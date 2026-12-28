r"""Pre-encoded 48 kHz AudioVAE multi-turn dataset builder for Liseor-Director x VoxCPM2 (Marche 2).

Recovers 100% exact verbatim French & English words (preserving `« » — "` dialogue marks!),
per-word CTC phoneme durations, speech-onset-aligned 160 ms patch boundaries, speaker-calibrated
F0 semitones (`* 6.0`, voiced-only, per-speaker quantiles), per-speaker median articulation rate,
per-speaker median RMS (eliminating calm-narration shout false positives), 7-axis emotions, and
6-axis vocal modes from pre-encoded `AudioVAE v2 48 kHz` (`shards/*.npz`) corpora:

Key Marche 2 QA invariants enforced deterministically:
1. **Zero duplicate shards & strict zero-leakage train/val split**: deduplicates `train.jsonl` +
   `val.jsonl` by `shard` path, strictly excludes `held_out_speakers` (`v09_male_dark`), and
   partitions by `(speaker_id, book_id, chapter_index)` (FR) and `(speaker_id, clip_key)` (EARS)
   BEFORE constructing separate `train_ref_pool` and `val_ref_pool` (0 shared shards, 0 shared
   clips, 0 ref->target leaks, 0 self-references).
2. **Exact EARS multi-window transcript recovery**: recovers ONLY each window's spoken words via
   English eSpeak phoneme matching (`_recover_window_words_and_spans`) instead of dumping the
   entire 20–35 s clip transcript onto partial `_w00`/`_w01` sub-windows.
3. **Speech-clean 10 ms -> 160 ms patch boundaries + `cond_patch_override`**: never slices across
   syllables; separates Turn `k-1` offset (`ceil(prev_speech_end_u / 16)`) from Turn `k` speech
   onset (`floor((cur_speech_start_u - 4) / 16)`) when a real pause exists, storing the silence
   boundary patch in `turn_{k}_cond_patch` to match the 40 ms subtractive pause clock at inference.
4. **Two-pass per-speaker calibration (Bugs #1, #2, #3)**: voiced-only F0 (`* 6.0` st) quantile
   registers (`p15`/`p85`), speaker-median pace normalization (`pace_ratio = pps / med_pps`),
   and speaker-median RMS normalization separating true shouts from firm narration.
5. **Calm-only `ref_pool` + 2/3-turn EARS contrast scenes + rare-mode oversampling (Bugs #3 & #6)**:
   EARS references come strictly from `_regular` clips; builds 2-turn `(regular -> extreme)` and
   3-turn `(regular -> extreme -> regular)` scenes so continuous KV-cache transitions from calm
   speech into full-lungs shouts / whispers / panic are trained directly (capped `<= 22%` EARS).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from transformers import LlamaTokenizerFast
from voxcpm.model.utils import mask_multichar_chinese_tokens

RESEARCH_CFM = Path(__file__).resolve().parents[2] / "liseor_cfm"
if str(RESEARCH_CFM) not in sys.path:
    sys.path.insert(0, str(RESEARCH_CFM))

from liseor_cfm.align_book import (  # noqa: E402
    match_audio_and_epub_chapters,
    read_epub_chapters,
    read_m4b_chapters,
)
from liseor_cfm.audiovae_wrapper import resolve_audiovae_files  # noqa: E402
from liseor_cfm.config import AudioConfig, EMOTION_AXES, SEGMENT_KINDS, VOCAL_MODE_AXES  # noqa: E402
from liseor_cfm.ears_ingest import fetch_ears_metadata  # noqa: E402
from liseor_cfm.phonemes import FrenchG2P, PhonemeVocab  # noqa: E402

from .tag_grammar import compile_turn_instruction, sanitize_spoken_text

_F0_ST_SCALE = float(AudioConfig().f0_st_scale)  # 6.0 semitones per normalized prosody unit
_CLAUSE_END_PUNCT = frozenset({".", "!", "?", "…", ";", "»"})
_STOP_FUNCTION_WORDS = frozenset(
    {
        "de", "du", "des", "le", "la", "les", "un", "une", "et", "ou", "où", "à", "au", "aux",
        "en", "dans", "sur", "par", "pour", "avec", "sans", "sous", "ce", "cet", "cette", "ces",
        "mon", "ton", "son", "ma", "ta", "sa", "mes", "tes", "ses", "nos", "vos", "leurs",
        "je", "tu", "il", "elle", "on", "nous", "vous", "ils", "elles", "me", "te", "se", "lui",
        "que", "qui", "quoi", "dont", "ne", "pas", "plus", "est", "sont", "était", "avait", "fait",
    }
)
_FR_INCISE_RE = re.compile(
    r"\b(?:dit|répondit|souffla|murmura|gronda|hurla|cria|chuchota|demanda|lança|grogna|"
    r"reprit|ajouta|siffla|ricana|coupa|susurra|geignit|aboya|fit|répliqua|rétorqua|tonna|"
    r"glapit|clama|grommela|marmonna|soupira|interrogea|ordonna|supplia)[-\s]+(?:t-)?(?:il|elle|on|ils|elles|je)\b",
    flags=re.IGNORECASE,
)
_FR_MONOLOGUE_RE = re.compile(
    r"\b(?:pensa|songea|se dit|se demanda|se répéta)[-\s]+(?:t-)?(?:il|elle|on|je)\b",
    flags=re.IGNORECASE,
)
_SEG_IDX = {name: i for i, name in enumerate(SEGMENT_KINDS)}


def classify_verbatim_french_segment_kind(text: str, shard_seg_kind_id: Optional[int] = None) -> str:
    """Classify verbatim French prose (preserving `« » — "`) into canonical segment_kind."""
    t = text.strip()
    if _FR_MONOLOGUE_RE.search(t):
        return "internal_monologue"
    if shard_seg_kind_id is not None and 0 <= shard_seg_kind_id < len(SEGMENT_KINDS):
        if SEGMENT_KINDS[shard_seg_kind_id] == "internal_monologue":
            return "internal_monologue"
    has_quote = ("«" in t) or ("»" in t) or ("—" in t) or t.startswith("–") or t.startswith("-") or ('"' in t) or ("“" in t)
    has_incise = bool(_FR_INCISE_RE.search(t))
    if has_incise and not has_quote:
        return "attribution"
    if has_quote:
        # Short pure incise after closing guillemet (e.g. `» souffla-t-il.`)
        if t.startswith("»") and has_incise and len(t.split()) <= 8:
            return "attribution"
        return "dialogue"
    if has_incise:
        return "attribution"
    if shard_seg_kind_id is not None and 0 <= shard_seg_kind_id < len(SEGMENT_KINDS):
        return SEGMENT_KINDS[shard_seg_kind_id]
    return "narration"


def load_voxcpm2_tokenizer(local_model_dir: Optional[Path] = None) -> Any:
    """Load and validate the VoxCPM2 tokenizer (ensuring `tokenizer.json` exists and emits non-empty IDs)."""
    if local_model_dir is None:
        env_dir = os.environ.get("LISEOR_VOXCPM2_MODEL_DIR", "").strip()
        if env_dir and Path(env_dir).is_dir():
            local_model_dir = Path(env_dir)
        else:
            cfg_p, _ = resolve_audiovae_files()
            local_model_dir = cfg_p.parent

    local_model_dir = Path(local_model_dir)
    if not (local_model_dir / "tokenizer.json").is_file() and not (local_model_dir / "tokenizer.model").is_file():
        from huggingface_hub import hf_hub_download

        tok_json = Path(hf_hub_download(repo_id="openbmb/VoxCPM2", filename="tokenizer.json"))
        for aux in ("tokenizer_config.json", "special_tokens_map.json"):
            try:
                hf_hub_download(repo_id="openbmb/VoxCPM2", filename=aux)
            except Exception:
                pass
        local_model_dir = tok_json.parent

    raw_tok = LlamaTokenizerFast.from_pretrained(str(local_model_dir))
    wrapped = mask_multichar_chinese_tokens(raw_tok)
    probe_ids = list(wrapped("bonjour"))
    if not probe_ids:
        raise RuntimeError(
            f"VoxCPM2 tokenizer loaded from {local_model_dir} returned empty token IDs! "
            f"Ensure tokenizer.json and tokenizer_config.json are present."
        )
    return wrapped


def _pad_mel_to_patches(mel_25hz: np.ndarray, patch_size: int = 4) -> np.ndarray:
    """Convert `[T_25hz, 64]` latents into `[N_patches, 4, 64]` using edge room-tone padding."""
    arr = np.asarray(mel_25hz, dtype=np.float16)
    rem = arr.shape[0] % patch_size
    if rem != 0:
        arr = np.pad(arr, ((0, patch_size - rem), (0, 0)), mode="edge")
    return arr.reshape(-1, patch_size, arr.shape[1])


def _extract_book_and_window_id(shard_rel: str) -> Tuple[str, int]:
    """Parse optional `_bNN` book tag and numeric `_wNNNN` window number from shard filename."""
    m_b = re.search(r"_b(\d+)_", shard_rel)
    book_id = f"b{int(m_b.group(1)):02d}" if m_b else "b00"
    m_w = re.search(r"_w(\d+)\.npz$", shard_rel)
    win_num = int(m_w.group(1)) if m_w else -1
    return book_id, win_num


def _build_chapter_phone_index(
    text: str,
    g2p: FrenchG2P,
    vocab: PhonemeVocab,
) -> Tuple[List[Any], List[str], List[Tuple[int, int]], List[Tuple[int, int]]]:
    """Phonemize chapter text and track exact source `(char_start, char_end)` spans per word.

    Fixes CRIT-07: keeping exact character offsets lets us slice verbatim text from `text`,
    retaining French `«`, `»`, `—`, `"` dialogue marks stripped by `FrenchG2P.phonemize_words`.
    """
    words = g2p.phonemize_words(text)
    flat_phones: List[str] = []
    phone_ranges: List[Tuple[int, int]] = []
    char_spans: List[Tuple[int, int]] = []

    cursor = 0
    n_txt = len(text)
    for gw in words:
        s0 = len(flat_phones)
        for ph in gw.phonemes:
            if ph in vocab.sym_to_id:
                flat_phones.append(ph)
        phone_ranges.append((s0, len(flat_phones)))

        # Locate `gw.surface` monotonically in `text` to preserve surrounding `«`/`»`/`—`
        surf = str(gw.surface or "")
        pos = text.find(surf, cursor) if surf else -1
        if pos < 0 and surf:
            # Case-insensitive fallback (e.g. expanded digit/symbol words)
            pos = text.lower().find(surf.lower(), cursor)
        if pos >= 0:
            end_pos = pos + len(surf)
            # Extend right across trailing punctuation + closing guillemets/quotes
            while end_pos < n_txt and text[end_pos] in " \t\u00a0\u202f,.;:?!…»”\"":
                if text[end_pos] in " \t\u00a0\u202f":
                    # Only include spaces if followed immediately by French spaced punctuation
                    look = end_pos + 1
                    while look < n_txt and text[look] in " \t\u00a0\u202f":
                        look += 1
                    if look < n_txt and text[look] in ",.;:?!…»”\"":
                        end_pos = look + 1
                        continue
                    break
                end_pos += 1
            char_spans.append((pos, end_pos))
            cursor = end_pos
        else:
            char_spans.append((cursor, cursor))

    return words, flat_phones, phone_ranges, char_spans


def _slice_verbatim_subturn_text(
    source_text: Optional[str],
    w_slice: Sequence[Dict[str, Any]],
) -> str:
    """Slice verbatim text (preserving opening `«`/`—` and closing `»`) for a word slice."""
    if source_text and w_slice and w_slice[0].get("char_start", -1) >= 0 and w_slice[-1].get("char_end", -1) > w_slice[0].get("char_start", -1):
        c0 = int(w_slice[0]["char_start"])
        c1 = int(w_slice[-1]["char_end"])
        # Pull in immediately preceding opening quote/dialogue dash (`« `, `— `, `“`)
        scan = c0
        while scan > 0 and source_text[scan - 1] in " \t\u00a0\u202f":
            scan -= 1
        while scan > 0 and source_text[scan - 1] in "«“\"—–-":
            scan -= 1
            c0 = scan
            while scan > 0 and source_text[scan - 1] in " \t\u00a0\u202f":
                scan -= 1
        raw = source_text[c0:c1].strip()
        if raw:
            return re.sub(r"\s+", " ", raw)
    return " ".join(str(w["text"]) for w in w_slice).strip()


def _recover_window_words_and_spans(
    z: Any,
    ch_words: Sequence[Any],
    flat_phones: Sequence[str],
    word_ranges: Sequence[Tuple[int, int]],
    cursor_hint: int,
    vocab: PhonemeVocab,
    *,
    char_spans: Optional[Sequence[Tuple[int, int]]] = None,
    source_text: Optional[str] = None,
) -> Optional[Tuple[List[Dict[str, Any]], int]]:
    """Map a shard's `token_ids` + `durations` back to exact orthographic words with 10 ms spans.

    Fixes CRIT-06: converts voiced vowel `pros[ti, 0]` from scaled units (`f0_rel_st / 6.0`)
    back to true semitones (`* 6.0`) and sets `f0_mean_st = None` for unvoiced words instead
    of diluting with `0.0`.
    """
    tids = z["token_ids"]
    durs = z["durations"]
    pros = z["prosody"]  # [L, 3]: f0_rel_st / 6.0, energy_z (dB / 6.0), roughness
    emos = z["emotions"]  # [L, 7]
    modes = z["vocal_modes"]  # [L, 6]
    seg_kinds = z["segment_kinds"] if "segment_kinds" in z.files else None

    speech_tok_indices: List[int] = []
    query_phones: List[str] = []
    for idx, tid in enumerate(tids):
        sym = vocab.id_to_sym[int(tid)]
        if sym not in ("<pad>", "<sil>", "<breath>") and not sym.startswith("<p:"):
            speech_tok_indices.append(idx)
            query_phones.append(sym)

    n_q = len(query_phones)
    if n_q < 4 or len(flat_phones) < n_q:
        return None

    found = -1
    lo = max(0, cursor_hint - 60)
    hi = len(flat_phones) - n_q + 1
    q0 = query_phones[0]
    for s in range(lo, hi):
        if flat_phones[s] == q0 and list(flat_phones[s : s + n_q]) == query_phones:
            found = s
            break
    if found < 0:
        for s in range(0, min(lo, hi)):
            if flat_phones[s] == q0 and list(flat_phones[s : s + n_q]) == query_phones:
                found = s
                break
    if found < 0:
        return None

    cum_u = np.zeros(len(durs) + 1, dtype=np.int32)
    np.cumsum(durs, out=cum_u[1:])

    w0 = next((i for i, (_, b) in enumerate(word_ranges) if b > found), -1)
    w1 = next((i for i in range(len(word_ranges) - 1, -1, -1) if word_ranges[i][0] < found + n_q), -1)
    if w0 < 0 or w1 < w0:
        return None

    word_records: List[Dict[str, Any]] = []
    prev_last_tok_idx = -1
    for wi in range(w0, w1 + 1):
        p_a, p_b = word_ranges[wi]
        ov_a = max(found, p_a) - found
        ov_b = min(found + n_q, p_b) - found
        if ov_b <= ov_a:
            continue
        t_first = speech_tok_indices[ov_a]
        t_last = speech_tok_indices[ov_b - 1]

        lead_sil_u = 0
        sil_start_u = int(cum_u[t_first])
        scan_lo = prev_last_tok_idx + 1
        for ti in range(scan_lo, t_first):
            sym_i = vocab.id_to_sym[int(tids[ti])]
            if sym_i in ("<sil>", "<breath>") and int(durs[ti]) > 0:
                if lead_sil_u == 0:
                    sil_start_u = int(cum_u[ti])
                lead_sil_u += int(durs[ti])

        vowel_ms = 0
        n_vowels = 0
        word_speech_ms = 0
        f0_voiced_st: List[float] = []
        rms_db_vals: List[float] = []
        for qi in range(ov_a, ov_b):
            ti = speech_tok_indices[qi]
            d_ms = int(durs[ti]) * 10
            word_speech_ms += d_ms
            sym_i = vocab.id_to_sym[int(tids[ti])]
            if vocab.is_vowel(sym_i):
                vowel_ms += d_ms
                n_vowels += 1
                raw_f0 = float(pros[ti, 0])
                # CRIT-06 fix: pros[:, 0] == 0.0 means unvoiced/missing F0; multiply voiced by 6.0 st!
                if abs(raw_f0) > 1e-4:
                    f0_voiced_st.append(raw_f0 * _F0_ST_SCALE)
            rms_db_vals.append(float(pros[ti, 1]) * 6.0)

        gw = ch_words[wi]
        cs, ce = char_spans[wi] if (char_spans is not None and wi < len(char_spans)) else (-1, -1)
        leading_quote_or_dash = False
        if source_text and cs > 0:
            scan = cs
            while scan > 0 and source_text[scan - 1] in " \t\u00a0\u202f":
                scan -= 1
            if scan > 0 and source_text[scan - 1] in "«—–\"“":
                leading_quote_or_dash = True

        sk_vote: Optional[int] = None
        if seg_kinds is not None and len(seg_kinds) > t_last:
            sk_vote = int(np.bincount(np.asarray(seg_kinds[t_first : t_last + 1], dtype=np.int64)).argmax())

        word_records.append(
            {
                "surface": gw.surface,
                "punct": gw.trailing_punct,
                "text": gw.surface + gw.trailing_punct,
                "char_start": cs,
                "char_end": ce,
                "leading_quote_or_dash": leading_quote_or_dash,
                "sil_start_u": sil_start_u,
                "speech_start_u": int(cum_u[t_first]),
                "speech_end_u": int(cum_u[t_last + 1]),
                "lead_pause_ms": lead_sil_u * 10,
                "vowel_ms": vowel_ms,
                "n_vowels": n_vowels,
                "speech_ms": max(10, word_speech_ms),
                "n_phones": ov_b - ov_a,
                "f0_mean_st": float(np.mean(f0_voiced_st)) if f0_voiced_st else None,
                "rms_db": float(np.mean(rms_db_vals)) if rms_db_vals else 0.0,
                "emo_vec": np.mean(emos[t_first : t_last + 1].astype(np.float32), axis=0),
                "mode_vec": np.mean(modes[t_first : t_last + 1].astype(np.float32), axis=0),
                "shard_seg_kind_id": sk_vote,
            }
        )
        prev_last_tok_idx = t_last

    if len(word_records) < 2:
        return None
    return word_records, found + n_q


def split_words_into_raw_subturns(
    word_records: Sequence[Dict[str, Any]],
    patches: np.ndarray,
    *,
    source_text: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Split a window's words into 1..4 raw sub-turns on syllable-safe 160 ms patch boundaries.

    Fixes CRIT-08 & Bug #4:
    - Never slices inside a word's speech span (`p_end_prev * 16 >= prev_word.speech_end_u` and
      `p_start_cur * 16 <= cur_word.speech_start_u + 1`).
    - When a real silence gap (`>= 160 ms`) separates Turn `k-1` and Turn `k`, ends Turn `k-1`
      at speech offset (`ceil(prev_end_u / 16)`) and starts Turn `k` near speech onset
      (`floor((cur_start_u - 4) / 16)`), recording `cond_patch_override = patches[p_start_cur - 1 : p_start_cur]`
      so Turn `k` does NOT bake hundreds of ms of silence inside `A_k` (matching inference!).
    """
    n_patches = int(patches.shape[0])
    n_words = len(word_records)
    if n_words == 0 or n_patches < 2:
        return []

    # Candidate split indices `wi` (start of a new turn at word `wi`)
    cand_splits: List[int] = []
    for wi in range(2, n_words - 1):
        prev_p = str(word_records[wi - 1]["punct"])
        cur_surf = str(word_records[wi]["surface"])
        pause_ms = int(word_records[wi]["lead_pause_ms"])
        is_quote_open = (
            bool(word_records[wi].get("leading_quote_or_dash", False))
            or cur_surf.startswith("«")
            or cur_surf.startswith("—")
            or "«" in prev_p
        )
        is_sent_end = any(ch in prev_p for ch in _CLAUSE_END_PUNCT)
        is_long_pause = pause_ms >= 280 and ("," in prev_p or "—" in prev_p or ":" in prev_p or is_sent_end)
        if is_sent_end or is_quote_open or is_long_pause:
            cand_splits.append(wi)

    # Choose syllable-safe patch bounds `[(w_start, w_end, p_start, p_end, cond_patch_override), ...]`
    chosen_word_starts = [0]
    chosen_p_ends: List[int] = []  # p_end of turn k
    chosen_p_starts: List[int] = [0]  # p_start of turn k
    chosen_cond_patches: List[Optional[np.ndarray]] = [None]

    for wi in cand_splits:
        if wi - chosen_word_starts[-1] < 2:
            continue
        prev_end_u = int(word_records[wi - 1]["speech_end_u"])
        cur_start_u = int(word_records[wi]["speech_start_u"])
        gap_u = cur_start_u - prev_end_u

        p_end_prev = int(math.ceil(prev_end_u / 16.0))
        if gap_u >= 16:
            # Real pause >= 160 ms: end Turn k-1 cleanly after speech, start Turn k near speech onset!
            p_start_cur = max(p_end_prev, int(max(0, cur_start_u - 4) // 16))
            p_start_cur = min(p_start_cur, int(cur_start_u // 16))
        else:
            # Tight gap < 160 ms: accept ONLY if patch grid lands cleanly without eating > 10 ms of speech!
            p_cand = int(math.ceil(prev_end_u / 16.0))
            if p_cand * 16 > cur_start_u + 1:
                # Try floor if it eats <= 10 ms of prev word and <= 10 ms of next word
                p_floor = int(prev_end_u // 16)
                if prev_end_u - p_floor * 16 <= 1 and p_floor * 16 <= cur_start_u:
                    p_cand = p_floor
                else:
                    continue
            p_end_prev = p_cand
            p_start_cur = p_cand

        # Enforce minimum turn duration >= 5 patches (0.80 s) on both sides
        if (p_end_prev - chosen_p_starts[-1]) < 5 or (n_patches - p_start_cur) < 5:
            continue

        chosen_word_starts.append(wi)
        chosen_p_ends.append(p_end_prev)
        chosen_p_starts.append(p_start_cur)
        if p_start_cur > p_end_prev and p_start_cur >= 1:
            chosen_cond_patches.append(patches[p_start_cur - 1 : p_start_cur].copy())
        else:
            chosen_cond_patches.append(None)
        if len(chosen_word_starts) >= 4:
            break

    chosen_word_starts.append(n_words)
    chosen_p_ends.append(n_patches)

    all_v_per_v = [
        w["vowel_ms"] / max(1, w["n_vowels"])
        for w in word_records
        if w["n_vowels"] > 0 and w["vowel_ms"] > 0
    ]
    base_vowel_ms = float(np.median(all_v_per_v)) if all_v_per_v else 85.0

    raw_turns: List[Dict[str, Any]] = []
    for ti in range(len(chosen_word_starts) - 1):
        wa, wb = chosen_word_starts[ti], chosen_word_starts[ti + 1]
        pa, pb = chosen_p_starts[ti], chosen_p_ends[ti]
        if pb <= pa:
            continue
        w_slice = word_records[wa:wb]
        txt = _slice_verbatim_subturn_text(source_text, w_slice)
        txt = sanitize_spoken_text(txt)
        if not txt:
            continue

        shard_sk_votes = [w["shard_seg_kind_id"] for w in w_slice if w.get("shard_seg_kind_id") is not None]
        shard_sk = int(Counter(shard_sk_votes).most_common(1)[0][0]) if shard_sk_votes else None
        sk_name = classify_verbatim_french_segment_kind(txt, shard_seg_kind_id=shard_sk)

        emo_mean = np.mean(np.stack([w["emo_vec"] for w in w_slice], axis=0), axis=0)
        mode_mean = np.mean(np.stack([w["mode_vec"] for w in w_slice], axis=0), axis=0)
        emo_dict = {EMOTION_AXES[i]: float(emo_mean[i]) for i in range(len(EMOTION_AXES))}
        mode_dict = {VOCAL_MODE_AXES[i]: float(mode_mean[i]) for i in range(len(VOCAL_MODE_AXES))}

        tot_phones = sum(int(w["n_phones"]) for w in w_slice)
        tot_speech_s = sum(int(w["speech_ms"]) for w in w_slice) / 1000.0
        phones_per_s = tot_phones / max(0.15, tot_speech_s)

        # Voiced-only F0 (true semitones) & voiced-only final F0 slope (fixes CRIT-06!)
        voiced_f0s = [float(w["f0_mean_st"]) for w in w_slice if w["f0_mean_st"] is not None]
        f0_shift_st: Optional[float] = float(np.median(voiced_f0s)) if voiced_f0s else None
        if len(voiced_f0s) >= 2 and w_slice[-1]["f0_mean_st"] is not None:
            final_f0_slope = float(w_slice[-1]["f0_mean_st"]) - float(np.median(voiced_f0s[:-1]))
        else:
            final_f0_slope = 0.0

        raw_rms_db = float(np.mean([float(w["rms_db"]) for w in w_slice]))

        # Detect strongest stretched focal word inside this sub-turn (slightly widened for Marche 2)
        best_stretch_w: Optional[str] = None
        best_stretch_r = 1.0
        for idx_in_t, w in enumerate(w_slice):
            surf_clean = re.sub(r"[^A-Za-zÀ-ÖØ-öø-ÿœŒæÆ]+", "", w["surface"])
            if len(surf_clean) < 3 or surf_clean.lower() in _STOP_FUNCTION_WORDS or w["n_vowels"] <= 0:
                continue
            expected_ms = base_vowel_ms * w["n_vowels"]
            ratio = float(w["vowel_ms"]) / max(35.0, expected_ms)
            is_final = (idx_in_t == len(w_slice) - 1) or any(c in w["punct"] for c in _CLAUSE_END_PUNCT)
            thresh = 1.95 if is_final else 1.65
            if ratio >= thresh and w["vowel_ms"] >= 165 and ratio > best_stretch_r:
                best_stretch_r = ratio
                best_stretch_w = surf_clean

        # Measure actual silence retained inside Turn k (0..150 ms after speech-onset slicing!)
        retained_lead_ms = max(0, (int(w_slice[0]["speech_start_u"]) - pa * 16) * 10) if ti > 0 else 0
        raw_gap_ms = int(w_slice[0]["lead_pause_ms"]) if ti > 0 else 0

        raw_turns.append(
            {
                "text": txt,
                "patches": patches[pa:pb],
                "cond_patch_override": chosen_cond_patches[ti],
                "patch_span": (pa, pb),
                "segment_kind": sk_name,
                "emotions": emo_dict,
                "vocal_modes": mode_dict,
                "phones_per_s": phones_per_s,
                "f0_shift_st": f0_shift_st,
                "raw_rms_db": raw_rms_db,
                "final_f0_slope_st": final_f0_slope,
                "ends_with_excl": "!" in str(w_slice[-1]["punct"]) or txt.rstrip(" »\"”").endswith("!"),
                "ends_with_question": "?" in str(w_slice[-1]["punct"]) or txt.rstrip(" »\"”").endswith("?"),
                "leading_pause_ms": retained_lead_ms,
                "raw_inter_turn_gap_ms": raw_gap_ms,
                "stretched_word": best_stretch_w,
                "stretch_ratio": best_stretch_r,
            }
        )

    return raw_turns


def compute_speaker_calibration_stats(
    raw_turns_by_speaker: Dict[str, Sequence[Dict[str, Any]]],
) -> Dict[str, Dict[str, float]]:
    """Compute per-speaker robust quantiles for F0 (st), articulation rate (phones/s), and RMS (dB).

    Fixes Bugs #1, #2, #3 by calibrating every speaker against their OWN vocal baseline.
    """
    stats: Dict[str, Dict[str, float]] = {}
    for spk, turns in raw_turns_by_speaker.items():
        pps_vals = [float(t["phones_per_s"]) for t in turns if float(t.get("phones_per_s", 0.0)) > 2.0]
        f0_vals = [float(t["f0_shift_st"]) for t in turns if t.get("f0_shift_st") is not None]
        rms_vals = [float(t["raw_rms_db"]) for t in turns if np.isfinite(float(t.get("raw_rms_db", 0.0)))]

        pps_med = float(np.median(pps_vals)) if pps_vals else 11.8
        pps_p15 = float(np.percentile(pps_vals, 15)) if len(pps_vals) >= 8 else pps_med * 0.87
        pps_p85 = float(np.percentile(pps_vals, 85)) if len(pps_vals) >= 8 else pps_med * 1.13

        f0_med = float(np.median(f0_vals)) if f0_vals else 0.0
        f0_p15 = float(np.percentile(f0_vals, 15)) if len(f0_vals) >= 8 else f0_med - 2.0
        f0_p85 = float(np.percentile(f0_vals, 85)) if len(f0_vals) >= 8 else f0_med + 2.0

        rms_med = float(np.median(rms_vals)) if rms_vals else 0.0
        rms_p95 = float(np.percentile(rms_vals, 95)) if len(rms_vals) >= 8 else rms_med + 4.5

        stats[spk] = {
            "pps_med": pps_med,
            "pps_p15": pps_p15,
            "pps_p85": pps_p85,
            "f0_med": f0_med,
            "f0_p15": f0_p15,
            "f0_p85": f0_p85,
            "rms_med": rms_med,
            "rms_p95": rms_p95,
        }
    return stats


def compile_calibrated_subturns(
    raw_turns: Sequence[Dict[str, Any]],
    *,
    spk_stats: Optional[Dict[str, float]] = None,
    is_elderly: bool = False,
    seed: int = 0,
) -> List[Tuple[str, str, np.ndarray, Dict[str, Any]]]:
    """Compile calibrated French instructions for a sequence of raw sub-turns (including narrator contamination)."""
    st = spk_stats or {}
    pps_med = float(st.get("pps_med", 11.8))
    pps_p15 = float(st.get("pps_p15", pps_med * 0.87))
    pps_p85 = float(st.get("pps_p85", pps_med * 1.13))
    f0_med = float(st.get("f0_med", 0.0))
    f0_p15 = float(st.get("f0_p15", f0_med - 2.0))
    f0_p85 = float(st.get("f0_p85", f0_med + 2.0))
    rms_med = float(st.get("rms_med", 0.0))

    out: List[Tuple[str, str, np.ndarray, Dict[str, Any]]] = []
    for ti, rt in enumerate(raw_turns):
        contam: Optional[str] = None
        if rt["segment_kind"] in ("narration", "attribution") and len(raw_turns) > 1:
            neighbors = []
            if ti > 0:
                neighbors.append(raw_turns[ti - 1])
            if ti + 1 < len(raw_turns):
                neighbors.append(raw_turns[ti + 1])
            for nb in neighbors:
                if nb["segment_kind"] == "dialogue":
                    if nb["emotions"].get("fear", 0.0) + nb["emotions"].get("tense", 0.0) >= 0.40:
                        contam = "fear"
                    elif nb["emotions"].get("anger", 0.0) >= 0.30 or nb["vocal_modes"].get("shout", 0.0) >= 0.45:
                        contam = "anger"

        pps = float(rt["phones_per_s"])
        pace_ratio = pps / max(4.0, pps_med)
        pace_band: Optional[str] = "normal"
        if pps <= min(pps_p15, pps_med * 0.90):
            pace_band = "slow"
        elif pps >= max(pps_p85, pps_med * 1.10):
            pace_band = "fast"

        f0_val = rt.get("f0_shift_st")
        f0_rel_spk = (float(f0_val) - f0_med) if f0_val is not None else 0.0
        f0_register: Optional[str] = "normal"
        if f0_val is not None:
            if float(f0_val) <= f0_p15 and f0_rel_spk <= -1.0:
                f0_register = "low"
            elif float(f0_val) >= f0_p85 and f0_rel_spk >= 1.0:
                f0_register = "high"

        rms_rel_db = float(rt["raw_rms_db"]) - rms_med

        inst = compile_turn_instruction(
            segment_kind=rt["segment_kind"],
            emotions=rt["emotions"],
            vocal_modes=rt["vocal_modes"],
            pace_ratio=pace_ratio,
            pace_band=pace_band,
            f0_shift_st=f0_rel_spk,
            f0_register=f0_register,
            rms_rel_db=rms_rel_db,
            final_f0_slope_st=float(rt["final_f0_slope_st"]),
            ends_with_excl=bool(rt["ends_with_excl"]),
            ends_with_question=bool(rt["ends_with_question"]),
            stretched_word=rt["stretched_word"],
            stretch_ratio=float(rt["stretch_ratio"]),
            narrator_contamination=contam,
            is_elderly_cracked=is_elderly,
            seed=seed + ti * 31,
            allow_empty_neutral_prob=0.10 if len(raw_turns) == 1 else 0.0,
        )
        meta = {
            "segment_kind": rt["segment_kind"],
            "leading_pause_ms": int(rt["leading_pause_ms"]),
            "raw_inter_turn_gap_ms": int(rt.get("raw_inter_turn_gap_ms", 0)),
            "stretched_word": rt["stretched_word"],
            "narrator_contamination": contam,
            "pace_band": pace_band,
            "f0_register": f0_register,
            "rms_rel_db": round(rms_rel_db, 2),
            "cond_patch_override": rt.get("cond_patch_override"),
        }
        out.append((inst, rt["text"], rt["patches"], meta))
    return out


def _split_words_into_subturns(
    word_records: Sequence[Dict[str, Any]],
    patches: np.ndarray,
    *,
    speaker_id: str,
    is_elderly: bool,
    seed: int,
    source_text: Optional[str] = None,
    spk_stats: Optional[Dict[str, float]] = None,
) -> List[Tuple[str, str, np.ndarray, Dict[str, Any]]]:
    """Convenience wrapper combining syllable-safe splitting + calibrated instruction compilation."""
    del speaker_id
    raw = split_words_into_raw_subturns(word_records, patches, source_text=source_text)
    return compile_calibrated_subturns(raw, spk_stats=spk_stats, is_elderly=is_elderly, seed=seed)


def _is_calm_french_shard(z: Any) -> bool:
    """Return True if a French shard has calm neutral delivery suitable as a mono-reader reference anchor."""
    emos = np.mean(z["emotions"].astype(np.float32), axis=0)
    modes = np.mean(z["vocal_modes"].astype(np.float32), axis=0)
    emo = {EMOTION_AXES[i]: float(emos[i]) for i in range(len(EMOTION_AXES))}
    mode = {VOCAL_MODE_AXES[i]: float(modes[i]) for i in range(len(VOCAL_MODE_AXES))}
    return (
        mode.get("shout", 0.0) < 0.15
        and mode.get("whisper", 0.0) < 0.15
        and emo.get("anger", 0.0) < 0.25
        and emo.get("fear", 0.0) < 0.25
    )


def _compute_tag_qa_distribution(entries: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute QA tag frequency distribution across all turns in a manifest split."""
    turns = [t for e in entries for t in e.get("turns", [])]
    n = max(1, len(turns))
    checks = {
        "registre_grave": ("registre plus grave", "timbre posé plus bas"),
        "registre_aigu": ("registre plus aigu", "timbre plus clair et haut"),
        "debit_lent": ("débit lent", "rythme ralenti"),
        "debit_rapide": ("débit rapide", "rythme vif"),
        "true_shout": ("hurle à pleins poumons", "aboie violemment", "crie à pleine voix", "tonne puissamment"),
        "firm_assertive": ("ton ferme et appuyé", "voix sèche, autoritaire", "ton dur et nerveux", "voix pressante et irritée"),
        "whisper": ("chuchotement", "murmure rauque", "souffle discret", "voix chuchotée"),
        "fear_tremor_pain": ("chevrotante", "tremblant", "effroi", "panique", "douleur et de détresse"),
        "stretched_word": ("étirant", "allongée", "allongement vocalique"),
        "dialogue_role": ("dialogue naturel", "réplique parlée", "prise de parole"),
        "attribution_role": ("incise",),
        "monologue_role": ("monologue", "pensée interne", "réflexion intérieure"),
        "narrator_contamination": ("contaminé", "gagnée par la peur", "sombre et nerveuse", "chargée de tension"),
        "pause_text_leak": ("pause de ", "ms de silence", "pause "),
    }
    counts: Dict[str, Dict[str, Any]] = {}
    for name, kws in checks.items():
        c = sum(1 for t in turns if any(k in str(t.get("instruction", "")).lower() for k in kws))
        counts[name] = {"count": c, "pct": round(100.0 * c / n, 2)}

    # Also count segment kinds from turn metadata
    sk_dist = Counter(str((t.get("meta") or {}).get("segment_kind", "unknown")) for t in turns)
    ears_turns = sum(len(e.get("turns", [])) for e in entries if str(e.get("speaker_id", "")).startswith("ears_"))
    return {
        "total_turns": len(turns),
        "ears_turns": ears_turns,
        "ears_turn_share_pct": round(100.0 * ears_turns / n, 2),
        "segment_kind_counts": dict(sk_dist),
        "tag_frequencies": counts,
    }


def _deduplicate_shard_meta(raw_train: Sequence[Dict[str, Any]], raw_val: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
    """Deduplicate shard rows strictly by normalized `shard` path (fixes 3x EARS duplication)."""
    seen: Set[str] = set()
    unique: List[Dict[str, Any]] = []
    dups = 0
    for m in list(raw_train) + list(raw_val):
        key = str(m.get("shard", "")).replace("\\", "/")
        if not key or key in seen:
            dups += 1
            continue
        seen.add(key)
        unique.append(m)
    return unique, dups


def build_voxcpm2_multiturn_dataset(
    *,
    shards_root: Path = Path(os.environ.get("LISEOR_SHARDS_ROOT", "work/liseor_v2_shards")),
    packed_books_root: Path = Path(os.environ.get("LISEOR_PACKED_BOOKS_ROOT", "work/packed_books")),
    ears_cache_dir: Path = Path(os.environ.get("LISEOR_EARS_CACHE", "work/ears_meta_cache")),
    out_dir: Path = Path(os.environ.get("LISEOR_M2_OUT_DIR", "work/voxcpm2_m2_dataset")),
    held_out_speakers: Sequence[str] = ("v09_male_dark",),
    elderly_speakers: Sequence[str] = ("v10_male_raspy",),
    max_fr_hours: float = 15.5,
    val_ratio: float = 0.08,
    max_ears_turn_share: float = 0.22,
    seed: int = 42,
    max_chapters_per_book: int = 0,
    tokenizer: Optional[Any] = None,
    fr_g2p: Optional[FrenchG2P] = None,
    en_g2p: Optional[FrenchG2P] = None,
    ears_metadata_override: Optional[Tuple[Dict[str, str], Dict[str, Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    """Build calibrated, zero-leakage pre-encoded AudioVAE multi-turn dataset (Marche 2)."""
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scenes_dir = out_dir / "scenes"
    scenes_dir.mkdir(parents=True, exist_ok=True)

    held_out = set(held_out_speakers)
    elderly_set = set(elderly_speakers)
    vocab = PhonemeVocab()
    g2p_fr = fr_g2p if fr_g2p is not None else FrenchG2P(backend="espeak")
    g2p_en = en_g2p if en_g2p is not None else FrenchG2P(backend="espeak", language="en-us")
    tok = tokenizer if tokenizer is not None else load_voxcpm2_tokenizer()

    raw_train = [json.loads(l) for l in (shards_root / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    raw_val = (
        [json.loads(l) for l in (shards_root / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        if (shards_root / "val.jsonl").is_file()
        else []
    )
    unique_meta, duplicate_shards_dropped = _deduplicate_shard_meta(raw_train, raw_val)
    all_meta = [m for m in unique_meta if str(m["speaker_id"]) not in held_out]

    # Group French shards by `(spk, book_id, ch_idx)` and EARS shards by `spk`
    by_spk_book_ch: Dict[Tuple[str, str, int], List[Dict[str, Any]]] = defaultdict(list)
    ears_by_spk: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for m in all_meta:
        spk = str(m["speaker_id"])
        if m.get("ears_clip"):
            ears_by_spk[spk].append(m)
        else:
            book_id, _ = _extract_book_and_window_id(str(m["shard"]))
            ch_idx = int(m.get("chapter_index", 0))
            by_spk_book_ch[(spk, book_id, ch_idx)].append(m)

    if ears_by_spk:
        if ears_metadata_override is not None:
            ears_transcripts, ears_spk_stats = ears_metadata_override
        else:
            ears_transcripts, ears_spk_stats = fetch_ears_metadata(ears_cache_dir)
    else:
        ears_transcripts, ears_spk_stats = {}, {}

    # ------------------------------------------------------------------
    # Step 1: Deterministic Group-Level Train/Val Split BEFORE ref_pool!
    # ------------------------------------------------------------------
    # Partition French chapters & EARS clips into strictly disjoint train vs val groups
    allowed_fr_groups: Set[Tuple[str, str, int]] = set()
    fr_groups_by_spk_book: Dict[Tuple[str, str], List[Tuple[str, str, int]]] = defaultdict(list)
    for grp in sorted(by_spk_book_ch.keys()):
        fr_groups_by_spk_book[(grp[0], grp[1])].append(grp)
    for _sb, grps in fr_groups_by_spk_book.items():
        kept = grps[:max_chapters_per_book] if max_chapters_per_book > 0 else grps
        allowed_fr_groups.update(kept)

    val_fr_groups: Set[Tuple[str, str, int]] = set()
    fr_groups_by_spk: Dict[str, List[Tuple[str, str, int]]] = defaultdict(list)
    for grp in sorted(allowed_fr_groups):
        fr_groups_by_spk[grp[0]].append(grp)
    for spk, grps in fr_groups_by_spk.items():
        if len(grps) >= 2:
            n_val_g = max(1, int(round(len(grps) * val_ratio)))
            for g in grps[-n_val_g:]:
                val_fr_groups.add(g)

    val_ears_clips: Set[Tuple[str, str]] = set()
    for spk, items in sorted(ears_by_spk.items()):
        # Keep `_regular` clips in train ref pool when scarce; split non-regular clips cleanly
        non_reg_clips = sorted({str(m["ears_clip"]) for m in items if not str(m["ears_clip"]).lower().endswith("_regular")})
        if len(non_reg_clips) >= 4:
            n_v = max(1, int(round(len(non_reg_clips) * val_ratio)))
            for ck in non_reg_clips[-n_v:]:
                val_ears_clips.add((spk, ck))

    # Helper to decide split of any shard
    def _is_val_shard(m: Dict[str, Any]) -> bool:
        spk = str(m["speaker_id"])
        if m.get("ears_clip"):
            return (spk, str(m["ears_clip"])) in val_ears_clips
        book_id, _ = _extract_book_and_window_id(str(m["shard"]))
        return (spk, book_id, int(m.get("chapter_index", 0))) in val_fr_groups

    # ------------------------------------------------------------------
    # Step 2: Build Strictly Disjoint Calm-Only `ref_pool` per Split!
    # ------------------------------------------------------------------
    # Notice: EARS val clips still need a `_regular` ref that is NEVER a val target clip!
    train_ref_pool: Dict[str, List[Tuple[str, np.ndarray]]] = defaultdict(list)
    val_ref_pool: Dict[str, List[Tuple[str, np.ndarray]]] = defaultdict(list)

    def _collect_ref_into(pool: Dict[str, List[Tuple[str, np.ndarray]]], m: Dict[str, Any], *, require_calm_fr: bool) -> None:
        spk = str(m["speaker_id"])
        if len(pool[spk]) >= 12:
            return
        dur = float(m.get("duration_s", 0.0))
        if not (2.4 <= dur <= 19.0):
            return
        if m.get("ears_clip"):
            if not str(m["ears_clip"]).lower().endswith("_regular"):
                return
        z = np.load(shards_root / m["shard"])
        if (not m.get("ears_clip")) and require_calm_fr and not _is_calm_french_shard(z):
            return
        p = _pad_mel_to_patches(z["mel"])[:40]  # cap ref anchor at 6.4 s (40 patches)
        if p.shape[0] >= 12:
            pool[spk].append((str(m["shard"]), p))

    # First pass: strict calm-only refs per split (with non-val `_regular` refs for EARS)
    for m in all_meta:
        is_v = _is_val_shard(m)
        if m.get("ears_clip"):
            # `_regular` clips are never in `val_ears_clips`; partition half of `_regular` windows for val refs if >=2 exist
            if str(m["ears_clip"]).lower().endswith("_regular"):
                _collect_ref_into(train_ref_pool, m, require_calm_fr=False)
        else:
            _collect_ref_into(val_ref_pool if is_v else train_ref_pool, m, require_calm_fr=True)

    # Relaxed FR fallback if a speaker had 0 calm-filtered shards inside its split
    for m in all_meta:
        if m.get("ears_clip"):
            continue
        spk = str(m["speaker_id"])
        is_v = _is_val_shard(m)
        pool = val_ref_pool if is_v else train_ref_pool
        if len(pool[spk]) < 2:
            _collect_ref_into(pool, m, require_calm_fr=False)

    # Dedicated val refs for EARS (only regular clips; never in val targets so zero target leak)
    for spk, items in sorted(ears_by_spk.items()):
        regs = train_ref_pool.get(spk, [])
        if regs:
            val_ref_pool[spk] = list(regs)

    # ------------------------------------------------------------------
    # Step 3: Pass 1 French Recovery (Verbatim Text + Raw Prosody)
    # ------------------------------------------------------------------
    manifest_book_map: Dict[str, Tuple[Optional[Path], Optional[Path]]] = {}
    bm_path = packed_books_root / "books_manifest.json"
    if bm_path.is_file():
        try:
            bm_rows = json.loads(bm_path.read_text(encoding="utf-8"))
            if isinstance(bm_rows, list):
                for row in bm_rows:
                    if not isinstance(row, dict) or not row.get("speaker_id"):
                        continue
                    sp_k = str(row["speaker_id"])
                    ep_raw = row.get("epub")
                    au_raw = row.get("m4b") or row.get("mka")
                    ep_cand = (packed_books_root / Path(str(ep_raw)).name) if ep_raw else None
                    au_cand = (packed_books_root / Path(str(au_raw)).name) if au_raw else None
                    manifest_book_map[sp_k] = (
                        ep_cand if (ep_cand and ep_cand.is_file()) else None,
                        au_cand if (au_cand and au_cand.is_file()) else None,
                    )
        except Exception:
            pass

    def _resolve_book_pair(spk_name: str) -> Tuple[Optional[Path], Optional[Path]]:
        if spk_name in manifest_book_map:
            ep_m, au_m = manifest_book_map[spk_name]
            if ep_m and au_m:
                return ep_m, au_m
        for ext in (".mka", ".m4b"):
            ep_p = packed_books_root / f"{spk_name}.epub"
            au_p = packed_books_root / f"{spk_name}{ext}"
            if ep_p.is_file() and au_p.is_file():
                return ep_p, au_p
        if packed_books_root.is_dir():
            eps = sorted(packed_books_root.glob(f"{spk_name}*.epub"))
            aus = sorted(packed_books_root.glob(f"{spk_name}*.m4b")) + sorted(packed_books_root.glob(f"{spk_name}*.mka"))
            if eps and aus:
                return eps[0], aus[0]
        return None, None

    epub_chapter_texts: Dict[Tuple[str, int], str] = {}
    epub_all_chapters_by_spk: Dict[str, List[str]] = {}
    epub_phone_cache: Dict[Tuple[str, int], Tuple[List[Any], List[str], List[Tuple[int, int]], List[Tuple[int, int]]]] = {}
    french_speakers = sorted({spk for (spk, _, _) in by_spk_book_ch.keys()})
    for spk in french_speakers:
        ep_p, mk_p = _resolve_book_pair(spk)
        if ep_p is not None and mk_p is not None:
            ep_c = read_epub_chapters(ep_p)
            epub_all_chapters_by_spk[spk] = [ec.text for ec in ep_c if ec.text and ec.text.strip()]
            a_c = read_m4b_chapters(mk_p)
            for ac, ec, _ in match_audio_and_epub_chapters(a_c, ep_c):
                epub_chapter_texts[(spk, ac.index)] = ec.text

    def _get_epub_indexed(spk_name: str, ep_pos: int) -> Tuple[str, List[Any], List[str], List[Tuple[int, int]], List[Tuple[int, int]]]:
        txt = epub_all_chapters_by_spk[spk_name][ep_pos]
        key = (spk_name, ep_pos)
        if key not in epub_phone_cache:
            epub_phone_cache[key] = _build_chapter_phone_index(txt, g2p_fr, vocab)
        cw, fp, wr, cs = epub_phone_cache[key]
        return txt, cw, fp, wr, cs

    fr_raw_windows: List[Dict[str, Any]] = []
    raw_turns_by_speaker: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    matched_windows = 0
    total_fr_windows = 0

    for (spk, book_id, ch_idx), items in sorted(by_spk_book_ch.items()):
        if (spk, book_id, ch_idx) not in allowed_fr_groups:
            continue
        ch_txt = epub_chapter_texts.get((spk, ch_idx))
        has_epub = ch_txt is not None
        if ch_txt is None:
            tr_p = shards_root / "transcripts" / f"{spk}_ch{ch_idx:02d}.txt"
            if tr_p.is_file():
                ch_txt = tr_p.read_text(encoding="utf-8")
        if not ch_txt and spk not in epub_all_chapters_by_spk:
            continue

        items_sorted = sorted(items, key=lambda x: (_extract_book_and_window_id(str(x["shard"]))[1], str(x["shard"])))
        ch_words, flat_phones, word_ranges, char_spans = (
            _build_chapter_phone_index(ch_txt, g2p_fr, vocab) if ch_txt else ([], [], [], [])
        )

        # Self-healing EPUB chapter matcher: if audio chapter indices differed between `.mka` and raw `.m4b`,
        # probe the speaker's EPUB chapters once using the first shard's phoneme sequence!
        if spk in epub_all_chapters_by_spk and items_sorted:
            z0 = np.load(shards_root / items_sorted[0]["shard"])
            probe0 = (
                _recover_window_words_and_spans(
                    z0, ch_words, flat_phones, word_ranges, 0, vocab, char_spans=char_spans, source_text=ch_txt
                )
                if flat_phones
                else None
            )
            if probe0 is None:
                for ep_pos in range(len(epub_all_chapters_by_spk[spk])):
                    cand_txt, cw, fp, wr, cs = _get_epub_indexed(spk, ep_pos)
                    if _recover_window_words_and_spans(
                        z0, cw, fp, wr, 0, vocab, char_spans=cs, source_text=cand_txt
                    ) is not None:
                        ch_txt, ch_words, flat_phones, word_ranges, char_spans = cand_txt, cw, fp, wr, cs
                        has_epub = True
                        break
        if not ch_txt or not flat_phones:
            continue

        cursor = 0

        for it in items_sorted:
            total_fr_windows += 1
            z = np.load(shards_root / it["shard"])
            rec = _recover_window_words_and_spans(
                z,
                ch_words,
                flat_phones,
                word_ranges,
                cursor,
                vocab,
                char_spans=char_spans,
                source_text=ch_txt,
            )
            if rec is None:
                continue
            w_recs, cursor = rec
            matched_windows += 1
            patches = _pad_mel_to_patches(z["mel"])
            _, w_num = _extract_book_and_window_id(str(it["shard"]))
            raw_subturns = split_words_into_raw_subturns(w_recs, patches, source_text=ch_txt)
            if not raw_subturns:
                continue
            raw_turns_by_speaker[spk].extend(raw_subturns)
            fr_raw_windows.append(
                {
                    "speaker_id": spk,
                    "book_id": book_id,
                    "chapter_index": ch_idx,
                    "window_num": w_num,
                    "shard": str(it["shard"]),
                    "is_val": (spk, book_id, ch_idx) in val_fr_groups,
                    "has_epub": has_epub,
                    "raw_subturns": raw_subturns,
                }
            )

    # ------------------------------------------------------------------
    # Step 4: Two-Pass Per-Speaker Calibration & French Scene Assembly
    # ------------------------------------------------------------------
    speaker_cal_stats = compute_speaker_calibration_stats(raw_turns_by_speaker)

    fr_window_entries: List[Dict[str, Any]] = []
    for idx_w, win in enumerate(fr_raw_windows):
        spk = win["speaker_id"]
        subturns = compile_calibrated_subturns(
            win["raw_subturns"],
            spk_stats=speaker_cal_stats.get(spk),
            is_elderly=(spk in elderly_set),
            seed=seed + idx_w * 17,
        )
        if not subturns:
            continue
        tot_p = sum(int(st[2].shape[0]) for st in subturns)
        has_stretch = any(st[3]["stretched_word"] is not None for st in subturns)
        has_dlg = any(st[3]["segment_kind"] != "narration" for st in subturns)
        has_contam = any(st[3]["narrator_contamination"] is not None for st in subturns)
        rms_vals = [float(st[3]["rms_rel_db"]) for st in subturns]
        has_dyn_contrast = (max(rms_vals) - min(rms_vals)) >= 3.5 if len(rms_vals) >= 2 else False
        score = (
            (2.5 if win["has_epub"] else 1.0)
            + (3.0 if len(subturns) >= 2 else 0.0)
            + (3.0 if has_stretch else 0.0)
            + (2.5 if has_contam else 0.0)
            + (2.0 if has_dyn_contrast else 0.0)
            + (1.5 if has_dlg else 0.0)
        )
        fr_window_entries.append(
            {
                **win,
                "duration_s": float(tot_p) * 0.160,
                "subturns": subturns,
                "has_stretch": has_stretch,
                "has_dyn_contrast": has_dyn_contrast,
                "priority_score": score,
            }
        )

    # Pair consecutive French windows strictly within the SAME `(spk, book_id, ch_idx, is_val)`
    train_fr_by_spk: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    val_candidates: List[Dict[str, Any]] = []

    i = 0
    while i < len(fr_window_entries):
        cur = fr_window_entries[i]
        paired = False
        if i + 1 < len(fr_window_entries):
            nxt = fr_window_entries[i + 1]
            if (
                nxt["speaker_id"] == cur["speaker_id"]
                and nxt["book_id"] == cur["book_id"]
                and nxt["chapter_index"] == cur["chapter_index"]
                and nxt["is_val"] == cur["is_val"]
                and cur["window_num"] >= 0
                and nxt["window_num"] == cur["window_num"] + 1
                and (cur["duration_s"] + nxt["duration_s"]) <= 33.5
                and (len(cur["subturns"]) + len(nxt["subturns"])) <= 6
            ):
                comb_turns = list(cur["subturns"]) + list(nxt["subturns"])
                sc_obj = {
                    "speaker_id": cur["speaker_id"],
                    "source_shards": [cur["shard"], nxt["shard"]],
                    "source_clips": [f"{cur['book_id']}_ch{cur['chapter_index']:02d}"],
                    "duration_s": cur["duration_s"] + nxt["duration_s"],
                    "turns": comb_turns,
                    "priority_score": cur["priority_score"] + nxt["priority_score"] + 3.0,
                    "has_stretch": cur["has_stretch"] or nxt["has_stretch"],
                    "has_dyn_contrast": cur["has_dyn_contrast"] or nxt["has_dyn_contrast"],
                    "is_val": cur["is_val"],
                    "lang": "fr",
                }
                if cur["is_val"]:
                    val_candidates.append(sc_obj)
                else:
                    train_fr_by_spk[cur["speaker_id"]].append(sc_obj)
                i += 2
                paired = True
        if not paired:
            sc_obj = {
                "speaker_id": cur["speaker_id"],
                "source_shards": [cur["shard"]],
                "source_clips": [f"{cur['book_id']}_ch{cur['chapter_index']:02d}"],
                "duration_s": cur["duration_s"],
                "turns": list(cur["subturns"]),
                "priority_score": cur["priority_score"],
                "has_stretch": cur["has_stretch"],
                "has_dyn_contrast": cur["has_dyn_contrast"],
                "is_val": cur["is_val"],
                "lang": "fr",
            }
            if cur["is_val"]:
                val_candidates.append(sc_obj)
            else:
                train_fr_by_spk[cur["speaker_id"]].append(sc_obj)
            i += 1

    # Balanced per-speaker French budget + targeted oversampling of high-contrast / stretched scenes
    selected_train_fr: List[Dict[str, Any]] = []
    per_spk_target_s = (max_fr_hours * 3600.0) / max(1, len(train_fr_by_spk))
    for spk, cands in sorted(train_fr_by_spk.items()):
        cands_ranked = sorted(cands, key=lambda x: x["priority_score"], reverse=True)
        acc_s = 0.0
        for c in cands_ranked:
            if acc_s >= per_spk_target_s and max_fr_hours > 0:
                break
            selected_train_fr.append(c)
            acc_s += float(c["duration_s"])
            # 2x oversample French scenes with genuine dynamic contrast or focal stretched words
            if c.get("has_dyn_contrast") or c.get("has_stretch"):
                selected_train_fr.append(c)

    # If small mini-smoke had only 1 chapter per speaker (so val_fr_groups was empty), carve out
    # non-overlapping tail scenes cleanly from selected_train_fr (removing ALL copies from train!)
    if not val_candidates and len(selected_train_fr) >= 4:
        seen_sh_val: Set[str] = set()
        n_v_target = max(1, int(round(len(selected_train_fr) * val_ratio)))
        picked_val: List[Dict[str, Any]] = []
        for c in reversed(selected_train_fr):
            if len(picked_val) >= n_v_target:
                break
            sh_set = set(c["source_shards"])
            if not sh_set.intersection(seen_sh_val):
                picked_val.append({**c, "is_val": True})
                seen_sh_val.update(sh_set)
        selected_train_fr = [c for c in selected_train_fr if not set(c["source_shards"]).intersection(seen_sh_val)]
        val_candidates.extend(picked_val)
        # Ensure val_ref_pool has non-overlapping calm refs from remaining train shards
        for spk, refs in train_ref_pool.items():
            safe_refs = [(sh, p) for sh, p in refs if sh not in seen_sh_val]
            if safe_refs and not val_ref_pool.get(spk):
                val_ref_pool[spk] = safe_refs

    # ------------------------------------------------------------------
    # Step 5: EARS Multi-Window Transcript Recovery + 2/3-Turn Contrast Scenes!
    # ------------------------------------------------------------------
    ears_window_scanned = 0
    ears_window_matched = 0
    ears_train_candidates: List[Dict[str, Any]] = []

    # Cache English phoneme indices per `clip_key` so repeated speakers reuse fast
    en_clip_index_cache: Dict[str, Tuple[List[Any], List[str], List[Tuple[int, int]], List[Tuple[int, int]]]] = {}

    for spk, items in sorted(ears_by_spk.items()):
        raw_id = spk.replace("ears_", "")
        spk_info = ears_spk_stats.get(raw_id, {})
        age_str = str(spk_info.get("age", "")).lower()
        # Only 66+ / 76+ are truly cracked elderly (fixes LOW-01: 56-65 is middle-aged)
        is_elderly = age_str.startswith("66") or age_str.startswith("76")

        regular_turns_train: List[Dict[str, Any]] = []
        extreme_turns_train: List[Dict[str, Any]] = []

        # Group by clip_key so cursor advances cleanly across `_w00`, `_w01`, `_w02`!
        by_clip: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for it in items:
            by_clip[str(it["ears_clip"])].append(it)

        for clip_key, clip_items in sorted(by_clip.items()):
            full_txt = str(ears_transcripts.get(clip_key, "")).strip()
            if not full_txt:
                continue
            if clip_key not in en_clip_index_cache:
                en_clip_index_cache[clip_key] = _build_chapter_phone_index(full_txt, g2p_en, vocab)
            ch_words, flat_phones, word_ranges, char_spans = en_clip_index_cache[clip_key]

            clip_items_sorted = sorted(clip_items, key=lambda x: (_extract_book_and_window_id(str(x["shard"]))[1], str(x["shard"])))
            cursor = 0
            is_val_clip = (spk, clip_key) in val_ears_clips

            for it in clip_items_sorted:
                ears_window_scanned += 1
                z = np.load(shards_root / it["shard"])
                patches = _pad_mel_to_patches(z["mel"])
                if patches.shape[0] < 4:
                    continue

                # CRIT-05 fix: recover ONLY this window's spoken words from `token_ids`!
                rec = _recover_window_words_and_spans(
                    z,
                    ch_words,
                    flat_phones,
                    word_ranges,
                    cursor,
                    vocab,
                    char_spans=char_spans,
                    source_text=full_txt,
                )
                if rec is not None:
                    w_recs, cursor = rec
                    win_txt = sanitize_spoken_text(_slice_verbatim_subturn_text(full_txt, w_recs))
                    ears_window_matched += 1
                    voiced_f0 = [float(w["f0_mean_st"]) for w in w_recs if w["f0_mean_st"] is not None]
                    f0_st = float(np.median(voiced_f0)) if voiced_f0 else 0.0
                    rms_db = float(np.mean([float(w["rms_db"]) for w in w_recs]))
                    tot_ph = sum(int(w["n_phones"]) for w in w_recs)
                    tot_s = sum(int(w["speech_ms"]) for w in w_recs) / 1000.0
                    pace_r = (tot_ph / max(0.15, tot_s)) / 12.5
                elif len(clip_items_sorted) == 1:
                    # Single-window full clip fallback ONLY when clip was NOT split into multiple windows
                    win_txt = sanitize_spoken_text(full_txt)
                    ears_window_matched += 1
                    f0_st, rms_db, pace_r = 0.0, 0.0, 1.0
                else:
                    # Multi-window clip whose exact sub-window words could not be matched -> skip!
                    continue

                if not win_txt:
                    continue

                emo_mean = np.mean(z["emotions"].astype(np.float32), axis=0)
                mode_mean = np.mean(z["vocal_modes"].astype(np.float32), axis=0)
                ck_low = clip_key.lower()
                is_regular = ck_low.endswith("_regular")
                inst = compile_turn_instruction(
                    segment_kind="narration" if is_regular else "dialogue",
                    emotions={EMOTION_AXES[j]: float(emo_mean[j]) for j in range(len(EMOTION_AXES))},
                    vocal_modes={VOCAL_MODE_AXES[j]: float(mode_mean[j]) for j in range(len(VOCAL_MODE_AXES))},
                    pace_ratio=pace_r,
                    f0_shift_st=f0_st,
                    rms_rel_db=rms_db,
                    ends_with_excl="!" in win_txt,
                    ends_with_question="?" in win_txt,
                    is_elderly_cracked=is_elderly,
                    ears_clip_stem=clip_key,
                    seed=seed + 100_000 + ears_window_matched,
                )
                turn_tuple = (
                    inst,
                    win_txt,
                    patches,
                    {
                        "segment_kind": "narration" if is_regular else "dialogue",
                        "leading_pause_ms": 0,
                        "stretched_word": None,
                        "narrator_contamination": None,
                        "ears_clip": clip_key,
                        "cond_patch_override": None,
                    },
                )
                rec_obj = {
                    "speaker_id": spk,
                    "shard": str(it["shard"]),
                    "clip_key": clip_key,
                    "duration_s": float(patches.shape[0]) * 0.160,
                    "turn": turn_tuple,
                    "is_high_priority": any(k in ck_low for k in ("_loud", "anger", "whisper", "fear", "pain", "distress", "_lowpitch", "_highpitch")),
                }
                if is_val_clip:
                    val_candidates.append(
                        {
                            "speaker_id": spk,
                            "source_shards": [str(it["shard"])],
                            "source_clips": [clip_key],
                            "duration_s": rec_obj["duration_s"],
                            "turns": [turn_tuple],
                            "is_val": True,
                            "lang": "en",
                        }
                    )
                elif is_regular:
                    regular_turns_train.append(rec_obj)
                else:
                    extreme_turns_train.append(rec_obj)

        # Build 2-turn `(regular -> extreme)` and 3-turn `(regular -> extreme -> regular)` contrast
        # scenes ONLY when enough disjoint `_regular` shards exist so `ref_patches` is strictly cross-clip!
        n_reg_pool = len(train_ref_pool.get(spk, []))
        for idx_ex, ex in enumerate(extreme_turns_train):
            ex_inst, ex_txt, ex_p, ex_meta = ex["turn"]
            if regular_turns_train and n_reg_pool >= 2:
                reg0 = regular_turns_train[idx_ex % len(regular_turns_train)]
                # Use quietest patch of reg0 as silence `cond_patch_override` (matches inference `sil_patch`)
                rf0 = reg0["turn"][2].astype(np.float32)
                sil_idx = int(np.argmin(rf0.var(axis=1).mean(axis=-1) + 0.15 * (rf0 ** 2).mean(axis=(1, 2))))
                sil_cond = reg0["turn"][2][sil_idx : sil_idx + 1].copy()

                ex_turn_with_cond = (ex_inst, ex_txt, ex_p, {**ex_meta, "cond_patch_override": sil_cond})
                turns_2 = [reg0["turn"], ex_turn_with_cond]
                src_sh = [reg0["shard"], ex["shard"]]
                src_cl = [reg0["clip_key"], ex["clip_key"]]
                dur_2 = reg0["duration_s"] + ex["duration_s"]

                # Every 3rd high-priority clip gets a 3-turn `(calm -> extreme -> calm recovery)` scene
                # when >= 3 regular shards exist (leaves >= 1 disjoint regular shard for ref_patches!)
                if ex["is_high_priority"] and len(regular_turns_train) >= 2 and n_reg_pool >= 3 and (idx_ex % 3 == 0):
                    reg1 = regular_turns_train[(idx_ex + 1) % len(regular_turns_train)]
                    if reg1["shard"] != reg0["shard"] and dur_2 + reg1["duration_s"] <= 34.0:
                        reg1_inst, reg1_txt, reg1_p, reg1_meta = reg1["turn"]
                        turns_2.append((reg1_inst, reg1_txt, reg1_p, {**reg1_meta, "cond_patch_override": sil_cond}))
                        src_sh.append(reg1["shard"])
                        src_cl.append(reg1["clip_key"])
                        dur_2 += reg1["duration_s"]

                sc_2 = {
                    "speaker_id": spk,
                    "source_shards": src_sh,
                    "source_clips": src_cl,
                    "duration_s": dur_2,
                    "turns": turns_2,
                    "is_val": False,
                    "lang": "en",
                }
                ears_train_candidates.append(sc_2)
                # Oversample true shouts/whispers/fears by 2x (subject to `max_ears_turn_share` cap below)
                if ex["is_high_priority"]:
                    ears_train_candidates.append(sc_2)
            else:
                sc_1 = {
                    "speaker_id": spk,
                    "source_shards": [ex["shard"]],
                    "source_clips": [ex["clip_key"]],
                    "duration_s": ex["duration_s"],
                    "turns": [ex["turn"]],
                    "is_val": False,
                    "lang": "en",
                }
                ears_train_candidates.append(sc_1)
                if ex["is_high_priority"]:
                    ears_train_candidates.append(sc_1)

    # Cap EARS share in training to `max_ears_turn_share` (default 22%) so French accent stays 100% pure!
    fr_train_turns = sum(len(sc["turns"]) for sc in selected_train_fr)
    rng = np.random.default_rng(seed)
    if ears_train_candidates and fr_train_turns > 0 and max_ears_turn_share < 1.0:
        max_ears_turns = int(math.floor(fr_train_turns * max_ears_turn_share / max(1e-6, 1.0 - max_ears_turn_share)))
        perm_e = rng.permutation(len(ears_train_candidates))
        capped_ears: List[Dict[str, Any]] = []
        acc_e_turns = 0
        for ei in perm_e.tolist():
            sc_e = ears_train_candidates[ei]
            if acc_e_turns + len(sc_e["turns"]) > max_ears_turns and capped_ears:
                break
            capped_ears.append(sc_e)
            acc_e_turns += len(sc_e["turns"])
        ears_train_candidates = capped_ears

    train_scenes_raw = list(selected_train_fr) + list(ears_train_candidates)
    val_scenes_raw = list(val_candidates)

    # ------------------------------------------------------------------
    # Step 6: Write `.npz` Scenes & Manifests with Strict Cross-Clip Refs
    # ------------------------------------------------------------------
    stats_counter: Counter[str] = Counter()
    speaker_hours: Dict[str, float] = defaultdict(float)
    scene_file_counter = 0

    def _materialize_split(
        raw_list: Sequence[Dict[str, Any]],
        ref_pool_split: Dict[str, List[Tuple[str, np.ndarray]]],
        split_name: str,
    ) -> List[Dict[str, Any]]:
        nonlocal scene_file_counter
        perm = rng.permutation(len(raw_list)) if raw_list else np.array([], dtype=np.int64)
        entries: List[Dict[str, Any]] = []

        for idx_p in perm.tolist():
            sc = raw_list[idx_p]
            spk = sc["speaker_id"]
            assert spk not in held_out, f"Held-out speaker {spk} leaked into {split_name}!"

            pool = ref_pool_split.get(spk, [])
            src_set = set(sc["source_shards"])
            # STRICT cross-clip rule: NEVER fall back to self-reference (`sh in src_set`)!
            cross_refs = [(sh, p) for sh, p in pool if sh not in src_set]
            if not cross_refs:
                stats_counter[f"{split_name}_skipped_no_cross_ref"] += 1
                continue
            ref_shard, ref_p = cross_refs[scene_file_counter % len(cross_refs)]

            turn_records = []
            npz_arrays: Dict[str, np.ndarray] = {"ref_patches": ref_p.astype(np.float16)}
            tot_audio_patches = 0
            tot_text_toks = 0

            for inst, txt, t_patches, t_meta in sc["turns"]:
                full_p = f"({inst}) {txt}".strip() if inst else txt
                t_ids = list(tok(full_p))
                if not t_ids or t_patches.shape[0] < 2:
                    continue
                t_slot = len(turn_records)
                npz_arrays[f"turn_{t_slot}_patches"] = t_patches.astype(np.float16)
                has_cond_ov = False
                cp = t_meta.get("cond_patch_override")
                if cp is not None:
                    npz_arrays[f"turn_{t_slot}_cond_patch"] = np.asarray(cp, dtype=np.float16)
                    has_cond_ov = True

                tot_audio_patches += int(t_patches.shape[0])
                tot_text_toks += len(t_ids)
                meta_clean = {k: v for k, v in t_meta.items() if k != "cond_patch_override"}
                turn_records.append(
                    {
                        "instruction": inst,
                        "text": txt,
                        "prompt": full_p,
                        "text_ids": t_ids,
                        "num_patches": int(t_patches.shape[0]),
                        "has_cond_patch_override": has_cond_ov,
                        "meta": meta_clean,
                    }
                )
                if meta_clean.get("stretched_word"):
                    stats_counter["turns_with_stretched_word"] += 1
                if meta_clean.get("narrator_contamination"):
                    stats_counter["turns_with_contamination"] += 1

            if not turn_records:
                continue
            est_seq_len = 2 + int(ref_p.shape[0]) + len(turn_records) * 2 + tot_text_toks + tot_audio_patches
            if est_seq_len > 2048:
                stats_counter["skipped_seq_too_long"] += 1
                continue

            rel_npz = f"scenes/scene_{scene_file_counter:05d}.npz"
            scene_file_counter += 1
            np.savez_compressed(out_dir / rel_npz, **npz_arrays)
            if len(turn_records) >= 2:
                stats_counter["multiturn_scenes"] += 1
            else:
                stats_counter["singleturn_scenes"] += 1

            actual_dur_s = round(float(tot_audio_patches) * 0.160, 2)
            speaker_hours[spk] += actual_dur_s / 3600.0
            entries.append(
                {
                    "scene_npz": rel_npz,
                    "speaker_id": spk,
                    "lang": sc["lang"],
                    "ref_shard": ref_shard,
                    "source_shards": list(sc["source_shards"]),
                    "source_clips": list(sc.get("source_clips") or []),
                    "num_turns": len(turn_records),
                    "duration_s": actual_dur_s,
                    "seq_len": est_seq_len,
                    "turns": turn_records,
                }
            )
        return entries

    train_entries = _materialize_split(train_scenes_raw, train_ref_pool, "train")
    val_entries = _materialize_split(val_scenes_raw, val_ref_pool, "val")

    # ------------------------------------------------------------------
    # Step 7: Hard Zero-Leakage Verification Gate!
    # ------------------------------------------------------------------
    tr_shards = {sh for e in train_entries for sh in e["source_shards"]}
    va_shards = {sh for e in val_entries for sh in e["source_shards"]}
    tr_refs = {e["ref_shard"] for e in train_entries}
    va_refs = {e["ref_shard"] for e in val_entries}
    shard_overlap = tr_shards.intersection(va_shards)
    ref_into_val_leak = tr_refs.intersection(va_shards)
    val_ref_into_train_target = va_refs.intersection({sh for e in train_entries if not e["speaker_id"].startswith("ears_") for sh in e["source_shards"]})
    self_ref_count = sum(1 for e in (train_entries + val_entries) if e["ref_shard"] in set(e["source_shards"]))
    held_out_leaks = [e["speaker_id"] for e in (train_entries + val_entries) if e["speaker_id"] in held_out]
    zero_leakage_ok = (
        len(shard_overlap) == 0
        and len(ref_into_val_leak) == 0
        and self_ref_count == 0
        and len(held_out_leaks) == 0
    )

    (out_dir / "train_scenes.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in train_entries),
        encoding="utf-8",
    )
    (out_dir / "val_scenes.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in val_entries),
        encoding="utf-8",
    )

    report = {
        "elapsed_s": round(time.time() - t0, 1),
        "held_out_speakers": sorted(held_out),
        "duplicate_shards_dropped": duplicate_shards_dropped,
        "fr_windows_scanned": total_fr_windows,
        "fr_windows_matched": matched_windows,
        "fr_match_rate_pct": round(100.0 * matched_windows / max(1, total_fr_windows), 2),
        "ears_windows_scanned": ears_window_scanned,
        "ears_windows_matched": ears_window_matched,
        "ears_match_rate_pct": round(100.0 * ears_window_matched / max(1, ears_window_scanned), 2),
        "total_scenes": len(train_entries) + len(val_entries),
        "train_scenes": len(train_entries),
        "val_scenes": len(val_entries),
        "num_speakers": len(speaker_hours),
        "total_hours": round(sum(speaker_hours.values()), 3),
        "zero_leakage": {
            "ok": zero_leakage_ok,
            "train_val_shard_overlap": len(shard_overlap),
            "train_ref_in_val_targets": len(ref_into_val_leak),
            "val_ref_in_fr_train_targets": len(val_ref_into_train_target),
            "self_reference_scenes": self_ref_count,
            "held_out_leaks": len(held_out_leaks),
        },
        "train_qa": _compute_tag_qa_distribution(train_entries),
        "val_qa": _compute_tag_qa_distribution(val_entries),
        "speaker_calibration": {
            spk: {k: round(v, 2) for k, v in st.items()}
            for spk, st in sorted(speaker_cal_stats.items())
        },
        "stats": dict(stats_counter),
        "speaker_hours": {k: round(v, 3) for k, v in sorted(speaker_hours.items())},
    }
    (out_dir / "dataset_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Build calibrated, zero-leakage Marche 2 AudioVAE multi-turn VoxCPM2 dataset.")
    ap.add_argument("--shards-root", type=Path, default=Path(os.environ.get("LISEOR_SHARDS_ROOT", "work/liseor_v2_shards")))
    ap.add_argument("--packed-books-root", type=Path, default=Path(os.environ.get("LISEOR_PACKED_BOOKS_ROOT", "work/packed_books")))
    ap.add_argument("--ears-cache-dir", type=Path, default=Path(os.environ.get("LISEOR_EARS_CACHE", "work/ears_meta_cache")))
    ap.add_argument("--out-dir", type=Path, default=Path(os.environ.get("LISEOR_M2_OUT_DIR", "work/voxcpm2_m2_dataset")))
    ap.add_argument("--held-out-speakers", nargs="*", default=["v09_male_dark"])
    ap.add_argument("--elderly-speakers", nargs="*", default=["v10_male_raspy"])
    ap.add_argument("--max-fr-hours", type=float, default=15.5)
    ap.add_argument("--max-ears-turn-share", type=float, default=0.22)
    ap.add_argument("--max-chapters-per-book", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rep = build_voxcpm2_multiturn_dataset(
        shards_root=args.shards_root,
        packed_books_root=args.packed_books_root,
        ears_cache_dir=args.ears_cache_dir,
        out_dir=args.out_dir,
        held_out_speakers=args.held_out_speakers,
        elderly_speakers=args.elderly_speakers,
        max_fr_hours=args.max_fr_hours,
        max_ears_turn_share=args.max_ears_turn_share,
        max_chapters_per_book=args.max_chapters_per_book,
        seed=args.seed,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
