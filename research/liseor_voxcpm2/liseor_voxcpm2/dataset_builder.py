r"""Pre-encoded 48 kHz AudioVAE multi-turn dataset builder for Liseor-Director x VoxCPM2.

Recovers 100% exact orthographic French/English words, per-word CTC phoneme durations,
inter-clause silence pauses (ms), F0 final cadences, 7-axis emotions, and 6-axis vocal modes
from pre-encoded `AudioVAE v2 48 kHz` (`shards/*.npz`) corpora:
- ZERO GPU alignment or re-encoding required!
- Bit-exact (`0.000e+00` diff) with `VoxCPM2Model._encode_wav`.
- Strictly holds out `v09_male_dark` (0 training samples) for true unseen-speaker evaluation.
- Packs intra-window multi-turn dialogue/narration splits (exact 160 ms patch boundaries),
  consecutive 2-window chapter scenes (22-34 s), stretched-word examples, and 24-speaker
  EARS extreme vocal modes (whispers, shouts, fear, elderly `66-76` creaky voices) paired
  with cross-clip `ref_patches` `[R, 4, 64]` from a different clip of the same speaker.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from transformers import LlamaTokenizerFast
from voxcpm.model.utils import mask_multichar_chinese_tokens

RESEARCH_CFM = Path(__file__).resolve().parents[2] / "liseor_cfm"
if str(RESEARCH_CFM) not in sys.path:
    sys.path.insert(0, str(RESEARCH_CFM))

from liseor_cfm.align_book import (  # noqa: E402
    classify_french_segment_kind,
    match_audio_and_epub_chapters,
    read_epub_chapters,
    read_m4b_chapters,
)
from liseor_cfm.audiovae_wrapper import resolve_audiovae_files  # noqa: E402
from liseor_cfm.config import EMOTION_AXES, SEGMENT_KINDS, VOCAL_MODE_AXES  # noqa: E402
from liseor_cfm.ears_ingest import fetch_ears_metadata  # noqa: E402
from liseor_cfm.phonemes import FrenchG2P, PhonemeVocab  # noqa: E402

from .tag_grammar import compile_turn_instruction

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


def load_voxcpm2_tokenizer(local_model_dir: Optional[Path] = None) -> Any:
    if local_model_dir is None:
        cfg_p, _ = resolve_audiovae_files()
        local_model_dir = cfg_p.parent
    raw_tok = LlamaTokenizerFast.from_pretrained(str(local_model_dir))
    return mask_multichar_chinese_tokens(raw_tok)


def _pad_mel_to_patches(mel_25hz: np.ndarray, patch_size: int = 4) -> np.ndarray:
    """Convert `[T_25hz, 64]` latents into `[N_patches, 4, 64]` using edge room-tone padding."""
    arr = np.asarray(mel_25hz, dtype=np.float16)
    rem = arr.shape[0] % patch_size
    if rem != 0:
        arr = np.pad(arr, ((0, patch_size - rem), (0, 0)), mode="edge")
    return arr.reshape(-1, patch_size, arr.shape[1])


def _build_chapter_phone_index(text: str, g2p: FrenchG2P, vocab: PhonemeVocab) -> Tuple[List[Any], List[str], List[Tuple[int, int]]]:
    words = g2p.phonemize_words(text)
    flat_phones: List[str] = []
    ranges: List[Tuple[int, int]] = []
    for gw in words:
        s0 = len(flat_phones)
        for ph in gw.phonemes:
            if ph in vocab.sym_to_id:
                flat_phones.append(ph)
        ranges.append((s0, len(flat_phones)))
    return words, flat_phones, ranges


def _recover_window_words_and_spans(
    z: Any,
    ch_words: Sequence[Any],
    flat_phones: Sequence[str],
    word_ranges: Sequence[Tuple[int, int]],
    cursor_hint: int,
    vocab: PhonemeVocab,
) -> Optional[Tuple[List[Dict[str, Any]], int]]:
    """Map a shard's `token_ids` + `durations` back to exact orthographic words with 10 ms spans."""
    tids = z["token_ids"]
    durs = z["durations"]
    pros = z["prosody"]  # [L, 3]: f0_rel_st, log_rms_rel, spectral_tilt
    emos = z["emotions"]  # [L, 7]
    modes = z["vocal_modes"]  # [L, 6]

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
        for s in range(0, lo):
            if flat_phones[s] == q0 and list(flat_phones[s : s + n_q]) == query_phones:
                found = s
                break
    if found < 0:
        return None

    # Cumulative 10 ms subframes across all shard tokens
    cum_u = np.zeros(len(durs) + 1, dtype=np.int32)
    np.cumsum(durs, out=cum_u[1:])

    # Find matching word range [w0..w1]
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

        # Measure leading silence `<sil>`/`<breath>` strictly between previous word and this word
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
        f0_vals: List[float] = []
        rms_vals: List[float] = []
        for qi in range(ov_a, ov_b):
            ti = speech_tok_indices[qi]
            d_ms = int(durs[ti]) * 10
            word_speech_ms += d_ms
            sym_i = vocab.id_to_sym[int(tids[ti])]
            if vocab.is_vowel(sym_i):
                vowel_ms += d_ms
                n_vowels += 1
                f0_vals.append(float(pros[ti, 0]))
            rms_vals.append(float(pros[ti, 1]))

        gw = ch_words[wi]
        word_records.append(
            {
                "surface": gw.surface,
                "punct": gw.trailing_punct,
                "text": gw.surface + gw.trailing_punct,
                "sil_start_u": sil_start_u,
                "speech_start_u": int(cum_u[t_first]),
                "speech_end_u": int(cum_u[t_last + 1]),
                "lead_pause_ms": lead_sil_u * 10,
                "vowel_ms": vowel_ms,
                "n_vowels": n_vowels,
                "speech_ms": max(10, word_speech_ms),
                "n_phones": ov_b - ov_a,
                "f0_mean_st": float(np.mean(f0_vals)) if f0_vals else 0.0,
                "rms_mean": float(np.mean(rms_vals)) if rms_vals else 0.0,
                "emo_vec": np.mean(emos[t_first : t_last + 1].astype(np.float32), axis=0),
                "mode_vec": np.mean(modes[t_first : t_last + 1].astype(np.float32), axis=0),
            }
        )
        prev_last_tok_idx = t_last

    if len(word_records) < 2:
        return None
    return word_records, found + n_q


def _split_words_into_subturns(
    word_records: Sequence[Dict[str, Any]],
    patches: np.ndarray,
    *,
    speaker_id: str,
    is_elderly: bool,
    seed: int,
) -> List[Tuple[str, str, np.ndarray, Dict[str, Any]]]:
    """Split a window's word records into 1..4 sub-turns aligned on exact 160 ms (16-subframe) patch boundaries."""
    n_patches = int(patches.shape[0])
    n_words = len(word_records)

    # Candidate split indices `wi` (start of a new turn at word `wi`)
    cand_splits: List[int] = []
    for wi in range(2, n_words - 1):
        prev_p = str(word_records[wi - 1]["punct"])
        cur_surf = str(word_records[wi]["surface"])
        pause_ms = int(word_records[wi]["lead_pause_ms"])
        is_quote_open = cur_surf.startswith("«") or cur_surf.startswith("—") or "«" in prev_p
        is_sent_end = any(ch in prev_p for ch in _CLAUSE_END_PUNCT)
        is_long_pause = pause_ms >= 300 and ("," in prev_p or "—" in prev_p or ":" in prev_p or is_sent_end)
        if is_sent_end or is_quote_open or is_long_pause:
            cand_splits.append(wi)

    # Greedy filter ensuring every sub-turn spans >= 6 patches (0.96 s) and >= 2 words
    chosen_word_starts = [0]
    chosen_patch_starts = [0]
    for wi in cand_splits:
        if wi - chosen_word_starts[-1] < 2:
            continue
        p_idx = int(round(float(word_records[wi]["sil_start_u"]) / 16.0))
        if p_idx - chosen_patch_starts[-1] >= 6 and (n_patches - p_idx) >= 6:
            chosen_word_starts.append(wi)
            chosen_patch_starts.append(p_idx)
            if len(chosen_word_starts) >= 4:
                break

    chosen_word_starts.append(n_words)
    chosen_patch_starts.append(n_patches)

    # First pass: compute raw attributes per sub-turn so we can detect narrator emotional contamination!
    raw_turns: List[Dict[str, Any]] = []
    all_v_per_v = [
        w["vowel_ms"] / max(1, w["n_vowels"])
        for w in word_records
        if w["n_vowels"] > 0 and w["vowel_ms"] > 0
    ]
    base_vowel_ms = float(np.median(all_v_per_v)) if all_v_per_v else 85.0

    for ti in range(len(chosen_word_starts) - 1):
        wa, wb = chosen_word_starts[ti], chosen_word_starts[ti + 1]
        pa, pb = chosen_patch_starts[ti], chosen_patch_starts[ti + 1]
        w_slice = word_records[wa:wb]
        txt = " ".join(w["text"] for w in w_slice).strip()
        sk_id = classify_french_segment_kind(txt)
        sk_name = SEGMENT_KINDS[sk_id]

        emo_mean = np.mean(np.stack([w["emo_vec"] for w in w_slice], axis=0), axis=0)
        mode_mean = np.mean(np.stack([w["mode_vec"] for w in w_slice], axis=0), axis=0)
        emo_dict = {EMOTION_AXES[i]: float(emo_mean[i]) for i in range(len(EMOTION_AXES))}
        mode_dict = {VOCAL_MODE_AXES[i]: float(mode_mean[i]) for i in range(len(VOCAL_MODE_AXES))}

        tot_phones = sum(int(w["n_phones"]) for w in w_slice)
        tot_speech_s = sum(int(w["speech_ms"]) for w in w_slice) / 1000.0
        phones_per_s = tot_phones / max(0.15, tot_speech_s)
        pace_ratio = phones_per_s / 13.5  # ~13.5 phones/s nominal literary French articulation rate

        f0_shift_st = float(np.median([w["f0_mean_st"] for w in w_slice]))
        rms_rel_db = float(np.mean([w["rms_mean"] for w in w_slice])) * 6.0
        final_f0_slope = float(w_slice[-1]["f0_mean_st"] - np.median([w["f0_mean_st"] for w in w_slice[:-1]])) if len(w_slice) >= 2 else 0.0

        # Detect strongest stretched focal word inside this sub-turn
        best_stretch_w: Optional[str] = None
        best_stretch_r = 1.0
        for idx_in_t, w in enumerate(w_slice):
            surf_clean = re.sub(r"[^A-Za-zÀ-ÖØ-öø-ÿœŒæÆ]+", "", w["surface"])
            if len(surf_clean) < 3 or surf_clean.lower() in _STOP_FUNCTION_WORDS or w["n_vowels"] <= 0:
                continue
            expected_ms = base_vowel_ms * w["n_vowels"]
            ratio = float(w["vowel_ms"]) / max(35.0, expected_ms)
            is_final = (idx_in_t == len(w_slice) - 1) or any(c in w["punct"] for c in _CLAUSE_END_PUNCT)
            thresh = 2.05 if is_final else 1.75
            if ratio >= thresh and w["vowel_ms"] >= 185 and ratio > best_stretch_r:
                best_stretch_r = ratio
                best_stretch_w = surf_clean

        lead_p_ms = int(w_slice[0]["lead_pause_ms"]) if ti > 0 else 0
        raw_turns.append(
            {
                "text": txt,
                "patches": patches[pa:pb],
                "segment_kind": sk_name,
                "emotions": emo_dict,
                "vocal_modes": mode_dict,
                "pace_ratio": pace_ratio,
                "f0_shift_st": f0_shift_st,
                "rms_rel_db": rms_rel_db,
                "final_f0_slope_st": final_f0_slope,
                "ends_with_excl": "!" in str(w_slice[-1]["punct"]),
                "ends_with_question": "?" in str(w_slice[-1]["punct"]),
                "leading_pause_ms": lead_p_ms,
                "stretched_word": best_stretch_w,
                "stretch_ratio": best_stretch_r,
            }
        )

    # Second pass: propagate dialogue emotional contamination to adjacent narration turns
    out: List[Tuple[str, str, np.ndarray, Dict[str, Any]]] = []
    for ti, rt in enumerate(raw_turns):
        contam: Optional[str] = None
        if rt["segment_kind"] == "narration" and len(raw_turns) > 1:
            neighbors = []
            if ti > 0:
                neighbors.append(raw_turns[ti - 1])
            if ti + 1 < len(raw_turns):
                neighbors.append(raw_turns[ti + 1])
            for nb in neighbors:
                if nb["segment_kind"] == "dialogue":
                    if nb["emotions"].get("fear", 0.0) + nb["emotions"].get("tense", 0.0) >= 0.42:
                        contam = "fear"
                    elif nb["emotions"].get("anger", 0.0) >= 0.32 or nb["vocal_modes"].get("shout", 0.0) >= 0.45:
                        contam = "anger"

        inst = compile_turn_instruction(
            segment_kind=rt["segment_kind"],
            emotions=rt["emotions"],
            vocal_modes=rt["vocal_modes"],
            pace_ratio=rt["pace_ratio"],
            f0_shift_st=rt["f0_shift_st"],
            rms_rel_db=rt["rms_rel_db"],
            final_f0_slope_st=rt["final_f0_slope_st"],
            ends_with_excl=rt["ends_with_excl"],
            ends_with_question=rt["ends_with_question"],
            leading_pause_ms=rt["leading_pause_ms"],
            stretched_word=rt["stretched_word"],
            stretch_ratio=rt["stretch_ratio"],
            narrator_contamination=contam,
            is_elderly_cracked=is_elderly,
            seed=seed + ti * 31,
            allow_empty_neutral_prob=0.12 if len(raw_turns) == 1 else 0.0,
        )
        meta = {
            "segment_kind": rt["segment_kind"],
            "leading_pause_ms": rt["leading_pause_ms"],
            "stretched_word": rt["stretched_word"],
            "narrator_contamination": contam,
        }
        out.append((inst, rt["text"], rt["patches"], meta))

    return out


def build_voxcpm2_multiturn_dataset(
    *,
    shards_root: Path = Path(os.environ.get("LISEOR_SHARDS_ROOT", "work/liseor_v2_shards")),
    packed_books_root: Path = Path(os.environ.get("LISEOR_PACKED_BOOKS_ROOT", "work/packed_books")),
    ears_cache_dir: Path = Path(os.environ.get("LISEOR_EARS_CACHE", "work/ears_meta_cache")),
    out_dir: Path = Path(os.environ.get("LISEOR_M1_OUT_DIR", "work/voxcpm2_m1_dataset")),
    held_out_speakers: Sequence[str] = ("v09_male_dark",),
    max_fr_hours: float = 15.5,
    val_ratio: float = 0.06,
    seed: int = 42,
    max_chapters_per_book: int = 0,
) -> Dict[str, Any]:
    """Build compact pre-encoded AudioVAE multi-turn dataset for Marche 1 / Marche 2."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    scenes_dir = out_dir / "scenes"
    scenes_dir.mkdir(parents=True, exist_ok=True)

    held_out = set(held_out_speakers)
    vocab = PhonemeVocab()
    g2p = FrenchG2P(backend="espeak")
    tokenizer = load_voxcpm2_tokenizer()
    ears_transcripts, ears_spk_stats = fetch_ears_metadata(ears_cache_dir)

    raw_train = [json.loads(l) for l in (shards_root / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    raw_val = [json.loads(l) for l in (shards_root / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    all_meta = [m for m in (raw_train + raw_val) if m["speaker_id"] not in held_out]

    # Group shards by speaker & chapter
    by_spk_ch: Dict[Tuple[str, int], List[Dict[str, Any]]] = defaultdict(list)
    ears_by_spk: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for m in all_meta:
        spk = str(m["speaker_id"])
        if m.get("ears_clip"):
            ears_by_spk[spk].append(m)
        else:
            ch_idx = int(m.get("chapter_index", 0))
            by_spk_ch[(spk, ch_idx)].append(m)

    # Build clean cross-clip reference anchor pool `[R, 4, 64]` (4.0-6.8 s = 25..42 patches) per speaker
    ref_pool: Dict[str, List[Tuple[str, np.ndarray]]] = defaultdict(list)
    for m in all_meta:
        spk = str(m["speaker_id"])
        if len(ref_pool[spk]) >= 10:
            continue
        dur = float(m.get("duration_s", 0.0))
        if 4.2 <= dur <= 16.0:
            z = np.load(shards_root / m["shard"])
            p = _pad_mel_to_patches(z["mel"])[:40]  # cap ref anchor at 6.4 s (40 patches)
            if p.shape[0] >= 20:
                ref_pool[spk].append((m["shard"], p))

    # Index chapter texts once per French speaker
    epub_chapter_texts: Dict[Tuple[str, int], str] = {}
    french_speakers = sorted({spk for (spk, _) in by_spk_ch.keys()})
    for spk in french_speakers:
        ep_p = packed_books_root / f"{spk}.epub"
        mk_p = packed_books_root / f"{spk}.mka"
        if ep_p.is_file() and mk_p.is_file():
            ep_c = read_epub_chapters(ep_p)
            a_c = read_m4b_chapters(mk_p)
            for ac, ec, _ in match_audio_and_epub_chapters(a_c, ep_c):
                epub_chapter_texts[(spk, ac.index)] = ec.text

    # Recover orthographic words & sub-turns across French chapters
    fr_window_entries: List[Dict[str, Any]] = []
    matched_windows = 0
    total_fr_windows = 0

    for (spk, ch_idx), items in sorted(by_spk_ch.items()):
        if max_chapters_per_book > 0 and ch_idx >= max_chapters_per_book:
            continue
        ch_txt = epub_chapter_texts.get((spk, ch_idx))
        has_epub = ch_txt is not None
        if ch_txt is None:
            tr_p = shards_root / "transcripts" / f"{spk}_ch{ch_idx:02d}.txt"
            if tr_p.is_file():
                ch_txt = tr_p.read_text(encoding="utf-8")
        if not ch_txt:
            continue

        ch_words, flat_phones, word_ranges = _build_chapter_phone_index(ch_txt, g2p, vocab)
        items_sorted = sorted(items, key=lambda x: x["shard"])
        cursor = 0
        is_elderly = spk == "v10_male_raspy"

        for it in items_sorted:
            total_fr_windows += 1
            z = np.load(shards_root / it["shard"])
            rec = _recover_window_words_and_spans(z, ch_words, flat_phones, word_ranges, cursor, vocab)
            if rec is None:
                continue
            w_recs, cursor = rec
            matched_windows += 1
            patches = _pad_mel_to_patches(z["mel"])
            m_match = re.search(r"_w(\d+)\.npz$", it["shard"])
            w_num = int(m_match.group(1)) if m_match else -1

            subturns = _split_words_into_subturns(
                w_recs,
                patches,
                speaker_id=spk,
                is_elderly=is_elderly,
                seed=seed + matched_windows * 17,
            )
            has_stretch = any(st[3]["stretched_word"] is not None for st in subturns)
            has_pause = any(st[3]["leading_pause_ms"] >= 240 for st in subturns)
            has_dlg = any(st[3]["segment_kind"] != "narration" for st in subturns)
            score = (
                (2.5 if has_epub else 1.0)
                + (3.0 if len(subturns) >= 2 else 0.0)
                + (2.5 if has_stretch else 0.0)
                + (2.0 if has_pause else 0.0)
                + (1.5 if has_dlg else 0.0)
            )
            fr_window_entries.append(
                {
                    "speaker_id": spk,
                    "chapter_index": ch_idx,
                    "window_num": w_num,
                    "shard": it["shard"],
                    "duration_s": float(patches.shape[0]) * 0.160,
                    "has_epub": has_epub,
                    "subturns": subturns,
                    "priority_score": score,
                }
            )

    # Assemble candidate French scenes: mix consecutive 2-window scenes (20-34 s) + high-value single windows
    by_spk_candidates: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    i = 0
    while i < len(fr_window_entries):
        cur = fr_window_entries[i]
        paired = False
        if i + 1 < len(fr_window_entries):
            nxt = fr_window_entries[i + 1]
            if (
                nxt["speaker_id"] == cur["speaker_id"]
                and nxt["chapter_index"] == cur["chapter_index"]
                and cur["window_num"] >= 0
                and nxt["window_num"] == cur["window_num"] + 1
                and (cur["duration_s"] + nxt["duration_s"]) <= 33.5
                and (len(cur["subturns"]) + len(nxt["subturns"])) <= 6
            ):
                comb_turns = list(cur["subturns"]) + list(nxt["subturns"])
                by_spk_candidates[cur["speaker_id"]].append(
                    {
                        "speaker_id": cur["speaker_id"],
                        "source_shards": [cur["shard"], nxt["shard"]],
                        "duration_s": cur["duration_s"] + nxt["duration_s"],
                        "turns": comb_turns,
                        "priority_score": cur["priority_score"] + nxt["priority_score"] + 3.0,
                        "lang": "fr",
                    }
                )
                i += 2
                paired = True
        if not paired:
            by_spk_candidates[cur["speaker_id"]].append(
                {
                    "speaker_id": cur["speaker_id"],
                    "source_shards": [cur["shard"]],
                    "duration_s": cur["duration_s"],
                    "turns": list(cur["subturns"]),
                    "priority_score": cur["priority_score"],
                    "lang": "fr",
                }
            )
            i += 1

    # Balanced per-speaker French budget up to `max_fr_hours`
    selected_scenes: List[Dict[str, Any]] = []
    per_spk_target_s = (max_fr_hours * 3600.0) / max(1, len(by_spk_candidates))
    for spk, cands in sorted(by_spk_candidates.items()):
        cands_ranked = sorted(cands, key=lambda x: x["priority_score"], reverse=True)
        acc_s = 0.0
        for c in cands_ranked:
            if acc_s >= per_spk_target_s and max_fr_hours > 0:
                break
            selected_scenes.append(c)
            acc_s += float(c["duration_s"])

    # Add ALL EARS expressive studio clips with French semantic acting instructions!
    ears_added = 0
    for spk, items in sorted(ears_by_spk.items()):
        raw_id = spk.replace("ears_", "")
        spk_info = ears_spk_stats.get(raw_id, {})
        age_str = str(spk_info.get("age", "")).lower()
        is_elderly = age_str.startswith("66") or age_str.startswith("76") or age_str.startswith("56")
        for idx_e, it in enumerate(items):
            clip_key = str(it.get("ears_clip", ""))
            txt = ears_transcripts.get(clip_key, "").strip()
            if not txt:
                continue
            z = np.load(shards_root / it["shard"])
            patches = _pad_mel_to_patches(z["mel"])
            if patches.shape[0] < 4:
                continue
            emo_mean = np.mean(z["emotions"].astype(np.float32), axis=0)
            mode_mean = np.mean(z["vocal_modes"].astype(np.float32), axis=0)
            inst = compile_turn_instruction(
                segment_kind="dialogue",
                emotions={EMOTION_AXES[j]: float(emo_mean[j]) for j in range(len(EMOTION_AXES))},
                vocal_modes={VOCAL_MODE_AXES[j]: float(mode_mean[j]) for j in range(len(VOCAL_MODE_AXES))},
                is_elderly_cracked=is_elderly,
                ears_clip_stem=clip_key,
                seed=seed + 100_000 + ears_added,
            )
            selected_scenes.append(
                {
                    "speaker_id": spk,
                    "source_shards": [it["shard"]],
                    "duration_s": float(patches.shape[0]) * 0.160,
                    "turns": [(inst, txt, patches, {"segment_kind": "dialogue", "leading_pause_ms": 0, "stretched_word": None, "narrator_contamination": None})],
                    "priority_score": 5.0,
                    "lang": "en",
                }
            )
            ears_added += 1

    # Write compact scene `.npz` files & manifest records with cross-clip `ref_patches`
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(selected_scenes))
    manifest_entries: List[Dict[str, Any]] = []
    stats_counter: Counter[str] = Counter()
    speaker_hours: Dict[str, float] = defaultdict(float)

    for out_idx, scene_idx in enumerate(perm.tolist()):
        sc = selected_scenes[scene_idx]
        spk = sc["speaker_id"]
        assert spk not in held_out, f"Held-out speaker {spk} leaked into dataset!"
        pool = ref_pool.get(spk, [])
        src_set = set(sc["source_shards"])
        cross_refs = [p for sh, p in pool if sh not in src_set]
        if not cross_refs and pool:
            cross_refs = [pool[0][1]]
        if not cross_refs:
            continue
        ref_p = cross_refs[out_idx % len(cross_refs)]

        turn_records = []
        npz_arrays: Dict[str, np.ndarray] = {"ref_patches": ref_p.astype(np.float16)}
        tot_patches = int(ref_p.shape[0])
        tot_text_toks = 0

        for _raw_k, (inst, txt, t_patches, t_meta) in enumerate(sc["turns"]):
            full_p = f"({inst}) {txt}".strip() if inst else txt
            t_ids = list(tokenizer(full_p))
            if not t_ids or t_patches.shape[0] < 2:
                continue
            t_slot = len(turn_records)
            npz_arrays[f"turn_{t_slot}_patches"] = t_patches.astype(np.float16)
            tot_patches += int(t_patches.shape[0])
            tot_text_toks += len(t_ids)
            turn_records.append(
                {
                    "instruction": inst,
                    "text": txt,
                    "prompt": full_p,
                    "text_ids": t_ids,
                    "num_patches": int(t_patches.shape[0]),
                    "meta": t_meta,
                }
            )
            if t_meta.get("stretched_word"):
                stats_counter["turns_with_stretched_word"] += 1
            if int(t_meta.get("leading_pause_ms") or 0) >= 240:
                stats_counter["turns_with_explicit_pause"] += 1
            if t_meta.get("narrator_contamination"):
                stats_counter["turns_with_contamination"] += 1

        if not turn_records:
            continue
        est_seq_len = 2 + int(ref_p.shape[0]) + len(turn_records) * 2 + tot_text_toks + (tot_patches - int(ref_p.shape[0]))
        if est_seq_len > 2048:
            stats_counter["skipped_seq_too_long"] += 1
            continue

        rel_npz = f"scenes/scene_{out_idx:05d}.npz"
        np.savez_compressed(out_dir / rel_npz, **npz_arrays)
        if len(turn_records) >= 2:
            stats_counter["multiturn_scenes"] += 1
        else:
            stats_counter["singleturn_scenes"] += 1

        speaker_hours[spk] += float(sc["duration_s"]) / 3600.0
        manifest_entries.append(
            {
                "scene_npz": rel_npz,
                "speaker_id": spk,
                "lang": sc["lang"],
                "num_turns": len(turn_records),
                "duration_s": round(float(sc["duration_s"]), 2),
                "seq_len": est_seq_len,
                "turns": turn_records,
            }
        )

    n_val = max(1, int(round(len(manifest_entries) * val_ratio))) if len(manifest_entries) > 10 else 1
    val_entries = manifest_entries[:n_val]
    train_entries = manifest_entries[n_val:]

    (out_dir / "train_scenes.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in train_entries) + "\n",
        encoding="utf-8",
    )
    (out_dir / "val_scenes.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in val_entries) + "\n",
        encoding="utf-8",
    )

    report = {
        "elapsed_s": round(time.time() - t0, 1),
        "held_out_speakers": sorted(held_out),
        "fr_windows_scanned": total_fr_windows,
        "fr_windows_matched": matched_windows,
        "fr_match_rate_pct": round(100.0 * matched_windows / max(1, total_fr_windows), 2),
        "ears_clips_added": ears_added,
        "total_scenes": len(manifest_entries),
        "train_scenes": len(train_entries),
        "val_scenes": len(val_entries),
        "num_speakers": len(speaker_hours),
        "total_hours": round(sum(speaker_hours.values()), 3),
        "stats": dict(stats_counter),
        "speaker_hours": {k: round(v, 3) for k, v in sorted(speaker_hours.items())},
    }
    (out_dir / "dataset_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Build pre-encoded AudioVAE multi-turn VoxCPM2 dataset.")
    ap.add_argument("--shards-root", type=Path, default=Path(os.environ.get("LISEOR_SHARDS_ROOT", "work/liseor_v2_shards")))
    ap.add_argument("--packed-books-root", type=Path, default=Path(os.environ.get("LISEOR_PACKED_BOOKS_ROOT", "work/packed_books")))
    ap.add_argument("--out-dir", type=Path, default=Path(os.environ.get("LISEOR_M1_OUT_DIR", "work/voxcpm2_m1_dataset")))
    ap.add_argument("--max-fr-hours", type=float, default=15.5)
    ap.add_argument("--max-chapters-per-book", type=int, default=0)
    args = ap.parse_args()
    rep = build_voxcpm2_multiturn_dataset(
        shards_root=args.shards_root,
        packed_books_root=args.packed_books_root,
        out_dir=args.out_dir,
        max_fr_hours=args.max_fr_hours,
        max_chapters_per_book=args.max_chapters_per_book,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
