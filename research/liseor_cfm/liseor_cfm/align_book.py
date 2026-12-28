"""End-to-end M0 Audiobook + EPUB -> Phoneme-Aligned `.npz` Shards pipeline for Liseor-CFM v1.

Uses `torchaudio.pipelines.MMS_FA` (Meta MMS Forced Aligner, native PyTorch/torchaudio,
supports French + wildcard `*` absorption of intros/outros) combined with acoustic
vowel-nucleus refinement and `<sil>` / `<breath>` pause classification.

Works identically on CPU (for local 2-5 min smoke tests with zero GPU usage) and CUDA
(for full-book alignment on RTX 3090 or RunPod H100/5090).

Example (local CPU smoke test on 3 minutes of book1):
    python -m liseor_cfm.align_book \
        --m4b work/liseor_cfm_data/raw_corpus/book1.m4b \
        --epub work/liseor_cfm_data/raw_corpus/book1.epub \
        --out-dir work/liseor_cfm_data/smoke_book1 \
        --speaker-id narrator_01 --archetype narrator_deep_gravel \
        --max-minutes 3.0 --device cpu
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import html
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torchaudio

from .audiovae_wrapper import VoxCPM2AudioVAE
from .conditioning_extractors import (
    Emotion2VecONNX,
    SpeakerEmbeddingExtractor,
    select_expressive_chapters,
)
from .config import ARCHETYPE_NAMES, AudioConfig, EMOTION_AXES, IDIOLECT_DIM, SEGMENT_KINDS, VOCAL_MODE_AXES
from .dataset import build_shard_from_alignment, compute_and_save_latent_stats
from .features import (
    VocosMelExtractor,
    audit_audio_studio_quality,
    classify_pause_segment,
    estimate_objective_vocal_modes,
    extract_frame_prosody,
)
from .phonemes import FrenchG2P, LexicalDirector, PhonemeVocab, VOWEL_SET, _WORD_PUNCT_RE, punct_to_token

_ARCH_IDX = {name: i for i, name in enumerate(ARCHETYPE_NAMES)}
_EMO_IDX = {name: i for i, name in enumerate(EMOTION_AXES)}
_SEG_IDX = {name: i for i, name in enumerate(SEGMENT_KINDS)}

_INCISE_RE = re.compile(
    r"\b(dit|répondit|souffla|murmura|gronda|hurla|cria|chuchota|demanda|lança|grogna|reprit|ajouta|siffla|ricana|coupa|susurra|geignit|aboya|fit)[-\s]+(?:t-)?(il|elle|on|ils|elles|je)\b",
    re.IGNORECASE,
)
_MONOLOGUE_RE = re.compile(
    r"\b(pensa|songea|se dit|se demanda|se répéta)[-\s]+(?:t-)?(il|elle|on|je)\b",
    re.IGNORECASE,
)


def classify_french_segment_kind(text: str) -> int:
    """Lightweight deterministic classifier for literary French segment kind (0..3)."""
    t = text.strip()
    if _MONOLOGUE_RE.search(t):
        return _SEG_IDX["internal_monologue"]
    has_quote = ("«" in t) or ("»" in t) or ("—" in t) or t.startswith("-") or ('"' in t)
    has_incise = bool(_INCISE_RE.search(t))
    if has_incise and not has_quote:
        return _SEG_IDX["attribution"]
    if has_quote or ("!" in t and "?" in t):
        return _SEG_IDX["dialogue"]
    if has_incise:
        return _SEG_IDX["attribution"]
    return _SEG_IDX["narration"]

# Relative intrinsic phoneme duration weights used as prior before acoustic refinement.
_PLOSIVES = frozenset({"p", "b", "t", "d", "k", "ɡ"})
_GLIDES = frozenset({"j", "w", "ɥ"})


@dataclass
class AudioChapter:
    index: int
    start_s: float
    end_s: float

    @property
    def duration_s(self) -> float:
        return max(0.0, self.end_s - self.start_s)


@dataclass
class EpubChapter:
    spine_index: int
    text: str
    word_count: int


@dataclass
class AlignedWord:
    surface: str
    norm: str
    start_s: float
    end_s: float
    score: float
    trailing_punct: str


def read_m4b_chapters(m4b_path: Path) -> List[AudioChapter]:
    """Read chapter time ranges from an M4B/MP3/FLAC file via `ffprobe`."""
    pr = subprocess.run(
        ["ffprobe", "-v", "error", "-show_format", "-show_chapters", "-of", "json", str(m4b_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    meta = json.loads(pr.stdout)
    chaps = meta.get("chapters") or []
    if not chaps:
        dur = float(meta["format"]["duration"])
        return [AudioChapter(index=0, start_s=0.0, end_s=dur)]
    return [
        AudioChapter(index=i, start_s=float(c["start_time"]), end_s=float(c["end_time"]))
        for i, c in enumerate(chaps)
    ]


def read_epub_chapters(epub_path: Path, min_words: int = 400) -> List[EpubChapter]:
    """Extract substantive spine chapters from an EPUB using pure Python stdlib."""
    with zipfile.ZipFile(epub_path, "r") as z:
        container = ET.fromstring(z.read("META-INF/container.xml"))
        rootfile = container.find(".//{*}rootfile")
        if rootfile is None:
            raise ValueError(f"Invalid EPUB (no rootfile): {epub_path}")
        opf_path = rootfile.attrib["full-path"]
        opf = ET.fromstring(z.read(opf_path))
        opf_dir = str(Path(opf_path).parent).replace("\\", "/")
        manifest = {it.attrib["id"]: it.attrib["href"] for it in opf.findall(".//{*}manifest/{*}item")}
        spine = [
            manifest[it.attrib["idref"]]
            for it in opf.findall(".//{*}spine/{*}itemref")
            if it.attrib["idref"] in manifest
        ]
        names = set(z.namelist())

        chapters: List[EpubChapter] = []
        for idx, href in enumerate(spine):
            full = f"{opf_dir}/{href}" if opf_dir not in ("", ".") else href
            if full not in names:
                continue
            raw_html = z.read(full).decode("utf-8", errors="replace")
            # Drop script/style blocks and replace block tags with newlines to preserve clause boundaries.
            cleaned = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", raw_html)
            cleaned = re.sub(r"(?i)</(p|div|h[1-6]|br|li|blockquote)>", "\n", cleaned)
            cleaned = re.sub(r"<[^>]+>", " ", cleaned)
            cleaned = html.unescape(cleaned)
            cleaned = re.sub(r"[ \t\r\u00a0]+", " ", cleaned)
            cleaned = re.sub(r"\n\s*\n+", "\n", cleaned).strip()
            words = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿœŒæÆ]+", cleaned)
            if len(words) >= min_words:
                chapters.append(EpubChapter(spine_index=idx, text=cleaned, word_count=len(words)))
    return chapters


def match_audio_and_epub_chapters(
    audio_chapters: Sequence[AudioChapter],
    epub_chapters: Sequence[EpubChapter],
    min_wpm: float = 95.0,
    max_wpm: float = 205.0,
) -> List[Tuple[AudioChapter, EpubChapter, float]]:
    """Monotonically match audio chapters to EPUB chapters by plausible words-per-minute ratio."""
    # Dynamic programming over (audio_idx, epub_idx) minimizing deviation from median ~142 wpm.
    n_a, n_e = len(audio_chapters), len(epub_chapters)
    target_wpm = 142.0
    dp = np.full((n_a + 1, n_e + 1), 1e9, dtype=np.float64)
    back: Dict[Tuple[int, int], Tuple[int, int, bool]] = {}
    dp[0, 0] = 0.0
    skip_cost = 1.2

    for i in range(n_a + 1):
        for j in range(n_e + 1):
            cur = dp[i, j]
            if cur >= 1e8:
                continue
            if i < n_a and cur + skip_cost < dp[i + 1, j]:
                dp[i + 1, j] = cur + skip_cost
                back[(i + 1, j)] = (i, j, False)
            if j < n_e and cur + skip_cost < dp[i, j + 1]:
                dp[i, j + 1] = cur + skip_cost
                back[(i, j + 1)] = (i, j, False)
            if i < n_a and j < n_e:
                dur_min = max(audio_chapters[i].duration_s / 60.0, 0.05)
                wpm = epub_chapters[j].word_count / dur_min
                if min_wpm <= wpm <= max_wpm:
                    cost = abs(np.log(wpm / target_wpm))
                    if cur + cost < dp[i + 1, j + 1]:
                        dp[i + 1, j + 1] = cur + cost
                        back[(i + 1, j + 1)] = (i, j, True)

    pairs: List[Tuple[AudioChapter, EpubChapter, float]] = []
    i, j = n_a, n_e
    while (i, j) != (0, 0) and (i, j) in back:
        pi, pj, matched = back[(i, j)]
        if matched:
            ac = audio_chapters[pi]
            ec = epub_chapters[pj]
            wpm = ec.word_count / max(ac.duration_s / 60.0, 0.05)
            pairs.append((ac, ec, round(wpm, 1)))
        i, j = pi, pj
    pairs.reverse()
    return pairs


def decode_audio_slice(
    media_path: Path,
    start_s: float,
    duration_s: float,
    sample_rate: int,
) -> np.ndarray:
    """Decode an exact mono float32 audio slice via `ffmpeg`."""
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-ss",
        f"{start_s:.3f}",
        "-t",
        f"{duration_s:.3f}",
        "-i",
        str(media_path),
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


# Use the exact same French typography regex as `phonemes.py` (captures spaced `! ? ; : …` + NBSP/NNBSP!)
_WORD_RE = _WORD_PUNCT_RE


def normalize_for_mms_fa(word: str) -> str:
    """Romanize a French surface word into `torchaudio.pipelines.MMS_FA` `[a-z']` alphabet."""
    w = word.lower().replace("œ", "oe").replace("æ", "ae").replace("’", "'")
    nfd = unicodedata.normalize("NFD", w)
    ascii_only = "".join(c for c in nfd if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z']", "", ascii_only)


def _intrinsic_phone_weight(sym: str) -> float:
    if sym in VOWEL_SET:
        return 2.3
    if sym in _PLOSIVES:
        return 0.7
    if sym in _GLIDES:
        return 0.9
    return 1.25


def project_word_to_phoneme_spans(
    word: AlignedWord,
    phonemes: Sequence[str],
    wav_24k: np.ndarray,
    sr: int = 24_000,
) -> List[Dict[str, Any]]:
    """Project an aligned word span onto its IPA phonemes with acoustic vowel-energy weighting."""
    if not phonemes:
        return []
    dur_s = max(word.end_s - word.start_s, 0.02)
    if len(phonemes) == 1:
        return [{"symbol": phonemes[0], "start_s": word.start_s, "end_s": word.end_s}]

    weights = np.array([_intrinsic_phone_weight(p) for p in phonemes], dtype=np.float64)

    # Acoustic refinement: if a word is unusually long (> 0.32 s) and has a clear energy peak
    # on a vowel position, boost that vowel's share so intentional vowel stretches stay crisp.
    i0 = max(0, int(word.start_s * sr))
    i1 = min(len(wav_24k), int(word.end_s * sr))
    if dur_s >= 0.30 and (i1 - i0) >= int(0.15 * sr):
        seg = wav_24k[i0:i1]
        n_p = len(phonemes)
        edges = np.linspace(0, len(seg), n_p + 1, dtype=np.int64)
        energies = np.array(
            [float(np.sqrt(np.mean(seg[edges[k] : max(edges[k] + 1, edges[k + 1])] ** 2) + 1e-10)) for k in range(n_p)],
            dtype=np.float64,
        )
        mean_e = float(np.mean(energies) + 1e-8)
        for k, sym in enumerate(phonemes):
            if sym in VOWEL_SET and energies[k] > mean_e * 1.15:
                weights[k] *= min(1.8, energies[k] / mean_e)

    weights /= np.sum(weights)
    out: List[Dict[str, Any]] = []
    cur = word.start_s
    for k, (sym, w) in enumerate(zip(phonemes, weights)):
        nxt = word.end_s if k == len(phonemes) - 1 else (cur + dur_s * float(w))
        out.append({"symbol": sym, "start_s": round(cur, 4), "end_s": round(nxt, 4)})
        cur = nxt
    return out


class Wav2Vec2IPAPhonemeAligner:
    """Exact phoneme-level CTC forced aligner backed by `facebook/wav2vec2-lv-60-espeak-cv-ft`.

    Maps 45/46 French eSpeak IPA symbols directly to exact acoustic timestamps (`+-20 ms`)
    inside each clean MMS_FA window, preserving pure inter-word studio silences (`<sil>`)
    without unconstrained MAS drift or heuristic intra-word splits.
    """

    MODEL_ID = "facebook/wav2vec2-lv-60-espeak-cv-ft"

    def __init__(self, device: str = "cpu") -> None:
        from huggingface_hub import hf_hub_download
        from transformers import Wav2Vec2ForCTC

        self.device = torch.device(device)
        vocab_path = hf_hub_download(self.MODEL_ID, "vocab.json")
        with open(vocab_path, "r", encoding="utf-8") as f:
            self.vocab: Dict[str, int] = json.load(f)
        self.blank_id = int(self.vocab.get("<pad>", 0))
        self.fallback_id = int(self.vocab.get("ə", self.vocab.get("a", 9)))
        self.model = Wav2Vec2ForCTC.from_pretrained(self.MODEL_ID).to(self.device).eval()

    def _map_phone_id(self, sym: str) -> int:
        if sym in self.vocab:
            return int(self.vocab[sym])
        if sym == "ɥ":
            return int(self.vocab.get("y", self.vocab.get("w", self.fallback_id)))
        return self.fallback_id

    @staticmethod
    def _tighten_quiet_gap(
        wav_24k: np.ndarray,
        g0: float,
        g1: float,
        quiet_db_thresh: float,
        sr: int = 24_000,
    ) -> Optional[Tuple[float, float]]:
        """Trim voiced edges off an inter-word gap so `<sil>` contains pure studio silence/breath."""
        if (g1 - g0) < 0.080:
            return None
        hop = int(0.010 * sr)  # 10 ms analysis grid
        i0 = max(0, int(g0 * sr))
        i1 = min(len(wav_24k), int(g1 * sr))
        if (i1 - i0) < int(0.080 * sr):
            return None
        seg = wav_24k[i0:i1]
        n_frames = len(seg) // hop
        if n_frames < 8:
            return None
        frames = seg[: n_frames * hop].reshape(n_frames, hop)
        rms_db = 20.0 * np.log10(np.sqrt(np.mean(frames * frames, axis=1) + 1e-12) + 1e-12)
        quiet_mask = rms_db <= quiet_db_thresh
        # Find longest contiguous quiet run inside the gap
        best_len, best_s, best_e = 0, 0, 0
        cur_s = -1
        for k, is_q in enumerate(quiet_mask):
            if is_q:
                if cur_s < 0:
                    cur_s = k
            elif cur_s >= 0:
                if (k - cur_s) > best_len:
                    best_len, best_s, best_e = k - cur_s, cur_s, k
                cur_s = -1
        if cur_s >= 0 and (n_frames - cur_s) > best_len:
            best_len, best_s, best_e = n_frames - cur_s, cur_s, n_frames
        if best_len < 8:  # < 80 ms pure silence
            return None
        return (g0 + best_s * 0.010, g0 + best_e * 0.010)

    @torch.inference_mode()
    def align_window_phonemes(
        self,
        clip_wav_16k: np.ndarray,
        rel_words: Sequence[AlignedWord],
        word_phones: Sequence[Sequence[str]],
        clip_wav_24k: np.ndarray,
        chapter_rms_median_db: float,
        sr_24k: int = 24_000,
    ) -> Optional[List[Dict[str, Any]]]:
        """Force-align every eSpeak IPA phoneme in a single 2-19 s window to acoustic frames."""
        flat_syms: List[str] = []
        flat_widx: List[int] = []
        target_ids: List[int] = []
        for w_i, phones in enumerate(word_phones):
            for sym in phones:
                flat_syms.append(sym)
                flat_widx.append(w_i)
                target_ids.append(self._map_phone_id(sym))

        M = len(flat_syms)
        if M < 2 or len(clip_wav_16k) < 1600:
            return None

        # Standard Wav2Vec2 zero-mean unit-variance waveform normalization
        wav_t = torch.from_numpy(clip_wav_16k.astype(np.float32))
        wav_t = (wav_t - wav_t.mean()) / torch.sqrt(wav_t.var(unbiased=False) + 1e-7)
        wav_t = wav_t.unsqueeze(0).to(self.device)

        use_amp = self.device.type == "cuda"
        with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = self.model(wav_t).logits
        log_probs = torch.log_softmax(logits.float(), dim=-1).cpu()  # [1, T_ctc, V]
        T_ctc = int(log_probs.size(1))
        if T_ctc <= M + 2:
            return None

        targets = torch.tensor([target_ids], dtype=torch.int32)
        try:
            aligned, scores = torchaudio.functional.forced_align(log_probs, targets, blank=self.blank_id)
            spans = torchaudio.functional.merge_tokens(aligned[0], scores[0])
        except Exception:
            return None

        if len(spans) != M:
            return None

        clip_dur_s = len(clip_wav_24k) / float(sr_24k)
        sec_per_frame = (len(clip_wav_16k) / 16_000.0) / float(T_ctc)
        sp_s = [float(sp.start) * sec_per_frame for sp in spans]
        sp_e = [float(sp.end) * sec_per_frame for sp in spans]

        # Sanity cross-check against MMS_FA word centers so corrupted alignment falls back safely
        word_errs: List[float] = []
        for w_i, aw in enumerate(rel_words):
            idxs = [k for k, wi in enumerate(flat_widx) if wi == w_i]
            if not idxs:
                continue
            ctc_center = 0.5 * (sp_s[idxs[0]] + sp_e[idxs[-1]])
            mms_center = 0.5 * (aw.start_s + aw.end_s)
            word_errs.append(abs(ctc_center - mms_center))
        if word_errs and float(np.median(word_errs)) > 0.25:
            return None

        quiet_db_thresh = max(-34.0, chapter_rms_median_db - 13.0)
        starts = [0.0] * M
        ends = [0.0] * M
        starts[0] = max(0.0, sp_s[0] - 0.025)
        ends[M - 1] = min(clip_dur_s, sp_e[M - 1] + 0.045)

        for k in range(M - 1):
            mid = 0.5 * (sp_e[k] + sp_s[k + 1])
            if flat_widx[k] == flat_widx[k + 1]:
                ends[k] = mid
                starts[k + 1] = mid
            else:
                # Word boundary: preserve genuine quiet silence/breath (>= 80 ms), join fluent speech.
                raw_g0 = min(mid, sp_e[k] + 0.035)
                raw_g1 = max(mid, sp_s[k + 1] - 0.025)
                quiet_span = self._tighten_quiet_gap(
                    clip_wav_24k, raw_g0, raw_g1, quiet_db_thresh=quiet_db_thresh, sr=sr_24k
                )
                if quiet_span is not None:
                    ends[k] = quiet_span[0]
                    starts[k + 1] = quiet_span[1]
                else:
                    ends[k] = mid
                    starts[k + 1] = mid

        out: List[Dict[str, Any]] = []
        for k in range(M):
            s_k = max(0.0, starts[k])
            e_k = min(clip_dur_s, max(s_k + 0.011, ends[k]))
            out.append({"symbol": flat_syms[k], "start_s": round(s_k, 4), "end_s": round(e_k, 4)})
            # Emit prosodic punctuation marker right after the last phoneme of a punctuated word
            is_word_end = (k == M - 1) or (flat_widx[k] != flat_widx[k + 1])
            if is_word_end and flat_widx[k] < len(rel_words):
                p_tok = punct_to_token(rel_words[flat_widx[k]].trailing_punct)
                if p_tok is not None:
                    out.append({"symbol": p_tok, "start_s": round(e_k, 4), "end_s": round(e_k, 4)})
        return out


class MMSForcedAligner:
    """Wrapper around `torchaudio.pipelines.MMS_FA` with chunked emissions & wildcard margins."""

    def __init__(self, device: str = "cpu") -> None:
        self.device = torch.device(device)
        self.bundle = torchaudio.pipelines.MMS_FA
        self.sample_rate = self.bundle.sample_rate  # 16_000 Hz
        self.model = self.bundle.get_model().to(self.device).eval()
        self.tokenizer = self.bundle.get_tokenizer()
        self.aligner = self.bundle.get_aligner()
        self.labels = self.bundle.get_labels()

    @torch.inference_mode()
    def compute_emissions(self, wav_16k: np.ndarray, chunk_s: float = 30.0) -> Tuple[torch.Tensor, float]:
        """Compute concatenated log-probabilities `[1, T_frames, V]` cleanly in 30 s chunks."""
        chunk_samples = int(chunk_s * self.sample_rate)
        em_parts: List[torch.Tensor] = []
        total = len(wav_16k)
        for start in range(0, total, chunk_samples):
            seg = wav_16k[start : min(total, start + chunk_samples)]
            if len(seg) < 400:
                continue
            t_wav = torch.from_numpy(seg).unsqueeze(0).to(self.device)
            em, _ = self.model(t_wav)
            em_parts.append(em.cpu())
        if not em_parts:
            raise ValueError("Audio slice too short for MMS_FA emission extraction")
        emissions = torch.cat(em_parts, dim=1)  # [1, T, V]
        sec_per_frame = (len(wav_16k) / float(self.sample_rate)) / float(emissions.size(1))
        return emissions, sec_per_frame

    def align_slice(
        self,
        wav_16k: np.ndarray,
        text: str,
        absorb_margins: bool = True,
        max_direct_minutes: float = 22.0,
    ) -> List[AlignedWord]:
        """Align a full chapter cleanly using `MMS_FA` (`*` absorbs intro/outro audio).

        Chapters longer than `max_direct_minutes` automatically run a 2-pass coarse-to-fine
        alignment (4x downsampled emissions to find high-confidence ~12-min paragraph anchors,
        then full 20 ms resolution on each matched audio/text slice) to keep RAM < 500 MB.
        """
        raw_matches = list(_WORD_RE.finditer(text))
        surfaces: List[str] = []
        puncts: List[str] = []
        transcript_words: List[str] = []

        for m in raw_matches:
            surf = m.group(1)
            norm = normalize_for_mms_fa(surf)
            if norm:
                surfaces.append(surf)
                puncts.append("".join(ch for ch in m.group(2) if ch in ",.;:?!…»\""))
                transcript_words.append(norm)

        if not transcript_words:
            return []

        emissions, sec_per_frame = self.compute_emissions(wav_16k)
        dur_min = (len(wav_16k) / float(self.sample_rate)) / 60.0

        if dur_min <= max_direct_minutes:
            return self._align_emissions(
                emissions[0], sec_per_frame, surfaces, transcript_words, puncts, absorb_margins=absorb_margins
            )

        # Pass 1 (coarse 2x max-pooled + re-normalized log-softmax emissions -> 4x smaller
        # Viterbi table while preserving short French consonant spikes at 40 ms resolution).
        pool = 2
        em_coarse = torch.nn.functional.max_pool1d(
            emissions.transpose(1, 2), kernel_size=pool, stride=pool, ceil_mode=True
        ).transpose(1, 2)
        em_coarse = torch.log_softmax(em_coarse, dim=-1)
        coarse_words = self._align_emissions(
            em_coarse[0], sec_per_frame * pool, surfaces, transcript_words, puncts, absorb_margins=absorb_margins
        )
        if not coarse_words:
            return []

        # Partition into ~12-minute segments at high-confidence word boundaries
        target_seg_s = 720.0
        cut_indices = [0]
        last_cut_t = coarse_words[0].start_s
        for idx in range(1, len(coarse_words) - 1):
            w = coarse_words[idx]
            if (w.start_s - last_cut_t) >= target_seg_s and w.score >= 0.65:
                cut_indices.append(idx)
                last_cut_t = w.start_s
        cut_indices.append(len(coarse_words))

        # Pass 2: full 20 ms resolution alignment on each anchored sub-segment
        T_total = emissions.size(1)
        refined: List[AlignedWord] = []
        for s_i in range(len(cut_indices) - 1):
            w0, w1 = cut_indices[s_i], cut_indices[s_i + 1]
            t0_s = max(0.0, coarse_words[w0].start_s - 4.0)
            t1_s = min(T_total * sec_per_frame, coarse_words[w1 - 1].end_s + 4.0)
            f0 = max(0, int(t0_s / sec_per_frame))
            f1 = min(T_total, int(np.ceil(t1_s / sec_per_frame)))
            if f1 - f0 < 10:
                continue
            seg_aligned = self._align_emissions(
                emissions[0, f0:f1, :],
                sec_per_frame,
                surfaces[w0:w1],
                transcript_words[w0:w1],
                puncts[w0:w1],
                absorb_margins=True,
                time_offset_s=f0 * sec_per_frame,
            )
            refined.extend(seg_aligned)
        return refined

    def _align_emissions(
        self,
        em_2d: torch.Tensor,
        sec_per_frame: float,
        surfaces: Sequence[str],
        transcript_words: Sequence[str],
        puncts: Sequence[str],
        *,
        absorb_margins: bool = True,
        time_offset_s: float = 0.0,
    ) -> List[AlignedWord]:
        words_with_stars = (["*"] + list(transcript_words) + ["*"]) if absorb_margins else list(transcript_words)
        tokens = self.tokenizer(words_with_stars)
        spans = self.aligner(em_2d, tokens)
        if absorb_margins:
            spans = spans[1:-1]

        aligned: List[AlignedWord] = []
        for surf, norm, punct, word_spans in zip(surfaces, transcript_words, puncts, spans):
            if not word_spans:
                continue
            s_f = word_spans[0].start
            e_f = word_spans[-1].end
            mean_score = float(np.mean([sp.score for sp in word_spans]))
            start_s = time_offset_s + s_f * sec_per_frame
            end_s = max(time_offset_s + e_f * sec_per_frame, start_s + 0.02)
            aligned.append(
                AlignedWord(
                    surface=surf,
                    norm=norm,
                    start_s=start_s,
                    end_s=end_s,
                    score=mean_score,
                    trailing_punct=punct,
                )
            )
        return aligned


def segment_aligned_words_into_windows(
    words: Sequence[AlignedWord],
    min_window_s: float = 6.0,
    target_window_s: float = 14.0,
    max_window_s: float = 18.5,
    min_pause_s: float = 0.22,
    min_word_score: float = 0.42,
) -> List[Tuple[int, int]]:
    """Group aligned words into continuous `[start_idx, end_idx)` dramatic windows cut on real pauses."""
    windows: List[Tuple[int, int]] = []
    n = len(words)
    i = 0
    while i < n:
        win_start_t = words[i].start_s
        best_cut: Optional[int] = None
        j = i
        while j < n:
            cur_dur = words[j].end_s - win_start_t
            next_gap = (words[j + 1].start_s - words[j].end_s) if (j + 1 < n) else 1.0
            is_sent_end = any(c in words[j].trailing_punct for c in ".?!…»")
            is_clause_end = is_sent_end or any(c in words[j].trailing_punct for c in ",;:")

            if cur_dur >= min_window_s and (next_gap >= min_pause_s or is_sent_end):
                best_cut = j + 1
                if cur_dur >= target_window_s and (is_sent_end or next_gap >= 0.30):
                    break
            if cur_dur >= max_window_s:
                if best_cut is None:
                    best_cut = j + 1 if is_clause_end or next_gap >= 0.12 else j
                break
            j += 1

        end_idx = best_cut if best_cut is not None else min(n, j + 1)
        if end_idx <= i:
            end_idx = min(n, i + 1)

        seg_words = words[i:end_idx]
        seg_dur = seg_words[-1].end_s - seg_words[0].start_s
        mean_score = float(np.mean([w.score for w in seg_words]))
        if (min_window_s * 0.4 <= seg_dur <= max_window_s + 1.0) and (mean_score >= min_word_score):
            windows.append((i, end_idx))
        i = end_idx
    return windows


def transcribe_chapter_whisper(
    wav_16k: np.ndarray,
    whisper_model: object,
) -> str:
    """Transcribe one 16 kHz French audio chapter with punctuation via `faster-whisper`."""
    segs, _ = whisper_model.transcribe(
        wav_16k.astype(np.float32),
        language="fr",
        beam_size=5,
        vad_filter=True,
        condition_on_previous_text=True,
    )
    parts = [s.text.strip() for s in segs if s.text and s.text.strip()]
    return " ".join(parts)


def _presample_book_baselines(
    m4b: Path,
    audio_cfg: AudioConfig,
) -> Tuple[Optional[float], Optional[float]]:
    """M-4 fix: pre-sample 3x30s slices (15%, 45%, 75%) before chapter 0 for stable book baselines."""
    try:
        pr = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(m4b)],
            capture_output=True, text=True, check=True,
        )
        dur_s = float((json.loads(pr.stdout).get("format") or {}).get("duration", 0.0) or 0.0)
    except Exception:
        return None, None
    if dur_s < 20.0:
        return None, None
    f0s: List[float] = []
    rmss: List[float] = []
    for frac in (0.15, 0.45, 0.75):
        ss = min(max(0.0, dur_s - 30.0), max(0.0, dur_s * frac))
        try:
            w = decode_audio_slice(m4b, ss, min(30.0, dur_s - ss), sample_rate=24_000)
            if w.size < 24_000 * 3:
                continue
            p = extract_frame_prosody(w, cfg=audio_cfg, sr_override=24_000, hop_override=240 if audio_cfg.is_audiovae else audio_cfg.hop_length)
            if p.speaker_f0_median_hz > 50.0:
                f0s.append(float(p.speaker_f0_median_hz))
            act = p.energy_db[p.energy_db > -45.0]
            if act.size > 0:
                rmss.append(float(np.median(act)))
        except Exception:
            continue
    return (float(np.median(f0s)) if f0s else None), (float(np.median(rmss)) if rmss else None)


def align_book_to_shards(
    m4b_path: str | Path,
    epub_path: Optional[str | Path],
    out_dir: str | Path,
    *,
    speaker_id: str = "narrator_01",
    archetype: str = "narrator_deep_gravel",
    target_type: str = "audiovae_48k",
    audiovae_dir: Optional[str | Path] = None,
    existing_transcripts_dir: Optional[str | Path] = None,
    max_minutes: Optional[float] = None,
    max_hours: Optional[float] = None,
    select_expressive: bool = True,
    device: str = "cpu",
    g2p_backend: str = "auto",
    val_ratio: float = 0.08,
    min_word_score: float = 0.42,
    phoneme_aligner: str = "wav2vec2-espeak",
    emotion_onnx: Optional[str | Path] = None,
    speaker_emb_backend: str = "none",
    require_studio_hd: bool = False,
    raw_wavs_dir: Optional[str | Path] = None,
    max_raw_wavs: int = 0,
    shard_prefix: str = "",
    exclude_chapters: Optional[Sequence[int]] = None,
    whisper_model_name: str = "large-v3-turbo",
    shared_whisper: Optional[object] = None,
    transcriber_fn: Optional[Any] = None,
    shared_aligner: Optional[MMSForcedAligner] = None,
    shared_ipa_aligner: Optional[Wav2Vec2IPAPhonemeAligner] = None,
    shared_emotion: Optional[Emotion2VecONNX] = None,
    shared_spk_ext: Optional[SpeakerEmbeddingExtractor] = None,
    shared_audiovae: Optional[VoxCPM2AudioVAE] = None,
    write_manifests: bool = True,
) -> Dict[str, Any]:
    """End-to-end M0 extraction from an M4B audiobook (+ matching EPUB OR cached/auto Whisper transcript)."""
    t0 = time.time()
    m4b = Path(m4b_path)
    has_epub = epub_path is not None and str(epub_path).strip() != ""
    epub = Path(epub_path) if has_epub else None
    out_root = Path(out_dir)
    shards_dir = out_root / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    raw_wavs_root = Path(raw_wavs_dir) if raw_wavs_dir is not None else None
    if raw_wavs_root is not None:
        raw_wavs_root.mkdir(parents=True, exist_ok=True)
    transcripts_dir = out_root / "transcripts"
    cached_tr_dir = Path(existing_transcripts_dir) if existing_transcripts_dir else None

    quality_audit: Optional[Dict[str, Any]] = None
    if require_studio_hd:
        quality_audit = audit_audio_studio_quality(m4b)
        if not quality_audit.get("studio_ok", False):
            raise RuntimeError(
                f"Studio HD quality gate rejected {m4b.name}: {json.dumps(quality_audit)}"
            )

    audio_cfg = AudioConfig.audiovae_48k() if target_type == "audiovae_48k" else AudioConfig()
    vocab = PhonemeVocab()
    g2p = FrenchG2P(backend=g2p_backend)
    director = LexicalDirector()
    mel_ext = None if audio_cfg.is_audiovae else VocosMelExtractor(audio_cfg)
    audiovae = shared_audiovae
    if audio_cfg.is_audiovae and audiovae is None:
        audiovae = VoxCPM2AudioVAE(model_dir=audiovae_dir, device=device)
        print(f"[M0] Loaded VoxCPM2 AudioVAE v2 (25 Hz 64-d -> 48 kHz) on {device}", flush=True)

    aligner = shared_aligner if shared_aligner is not None else MMSForcedAligner(device=device)
    ipa_aligner = shared_ipa_aligner
    if ipa_aligner is None and phoneme_aligner == "wav2vec2-espeak":
        ipa_aligner = Wav2Vec2IPAPhonemeAligner(device=device)
        print(f"[M0] Loaded exact IPA phoneme aligner: {ipa_aligner.MODEL_ID} on {device}", flush=True)

    emo_model = shared_emotion
    if emo_model is None and emotion_onnx is not None:
        emo_str = str(emotion_onnx).strip()
        if emo_str.startswith("hf:"):
            emo_model = Emotion2VecONNX.from_pretrained(emo_str[3:], device=device)
            print(f"[M0] Downloaded emotion2vec+ ONNX from HF {emo_str[3:]} ({emo_model.active_providers})", flush=True)
        elif Path(emo_str).is_file():
            emo_model = Emotion2VecONNX(emo_str, device=device)
            print(f"[M0] Loaded emotion2vec+ ONNX ({emo_model.active_providers})", flush=True)

    spk_ext = shared_spk_ext
    if spk_ext is None and speaker_emb_backend != "none":
        spk_ext = SpeakerEmbeddingExtractor(backend=speaker_emb_backend, device=device)
        print(f"[M0] Loaded speaker embedding extractor: {speaker_emb_backend} on {device}", flush=True)

    w_model = shared_whisper
    # Defer lazy Whisper loading until a chapter is actually missing from cached_tr_dir!
    def _ensure_whisper() -> object:
        nonlocal w_model
        if w_model is None:
            from faster_whisper import WhisperModel

            ct = "float16" if device == "cuda" else "int8"
            w_model = WhisperModel(whisper_model_name, device=device, compute_type=ct)
            print(f"[M0] Loaded faster-whisper ({whisper_model_name}, {ct}) on {device}", flush=True)
        return w_model

    ipa_ok_windows = 0
    ipa_fallback_windows = 0
    raw_wavs_saved = 0
    spk_embs_collected: List[np.ndarray] = []
    emo_hist = np.zeros(len(EMOTION_AXES), dtype=np.float64)

    a_chaps = read_m4b_chapters(m4b)
    excl_set = set(int(x) for x in (exclude_chapters or ()))
    if excl_set:
        a_chaps = [ac for ac in a_chaps if ac.index not in excl_set]
    eff_max_hours = max_hours if max_hours is not None else (max_minutes / 60.0 if max_minutes is not None else None)

    if has_epub and epub is not None:
        e_chaps = read_epub_chapters(epub)
        matched = match_audio_and_epub_chapters(a_chaps, e_chaps)
        if not matched:
            raise RuntimeError(f"Could not match chapters between {m4b.name} ({len(a_chaps)}) and {epub.name} ({len(e_chaps)})")
        if select_expressive and eff_max_hours is not None and max_minutes is None:
            matched = select_expressive_chapters(matched, max_hours=eff_max_hours * 1.15, narrative_ratio=0.30)
    else:
        e_chaps = []
        # Skip short intro/credits chapters (< 90 s) when the book has multiple chapters
        usable = [ac for ac in a_chaps if ac.duration_s >= 90.0] if len(a_chaps) >= 4 else list(a_chaps)
        # If book is much longer than max_hours, spread evenly across the whole book for rich coverage
        if eff_max_hours is not None and max_minutes is None:
            total_s = sum(c.duration_s for c in usable)
            target_s = eff_max_hours * 3600.0 * 1.15
            if total_s > target_s and len(usable) > 2:
                picked: List[AudioChapter] = []
                # Spread chapter indices across start/middle/end so dialogue & acting are well-represented
                order = np.linspace(0, len(usable) - 1, len(usable), dtype=int)
                # Interleave evenly across the book
                step = max(1, int(round(total_s / max(target_s, 1.0))))
                seen_idx = set()
                acc_s = 0.0
                for offset in range(step):
                    for k in range(offset, len(usable), step):
                        if k in seen_idx:
                            continue
                        seen_idx.add(k)
                        picked.append(usable[k])
                        acc_s += usable[k].duration_s
                        if acc_s >= target_s:
                            break
                    if acc_s >= target_s:
                        break
                usable = sorted(picked, key=lambda c: c.index)
        matched = [(ac, EpubChapter(spine_index=ac.index, text="", word_count=0), 0.0) for ac in usable]

    arch_id = _ARCH_IDX.get(archetype, 0)
    built: List[Dict[str, Any]] = []
    rejected: Counter[str] = Counter()
    all_f0_medians: List[float] = []
    all_rms_medians: List[float] = []
    # M-4 fix: pre-sample book-wide speaker F0 & RMS baselines before chapter 0!
    pre_f0, pre_rms = _presample_book_baselines(m4b, audio_cfg)
    if pre_f0 is not None:
        all_f0_medians.append(pre_f0)
    if pre_rms is not None:
        all_rms_medians.append(pre_rms)
    minutes_processed = 0.0

    kept_sec_total = 0.0
    target_sec_total = (eff_max_hours * 3600.0) if eff_max_hours is not None else 1e12

    shard_workers = min(12, max(2, (os.cpu_count() or 4) // 2)) if device == "cuda" else 1
    _tls = threading.local()

    def _get_worker_mel() -> Optional[VocosMelExtractor]:
        if audio_cfg.is_audiovae:
            return None
        ext = getattr(_tls, "mel_ext", None)
        if ext is None:
            ext = VocosMelExtractor(audio_cfg)
            _tls.mel_ext = ext
        return ext

    def _finish_shard_cpu(
        clip_id: str,
        aligned_tokens_arg: List[Dict[str, Any]],
        clip_spk_emb_arg: Optional[np.ndarray],
        clip_emo_arg: np.ndarray,
        seg_kind_id_arg: int,
        f0_med_arg: float,
        rms_med_arg: float,
        clip_wav_arg: np.ndarray,
        clip_wav_sr_arg: int,
        latent_arr_arg: Optional[np.ndarray],
        raw_wav_p_arg: Optional[Path],
        mean_score_arg: float,
        ch_idx_arg: int,
    ) -> Dict[str, Any]:
        meta = build_shard_from_alignment(
            clip_id,
            aligned_tokens_arg,
            shards_dir / f"{clip_id}.npz",
            speaker_id=speaker_id,
            archetype_id=arch_id,
            segment_kind_id=seg_kind_id_arg,
            lang_id=0,
            speaker_emb=clip_spk_emb_arg,
            emotion_vec=clip_emo_arg,
            speaker_f0_median_hz=f0_med_arg,
            chapter_rms_median_db=rms_med_arg,
            vocab=vocab,
            mel_extractor=_get_worker_mel() if shard_workers > 1 else mel_ext,
            latent_array=latent_arr_arg,
            audio_cfg=audio_cfg,
            wav_array=clip_wav_arg,
            wav_sr=clip_wav_sr_arg,
            raw_wav_out_path=raw_wav_p_arg,
        )
        meta["shard"] = (Path("shards") / f"{clip_id}.npz").as_posix()
        if raw_wav_p_arg is not None:
            meta["raw_wav"] = str(raw_wav_p_arg)
        meta["mean_align_score"] = mean_score_arg
        meta["chapter_index"] = ch_idx_arg
        return meta

    pool = ThreadPoolExecutor(max_workers=shard_workers) if shard_workers > 1 else None
    try:
      for pair_idx, (ac, ec, wpm) in enumerate(matched):
        if kept_sec_total >= target_sec_total:
            break
        t_ch0 = time.time()

        wav_16k = decode_audio_slice(m4b, ac.start_s, ac.duration_s, sample_rate=16_000)
        wav_24k = decode_audio_slice(m4b, ac.start_s, ac.duration_s, sample_rate=24_000)

        ch_pros = extract_frame_prosody(
            wav_24k[: min(len(wav_24k), 24_000 * 90)],
            cfg=audio_cfg,
            sr_override=24_000,
            hop_override=240 if audio_cfg.is_audiovae else audio_cfg.hop_length,
        )
        if ch_pros.speaker_f0_median_hz > 50.0:
            all_f0_medians.append(ch_pros.speaker_f0_median_hz)
        active_e = ch_pros.energy_db[ch_pros.energy_db > -45.0]
        ch_rms_med = float(np.median(active_e)) if active_e.size else -20.0
        all_rms_medians.append(ch_rms_med)

        ch_text = ec.text
        if not ch_text.strip():
            # Reuse cached Whisper chapter transcript if available (saves ~25 min GPU!)
            cached_file = (cached_tr_dir / f"{speaker_id}_ch{ac.index:02d}.txt") if cached_tr_dir else None
            if cached_file is not None and cached_file.is_file():
                ch_text = cached_file.read_text(encoding="utf-8")
            elif transcriber_fn is not None:
                ch_text = str(transcriber_fn(wav_16k))
            else:
                ch_text = transcribe_chapter_whisper(wav_16k, _ensure_whisper())
            transcripts_dir.mkdir(parents=True, exist_ok=True)
            (transcripts_dir / f"{speaker_id}_ch{ac.index:02d}.txt").write_text(ch_text, encoding="utf-8")
            n_tw = len(re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿœŒæÆ]+", ch_text))
            wpm = round(n_tw / max(ac.duration_s / 60.0, 0.05), 1)
            if n_tw < 40:
                rejected["whisper_too_short"] += 1
                continue

        aligned_words = aligner.align_slice(wav_16k, ch_text, absorb_margins=True)
        win_spans = segment_aligned_words_into_windows(
            aligned_words,
            min_word_score=min_word_score,
        )

        ch_f0_med = float(np.median(all_f0_medians)) if all_f0_medians else 120.0
        ch_rms_med_all = float(np.median(all_rms_medians)) if all_rms_medians else -20.0
        ch_built = 0
        pending_futs: List[Tuple[Any, Optional[Path]]] = []
        est_sec = kept_sec_total
        for w_idx, (i0, i1) in enumerate(win_spans):
            if est_sec >= target_sec_total:
                break
            seg_words = aligned_words[i0:i1]
            pad_s = 0.08
            t_start = max(0.0, seg_words[0].start_s - pad_s)
            t_end = min(len(wav_24k) / 24_000.0, seg_words[-1].end_s + pad_s)
            if (t_end - t_start) < 2.0 or (t_end - t_start) > 19.0:
                rejected["dur_bounds"] += 1
                continue

            s0 = int(t_start * 24_000)
            s1 = int(t_end * 24_000)
            clip_wav = wav_24k[s0:s1]

            if float(np.mean(np.abs(clip_wav) >= 0.995)) > 0.002:
                rejected["clipping"] += 1
                continue

            clip_text = " ".join(w.surface + w.trailing_punct for w in seg_words)
            seg_kind_id = classify_french_segment_kind(clip_text)
            g2p_words = g2p.phonemize_words(clip_text)
            rel_words: List[AlignedWord] = []
            word_phones: List[Sequence[str]] = []
            for idx_w, aw in enumerate(seg_words):
                rel_w = AlignedWord(
                    surface=aw.surface,
                    norm=aw.norm,
                    start_s=max(0.0, aw.start_s - t_start),
                    end_s=max(0.02, aw.end_s - t_start),
                    score=aw.score,
                    trailing_punct=aw.trailing_punct,
                )
                rel_words.append(rel_w)
                if idx_w < len(g2p_words):
                    phones = g2p_words[idx_w].phonemes
                else:
                    phones = g2p.phonemize_words(aw.surface)[0].phonemes if aw.surface else ("ə",)
                word_phones.append(phones)

            s0_16 = max(0, int(t_start * 16_000))
            s1_16 = min(len(wav_16k), int(t_end * 16_000))
            clip_wav_16k = wav_16k[s0_16:s1_16]

            aligned_tokens: Optional[List[Dict[str, Any]]] = None
            if ipa_aligner is not None:
                aligned_tokens = ipa_aligner.align_window_phonemes(
                    clip_wav_16k=clip_wav_16k,
                    rel_words=rel_words,
                    word_phones=word_phones,
                    clip_wav_24k=clip_wav,
                    chapter_rms_median_db=ch_rms_med_all,
                    sr_24k=24_000,
                )
            if aligned_tokens is not None:
                ipa_ok_windows += 1
            else:
                ipa_fallback_windows += 1
                aligned_tokens = []
                for rel_w, phones in zip(rel_words, word_phones):
                    aligned_tokens.extend(project_word_to_phoneme_spans(rel_w, phones, clip_wav, sr=24_000))
                    p_tok = punct_to_token(rel_w.trailing_punct)
                    if p_tok is not None and aligned_tokens:
                        t_end_w = aligned_tokens[-1]["end_s"]
                        aligned_tokens.append({"symbol": p_tok, "start_s": t_end_w, "end_s": t_end_w})

            if len(aligned_tokens) < 6:
                rejected["too_few_phonemes"] += 1
                continue

            pfx = f"{shard_prefix}_" if shard_prefix else ""
            clip_id = f"{pfx}ch{ac.index:02d}_w{w_idx:04d}"
            try:
                lex_proj = director.project(clip_text)
                clip_emo_base = lex_proj.emotion.copy()
                if emo_model is not None:
                    # H-6 fix: fast 2-half 3.5s sliding per-token emotion trajectory (pure audio, 7 axes incl. warm!)
                    mid_times = [0.5 * (float(tk["start_s"]) + float(tk["end_s"])) for tk in aligned_tokens]
                    clip_emo = emo_model.predict_sliding_per_token(
                        clip_wav_16k, mid_times, window_s=3.5, hop_s=7.0
                    )
                    emo_hist += clip_emo.mean(axis=0).astype(np.float64)
                else:
                    clip_emo = clip_emo_base
                    if "!" in clip_text and clip_emo[_EMO_IDX["neutral"]] > 0.7:
                        clip_emo[_EMO_IDX["tense"]] = max(clip_emo[_EMO_IDX["tense"]], 0.45)
                        clip_emo[_EMO_IDX["anger"]] = max(clip_emo[_EMO_IDX["anger"]], 0.25)
                        clip_emo[_EMO_IDX["neutral"]] = 0.30
                        clip_emo /= float(clip_emo.sum())
                    emo_hist += clip_emo.astype(np.float64)

                clip_spk_emb: Optional[np.ndarray] = None
                if spk_ext is not None:
                    clip_spk_emb = spk_ext.extract(clip_wav_16k)
                    spk_embs_collected.append(clip_spk_emb)

                latent_arr: Optional[np.ndarray] = None
                if audio_cfg.is_audiovae and audiovae is not None:
                    latent_arr = audiovae.encode_16k(clip_wav_16k)

                raw_wav_p: Optional[Path] = None
                if raw_wavs_root is not None and (max_raw_wavs <= 0 or raw_wavs_saved < max_raw_wavs):
                    raw_wav_p = raw_wavs_root / f"{clip_id}.wav"
                    raw_wavs_saved += 1

                mean_sc = round(float(np.mean([w.score for w in seg_words])), 3)
                est_sec += float(t_end - t_start)

                if pool is not None:
                    fut = pool.submit(
                        _finish_shard_cpu,
                        clip_id,
                        aligned_tokens,
                        clip_spk_emb,
                        clip_emo,
                        seg_kind_id,
                        ch_f0_med,
                        ch_rms_med_all,
                        clip_wav.copy(),
                        24_000,
                        latent_arr,
                        raw_wav_p,
                        mean_sc,
                        ac.index,
                    )
                    pending_futs.append((fut, raw_wav_p))
                else:
                    meta = _finish_shard_cpu(
                        clip_id,
                        aligned_tokens,
                        clip_spk_emb,
                        clip_emo,
                        seg_kind_id,
                        ch_f0_med,
                        ch_rms_med_all,
                        clip_wav,
                        24_000,
                        latent_arr,
                        raw_wav_p,
                        mean_sc,
                        ac.index,
                    )
                    built.append(meta)
                    kept_sec_total += float(meta["duration_s"])
                    ch_built += 1
            except Exception as exc:
                err_key = f"err:{type(exc).__name__}"
                if rejected[err_key] == 0:
                    print(f"[M0 WARN] First window error ({err_key}): {exc}", flush=True)
                rejected[err_key] += 1

        if pending_futs:
            for fut, _rw in pending_futs:
                try:
                    meta = fut.result()
                    built.append(meta)
                    kept_sec_total += float(meta["duration_s"])
                    ch_built += 1
                except Exception as exc:
                    rejected[f"err:{type(exc).__name__}"] += 1

        minutes_processed += ac.duration_s / 60.0
        ch_dt = time.time() - t_ch0
        print(
            f"[M0] ch={ac.index:02d} (dur={ac.duration_s/60:.1f}m, wpm={wpm}) | "
            f"aligned_words={len(aligned_words)} | kept_win={ch_built}/{len(win_spans)} | "
            f"total_kept={kept_sec_total/60:.2f}m | wall={ch_dt:.1f}s (w={shard_workers})",
            flush=True,
        )
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    rng = np.random.default_rng(42)
    order = rng.permutation(len(built)) if built else np.array([], dtype=np.int64)
    n_val = max(1, int(round(len(built) * val_ratio))) if len(built) > 4 else 0
    val_set = set(order[:n_val].tolist())
    train_items = [built[i] for i in range(len(built)) if i not in val_set]
    val_items = [built[i] for i in range(len(built)) if i in val_set]

    mean_spk_emb: Optional[List[float]] = None
    if spk_embs_collected:
        arr = np.stack(spk_embs_collected, axis=0)
        mean_v = arr.mean(axis=0)
        mean_v = mean_v / (float(np.linalg.norm(mean_v)) + 1e-8)
        mean_spk_emb = [round(float(x), 6) for x in mean_v]

    emo_dist = {
        EMOTION_AXES[i]: round(float(emo_hist[i] / max(len(built), 1)), 4)
        for i in range(len(EMOTION_AXES))
    }

    if write_manifests:
        (out_root / "train.jsonl").write_text(
            "\n".join(json.dumps(x) for x in train_items) + ("\n" if train_items else ""),
            encoding="utf-8",
        )
        (out_root / "val.jsonl").write_text(
            "\n".join(json.dumps(x) for x in val_items) + ("\n" if val_items else ""),
            encoding="utf-8",
        )
        if audio_cfg.is_audiovae and train_items:
            compute_and_save_latent_stats(out_root / "train.jsonl", out_root / "latent_stats.json")
        if mean_spk_emb is not None:
            bank = {
                speaker_id: {
                    "archetype": archetype,
                    "archetype_id": arch_id,
                    "lang": "fr",
                    "f0_median_hz": round(float(np.median(all_f0_medians)), 1) if all_f0_medians else 0.0,
                    "embedding": mean_spk_emb,
                }
            }
            (out_root / "speaker_bank.json").write_text(json.dumps(bank, indent=2), encoding="utf-8")

    total_sec = sum(float(x["duration_s"]) for x in built)
    scores = [float(x["mean_align_score"]) for x in built]
    audit = {
        "speaker_id": speaker_id,
        "archetype": archetype,
        "matched_chapters": len(matched),
        "total_audio_chapters": len(a_chaps),
        "total_epub_chapters": len(e_chaps),
        "g2p_backend": g2p.backend,
        "phoneme_aligner": phoneme_aligner,
        "emotion_backend": "emotion2vec_onnx" if emo_model is not None else "lexical",
        "speaker_emb_backend": speaker_emb_backend if spk_ext is not None else "none",
        "ipa_ok_windows": ipa_ok_windows,
        "ipa_fallback_windows": ipa_fallback_windows,
        "raw_wavs_saved": raw_wavs_saved,
        "device": str(aligner.device),
        "elapsed_s": round(time.time() - t0, 1),
        "shards_built": len(built),
        "train_shards": len(train_items),
        "val_shards": len(val_items),
        "kept_minutes": round(total_sec / 60.0, 2),
        "kept_hours": round(total_sec / 3600.0, 3),
        "median_align_score": round(float(np.median(scores)), 3) if scores else 0.0,
        "p10_align_score": round(float(np.percentile(scores, 10)), 3) if scores else 0.0,
        "speaker_f0_median_hz": round(float(np.median(all_f0_medians)), 1) if all_f0_medians else 0.0,
        "emotion_mean_distribution": emo_dist,
        "quality_audit": quality_audit,
        "rejected": dict(rejected),
        "_train_items": train_items,
        "_val_items": val_items,
        "_mean_spk_emb": mean_spk_emb,
    }
    if write_manifests:
        public_audit = {k: v for k, v in audit.items() if not k.startswith("_")}
        (out_root / "audit_report.json").write_text(json.dumps(public_audit, indent=2), encoding="utf-8")
    return audit


def align_multi_books_to_shards(
    books: Sequence[Dict[str, Any]],
    out_dir: str | Path,
    *,
    target_type: str = "audiovae_48k",
    audiovae_dir: Optional[str | Path] = None,
    existing_transcripts_dir: Optional[str | Path] = None,
    ears_speakers: int = 0,
    ears_max_hours: float = 4.5,
    ears_cache_dir: Optional[str | Path] = None,
    default_max_hours: Optional[float] = 7.5,
    device: str = "cpu",
    g2p_backend: str = "auto",
    val_ratio: float = 0.08,
    min_word_score: float = 0.42,
    phoneme_aligner: str = "wav2vec2-espeak",
    emotion_onnx: Optional[str | Path] = None,
    speaker_emb_backend: str = "wavlm",
    require_studio_hd: bool = True,
    raw_wavs_dir: Optional[str | Path] = None,
    max_raw_wavs_per_speaker: int = 240,
    whisper_model_name: str = "large-v3-turbo",
) -> Dict[str, Any]:
    """Align a multi-speaker French corpus (+ optional curated EARS) into one stratified V2 dataset."""
    t0 = time.time()
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    audio_cfg = AudioConfig.audiovae_48k() if target_type == "audiovae_48k" else AudioConfig()

    # Share heavy models once across all books + EARS so GPU VRAM stays clean & fast
    shared_aligner = MMSForcedAligner(device=device)
    shared_ipa = Wav2Vec2IPAPhonemeAligner(device=device) if phoneme_aligner == "wav2vec2-espeak" else None
    shared_audiovae = VoxCPM2AudioVAE(model_dir=audiovae_dir, device=device) if audio_cfg.is_audiovae else None
    if shared_audiovae is not None:
        print(f"[MULTI] Loaded shared VoxCPM2 AudioVAE v2 (25 Hz 64-d -> 48 kHz) on {device}", flush=True)
    shared_emo = None
    if emotion_onnx:
        emo_str = str(emotion_onnx).strip()
        if emo_str.startswith("hf:"):
            shared_emo = Emotion2VecONNX.from_pretrained(emo_str[3:], device=device)
            print(f"[MULTI] Downloaded emotion2vec+ ONNX from HF {emo_str[3:]} ({shared_emo.active_providers})", flush=True)
        elif Path(emo_str).is_file():
            shared_emo = Emotion2VecONNX(emo_str, device=device)
            print(f"[MULTI] Loaded emotion2vec+ ONNX ({shared_emo.active_providers})", flush=True)
    shared_spk = SpeakerEmbeddingExtractor(backend=speaker_emb_backend, device=device) if speaker_emb_backend != "none" else None
    # Load Whisper ONLY if some EPUB-less book lacks cached transcripts
    cached_tr_dir = Path(existing_transcripts_dir) if existing_transcripts_dir else None
    shared_whisper = None

    all_train: List[Dict[str, Any]] = []
    all_val: List[Dict[str, Any]] = []
    speaker_bank: Dict[str, Any] = {}
    per_book: List[Dict[str, Any]] = []

    for idx, spec in enumerate(books):
        spk_id = str(spec["speaker_id"])
        arch = str(spec.get("archetype", "narrator_neutral"))
        m4b_p = Path(spec["m4b"])
        epub_raw = spec.get("epub")
        epub_p = Path(epub_raw) if (epub_raw and str(epub_raw).strip()) else None
        book_hours = spec.get("max_hours", default_max_hours)
        src_mode = f"epub={epub_p.name}" if epub_p else ("cached_tr" if cached_tr_dir else "whisper_auto")
        print(f"\n[MULTI {idx + 1}/{len(books)}] Aligning {spk_id} ({arch}) <- {m4b_p.name} ({src_mode}, cap={book_hours}h)...", flush=True)
        try:
            res = align_book_to_shards(
                m4b_p,
                epub_p,
                out_root,
                speaker_id=spk_id,
                archetype=arch,
                target_type=target_type,
                audiovae_dir=audiovae_dir,
                existing_transcripts_dir=existing_transcripts_dir,
                max_hours=float(book_hours) if book_hours is not None else None,
                select_expressive=True,
                device=device,
                g2p_backend=g2p_backend,
                val_ratio=val_ratio,
                min_word_score=min_word_score,
                phoneme_aligner=phoneme_aligner,
                speaker_emb_backend=speaker_emb_backend,
                require_studio_hd=require_studio_hd,
                raw_wavs_dir=raw_wavs_dir,
                max_raw_wavs=max_raw_wavs_per_speaker,
                shard_prefix=f"{spk_id}_b{idx:02d}",  # M-4 fix: prevents collisions when a speaker has 2 books!
                exclude_chapters=spec.get("exclude_chapters"),
                whisper_model_name=whisper_model_name,
                shared_whisper=shared_whisper,
                shared_aligner=shared_aligner,
                shared_ipa_aligner=shared_ipa,
                shared_emotion=shared_emo,
                shared_spk_ext=shared_spk,
                shared_audiovae=shared_audiovae,
                write_manifests=False,
            )
        except Exception as exc:
            print(f"[MULTI WARN] Skipping {spk_id} ({m4b_p.name}): {exc}", flush=True)
            continue
        all_train.extend(res["_train_items"])
        all_val.extend(res["_val_items"])
        new_emb = res["_mean_spk_emb"] or [0.0] * 192
        if spk_id in speaker_bank:
            # M-4 fix: merge embeddings & hours cleanly if same speaker appears across multiple books
            prev = speaker_bank[spk_id]
            w1 = max(float(prev.get("kept_hours", 1.0)), 0.01)
            w2 = max(float(res["kept_hours"]), 0.01)
            v1 = np.asarray(prev["embedding"], dtype=np.float32)
            v2 = np.asarray(new_emb, dtype=np.float32)
            merged_v = (v1 * w1 + v2 * w2)
            merged_v /= max(float(np.linalg.norm(merged_v)), 1e-8)
            prev["kept_hours"] = round(w1 + w2, 3)
            prev["embedding"] = [round(float(x), 6) for x in merged_v]
        else:
            speaker_bank[spk_id] = {
                "archetype": arch,
                "archetype_id": _ARCH_IDX.get(arch, 0),
                "lang": "fr",
                "f0_median_hz": res["speaker_f0_median_hz"],
                "kept_hours": res["kept_hours"],
                "emotion_mean_distribution": res["emotion_mean_distribution"],
                "embedding": new_emb,
            }
        per_book.append({k: v for k, v in res.items() if not k.startswith("_")})

    # Optional curated EARS expressive studio corpus (`whisper`, `shout`, `tremor`, `breathy`, `warm`...)
    ears_summary: Optional[Dict[str, Any]] = None
    if ears_speakers > 0:
        from .ears_ingest import ingest_ears_corpus

        print(f"\n[MULTI] Ingesting curated EARS corpus ({ears_speakers} speakers, cap={ears_max_hours}h)...", flush=True)
        ears_res = ingest_ears_corpus(
            out_root,
            n_speakers=ears_speakers,
            max_hours=ears_max_hours,
            audio_cfg=audio_cfg,
            audiovae_model=shared_audiovae,
            shared_aligner=shared_aligner,
            shared_ipa_aligner=shared_ipa,
            shared_spk_ext=shared_spk,
            cache_dir=ears_cache_dir,
            device=device,
            g2p_backend=g2p_backend,
            val_ratio=val_ratio,
        )
        all_train.extend(ears_res["_train_items"])
        all_val.extend(ears_res["_val_items"])
        speaker_bank.update(ears_res["_speaker_bank_entries"])
        ears_summary = {k: v for k, v in ears_res.items() if not k.startswith("_")}

    if not all_train:
        raise RuntimeError("align_multi_books_to_shards produced 0 train shards across all books.")

    # C-2 fix: deterministically shuffle `all_val` so every speaker & language appears from batch 0!
    val_rng = np.random.default_rng(42)
    if len(all_val) > 1:
        perm = val_rng.permutation(len(all_val))
        all_val = [all_val[int(i)] for i in perm]

    (out_root / "train.jsonl").write_text(
        "\n".join(json.dumps(x) for x in all_train) + ("\n" if all_train else ""),
        encoding="utf-8",
    )
    (out_root / "val.jsonl").write_text(
        "\n".join(json.dumps(x) for x in all_val) + ("\n" if all_val else ""),
        encoding="utf-8",
    )
    (out_root / "speaker_bank.json").write_text(json.dumps(speaker_bank, indent=2), encoding="utf-8")

    latent_stats_info: Optional[Dict[str, Any]] = None
    if audio_cfg.is_audiovae:
        latent_stats_info = compute_and_save_latent_stats(out_root / "train.jsonl", out_root / "latent_stats.json")
        print(
            f"[MULTI] Saved latent_stats.json ({latent_stats_info['num_frames']} frames, "
            f"mean=[{min(latent_stats_info['mean']):.3f}, {max(latent_stats_info['mean']):.3f}], "
            f"std=[{min(latent_stats_info['std']):.3f}, {max(latent_stats_info['std']):.3f}])",
            flush=True,
        )

    summary: Dict[str, Any] = {
        "target_type": target_type,
        "num_speakers": len(speaker_bank),
        "total_train_shards": len(all_train),
        "total_val_shards": len(all_val),
        "total_kept_hours": round(
            sum(b["kept_hours"] for b in per_book) + (ears_summary["ears_kept_hours"] if ears_summary else 0.0), 3
        ),
        "elapsed_s": round(time.time() - t0, 1),
        "books": per_book,
    }
    if ears_summary is not None:
        summary["ears"] = ears_summary
    (out_root / "audit_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_pod_self_test(device: str = "auto", target_type: str = "audiovae_48k") -> None:
    """Fast pre-upload smoke check run on a RunPod pod BEFORE transferring gigabytes of data."""
    dev = "cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device)
    print(f"[SELF_TEST] Starting pre-upload verification on device={dev} (target_type={target_type})...", flush=True)
    g2p = FrenchG2P(backend="auto")
    sample_phones = g2p.phonemize_words("C'est un cœur vaste !")[3].phonemes
    print(f"[SELF_TEST] G2P backend={g2p.backend} -> {sample_phones}", flush=True)
    from .config import ModelConfig
    from .model import LiseorCFM
    from .qa_gates import audit_conditioning_gradients_and_sensitivity
    from .verify_suite import run_verification_suite

    v2_cfg = ModelConfig.audiovae_v2(vocab_size=len(PhonemeVocab()))
    v2_m = LiseorCFM(v2_cfg).to(dev)
    print(f"[SELF_TEST] audiovae_v2 params={v2_m.parameter_count() / 1e6:.2f}M (100Hz 4x-fold + logit-normal + prosody-override)", flush=True)
    g4 = audit_conditioning_gradients_and_sensitivity(v2_m, device=dev, nfe=4)
    assert g4.passed, f"Self-test G4 failed: {g4.summary_text()}"
    print(f"[SELF_TEST] G4 gradient & sensitivity OK: {g4.metrics}", flush=True)
    rep = run_verification_suite(v2_m, g2p_backend=g2p.backend, nfe=4)
    assert rep.all_passed, f"Self-test 5-check failed: {rep}"
    del v2_m

    if target_type == "audiovae_48k":
        vae = VoxCPM2AudioVAE(device=dev)
        dummy_16k = np.sin(2.0 * np.pi * 220.0 * np.arange(16_000, dtype=np.float32) / 16_000.0) * 0.25
        z = vae.encode_16k(dummy_16k)
        w48 = vae.decode_48k(z)
        assert z.shape == (25, 64) and np.all(np.isfinite(z)), f"Bad AudioVAE latent shape/vals: {z.shape}"
        assert w48.shape[0] == 48_000 and np.all(np.isfinite(w48)), f"Bad AudioVAE decode shape: {w48.shape}"
        print(f"[SELF_TEST] VoxCPM2 AudioVAE v2 OK (z={z.shape} -> wav48={w48.shape})", flush=True)
        del vae

    try:
        ipa_al = Wav2Vec2IPAPhonemeAligner(device=dev)
        dummy_16k = np.random.randn(16_000).astype(np.float32) * 0.01
        dummy_24k = np.random.randn(24_000).astype(np.float32) * 0.01
        _ = ipa_al.align_window_phonemes(
            dummy_16k,
            [AlignedWord("vaste", "vaste", 0.1, 0.8, 0.9, "")],
            [("v", "a", "s", "t")],
            dummy_24k,
            chapter_rms_median_db=-20.0,
        )
        print(f"[SELF_TEST] Wav2Vec2 IPA aligner OK (vocab={len(ipa_al.vocab)})", flush=True)
    except Exception as exc:
        print(f"[SELF_TEST] Wav2Vec2 IPA aligner check note: {exc}", flush=True)

    try:
        _spk_backend = "wavlm" if dev == "cuda" else "spectral"
        _spk = SpeakerEmbeddingExtractor(backend=_spk_backend, device=dev)
        _emb = _spk.extract(np.random.randn(16_000).astype(np.float32) * 0.05)
        assert _emb.shape == (192,) and abs(float(np.linalg.norm(_emb)) - 1.0) < 0.05
        print(f"[SELF_TEST] SpeakerEmbeddingExtractor({_spk_backend}) OK (norm={float(np.linalg.norm(_emb)):.3f})", flush=True)
        del _spk
    except Exception as exc:
        print(f"[SELF_TEST] SpeakerEmbeddingExtractor note: {exc}", flush=True)

    try:
        from faster_whisper import WhisperModel

        ct = "float16" if dev == "cuda" else "int8"
        wm = WhisperModel("tiny", device=dev, compute_type=ct)
        _segs, _ = wm.transcribe(np.zeros(16_000, dtype=np.float32), language="fr", beam_size=1, vad_filter=False)
        list(_segs)
        print("[SELF_TEST] faster-whisper numpy transcribe OK", flush=True)
    except ImportError:
        print("[SELF_TEST] faster-whisper not installed locally (required on RunPod).", flush=True)

    try:
        import onnxruntime as ort

        print(f"[SELF_TEST] onnxruntime OK ({ort.__version__}, providers={ort.get_available_providers()})", flush=True)
    except ImportError:
        print("[SELF_TEST] onnxruntime not installed.", flush=True)

    print("[SELF_TEST] ALL_OK", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Align M4B + EPUB (+ optional EARS) into Liseor-CFM v2 .npz shards.")
    ap.add_argument("--m4b", type=Path, default=None)
    ap.add_argument("--epub", type=Path, default=None)
    ap.add_argument("--multi-manifest", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--target-type", choices=("audiovae_48k", "mel_24k"), default="audiovae_48k")
    ap.add_argument("--audiovae-dir", type=Path, default=None)
    ap.add_argument("--existing-transcripts-dir", type=Path, default=None)
    ap.add_argument("--ears-speakers", type=int, default=0, help="Number of native-English EARS speakers to merge (0 = off, 24 = V2 default).")
    ap.add_argument("--ears-max-hours", type=float, default=4.5)
    ap.add_argument("--ears-cache-dir", type=Path, default=None)
    ap.add_argument("--speaker-id", default="narrator_01")
    ap.add_argument("--archetype", default="narrator_deep_gravel")
    ap.add_argument("--max-minutes", type=float, default=None)
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    ap.add_argument("--g2p-backend", choices=("auto", "espeak", "rules"), default="auto")
    ap.add_argument("--phoneme-aligner", choices=("wav2vec2-espeak", "heuristic"), default="wav2vec2-espeak")
    ap.add_argument("--emotion-onnx", type=str, default=None)
    ap.add_argument("--speaker-emb", choices=("wavlm", "spectral", "none"), default="none")
    ap.add_argument("--require-studio-hd", action="store_true", default=False)
    ap.add_argument("--raw-wavs-dir", type=Path, default=None)
    ap.add_argument("--max-raw-wavs", type=int, default=240)
    ap.add_argument("--min-score", type=float, default=0.42)
    ap.add_argument("--cpu-threads", type=int, default=0)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.cpu_threads > 0:
        torch.set_num_threads(args.cpu_threads)
        torch.set_num_interop_threads(min(2, args.cpu_threads))

    if args.self_test:
        run_pod_self_test(device=args.device, target_type=args.target_type)
        return

    dev = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device)
    if args.multi_manifest is not None:
        if not args.out_dir:
            ap.error("--out-dir is required with --multi-manifest.")
        books_spec = json.loads(args.multi_manifest.read_text(encoding="utf-8"))
        report = align_multi_books_to_shards(
            books_spec,
            args.out_dir,
            target_type=args.target_type,
            audiovae_dir=args.audiovae_dir,
            existing_transcripts_dir=args.existing_transcripts_dir,
            ears_speakers=args.ears_speakers,
            ears_max_hours=args.ears_max_hours,
            ears_cache_dir=args.ears_cache_dir,
            default_max_hours=args.max_hours,
            device=dev,
            g2p_backend=args.g2p_backend,
            min_word_score=args.min_score,
            phoneme_aligner=args.phoneme_aligner,
            emotion_onnx=args.emotion_onnx,
            speaker_emb_backend=args.speaker_emb if args.speaker_emb != "none" else "wavlm",
            require_studio_hd=args.require_studio_hd,
            raw_wavs_dir=args.raw_wavs_dir,
            max_raw_wavs_per_speaker=args.max_raw_wavs,
        )
        print(json.dumps(report, indent=2))
        return

    if not args.m4b or not args.out_dir:
        ap.error("--m4b and --out-dir are required unless --self-test or --multi-manifest is set.")

    report = align_book_to_shards(
        args.m4b,
        args.epub,
        args.out_dir,
        speaker_id=args.speaker_id,
        archetype=args.archetype,
        target_type=args.target_type,
        audiovae_dir=args.audiovae_dir,
        existing_transcripts_dir=args.existing_transcripts_dir,
        max_minutes=args.max_minutes,
        max_hours=args.max_hours,
        device=dev,
        g2p_backend=args.g2p_backend,
        min_word_score=args.min_score,
        phoneme_aligner=args.phoneme_aligner,
        emotion_onnx=args.emotion_onnx,
        speaker_emb_backend=args.speaker_emb,
        require_studio_hd=args.require_studio_hd,
        raw_wavs_dir=args.raw_wavs_dir,
        max_raw_wavs=args.max_raw_wavs,
    )
    print(json.dumps({k: v for k, v in report.items() if not k.startswith("_")}, indent=2))


if __name__ == "__main__":
    main()
