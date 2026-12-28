"""Acoustic conditioning extractors for multi-speaker & M2b acting training.

Provides:
1. `Emotion2VecONNX`: runs `emotion2vec_plus_large.onnx` (16 kHz mono -> 9-class probabilities)
   via ONNX Runtime (CUDA or CPU) and projects cleanly onto Liseor's canonical 6-axis emotion
   simplex (`neutral, anger, fear, sad, tense, ironic`).
2. `SpeakerEmbeddingExtractor`: extracts L2-normalized 192-d speaker identity vectors using
   `microsoft/wavlm-base-plus-sv` (MIT, pure `transformers`, zero SpeechBrain/torchaudio conflicts)
   with a deterministic orthonormal 512->192 Johnson-Lindenstrauss projection, plus a fast
   offline `spectral` fallback for zero-download CPU unit tests.
3. `select_expressive_chapters`: scores matched EPUB/audio chapters for dialogue & acting
   density and selects a balanced ~30% narrative / ~70% dramatic subset up to `max_hours`.
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, List, Optional, Sequence, Tuple

import librosa
import numpy as np
import torch

from .config import EMOTION_AXES

_EMO_IDX = {name: i for i, name in enumerate(EMOTION_AXES)}

# Canonical emotion2vec+ large ONNX label order verified against `export_report.json`
E2V_LABELS: Tuple[str, ...] = (
    "angry",
    "disgusted",
    "fearful",
    "happy",
    "neutral",
    "other",
    "sad",
    "surprised",
    "unknown",
)

_ACTING_CUE_RE = re.compile(
    r"\b(hurl\w*|cri\w*|murmur\w*|chuchot\w*|souffl\w*|grond\w*|trembl\w*|halet\w*|"
    r"sanglot\w*|rican\w*|rug\w*|aboy\w*|gém\w*|suppli\w*|menaç\w*|siffl\w*|éclat\w*)\b",
    flags=re.IGNORECASE,
)


def project_e2v_to_liseor_6axis(
    scores_9: np.ndarray,
    lexical_emotion: Optional[np.ndarray] = None,
    lexical_blend: float = 0.0,
) -> np.ndarray:
    """Map `emotion2vec+` 9-class probabilities onto Liseor's canonical 7-axis emotion simplex.

    Axes: `(neutral, anger, fear, sad, tense, ironic, warm)`.
    `happy` maps directly to `warm` (7th axis) instead of being diluted into neutral/ironic.
    `lexical_blend` defaults to `0.0` so raw story prose words never inject false emotion when
    `emotion2vec+` ONNX is active (H-6 fix).
    """
    s = np.asarray(scores_9, dtype=np.float32).reshape(-1)
    if s.size != 9 or not np.all(np.isfinite(s)):
        out = np.zeros(len(EMOTION_AXES), dtype=np.float32)
        out[_EMO_IDX["neutral"]] = 1.0
        return out

    angry, disgusted, fearful, happy, neutral, other, sad, surprised, unknown = [float(x) for x in s]
    out = np.zeros(len(EMOTION_AXES), dtype=np.float32)
    out[_EMO_IDX["neutral"]] = neutral + 0.55 * other + 0.55 * unknown
    out[_EMO_IDX["anger"]] = angry + 0.35 * disgusted
    out[_EMO_IDX["fear"]] = fearful + 0.40 * surprised
    out[_EMO_IDX["sad"]] = sad
    out[_EMO_IDX["tense"]] = 0.50 * surprised + 0.25 * fearful + 0.20 * angry + 0.15 * other
    out[_EMO_IDX["ironic"]] = 0.65 * disgusted + 0.10 * happy
    if "warm" in _EMO_IDX:
        out[_EMO_IDX["warm"]] = 0.90 * happy
    else:
        out[_EMO_IDX["neutral"]] += 0.30 * happy
        out[_EMO_IDX["ironic"]] += 0.30 * happy
    out = np.clip(out, 0.0, None)
    tot = float(out.sum())
    if tot <= 1e-6:
        out[_EMO_IDX["neutral"]] = 1.0
    else:
        out /= tot

    if lexical_emotion is not None and lexical_blend > 0.0:
        lex = np.asarray(lexical_emotion, dtype=np.float32).reshape(-1)
        if lex.size == len(EMOTION_AXES) and float(lex[_EMO_IDX["neutral"]]) < 0.72:
            w = float(np.clip(lexical_blend, 0.0, 0.5))
            out = (1.0 - w) * out + w * lex
            out /= max(float(out.sum()), 1e-6)
    return out.astype(np.float32)


class Emotion2VecONNX:
    """Local/RunPod ONNX wrapper for `emotion2vec_plus_large.onnx` (16 kHz raw audio -> 6 axes)."""

    DEFAULT_HF_REPO = "Voldorn/emotion2vec-plus-large-onnx"
    DEFAULT_HF_FILE = "emotion2vec_plus_large.onnx"

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str = DEFAULT_HF_REPO,
        filename: str = DEFAULT_HF_FILE,
        device: str = "auto",
    ) -> "Emotion2VecONNX":
        from huggingface_hub import hf_hub_download

        local_p = hf_hub_download(repo_id=repo_id, filename=filename)
        return cls(local_p, device=device)

    def __init__(self, onnx_path: str | Path, device: str = "auto") -> None:
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.is_file():
            raise FileNotFoundError(f"emotion2vec+ ONNX file not found: {self.onnx_path}")

        ort.set_default_logger_severity(3)
        avail = ort.get_available_providers()
        cuda_opts = {"cudnn_conv_algo_search": "HEURISTIC", "cudnn_conv_use_max_workspace": "0"}
        if device == "cuda" and "CUDAExecutionProvider" in avail:
            providers: List[Any] = [("CUDAExecutionProvider", cuda_opts), "CPUExecutionProvider"]
        elif device == "auto" and "CUDAExecutionProvider" in avail and torch.cuda.is_available():
            providers = [("CUDAExecutionProvider", cuda_opts), "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2 if "CUDAExecutionProvider" in avail else 8
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(self.onnx_path), sess_options=opts, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.active_providers = self.session.get_providers()

    def predict_raw(self, wav_16k: np.ndarray, max_window_s: float = 4.0) -> np.ndarray:
        """Return raw 9-class probabilities for a 16 kHz mono float32 clip.

        `emotion2vec_plus_large.onnx` uses O(T^2) relative-position ScatterND attention and was
        trained on ~3.5-4.5s utterances. For longer audiobook windows (10-16s), selecting the
        peak-RMS 4.0s active speech crop gives both sharper acting recall (no dilution by calm
        narration) and ~12x faster CUDA inference (~144 ms/clip on RTX 5090).
        """
        y = np.asarray(wav_16k, dtype=np.float32).reshape(-1)
        max_len = int(round(max_window_s * 16_000))
        if y.size < 4000:
            y = np.pad(y, (0, 4000 - y.size))
        elif y.size > max_len:
            # Pick the highest-RMS 4.0s active window in 0.5s hops (fast O(N) prefix-sum)
            sq = y.astype(np.float64) ** 2
            cs = np.concatenate(([0.0], np.cumsum(sq)))
            hop = 8000
            starts = np.arange(0, y.size - max_len + 1, hop)
            energies = cs[starts + max_len] - cs[starts]
            best_s = int(starts[int(np.argmax(energies))])
            y = y[best_s : best_s + max_len]
        peak = float(np.max(np.abs(y)))
        if peak > 1.0:
            y = y / peak
        out = self.session.run([self.output_name], {self.input_name: y[None, :]})[0]
        return np.asarray(out[0], dtype=np.float32)

    def predict_6axis(
        self,
        wav_16k: np.ndarray,
        lexical_emotion: Optional[np.ndarray] = None,
        lexical_blend: float = 0.0,
    ) -> np.ndarray:
        scores = self.predict_raw(wav_16k, max_window_s=3.5)
        return project_e2v_to_liseor_6axis(scores, lexical_emotion=lexical_emotion, lexical_blend=lexical_blend)

    def predict_sliding_per_token(
        self,
        wav_16k: np.ndarray,
        token_mid_times_s: Sequence[float],
        *,
        window_s: float = 3.5,
        hop_s: float = 7.0,
        lexical_emotion: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Score up to 2-3 fast 3.5 s windows across the clip and interpolate per-token `[L, E]` emotions.

        Using 3.5 s windows avoids the O(T^2) ScatterND cliff at 4.0 s (~3.2x faster on CUDA)
        while preserving separate start/end emotion trajectories on 10-18 s audiobook clips.
        """
        y = np.asarray(wav_16k, dtype=np.float32).reshape(-1)
        L = len(token_mid_times_s)
        E = len(EMOTION_AXES)
        if L == 0:
            return np.zeros((0, E), dtype=np.float32)
        win_n = int(round(window_s * 16_000))
        if y.size <= int(round(hop_s * 16_000)):
            e = self.predict_6axis(y, lexical_emotion=lexical_emotion)
            return np.broadcast_to(e[None, :], (L, E)).copy()

        # Split long clips cleanly into 2 balanced halves (first-half & second-half peak-RMS 3.5s)
        mid = y.size // 2
        halves = [y[:mid], y[mid:]]
        offsets = [0, mid]
        centers: List[float] = []
        probs: List[np.ndarray] = []
        for off, seg in zip(offsets, halves):
            centers.append((off + 0.5 * len(seg)) / 16_000.0)
            probs.append(project_e2v_to_liseor_6axis(self.predict_raw(seg, max_window_s=window_s), lexical_emotion=lexical_emotion, lexical_blend=0.0))
        c_arr = np.asarray(centers, dtype=np.float32)
        p_arr = np.stack(probs, axis=0)  # [2, E]
        q_t = np.asarray(token_mid_times_s, dtype=np.float32)
        out = np.zeros((L, E), dtype=np.float32)
        for j in range(E):
            out[:, j] = np.interp(q_t, c_arr, p_arr[:, j])
        row_sum = np.maximum(out.sum(axis=1, keepdims=True), 1e-6)
        return (out / row_sum).astype(np.float32)


def _deterministic_orthonormal_proj(in_dim: int, out_dim: int, seed: int = 20260401) -> np.ndarray:
    """Deterministic orthonormal projection `[in_dim, out_dim]` (works for both down- and up-projection)."""
    rng = np.random.default_rng(seed)
    if in_dim >= out_dim:
        q, _ = np.linalg.qr(rng.standard_normal((in_dim, out_dim)).astype(np.float64), mode="reduced")
        return q.astype(np.float32)
    q, _ = np.linalg.qr(rng.standard_normal((out_dim, in_dim)).astype(np.float64), mode="reduced")
    return q.T.astype(np.float32)


class SpeakerEmbeddingExtractor:
    """Extracts L2-normalized 192-d speaker identity vectors (`wavlm` or offline `spectral`)."""

    MODEL_ID = "microsoft/wavlm-base-plus-sv"

    def __init__(self, backend: str = "wavlm", device: str = "cpu", out_dim: int = 192) -> None:
        self.backend = backend
        self.device = torch.device(device)
        self.out_dim = out_dim
        self.model = None
        self.feature_extractor = None
        self._proj: Optional[np.ndarray] = None

        if backend == "wavlm":
            from transformers import AutoFeatureExtractor, AutoModelForAudioXVector

            self.feature_extractor = AutoFeatureExtractor.from_pretrained(self.MODEL_ID)
            self.model = AutoModelForAudioXVector.from_pretrained(self.MODEL_ID).to(self.device).eval()
            emb_dim = int(getattr(self.model.config, "xvector_output_dim", 512))
            if emb_dim != out_dim:
                self._proj = _deterministic_orthonormal_proj(emb_dim, out_dim)
        elif backend == "spectral":
            self._proj = _deterministic_orthonormal_proj(96, out_dim, seed=20260402)
        elif backend == "none":
            pass
        else:
            raise ValueError(f"Unknown speaker embedding backend: {backend}")

    @torch.inference_mode()
    def extract(self, wav_16k: np.ndarray) -> np.ndarray:
        """Extract one L2-normalized `[out_dim]` float32 speaker embedding from 16 kHz audio."""
        if self.backend == "none":
            return np.zeros(self.out_dim, dtype=np.float32)

        y = np.asarray(wav_16k, dtype=np.float32).reshape(-1)
        if y.size < 4000:
            y = np.pad(y, (0, 4000 - y.size))
        elif y.size > 16_000 * 15:
            # Take center 15 s for fast stable speaker identity estimation
            mid = y.size // 2
            y = y[mid - 16_000 * 7 : mid + 16_000 * 8]

        if self.backend == "wavlm":
            assert self.feature_extractor is not None and self.model is not None
            inputs = self.feature_extractor(
                y, sampling_rate=16_000, return_tensors="pt", padding=True
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            use_amp = self.device.type == "cuda"
            with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_amp):
                emb = self.model(**inputs).embeddings[0].float().cpu().numpy()
            emb = emb / (float(np.linalg.norm(emb)) + 1e-8)
            if self._proj is not None:
                emb = emb @ self._proj
                emb = emb / (float(np.linalg.norm(emb)) + 1e-8)
            return emb.astype(np.float32)

        # Offline deterministic spectral voiceprint fallback (32 MFCC mean/std/delta-std -> 96-d -> 192-d)
        mfcc = librosa.feature.mfcc(y=y, sr=16_000, n_mfcc=32, n_fft=512, hop_length=160)
        d1 = librosa.feature.delta(mfcc)
        feat = np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1), d1.std(axis=1)], axis=0).astype(np.float32)
        feat = (feat - feat.mean()) / (feat.std() + 1e-6)
        assert self._proj is not None
        emb = feat @ self._proj
        emb = emb / (float(np.linalg.norm(emb)) + 1e-8)
        return emb.astype(np.float32)


def score_chapter_expressiveness(text: str) -> float:
    """Score a French EPUB chapter for dramatic dialogue, exclamation/question, and acting cues."""
    words = max(1, len(re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿœŒæÆ]+", text)))
    per_100 = 100.0 / float(words)
    dlg_marks = text.count("«") + text.count("»") + text.count("—") + text.count('"') * 0.5
    excls = text.count("!")
    quests = text.count("?")
    cues = len(_ACTING_CUE_RE.findall(text))
    return float((0.8 * dlg_marks + 2.2 * excls + 1.6 * quests + 1.5 * cues) * per_100)


def select_expressive_chapters(
    matched_pairs: Sequence[Tuple[Any, Any, float]],
    max_hours: Optional[float] = None,
    narrative_ratio: float = 0.30,
) -> List[Tuple[Any, Any, float]]:
    """Select a high-value subset of matched `(AudioChapter, EpubChapter, wpm)` pairs up to `max_hours`.

    Combines ~30% calm narrative chapters (anchoring clean narration) with ~70% top-expressiveness
    dialogue/dramatic chapters, then returns them in original chronological order.
    """
    if max_hours is None or max_hours <= 0.0:
        return list(matched_pairs)
    total_s = sum(float(ac.duration_s) for ac, _, _ in matched_pairs)
    target_s = max_hours * 3600.0
    if total_s <= target_s * 1.05:
        return list(matched_pairs)

    scored = [
        (idx, score_chapter_expressiveness(ec.text), float(ac.duration_s))
        for idx, (ac, ec, _) in enumerate(matched_pairs)
    ]
    # Rank by expressiveness descending
    by_expr = sorted(scored, key=lambda x: x[1], reverse=True)
    # Also find balanced narrative chapters (around 25th-55th percentile of expressiveness)
    scores_only = [s[1] for s in scored]
    p35 = float(np.percentile(scores_only, 35))
    by_narr = sorted(scored, key=lambda x: abs(x[1] - p35))

    chosen = set()
    kept_s = 0.0
    narr_target_s = target_s * float(np.clip(narrative_ratio, 0.0, 0.8))

    # 1. Pick calm narrative anchor chapters (~30%)
    for idx, _, dur in by_narr:
        if kept_s >= narr_target_s:
            break
        chosen.add(idx)
        kept_s += dur

    # 2. Fill remaining ~70% with highest-expressiveness dramatic chapters
    for idx, _, dur in by_expr:
        if kept_s >= target_s:
            break
        if idx in chosen:
            continue
        chosen.add(idx)
        kept_s += dur

    return [matched_pairs[i] for i in sorted(chosen)]
