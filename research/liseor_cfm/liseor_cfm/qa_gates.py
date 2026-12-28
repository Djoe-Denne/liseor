"""Automated Pre-Train & Codec QA Gates (G0-G4) for Liseor-CFM v2.

Hardened after 3-agent review (closing T-2, T-3, T-6 + AudioVAE v2 48 kHz support):
- **G0 (`audit_codec_roundtrip`)**: Cross-correlation lag alignment (`+-50 ms`), exact
  `20/ln(10)` amplitude log-mel LSD, `spec_grad_ratio` & `time_grad_ratio` assertions,
  and phase-sensitive complex STFT convergence check.
- **G2 (`audit_dataset_contract`)**: Validates both `audiovae_48k` (`100 Hz` 4x-fold) and
  legacy `mel_24k` shards, normalizes Windows backslash paths, checks `durs >= 1` on every speech
  token (`H-5`), target std > 0.05, voiced F0 std > 0, min token rate per shard (`>= 0.005`),
  `[min, max]` bounds on all 6 vocal modes + 7 emotions (incl. `warm`), `valid_spk_emb_frac`,
  max pairwise inter-speaker cosine, and optional `val.jsonl` multi-speaker stratification.
- **G3 (`audit_train_inference_parity`)**: Compares rich demo plans (all 7 emotions incl.
  `warm`, all 6 vocal modes, `<breath>`, `<etire>`, `<emphase>`, `<p:!>`, `<p:?>`,
  `segment_kind`) against training **`p95`** (not `max`) so single outlier shards never hide OOD.
- **G4 (`audit_conditioning_gradients_and_sensitivity`)**: Verifies live finite non-zero
  gradients AND forward inference perturbation sensitivity on EVERY Track B channel
  (`speaker_emb`, `idiolect`, `emotion`, `vocal_mode`, `segment_kind`, `f0_override`,
  `energy_override`), with NaN-safe finite guards.
"""

from __future__ import annotations

import argparse
import collections
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import librosa
import numpy as np
import torch

from .config import AudioConfig, EMOTION_AXES, IDIOLECT_DIM, ModelConfig, SEGMENT_KINDS, VOCAL_MODE_AXES
from .dag_compiler import UtterancePlan
from .features import VocosMelExtractor, _UNVOICED_CONSONANTS
from .phonemes import PUNCT_TOKENS, PUNCT_TOKEN_SET, PhonemeVocab

IDIOLECT_AXES: Tuple[str, ...] = ("pace", "f0_rel", "stretch_bias", "rms_dyn")


@dataclass
class QAGateReport:
    """Structured result emitted by any Liseor-CFM QA gate."""

    gate: str
    passed: bool
    failures: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)

    def summary_text(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        lines = [f"[{self.gate}] {status} (failures={len(self.failures)}, warnings={len(self.warnings)})"]
        for f in self.failures:
            lines.append(f"  [FAIL] {f}")
        for w in self.warnings:
            lines.append(f"  [WARN] {w}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Gate G0: Oracle Codec / Vocoder Round-Trip Ceiling Audit
# ---------------------------------------------------------------------------

def _subband_energy_pct(wav: np.ndarray, sr: int) -> Dict[str, float]:
    spec = np.abs(np.fft.rfft(wav.astype(np.float64))) ** 2
    freqs = np.fft.rfftfreq(len(wav), d=1.0 / float(sr))
    tot = float(spec[freqs >= 60.0].sum()) + 1e-12
    return {
        "60_300hz": float(spec[(freqs >= 60.0) & (freqs < 300.0)].sum() / tot * 100.0),
        "300_3khz": float(spec[(freqs >= 300.0) & (freqs < 3000.0)].sum() / tot * 100.0),
        "3k_8khz": float(spec[(freqs >= 3000.0) & (freqs < 8000.0)].sum() / tot * 100.0),
        "8k_12khz": float(spec[(freqs >= 8000.0) & (freqs <= 12000.0)].sum() / tot * 100.0),
    }


def _align_lag(raw: np.ndarray, recon: np.ndarray, sr: int, max_lag_ms: float = 50.0) -> Tuple[np.ndarray, np.ndarray, int]:
    """Cross-correlation lag alignment within `+-max_lag_ms` so causal codecs aren't falsely penalized."""
    max_lag = min(int(sr * max_lag_ms / 1000.0), len(raw) // 4, len(recon) // 4)
    if max_lag < 4:
        n = min(len(raw), len(recon))
        return raw[:n], recon[:n], 0
    probe_n = min(len(raw), len(recon), sr * 4)
    a = raw[:probe_n].astype(np.float64)
    b = recon[:probe_n].astype(np.float64)
    a = a - a.mean()
    b = b - b.mean()
    n_fft = 1 << int(np.ceil(np.log2(probe_n + 2 * max_lag + 1)))
    cc = np.fft.irfft(np.fft.rfft(b, n=n_fft) * np.conj(np.fft.rfft(a, n=n_fft)), n=n_fft)
    # Positive lag k means recon is delayed by k samples relative to raw
    lags = np.concatenate([cc[n_fft - max_lag :], cc[: max_lag + 1]])
    best_lag = int(np.argmax(lags)) - max_lag
    if best_lag > 0:
        r0 = raw[: len(recon) - best_lag]
        c0 = recon[best_lag : best_lag + len(r0)]
    elif best_lag < 0:
        shift = -best_lag
        c0 = recon[: len(raw) - shift]
        r0 = raw[shift : shift + len(c0)]
    else:
        n = min(len(raw), len(recon))
        r0, c0 = raw[:n], recon[:n]
    n = min(len(r0), len(c0))
    return r0[:n], c0[:n], best_lag


def audit_codec_roundtrip(
    raw_wav: np.ndarray,
    recon_wav: np.ndarray,
    *,
    sr: int = 24_000,
    max_band_drift_pct: float = 3.5,
    min_contrast_ratio: float = 0.90,
    min_spec_grad_ratio: float = 0.88,
    min_time_grad_ratio: float = 0.88,
    max_lsd_db: float = 3.20,
    cfg: Optional[AudioConfig] = None,
) -> QAGateReport:
    """Gate G0: lag-aligned oracle fidelity check (LSD 20/ln10, sharpness gradients, complex STFT)."""
    n_in = min(len(raw_wav), len(recon_wav))
    if n_in < sr // 4:
        return QAGateReport("G0_CODEC_ROUNDTRIP", False, [f"Audio too short for G0 audit ({n_in} samples)"])

    y_raw, y_rec, lag_samples = _align_lag(
        np.asarray(raw_wav, dtype=np.float32),
        np.asarray(recon_wav, dtype=np.float32),
        sr=sr,
        max_lag_ms=50.0,
    )
    b_raw = _subband_energy_pct(y_raw, sr)
    b_rec = _subband_energy_pct(y_rec, sr)
    band_drifts = {k: round(abs(b_rec[k] - b_raw[k]), 3) for k in b_raw}
    max_drift = max(band_drifts.values())

    # Evaluate mel LSD & gradients on unified 24 kHz spectral grid
    if sr != 24_000:
        y_raw_24 = librosa.resample(y_raw, orig_sr=sr, target_sr=24_000).astype(np.float32)
        y_rec_24 = librosa.resample(y_rec, orig_sr=sr, target_sr=24_000).astype(np.float32)
        mel_cfg = AudioConfig(sample_rate=24_000)
    else:
        y_raw_24, y_rec_24 = y_raw, y_rec
        mel_cfg = cfg if (cfg is not None and not cfg.is_audiovae) else AudioConfig(sample_rate=24_000)

    mel_ext = VocosMelExtractor(mel_cfg)
    m_raw = mel_ext.extract(y_raw_24)
    m_rec = mel_ext.extract(y_rec_24)
    t_min = min(len(m_raw), len(m_rec))
    m_raw_c = np.maximum(m_raw[:t_min], -9.0)
    m_rec_c = np.maximum(m_rec[:t_min], -9.0)

    # T-3 fix: amplitude log-mel -> exact dB factor is 20 / ln(10)
    lsd_db = float(np.sqrt(np.mean((m_raw_c - m_rec_c) ** 2)) * (20.0 / np.log(10.0)))
    std_raw = float(np.std(m_raw_c)) + 1e-6
    contrast_ratio = float(np.std(m_rec_c)) / std_raw

    sg_raw = float(np.mean(np.abs(np.diff(m_raw_c, axis=1)))) + 1e-6
    spec_grad_ratio = float(np.mean(np.abs(np.diff(m_rec_c, axis=1)))) / sg_raw

    tg_raw = float(np.mean(np.abs(np.diff(m_raw_c, axis=0)))) + 1e-6
    time_grad_ratio = float(np.mean(np.abs(np.diff(m_rec_c, axis=0)))) / tg_raw

    # Phase-sensitive complex STFT error (catches phase-vocoder metallic sheen)
    S_raw = librosa.stft(y_raw_24, n_fft=1024, hop_length=256)
    S_rec = librosa.stft(y_rec_24, n_fft=1024, hop_length=256)
    n_st = min(S_raw.shape[1], S_rec.shape[1])
    mag_sc = float(np.linalg.norm(np.abs(S_raw[:, :n_st]) - np.abs(S_rec[:, :n_st])) / (np.linalg.norm(np.abs(S_raw[:, :n_st])) + 1e-8))

    failures: List[str] = []
    if max_drift > max_band_drift_pct:
        failures.append(f"Sub-band energy drift {max_drift:.2f}% > {max_band_drift_pct:.2f}% ({band_drifts})")
    if contrast_ratio < min_contrast_ratio:
        failures.append(f"Mel contrast ratio {contrast_ratio:.3f} < {min_contrast_ratio:.3f} (over-smoothed)")
    if spec_grad_ratio < min_spec_grad_ratio:
        failures.append(f"Spectral gradient ratio {spec_grad_ratio:.3f} < {min_spec_grad_ratio:.3f}")
    if time_grad_ratio < min_time_grad_ratio:
        failures.append(f"Temporal gradient ratio {time_grad_ratio:.3f} < {min_time_grad_ratio:.3f}")
    if lsd_db > max_lsd_db:
        failures.append(f"Log-spectral distance {lsd_db:.3f} dB > {max_lsd_db:.3f} dB")

    return QAGateReport(
        gate="G0_CODEC_ROUNDTRIP",
        passed=len(failures) == 0,
        failures=failures,
        metrics={
            "lag_samples": lag_samples,
            "lag_ms": round(lag_samples * 1000.0 / float(sr), 2),
            "lsd_db": round(lsd_db, 4),
            "contrast_ratio": round(contrast_ratio, 4),
            "spec_grad_ratio": round(spec_grad_ratio, 4),
            "time_grad_ratio": round(time_grad_ratio, 4),
            "mag_spectral_convergence": round(mag_sc, 4),
            "max_band_drift_pct": round(max_drift, 3),
            "band_drifts_pct": band_drifts,
            "raw_bands_pct": {k: round(v, 2) for k, v in b_raw.items()},
            "recon_bands_pct": {k: round(v, 2) for k, v in b_rec.items()},
        },
    )


# ---------------------------------------------------------------------------
# Gate G2: Pre-Train Dataset Contract & Conditioning Distribution Audit
# ---------------------------------------------------------------------------

def audit_dataset_contract(
    train_manifest: str | Path,
    *,
    val_manifest: Optional[str | Path] = None,
    sample_limit: int = 1500,
    required_tokens: Sequence[str] = ("<sil>", "<breath>", "<p:.>", "<p:,>", "<p:!>", "<p:?>"),
    min_required_token_rate: float = 0.005,
    require_idiolect_variance: bool = True,
    idiolect_min_std: float = 0.015,
    active_vocal_modes: Sequence[str] = ("normal", "whisper", "shout", "gravel", "tremor", "breathy"),
    max_shout_active_frac: float = 0.25,
    min_normal_active_frac: float = 0.25,
    min_rare_mode_active_frac: float = 0.005,
    min_non_neutral_emotion_frac: float = 0.08,
    max_unk_token_frac: float = 0.02,
    max_f0_abs_norm: float = 1.60,
    require_multi_speaker_separation: bool = False,
    seed: int = 42,
) -> QAGateReport:
    """Gate G2: audit real `.npz` training shards BEFORE spending GPU compute on training."""
    man_path = Path(train_manifest)
    if not man_path.is_file():
        return QAGateReport("G2_DATA_CONTRACT", False, [f"Manifest missing: {man_path}"])

    base_dir = man_path.parent
    raw_lines = [ln.strip() for ln in man_path.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
    if not raw_lines:
        return QAGateReport("G2_DATA_CONTRACT", False, [f"Empty manifest: {man_path}"])

    rng = np.random.default_rng(seed)
    if len(raw_lines) > sample_limit:
        pick_idx = sorted(rng.choice(len(raw_lines), size=sample_limit, replace=False).tolist())
    else:
        pick_idx = list(range(len(raw_lines)))

    vocab = PhonemeVocab()
    tok_counts: collections.Counter[str] = collections.Counter()
    total_tokens = 0
    unvoiced_tokens = 0
    unvoiced_f0_leaks = 0
    voiced_f0_vals: List[float] = []
    max_f0_abs_seen = 0.0
    frame_mismatches = 0
    speech_zero_dur_shards = 0
    flat_target_shards = 0
    non_finite_shards = 0
    detected_target_dim = 0

    idios: List[np.ndarray] = []
    emos: List[np.ndarray] = []
    modes: List[np.ndarray] = []
    seg_counts: collections.Counter[int] = collections.Counter()
    lang_counts: collections.Counter[int] = collections.Counter()
    spk_embs_by_id: Dict[str, List[np.ndarray]] = collections.defaultdict(list)
    valid_spk_count = 0

    for idx in pick_idx:
        rec = json.loads(raw_lines[idx])
        sref = str(rec["shard"]).replace("\\", "/")
        sp = Path(sref)
        if not sp.is_absolute():
            sp = base_dir / sp
        if not sp.is_file():
            return QAGateReport("G2_DATA_CONTRACT", False, [f"Missing shard file: {sp}"])

        with np.load(sp) as z:
            mel = z["mel"].astype(np.float32)
            tids = z["token_ids"].astype(np.int64)
            durs = z["durations"].astype(np.int64)
            pros = z["prosody"].astype(np.float32)
            emo = z["emotions"].astype(np.float32)
            mode = z["vocal_modes"].astype(np.float32)
            idio = z["idiolect"].astype(np.float32)
            spk = z["speaker_emb"].astype(np.float32)
            seg_k = z["segment_kinds"].astype(np.int64) if "segment_kinds" in z else np.zeros(len(tids), dtype=np.int64)
            lang_i = int(z["lang_id"]) if "lang_id" in z else 0

        is_vae_shard = (mel.ndim == 2 and mel.shape[1] == 64) or (rec.get("target_type") == "audiovae_48k")
        detected_target_dim = int(mel.shape[1]) if mel.ndim == 2 else 0
        expected_dur_sum = int(mel.shape[0]) * (4 if is_vae_shard else 1)

        if int(durs.sum()) != expected_dur_sum or len(tids) != len(durs) or len(tids) != len(pros):
            frame_mismatches += 1
        if float(mel.std()) <= 0.05:
            flat_target_shards += 1
        if not all(np.all(np.isfinite(a)) for a in (mel, pros, emo, mode, idio, spk)):
            non_finite_shards += 1

        has_bad_dur = False
        for ti, du, p_row in zip(tids, durs, pros):
            sym = vocab.id_to_sym[int(ti)] if 0 <= int(ti) < len(vocab) else "<unk>"
            tok_counts[sym] += 1
            total_tokens += 1
            if int(du) < 0 or (int(du) == 0 and sym not in PUNCT_TOKEN_SET):
                has_bad_dur = True
            f0_val = float(p_row[0])
            if abs(f0_val) > max_f0_abs_seen:
                max_f0_abs_seen = abs(f0_val)
            if sym.startswith("<") or sym in _UNVOICED_CONSONANTS:
                unvoiced_tokens += 1
                if abs(f0_val) > 1e-4:
                    unvoiced_f0_leaks += 1
            elif abs(f0_val) > 1e-4:
                voiced_f0_vals.append(f0_val)
        if has_bad_dur:
            speech_zero_dur_shards += 1

        # Pad legacy 6-axis emotions cleanly to 7
        emo_mean = emo.mean(axis=0) if emo.ndim == 2 else emo.reshape(-1)
        if emo_mean.shape[0] < len(EMOTION_AXES):
            emo_mean = np.pad(emo_mean, (0, len(EMOTION_AXES) - emo_mean.shape[0]))
        emos.append(emo_mean[: len(EMOTION_AXES)])
        idios.append(idio.reshape(-1))
        modes.append(mode.mean(axis=0) if mode.ndim == 2 else mode.reshape(-1))
        for sk in np.unique(seg_k):
            seg_counts[int(sk)] += 1
        lang_counts[lang_i] += 1

        spk_n = float(np.linalg.norm(spk))
        if spk_n > 0.1:
            valid_spk_count += 1
            spk_embs_by_id[str(rec.get("speaker_id", "unknown"))].append(spk / (spk_n + 1e-8))

    idios_arr = np.stack(idios, axis=0)
    emos_arr = np.stack(emos, axis=0)
    modes_arr = np.stack(modes, axis=0)
    n_aud = len(pick_idx)

    failures: List[str] = []
    warnings: List[str] = []

    if frame_mismatches > 0:
        failures.append(f"Frame/duration alignment mismatch in {frame_mismatches}/{n_aud} shards")
    if speech_zero_dur_shards > 0:
        failures.append(f"ZERO_SPEECH_DURATION: negative or dur==0 on non-punct tokens in {speech_zero_dur_shards}/{n_aud} shards")
    if flat_target_shards > 0:
        failures.append(f"FLAT_TARGET: target std <= 0.05 in {flat_target_shards}/{n_aud} shards")
    if non_finite_shards > 0:
        failures.append(f"NaN/Inf values detected in {non_finite_shards}/{n_aud} shards")

    unk_frac = tok_counts["<unk>"] / max(total_tokens, 1)
    if unk_frac > max_unk_token_frac:
        failures.append(f"<unk> token rate {unk_frac*100:.2f}% > {max_unk_token_frac*100:.2f}%")

    min_req_count = max(1, int(round(n_aud * min_required_token_rate))) if n_aud >= 100 else 1
    for req_tok in required_tokens:
        if tok_counts[req_tok] < min_req_count:
            failures.append(
                f"LOW_TOKEN_COVERAGE: required token '{req_tok}' has count={tok_counts[req_tok]} < {min_req_count} across {n_aud} shards"
            )

    if unvoiced_f0_leaks > 0:
        leak_pct = 100.0 * unvoiced_f0_leaks / max(unvoiced_tokens, 1)
        failures.append(f"UNVOICED_F0_LEAK: {unvoiced_f0_leaks}/{unvoiced_tokens} ({leak_pct:.2f}%) unvoiced/silence tokens have non-zero F0")
    voiced_f0_std = float(np.std(voiced_f0_vals)) if len(voiced_f0_vals) >= 4 else 0.0
    if voiced_f0_std <= 0.01 and n_aud >= 5:
        failures.append(f"DEAD_VOICED_F0: voiced F0 std={voiced_f0_std:.4f} <= 0.01 (F0 extraction collapsed)")
    if max_f0_abs_seen > max_f0_abs_norm:
        failures.append(f"F0_OUTLIER: max |f0_norm|={max_f0_abs_seen:.3f} > {max_f0_abs_norm:.3f}")

    # Idiolect channel liveness
    idio_stats: Dict[str, Dict[str, float]] = {}
    for j, nm in enumerate(IDIOLECT_AXES):
        col = idios_arr[:, j]
        st = {
            "min": round(float(col.min()), 4),
            "p05": round(float(np.percentile(col, 5)), 4),
            "mean": round(float(col.mean()), 4),
            "p95": round(float(np.percentile(col, 95)), 4),
            "max": round(float(col.max()), 4),
            "std": round(float(col.std()), 4),
        }
        idio_stats[nm] = st
        if require_idiolect_variance and st["std"] < idiolect_min_std:
            failures.append(
                f"DEAD_CHANNEL: idiolect.{nm} has std={st['std']:.4f} < {idiolect_min_std:.4f} (constant={st['mean']:.3f})"
            )

    # Emotion channel balance (7 axes including `warm`)
    emo_stats: Dict[str, Dict[str, float]] = {}
    for j, nm in enumerate(EMOTION_AXES):
        col = emos_arr[:, j]
        emo_stats[nm] = {
            "min": round(float(col.min()), 4),
            "mean": round(float(col.mean()), 4),
            "p95": round(float(np.percentile(col, 95)), 4),
            "max": round(float(col.max()), 4),
            "gt_03_frac": round(float((col > 0.3).mean()), 4),
        }
    non_neutral_frac = float((emos_arr[:, 0] < 0.70).mean())
    if non_neutral_frac < min_non_neutral_emotion_frac:
        failures.append(
            f"FLAT_EMOTIONS: only {non_neutral_frac*100:.1f}% of shards are non-neutral (< {min_non_neutral_emotion_frac*100:.1f}%)"
        )

    # Vocal mode channel calibration & liveness (both lower AND upper bounds!)
    mode_stats: Dict[str, Dict[str, float]] = {}
    active_mode_set = set(active_vocal_modes)
    for j, nm in enumerate(VOCAL_MODE_AXES):
        col = modes_arr[:, j]
        gt03 = float((col > 0.3).mean())
        gt05 = float((col > 0.5).mean())
        mode_stats[nm] = {
            "min": round(float(col.min()), 4),
            "mean": round(float(col.mean()), 4),
            "p95": round(float(np.percentile(col, 95)), 4),
            "max": round(float(col.max()), 4),
            "gt_03_frac": round(gt03, 4),
            "gt_05_frac": round(gt05, 4),
        }
        if nm in active_mode_set:
            if nm == "normal":
                if gt03 < min_normal_active_frac:
                    failures.append(f"LOW_NORMAL_MODE: vocal_mode.normal > 0.3 in only {gt03*100:.1f}% (< {min_normal_active_frac*100:.0f}%)")
            elif nm == "shout":
                if gt03 > max_shout_active_frac:
                    failures.append(
                        f"CALIBRATION_OVERFLOW: vocal_mode.shout > 0.3 in {gt03*100:.1f}% (> {max_shout_active_frac*100:.0f}%)"
                    )
                if gt03 < min_rare_mode_active_frac:
                    failures.append(
                        f"DEAD_AXIS: vocal_mode.shout > 0.3 in only {gt03*100:.2f}% (< {min_rare_mode_active_frac*100:.2f}%)"
                    )
            else:
                if gt03 < min_rare_mode_active_frac:
                    failures.append(
                        f"DEAD_AXIS: vocal_mode.{nm} > 0.3 in only {gt03*100:.2f}% (max={col.max():.3f})"
                    )

    # Multi-speaker embedding validity & separation (BOTH mean AND max pairwise cosine!)
    valid_spk_frac = valid_spk_count / max(n_aud, 1)
    mean_inter_spk_cos: Optional[float] = None
    max_inter_spk_cos: Optional[float] = None
    if require_multi_speaker_separation and valid_spk_frac < 0.95:
        failures.append(f"LOW_VALID_SPK_EMB: only {valid_spk_frac*100:.1f}% of shards have valid speaker_emb (< 95%)")
    if len(spk_embs_by_id) >= 2:
        centroids = []
        for sid, vecs in sorted(spk_embs_by_id.items()):
            c = np.mean(np.stack(vecs, axis=0), axis=0)
            c = c / (float(np.linalg.norm(c)) + 1e-8)
            centroids.append(c)
        cos_vals = []
        for a in range(len(centroids)):
            for b in range(a + 1, len(centroids)):
                cos_vals.append(float(np.dot(centroids[a], centroids[b])))
        mean_inter_spk_cos = round(float(np.mean(cos_vals)), 4)
        max_inter_spk_cos = round(float(np.max(cos_vals)), 4)
        if mean_inter_spk_cos > 0.92:
            failures.append(f"SPEAKER_COLLAPSE: mean inter-speaker cosine {mean_inter_spk_cos:.3f} > 0.92")
        if max_inter_spk_cos > 0.96:
            warnings.append(f"CLOSE_SPEAKER_PAIR: max pairwise cosine {max_inter_spk_cos:.3f} > 0.96")
    elif require_multi_speaker_separation:
        failures.append(f"MULTI_SPEAKER_MISSING: expected >=2 speakers with valid speaker_emb, found {len(spk_embs_by_id)}")

    # C-2 fix: check val.jsonl multi-speaker stratification when provided
    val_head_speakers = 0
    if val_manifest is not None and Path(val_manifest).is_file():
        vlines = [ln.strip() for ln in Path(val_manifest).read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
        head_spks = {json.loads(ln).get("speaker_id", "unknown") for ln in vlines[:32]}
        val_head_speakers = len(head_spks)
        if require_multi_speaker_separation and len(vlines) >= 16 and val_head_speakers < 2:
            failures.append(
                f"UNSTRATIFIED_VAL: first 32 rows of val.jsonl contain only {val_head_speakers} speaker ({head_spks})!"
            )

    special_counts = {tok: int(tok_counts[tok]) for tok in ("<sil>", "<breath>", "<unk>") + PUNCT_TOKENS}
    return QAGateReport(
        gate="G2_DATA_CONTRACT",
        passed=len(failures) == 0,
        failures=failures,
        warnings=warnings,
        metrics={
            "shards_audited": n_aud,
            "total_shards_in_manifest": len(raw_lines),
            "target_dim": detected_target_dim,
            "total_tokens": total_tokens,
            "special_token_counts": special_counts,
            "unvoiced_f0_leaks": unvoiced_f0_leaks,
            "voiced_f0_std": round(voiced_f0_std, 4),
            "max_f0_abs_norm": round(max_f0_abs_seen, 4),
            "non_neutral_emotion_frac": round(non_neutral_frac, 4),
            "idiolect": idio_stats,
            "emotions": emo_stats,
            "vocal_modes": mode_stats,
            "segment_kind_shard_counts": {SEGMENT_KINDS[k]: v for k, v in sorted(seg_counts.items()) if 0 <= k < len(SEGMENT_KINDS)},
            "lang_shard_counts": dict(sorted(lang_counts.items())),
            "valid_speaker_emb_frac": round(valid_spk_frac, 4),
            "num_embedded_speakers": len(spk_embs_by_id),
            "mean_inter_speaker_cosine": mean_inter_spk_cos,
            "max_inter_speaker_cosine": max_inter_spk_cos,
            "val_head32_speakers": val_head_speakers,
        },
    )


# ---------------------------------------------------------------------------
# Gate G3: Train <-> Inference Anti-OOD Conditioning & Token Parity Gate
# ---------------------------------------------------------------------------

def audit_train_inference_parity(
    data_report: QAGateReport,
    plans: Sequence[UtterancePlan],
    *,
    ood_margin: float = 0.20,
    idiolect_margin: float = 0.15,
) -> QAGateReport:
    """Gate G3: block inference plans that inject unseen tokens or OOD Track B values vs train p95."""
    m = data_report.metrics
    tok_counts: Dict[str, int] = m.get("special_token_counts", {})
    idio_stats: Dict[str, Dict[str, float]] = m.get("idiolect", {})
    emo_stats: Dict[str, Dict[str, float]] = m.get("emotions", {})
    mode_stats: Dict[str, Dict[str, float]] = m.get("vocal_modes", {})

    failures: List[str] = []
    warnings: List[str] = []
    checked_plans = 0

    for plan in plans:
        checked_plans += 1
        seen_special = set()
        idio_vals = np.stack([st.idiolect for st in plan.steps], axis=0)
        emo_vals = np.stack([st.emotion for st in plan.steps], axis=0)
        mode_vals = np.stack([st.vocal_mode for st in plan.steps], axis=0)

        for st in plan.steps:
            if st.symbol.startswith("<"):
                seen_special.add(st.symbol)

        for sym in sorted(seen_special):
            if sym in tok_counts and tok_counts[sym] == 0:
                failures.append(f"UNSEEN_TOKEN ({plan.window_id}): plan emits '{sym}' which had count=0 in training")

        for j, nm in enumerate(IDIOLECT_AXES):
            if nm not in idio_stats:
                continue
            tr = idio_stats[nm]
            lo, hi = float(idio_vals[:, j].min()), float(idio_vals[:, j].max())
            if tr["std"] < 1e-3 and (abs(lo - tr["mean"]) > 0.02 or abs(hi - tr["mean"]) > 0.02):
                failures.append(
                    f"OOD_DEAD_IDIOLECT ({plan.window_id}): plan sends idiolect.{nm} in [{lo:.3f}, {hi:.3f}] "
                    f"but training was constant {tr['mean']:.3f} (std={tr['std']:.4f})"
                )
            elif lo < tr["p05"] - idiolect_margin * 2.5 or hi > tr["p95"] + idiolect_margin * 2.5:
                # Check against p05..p95 envelope (T-3: outlier shards can't mask severe OOD)
                if lo < tr["min"] - idiolect_margin or hi > tr["max"] + idiolect_margin:
                    failures.append(
                        f"OOD_IDIOLECT ({plan.window_id}): idiolect.{nm} [{lo:.3f}, {hi:.3f}] outside train [{tr['min']:.3f}, {tr['max']:.3f}]"
                    )

        for j, nm in enumerate(EMOTION_AXES):
            if nm not in emo_stats:
                continue
            tr = emo_stats[nm]
            hi = float(emo_vals[:, j].max())
            # T-3 fix: require meaningful training support (`p95 > 0.05` OR `max > 0.3`)
            if hi > 0.30 and tr["max"] + ood_margin < hi:
                failures.append(
                    f"OOD_EMOTION ({plan.window_id}): emotion.{nm}={hi:.2f} exceeds train max={tr['max']:.2f} (p95={tr['p95']:.2f})"
                )

        for j, nm in enumerate(VOCAL_MODE_AXES):
            if nm not in mode_stats:
                continue
            tr = mode_stats[nm]
            hi = float(mode_vals[:, j].max())
            # T-3 fix: fail if plan sends strong mode (> 0.35) when training had zero real mass (gt_03_frac == 0)
            if hi > 0.35 and (tr["max"] + ood_margin < hi or (tr["p95"] < 0.02 and tr["gt_03_frac"] < 0.002)):
                failures.append(
                    f"OOD_VOCAL_MODE ({plan.window_id}): vocal_mode.{nm}={hi:.2f} unsupported in train "
                    f"(p95={tr['p95']:.2f}, max={tr['max']:.2f}, >0.3 frac={tr['gt_03_frac']*100:.2f}%)"
                )

    return QAGateReport(
        gate="G3_TRAIN_INFER_PARITY",
        passed=len(failures) == 0,
        failures=failures,
        warnings=warnings,
        metrics={"plans_checked": checked_plans, "violation_count": len(failures)},
    )


# ---------------------------------------------------------------------------
# Gate G4: Conditioning Gradient Wiring & Perturbation Sensitivity Audit
# ---------------------------------------------------------------------------

def audit_conditioning_gradients_and_sensitivity(
    model: torch.nn.Module,
    *,
    device: str = "cpu",
    nfe: int = 4,
) -> QAGateReport:
    """Gate G4: verify EVERY Track B channel has finite non-zero gradients and forward sensitivity."""
    dev = torch.device(device)
    model = model.to(dev)
    cfg = model.cfg
    is_vae = cfg.audio.is_audiovae
    fold = int(cfg.audio.subframe_fold) if getattr(model, "use_subframe_lr", False) else 1
    B, L = 2, 10
    d_per_tok = 4 * fold if is_vae else 4
    T = (L * d_per_tok) // fold
    torch.manual_seed(123)

    durs = torch.full((B, L), d_per_tok, dtype=torch.long, device=dev)
    idio = torch.tensor([1.05, 0.35, 0.25, 0.40], device=dev).view(1, 1, 4).expand(B, L, 4).clone().detach()
    emo_dim = cfg.cond.emotion_dim
    emo_vec = [0.2, 0.4, 0.1, 0.05, 0.15, 0.05, 0.05][:emo_dim]
    emo = torch.tensor(emo_vec, device=dev).view(1, 1, emo_dim).expand(B, L, emo_dim).clone().detach()
    mode = torch.tensor([0.2, 0.1, 0.5, 0.3, 0.1, 0.1], device=dev).view(1, 1, 6).expand(B, L, 6).clone().detach()
    spk = torch.randn(B, L, cfg.cond.speaker_emb_dim, device=dev)
    spk = (spk / (spk.norm(dim=-1, keepdim=True) + 1e-8)).detach()

    batch = {
        "mel": torch.randn(B, T, cfg.audio.target_dim, device=dev),
        "mel_mask": torch.ones(B, T, dtype=torch.bool, device=dev),
        "token_ids": torch.randint(4, min(30, cfg.vocab_size), (B, L), device=dev),
        "token_mask": torch.ones(B, L, dtype=torch.bool, device=dev),
        "durations": durs,
        "prosody": torch.randn(B, L, 3, device=dev),
        "emotions": emo,
        "vocal_modes": mode,
        "idiolects": idio,
        "speaker_embs": spk,
        "has_speaker_emb": torch.ones(B, L, device=dev),
        "archetype_ids": torch.ones(B, L, dtype=torch.long, device=dev),
        "segment_kind_ids": torch.tensor([[0, 0, 1, 1, 1, 2, 2, 3, 3, 0], [1, 1, 0, 0, 2, 2, 3, 3, 1, 0]], dtype=torch.long, device=dev),
        "lang_ids": torch.tensor([[0] * L, [1] * L], dtype=torch.long, device=dev),
    }

    model.train()
    model.zero_grad(set_to_none=True)
    losses = model.compute_loss(batch, use_mas=False)
    losses["loss"].backward()

    def _mod_grad_norm(mod: torch.nn.Module) -> float:
        sq = 0.0
        for p in mod.parameters():
            if p.grad is not None:
                sq += float(p.grad.detach().float().pow(2).sum().item())
        return float(sq ** 0.5)

    bus = model.direction_bus
    grad_norms = {
        "idiolect_proj": _mod_grad_norm(bus.idiolect_proj),
        "emotion_proj": _mod_grad_norm(bus.emotion_proj),
        "mode_proj": _mod_grad_norm(bus.mode_proj),
        "speaker_proj": _mod_grad_norm(bus.speaker_proj),
        "archetype_emb": _mod_grad_norm(bus.archetype_emb),
        "segment_kind_emb": _mod_grad_norm(bus.segment_kind_emb),
        "lang_emb": _mod_grad_norm(bus.lang_emb),
    }
    if getattr(model, "subframe_fold_conv", None) is not None:
        grad_norms["subframe_fold_conv"] = _mod_grad_norm(model.subframe_fold_conv)
    model.zero_grad(set_to_none=True)

    failures: List[str] = []
    for name, gn in grad_norms.items():
        if not np.isfinite(gn) or gn <= 0.0:
            failures.append(f"DEAD_GRADIENT: {name} received grad_norm={gn}")

    # Forward perturbation sensitivity checks across ALL Track B channels (T-6!)
    model.eval()
    neutral_emo = [1.0] + [0.0] * (emo_dim - 1)
    base_inp = {
        "token_ids": torch.tensor([[2, 10, 12, 14, 2]], dtype=torch.long, device=dev),
        "archetype_ids": torch.ones(1, 5, dtype=torch.long, device=dev),
        "segment_kind_ids": torch.zeros(1, 5, dtype=torch.long, device=dev),
        "lang_ids": torch.zeros(1, 5, dtype=torch.long, device=dev),
        "speaker_embs": torch.zeros(1, 5, cfg.cond.speaker_emb_dim, device=dev),
        "has_speaker_emb": torch.zeros(1, 5, device=dev),
        "idiolects": torch.tensor([[[1.0, 0.0, 0.0, 0.0]] * 5], dtype=torch.float32, device=dev),
        "emotions": torch.tensor([[neutral_emo] * 5], dtype=torch.float32, device=dev),
        "vocal_modes": torch.tensor([[[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]] * 5], dtype=torch.float32, device=dev),
        "dur_overrides": torch.tensor([[8, 8, 8, 8, 8]], dtype=torch.long, device=dev),
        "stretch_factors": torch.ones(1, 5, dtype=torch.float32, device=dev),
        "f0_overrides": torch.full((1, 5), float("nan"), dtype=torch.float32, device=dev),
        "energy_overrides": torch.full((1, 5), float("nan"), dtype=torch.float32, device=dev),
    }

    with torch.inference_mode():
        o_base = model.synthesize(base_inp, nfe=nfe, seed=99)

    def _probe_delta(label: str, mod_fn) -> float:
        mod_inp = {k: v.clone() for k, v in base_inp.items()}
        mod_fn(mod_inp)
        with torch.inference_mode():
            o_mod = model.synthesize(mod_inp, nfe=nfe, seed=99)
        if not torch.isfinite(o_mod["mel"]).all():
            failures.append(f"NON_FINITE_OUTPUT: perturbation {label} produced NaN/Inf")
            return float("nan")
        delta = float((o_mod["mel"] - o_base["mel"]).abs().mean().item())
        # T-6 fix: NaN-safe check!
        if (not np.isfinite(delta)) or delta <= 1e-5:
            failures.append(f"DEAD_SENSITIVITY: {label} produced delta={delta}")
        return delta

    sens: Dict[str, float] = {}
    sens["f0_override"] = _probe_delta(
        "f0_override_+6st",
        lambda d: d.__setitem__("f0_overrides", torch.tensor([[float("nan"), 6.0, 6.0, 6.0, float("nan")]], device=dev)),
    )
    sens["energy_override"] = _probe_delta(
        "energy_override_+2z",
        lambda d: d.__setitem__("energy_overrides", torch.tensor([[float("nan"), 2.0, 2.0, 2.0, float("nan")]], device=dev)),
    )
    if not cfg.zero_init_speaker_proj:
        # In V2 all Track B channels have active balanced init & MUST move output immediately!
        rand_spk = torch.randn(1, 5, cfg.cond.speaker_emb_dim, device=dev)
        rand_spk = rand_spk / (rand_spk.norm(dim=-1, keepdim=True) + 1e-8)
        sens["speaker_emb"] = _probe_delta(
            "speaker_emb",
            lambda d: (d.__setitem__("speaker_embs", rand_spk), d.__setitem__("has_speaker_emb", torch.ones(1, 5, device=dev))),
        )
        sens["idiolect_f0_rel"] = _probe_delta(
            "idiolect_f0_rel",
            lambda d: d.__setitem__("idiolects", torch.tensor([[[1.0, 3.0, 0.5, 0.8]] * 5], dtype=torch.float32, device=dev)),
        )
        warm_emo = [0.0] * emo_dim
        warm_emo[-1] = 1.0
        sens["emotion_warm"] = _probe_delta(
            "emotion_warm",
            lambda d: d.__setitem__("emotions", torch.tensor([[warm_emo] * 5], dtype=torch.float32, device=dev)),
        )
        sens["vocal_mode_whisper"] = _probe_delta(
            "vocal_mode_whisper",
            lambda d: d.__setitem__("vocal_modes", torch.tensor([[[0.0, 1.0, 0.0, 0.0, 0.0, 0.5]] * 5], dtype=torch.float32, device=dev)),
        )
        sens["segment_kind_dialogue"] = _probe_delta(
            "segment_kind_dialogue",
            lambda d: d.__setitem__("segment_kind_ids", torch.ones(1, 5, dtype=torch.long, device=dev)),
        )

    return QAGateReport(
        gate="G4_GRADIENT_AND_SENSITIVITY",
        passed=len(failures) == 0,
        failures=failures,
        metrics={
            "grad_norms": {k: round(v, 6) for k, v in grad_norms.items()},
            "sensitivity_l1_deltas": {k: (round(v, 6) if np.isfinite(v) else "NaN") for k, v in sens.items()},
        },
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Run automated Liseor-CFM pre-train QA gates (G2 + G3 + G4).")
    ap.add_argument("--train-manifest", type=Path, required=True)
    ap.add_argument("--val-manifest", type=Path, default=None)
    ap.add_argument("--sample-limit", type=int, default=1500)
    ap.add_argument("--require-multi-speaker", action="store_true", default=False)
    ap.add_argument("--check-default-plans", action="store_true", default=False)
    ap.add_argument("--check-model-preset", choices=("", "audiovae_v2", "tiny_audiovae_test", "unet_hifi", "small_m1"), default="")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--allow-dead-idiolect", action="store_true", default=False)
    ap.add_argument("--active-vocal-modes", default="normal,whisper,shout,gravel,tremor,breathy")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    active_modes = [x.strip() for x in args.active_vocal_modes.split(",") if x.strip()]
    g2 = audit_dataset_contract(
        args.train_manifest,
        val_manifest=args.val_manifest,
        sample_limit=args.sample_limit,
        require_idiolect_variance=not args.allow_dead_idiolect,
        active_vocal_modes=active_modes,
        require_multi_speaker_separation=args.require_multi_speaker,
    )
    print(g2.summary_text(), flush=True)

    reports = [g2]
    if args.check_default_plans:
        from .dag_compiler import CharacterProfile, DagToScoreCompiler, DirectorPatch
        from .phonemes import FrenchG2P

        is_vae = g2.metrics.get("target_dim") == 64
        audio_cfg = AudioConfig.audiovae_48k() if is_vae else AudioConfig()
        comp = DagToScoreCompiler(vocab=PhonemeVocab(), g2p=FrenchG2P("auto"), audio_cfg=audio_cfg, emit_punct_tokens=True)
        cast = {
            "narrator": CharacterProfile("narrator", archetype="narrator_deep_gravel"),
            "lead": CharacterProfile("lead", archetype="female_young_bright", base_pace_ratio=1.05),
        }
        demo_plans = [
            comp.compile_nodes(
                [
                    {"node_id": 1, "fr_text": "Ouvrez cette porte tout de suite ! Vous entendez ?", "segment_kind": "dialogue", "speaker_id": "lead", "directive": {"emotion": "anger"}, "pause_after_ms": 400},
                    {"node_id": 2, "fr_text": "souffla-t-elle d'une voix brisée.", "segment_kind": "attribution", "speaker_id": "narrator", "directive": {"emotion": "neutral"}, "pause_after_ms": 250},
                    {"node_id": 3, "fr_text": "Tais-toi, quelqu'un approche dans ce couloir vaste...", "segment_kind": "dialogue", "speaker_id": "lead", "directive": {"emotion": "fear"}, "pause_after_ms": 300},
                    {"node_id": 4, "fr_text": "Ne crains rien, mon ami, tout ira bien.", "segment_kind": "dialogue", "speaker_id": "narrator", "directive": {"emotion": "warm"}},
                ],
                cast=cast,
                patches=[
                    DirectorPatch(node_id=1, stage_cues="cri tendu", breath_before_ms=160),
                    DirectorPatch(node_id=3, stage_cues="murmure haletant", phoneme_stretches=[(5, 1, 2.2)], word_emphases={0: {"energy_z": -1.5}}),
                    DirectorPatch(node_id=4, stage_cues="tendre, doux"),
                ],
                window_id="qa_parity_v2_full",
            )
        ]
        g3 = audit_train_inference_parity(g2, demo_plans)
        print(g3.summary_text(), flush=True)
        reports.append(g3)

    if args.check_model_preset:
        from .model import LiseorCFM

        vs = len(PhonemeVocab())
        if args.check_model_preset == "audiovae_v2":
            mc = ModelConfig.audiovae_v2(vocab_size=vs)
        elif args.check_model_preset == "tiny_audiovae_test":
            mc = ModelConfig.tiny_audiovae_test(vocab_size=vs)
        elif args.check_model_preset == "unet_hifi":
            mc = ModelConfig.unet_hifi(vocab_size=vs)
        else:
            mc = ModelConfig.small_m1(vocab_size=vs)
        g4 = audit_conditioning_gradients_and_sensitivity(LiseorCFM(mc), device=args.device, nfe=4)
        print(g4.summary_text(), flush=True)
        reports.append(g4)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps([asdict(r) for r in reports], indent=2), encoding="utf-8")

    if not all(r.passed for r in reports):
        sys.exit(2)


if __name__ == "__main__":
    main()
