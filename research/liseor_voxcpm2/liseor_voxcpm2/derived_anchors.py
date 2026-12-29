"""Phase-pure same-mic derived character anchor generator for Liseor (ZERO phase vocoder).

Derives studio-consistent character coloration anchors strictly from ONE base narrator
studio recording (`base_ref.wav`) using **pure bandlimited tape varispeed**
(`scipy.signal.resample_poly`) + optional gentle zero-phase biquad EQ — NEVER STFT
phase vocoders (`librosa.effects.pitch_shift` / `time_stretch`) and NEVER clipping
saturation, which introduce metallic robotic artifacts that zero-shot neural codecs
(`AudioVAE v2`) faithfully clone onto every dialogue line.

Key design invariants (empirically validated via human listening):
- `narr`, `shout`, and `whisper` preserve the **unmodified** studio base recording
  (`0.0 st`, zero pitch/formant shift) so screams never flip a male narrator into a
  higher/female vocal tract and retain 100% native 48 kHz studio purity; vocal effort
  is driven by pure-French vivid acting prompts at `lora_scale=0.0`.
- Character differentiation (`char_low` `-1.7 st`, `char_high` `+1.6 st`, `char_raspy`
  `-0.9 st`) uses subtle pure varispeed (`±5–10%`), naturally coupling deeper pitch
  with slightly heavier cadence and lighter pitch with brisker cadence, with ZERO
  STFT phase smearing.

Zero GPU required; pure NumPy / SciPy DSP.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from scipy import signal
import soundfile as sf


@dataclass(frozen=True)
class DerivedAnchorPreset:
    """Phase-pure varispeed + gentle zero-phase EQ parameters for one derived anchor."""

    key: str
    description: str
    varispeed_st: float = 0.0  # pure bandlimited tape varispeed in semitones (0.0 = untouched)
    low_shelf_db: float = 0.0
    low_shelf_hz: float = 200.0
    presence_db: float = 0.0
    presence_hz: float = 2600.0
    presence_q: float = 1.2
    high_shelf_db: float = 0.0
    high_shelf_hz: float = 5500.0
    rms_offset_db: float = 0.0  # gentle relative level trim (0.0 = keep exact base RMS)


# Phase-pure mono-reader theatrical anchor presets (ZERO phase vocoder, ZERO saturation!)
DEFAULT_ANCHOR_PRESETS: Dict[str, DerivedAnchorPreset] = {
    "narr": DerivedAnchorPreset(
        key="narr",
        description="Base narrator studio reference (100% unmodified)",
        varispeed_st=0.0,
    ),
    "char_low": DerivedAnchorPreset(
        key="char_low",
        description="Deeper heavy baritone character via pure -1.7 st varispeed (zero vocoder)",
        varispeed_st=-1.7,
        low_shelf_db=1.5,
        low_shelf_hz=190.0,
        high_shelf_db=-0.6,
        high_shelf_hz=5200.0,
    ),
    "char_high": DerivedAnchorPreset(
        key="char_high",
        description="Lighter brisker young/aristocratic male character via pure +1.6 st varispeed (zero vocoder)",
        varispeed_st=1.6,
        low_shelf_db=-1.0,
        low_shelf_hz=200.0,
        presence_db=1.2,
        presence_hz=2600.0,
        presence_q=1.2,
    ),
    "char_raspy": DerivedAnchorPreset(
        key="char_raspy",
        description="Slightly lower unhurried dry-edged character via pure -0.9 st varispeed (zero vocoder)",
        varispeed_st=-0.9,
        low_shelf_db=-0.8,
        low_shelf_hz=250.0,
        presence_db=1.6,
        presence_hz=1600.0,
        presence_q=1.6,
    ),
    "shout": DerivedAnchorPreset(
        key="shout",
        description="Unmodified studio base (0 st, zero vocoder — preserves male vocal tract during screams)",
        varispeed_st=0.0,
    ),
    "whisper": DerivedAnchorPreset(
        key="whisper",
        description="Unmodified studio base with gentle -3 dB level trim (zero vocoder)",
        varispeed_st=0.0,
        rms_offset_db=-3.0,
    ),
}


def _active_rms_dbfs(wav: np.ndarray, sr: int) -> float:
    y = np.asarray(wav, dtype=np.float64).reshape(-1)
    if y.size == 0 or sr <= 0:
        return -80.0
    hop = max(1, int(round(0.020 * sr)))
    vals: List[float] = []
    for i in range(0, max(1, y.size - hop + 1), hop):
        seg = y[i : i + hop]
        r = float(np.sqrt(np.mean(seg * seg) + 1e-12))
        if r > 1e-3:
            vals.append(r)
    if not vals:
        r_all = float(np.sqrt(np.mean(y * y) + 1e-12))
        return 20.0 * math.log10(max(r_all, 1e-7))
    return 20.0 * math.log10(max(float(np.percentile(vals, 75)), 1e-7))


def _biquad_low_shelf_sos(sr: int, freq_hz: float, gain_db: float, slope: float = 0.9) -> np.ndarray:
    a_lin = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * min(freq_hz, 0.45 * sr) / float(sr)
    cos_w = math.cos(w0)
    sin_w = math.sin(w0)
    alpha = sin_w / 2.0 * math.sqrt((a_lin + 1.0 / a_lin) * (1.0 / max(slope, 0.1) - 1.0) + 2.0)
    two_sqrt_a_alpha = 2.0 * math.sqrt(a_lin) * alpha
    b0 = a_lin * ((a_lin + 1.0) - (a_lin - 1.0) * cos_w + two_sqrt_a_alpha)
    b1 = 2.0 * a_lin * ((a_lin - 1.0) - (a_lin + 1.0) * cos_w)
    b2 = a_lin * ((a_lin + 1.0) - (a_lin - 1.0) * cos_w - two_sqrt_a_alpha)
    a0 = (a_lin + 1.0) + (a_lin - 1.0) * cos_w + two_sqrt_a_alpha
    a1 = -2.0 * ((a_lin - 1.0) + (a_lin + 1.0) * cos_w)
    a2 = (a_lin + 1.0) + (a_lin - 1.0) * cos_w - two_sqrt_a_alpha
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _biquad_high_shelf_sos(sr: int, freq_hz: float, gain_db: float, slope: float = 0.9) -> np.ndarray:
    a_lin = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * min(freq_hz, 0.45 * sr) / float(sr)
    cos_w = math.cos(w0)
    sin_w = math.sin(w0)
    alpha = sin_w / 2.0 * math.sqrt((a_lin + 1.0 / a_lin) * (1.0 / max(slope, 0.1) - 1.0) + 2.0)
    two_sqrt_a_alpha = 2.0 * math.sqrt(a_lin) * alpha
    b0 = a_lin * ((a_lin + 1.0) + (a_lin - 1.0) * cos_w + two_sqrt_a_alpha)
    b1 = -2.0 * a_lin * ((a_lin - 1.0) + (a_lin + 1.0) * cos_w)
    b2 = a_lin * ((a_lin + 1.0) + (a_lin - 1.0) * cos_w - two_sqrt_a_alpha)
    a0 = (a_lin + 1.0) - (a_lin - 1.0) * cos_w + two_sqrt_a_alpha
    a1 = 2.0 * ((a_lin - 1.0) - (a_lin + 1.0) * cos_w)
    a2 = (a_lin + 1.0) - (a_lin - 1.0) * cos_w - two_sqrt_a_alpha
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _biquad_peaking_sos(sr: int, freq_hz: float, gain_db: float, q: float = 1.0) -> np.ndarray:
    a_lin = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * min(freq_hz, 0.45 * sr) / float(sr)
    cos_w = math.cos(w0)
    sin_w = math.sin(w0)
    alpha = sin_w / (2.0 * max(q, 0.1))
    b0 = 1.0 + alpha * a_lin
    b1 = -2.0 * cos_w
    b2 = 1.0 - alpha * a_lin
    a0 = 1.0 + alpha / a_lin
    a1 = -2.0 * cos_w
    a2 = 1.0 - alpha / a_lin
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _soft_limit(wav: np.ndarray, ceiling: float = 0.92) -> np.ndarray:
    x = np.asarray(wav, dtype=np.float64)
    knee = 0.78
    headroom = max(1e-4, ceiling - knee)
    ax = np.abs(x)
    over = ax > knee
    if np.any(over):
        out = x.copy()
        out[over] = np.sign(x[over]) * (knee + headroom * np.tanh((ax[over] - knee) / headroom))
        x = out
    return np.clip(x, -ceiling, ceiling).astype(np.float32)


def _pure_varispeed_resample(y64: np.ndarray, semitones: float) -> np.ndarray:
    """Apply pure bandlimited tape varispeed (ZERO STFT, ZERO phase vocoder!).

    `semitones < 0` plays slower and deeper (`up > down`, longer waveform);
    `semitones > 0` plays faster and brighter (`up < down`, shorter waveform).
    """
    if abs(semitones) < 1e-4 or y64.size == 0:
        return y64.copy()
    # Pitch factor `p = 2^(st/12)`; playback length scales by `1 / p`
    p = 2.0 ** (float(semitones) / 12.0)
    # Quantize ratio `1 / p = up / down` with denominator 1000 (< 0.08% pitch error, fast polyphase FIR)
    down = 1000
    up = max(250, min(4000, int(round(down / p))))
    g = math.gcd(up, down)
    return signal.resample_poly(y64, up // g, down // g)


def transform_anchor_waveform(
    wav: np.ndarray,
    sr: int,
    preset: DerivedAnchorPreset,
) -> np.ndarray:
    """Apply a phase-pure `DerivedAnchorPreset` (zero phase vocoder, zero saturation)."""
    y = np.asarray(wav, dtype=np.float32).reshape(-1)
    if y.size == 0:
        return y.copy()

    is_identity = (
        abs(preset.varispeed_st) < 1e-4
        and abs(preset.low_shelf_db) < 1e-4
        and abs(preset.presence_db) < 1e-4
        and abs(preset.high_shelf_db) < 1e-4
        and abs(preset.rms_offset_db) < 1e-4
    )
    if is_identity:
        return y.astype(np.float32, copy=True)

    base_db = _active_rms_dbfs(y, sr)
    y64 = y.astype(np.float64)

    # 1. Pure bandlimited tape varispeed (ZERO STFT, ZERO metallic vocoder phasiness!)
    if abs(preset.varispeed_st) >= 0.05:
        y64 = _pure_varispeed_resample(y64, preset.varispeed_st)

    # 2. Gentle zero-phase studio EQ (preserves phase alignment across all harmonics)
    if abs(preset.low_shelf_db) >= 0.05:
        y64 = signal.sosfiltfilt(_biquad_low_shelf_sos(sr, preset.low_shelf_hz, preset.low_shelf_db), y64)
    if abs(preset.presence_db) >= 0.05:
        y64 = signal.sosfiltfilt(
            _biquad_peaking_sos(sr, preset.presence_hz, preset.presence_db, preset.presence_q), y64
        )
    if abs(preset.high_shelf_db) >= 0.05:
        y64 = signal.sosfiltfilt(_biquad_high_shelf_sos(sr, preset.high_shelf_hz, preset.high_shelf_db), y64)

    # 3. Preserve base studio RMS + optional gentle relative offset
    cur_db = _active_rms_dbfs(y64, sr)
    target_db = base_db + float(preset.rms_offset_db)
    gain_db = float(np.clip(target_db - cur_db, -9.0, 6.0))
    y64 = y64 * (10.0 ** (gain_db / 20.0))
    return _soft_limit(y64, ceiling=0.92)


def select_anchor_key_for_turn(
    *,
    segment_kind: str,
    dynamic_level: str,
    f0_shift_st: float = 0.0,
    gravel: float = 0.0,
    apply_physical_on_monologue: bool = False,
) -> str:
    """Map a compiled turn's physical traits + dynamic level to a derived anchor key.

    Strictly enforces the **Glokta Rule**: `internal_monologue` always returns `"narr"`
    unless `apply_physical_on_monologue` is explicitly `True`.
    """
    sk = segment_kind.strip().lower()
    dyn = dynamic_level.strip().lower()

    if sk == "internal_monologue" and not apply_physical_on_monologue:
        return "narr"
    if sk in ("narration", "attribution"):
        if dyn == "whisper":
            return "whisper"
        return "narr"

    # Spoken dialogue (or explicitly opted-in monologue)
    if dyn == "shout":
        return "shout"
    if dyn == "whisper":
        return "whisper"
    if f0_shift_st <= -1.5:
        return "char_low"
    if f0_shift_st >= 1.3:
        return "char_high"
    if gravel >= 0.55 or f0_shift_st <= -0.8:
        return "char_raspy"
    return "narr"


def _estimate_median_f0_hz(wav: np.ndarray, sr: int) -> float:
    y = np.asarray(wav, dtype=np.float32).reshape(-1)
    if y.size < max(512, int(0.1 * sr)):
        return 0.0
    if sr != 16000:
        g = math.gcd(sr, 16000)
        y16 = signal.resample_poly(y, 16000 // g, sr // g).astype(np.float64)
        sr_eff = 16000
    else:
        y16 = y.astype(np.float64)
        sr_eff = sr
    win = int(0.040 * sr_eff)
    hop = int(0.020 * sr_eff)
    lag_min = int(sr_eff / 340.0)
    lag_max = int(sr_eff / 55.0)
    rms_all = float(np.sqrt(np.mean(y16 * y16) + 1e-12))
    floor = rms_all * 0.25
    n_fft = 1 << int(math.ceil(math.log2(win * 2)))
    f0s: List[float] = []
    for i in range(0, max(0, y16.size - win + 1), hop):
        seg = y16[i : i + win]
        if float(np.sqrt(np.mean(seg * seg) + 1e-12)) < floor:
            continue
        seg0 = seg - np.mean(seg)
        en = float(np.sum(seg0 * seg0) + 1e-12)
        spec = np.fft.rfft(seg0, n=n_fft)
        ac = np.fft.irfft(spec.real * spec.real + spec.imag * spec.imag, n=n_fft)[:win]
        sl = ac[lag_min : lag_max + 1] / en
        pk_i = int(np.argmax(sl))
        if float(sl[pk_i]) >= 0.45:
            f0s.append(float(sr_eff) / float(lag_min + pk_i))
    return round(float(np.median(f0s)), 1) if f0s else 0.0


def build_derived_anchor_bank(
    base_wav_path: Path,
    out_dir: Path,
    *,
    prefix: str = "reader",
    presets: Optional[Dict[str, DerivedAnchorPreset]] = None,
    also_export_16k: bool = True,
) -> Dict[str, Any]:
    """Generate a phase-pure same-mic derived anchor bank (`48 kHz` + optional `16 kHz`) + manifest JSON."""
    base_wav_path = Path(base_wav_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if also_export_16k:
        (out_dir / "16k").mkdir(parents=True, exist_ok=True)

    wav, sr = sf.read(str(base_wav_path), dtype="float32")
    if wav.ndim > 1:
        wav = np.mean(wav, axis=-1).astype(np.float32)

    use_presets = presets or DEFAULT_ANCHOR_PRESETS
    manifest: Dict[str, Any] = {
        "source_wav": base_wav_path.name,
        "sample_rate": int(sr),
        "prefix": prefix,
        "dsp_mode": "pure_varispeed_zero_phase_vocoder",
        "anchors": {},
    }

    for key, preset in use_presets.items():
        derived = transform_anchor_waveform(wav, int(sr), preset)
        fname = f"{prefix}_{key}.wav"
        p_full = out_dir / fname
        sf.write(str(p_full), derived, int(sr), subtype="PCM_16")

        entry: Dict[str, Any] = {
            "key": key,
            "wav_48k": fname,
            "duration_s": round(float(derived.size) / float(sr), 2),
            "active_rms_dbfs": round(_active_rms_dbfs(derived, int(sr)), 1),
            "median_f0_hz": _estimate_median_f0_hz(derived, int(sr)),
            "preset": asdict(preset),
        }

        if also_export_16k:
            g = math.gcd(int(sr), 16000)
            y16 = signal.resample_poly(derived.astype(np.float64), 16000 // g, int(sr) // g)
            y16_f32 = _soft_limit(y16, ceiling=0.92)
            p16 = out_dir / "16k" / fname
            sf.write(str(p16), y16_f32, 16000, subtype="PCM_16")
            entry["wav_16k"] = f"16k/{fname}"

        manifest["anchors"][key] = entry

    (out_dir / "anchor_bank_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest
