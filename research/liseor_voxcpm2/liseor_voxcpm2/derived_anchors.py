"""Same-mic DSP derived character & dynamic anchor generator for Liseor.

Derives a studio-consistent bank of character and vocal-effort reference anchors
strictly from ONE narrator studio recording (`base_ref.wav`). Because every derived
anchor originates from the exact same microphone, room acoustics, and narrator
identity, engines that accept a per-turn reference prompt (`VoxCPM 2`, `CosyVoice 3`,
`IndexTTS-2`) can differentiate characters (e.g. deep gruff warrior vs bright young
noble vs drawling inquisitor) and extreme vocal effort (full-lungs shout, icy
whisper) WITHOUT multi-actor patchwork or microphone/room discontinuities.

Zero GPU required; pure NumPy / SciPy / Librosa DSP.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import librosa
import numpy as np
from scipy import signal
import soundfile as sf


@dataclass(frozen=True)
class DerivedAnchorPreset:
    """DSP transformation parameters applied to one base narrator reference WAV."""

    key: str
    description: str
    pitch_shift_st: float = 0.0
    tempo_scale: float = 1.0  # >1.0 faster, <1.0 slower
    low_shelf_db: float = 0.0
    low_shelf_hz: float = 200.0
    presence_db: float = 0.0
    presence_hz: float = 2800.0
    presence_q: float = 1.1
    high_shelf_db: float = 0.0
    high_shelf_hz: float = 5500.0
    highpass_hz: float = 0.0
    saturation_drive: float = 0.0  # 0.0 = off; >1.0 adds pressed-glottis harmonic grit
    target_rms_dbfs: float = -18.5


# Standard mono-reader theatrical anchor presets (100% generic, character-agnostic)
DEFAULT_ANCHOR_PRESETS: Dict[str, DerivedAnchorPreset] = {
    "narr": DerivedAnchorPreset(
        key="narr",
        description="Base narrator studio reference (unmodified identity)",
        pitch_shift_st=0.0,
        tempo_scale=1.0,
        target_rms_dbfs=-18.5,
    ),
    "char_low": DerivedAnchorPreset(
        key="char_low",
        description="Deep chest-resonant gruff character coloration (same mic)",
        pitch_shift_st=-2.6,
        tempo_scale=0.95,
        low_shelf_db=2.5,
        low_shelf_hz=210.0,
        presence_db=0.8,
        presence_hz=1200.0,
        presence_q=1.2,
        high_shelf_db=-1.0,
        high_shelf_hz=5000.0,
        saturation_drive=1.15,
        target_rms_dbfs=-18.0,
    ),
    "char_high": DerivedAnchorPreset(
        key="char_high",
        description="Lighter, brighter, brisker young/haughty character coloration (same mic)",
        pitch_shift_st=2.6,
        tempo_scale=1.05,
        low_shelf_db=-1.8,
        low_shelf_hz=220.0,
        presence_db=2.5,
        presence_hz=2900.0,
        presence_q=1.1,
        high_shelf_db=1.0,
        high_shelf_hz=6000.0,
        target_rms_dbfs=-18.5,
    ),
    "char_raspy": DerivedAnchorPreset(
        key="char_raspy",
        description="Dry, slightly lower, nasal-edged drawling/sardonic character (same mic)",
        pitch_shift_st=-1.4,
        tempo_scale=0.93,
        low_shelf_db=-1.2,
        low_shelf_hz=260.0,
        presence_db=2.8,
        presence_hz=1650.0,
        presence_q=1.7,
        saturation_drive=1.22,
        target_rms_dbfs=-19.0,
    ),
    "shout": DerivedAnchorPreset(
        key="shout",
        description="High-projection strained full-lungs shout coloration (same mic)",
        pitch_shift_st=2.8,
        tempo_scale=1.07,
        low_shelf_db=-1.5,
        low_shelf_hz=180.0,
        presence_db=4.8,
        presence_hz=2800.0,
        presence_q=0.9,
        high_shelf_db=1.5,
        high_shelf_hz=5500.0,
        highpass_hz=95.0,
        saturation_drive=1.40,
        target_rms_dbfs=-14.0,
    ),
    "whisper": DerivedAnchorPreset(
        key="whisper",
        description="Close-mic airy quiet whisper coloration (same mic)",
        pitch_shift_st=-0.5,
        tempo_scale=0.94,
        low_shelf_db=-3.0,
        low_shelf_hz=240.0,
        high_shelf_db=1.8,
        high_shelf_hz=5500.0,
        highpass_hz=130.0,
        target_rms_dbfs=-26.0,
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
    knee = 0.72
    headroom = max(1e-4, ceiling - knee)
    ax = np.abs(x)
    over = ax > knee
    if np.any(over):
        out = x.copy()
        out[over] = np.sign(x[over]) * (knee + headroom * np.tanh((ax[over] - knee) / headroom))
        x = out
    return np.clip(x, -ceiling, ceiling).astype(np.float32)


def transform_anchor_waveform(
    wav: np.ndarray,
    sr: int,
    preset: DerivedAnchorPreset,
) -> np.ndarray:
    """Apply a single `DerivedAnchorPreset` cleanly to a mono float32 waveform."""
    y = np.asarray(wav, dtype=np.float32).reshape(-1)
    if y.size == 0:
        return y.copy()

    # Exact identity preset: return unmodified base recording (preserves byte-exact studio floor)
    if (
        abs(preset.pitch_shift_st) < 1e-4
        and abs(preset.tempo_scale - 1.0) < 1e-4
        and abs(preset.low_shelf_db) < 1e-4
        and abs(preset.presence_db) < 1e-4
        and abs(preset.high_shelf_db) < 1e-4
        and preset.highpass_hz <= 0.0
        and preset.saturation_drive <= 0.0
    ):
        return y.astype(np.float32, copy=True)

    # High-resolution STFT settings scaled to sample rate for phase-coherent pitch/tempo
    n_fft = 4096 if sr >= 32000 else 2048
    hop_len = n_fft // 8

    # 1. Pitch + vocal-tract formant shift (phase vocoder + resampling)
    if abs(preset.pitch_shift_st) >= 0.05:
        y = librosa.effects.pitch_shift(
            y,
            sr=sr,
            n_steps=float(preset.pitch_shift_st),
            bins_per_octave=12,
            n_fft=n_fft,
            hop_length=hop_len,
            res_type="soxr_hq",
        ).astype(np.float32)

    # 2. Gentle tempo adjustment (kept within [0.85, 1.15] so transients stay crisp)
    if abs(preset.tempo_scale - 1.0) >= 0.01:
        rate = float(np.clip(preset.tempo_scale, 0.85, 1.15))
        y = librosa.effects.time_stretch(y, rate=rate, n_fft=n_fft, hop_length=hop_len).astype(np.float32)

    y64 = y.astype(np.float64)

    # 3. Zero-phase studio EQ chain
    if preset.highpass_hz > 0.0:
        sos_hp = signal.butter(2, min(preset.highpass_hz, 0.4 * sr) / (0.5 * sr), btype="highpass", output="sos")
        y64 = signal.sosfiltfilt(sos_hp, y64)
    if abs(preset.low_shelf_db) >= 0.05:
        y64 = signal.sosfiltfilt(_biquad_low_shelf_sos(sr, preset.low_shelf_hz, preset.low_shelf_db), y64)
    if abs(preset.presence_db) >= 0.05:
        y64 = signal.sosfiltfilt(
            _biquad_peaking_sos(sr, preset.presence_hz, preset.presence_db, preset.presence_q), y64
        )
    if abs(preset.high_shelf_db) >= 0.05:
        y64 = signal.sosfiltfilt(_biquad_high_shelf_sos(sr, preset.high_shelf_hz, preset.high_shelf_db), y64)

    # 4. Optional pressed-glottis harmonic saturation (subtle warm grit on shouts/gruff voices)
    if preset.saturation_drive > 1.0:
        rms_now = float(np.sqrt(np.mean(y64 * y64) + 1e-12))
        if rms_now > 1e-5:
            norm = y64 / (rms_now * 4.0)
            sat = np.tanh(norm * preset.saturation_drive) / math.tanh(preset.saturation_drive)
            # Blend 55% saturated + 45% clean so dynamics and intelligibility remain intact
            y64 = (0.55 * sat + 0.45 * norm) * (rms_now * 4.0)

    # 5. Match active speech RMS cleanly and C1 soft-limit
    cur_db = _active_rms_dbfs(y64, sr)
    gain_db = float(np.clip(preset.target_rms_dbfs - cur_db, -12.0, 12.0))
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
    if f0_shift_st <= -1.8:
        return "char_low"
    if f0_shift_st >= 1.5:
        return "char_high"
    if gravel >= 0.55 or f0_shift_st <= -0.9:
        return "char_raspy"
    return "narr"


def _estimate_median_f0_hz(wav: np.ndarray, sr: int) -> float:
    y = np.asarray(wav, dtype=np.float32).reshape(-1)
    if y.size < max(512, int(0.1 * sr)):
        return 0.0
    # Downsample to 16 kHz for fast, consistent autocorrelation F0 estimation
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
    """Generate a full same-mic derived anchor bank (`48 kHz` + optional `16 kHz`) + manifest JSON."""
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
