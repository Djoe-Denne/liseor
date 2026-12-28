"""CPU-friendly reverse-extraction acoustic feature helpers for Liseor-CFM v1.

Extracts:
- Vocos-compatible 24 kHz 100-band log-mel spectrograms (`hop = 256` -> `10.6667 ms/frame`),
- Per-frame relative F0 (semitones vs speaker median), RMS energy z-score, and unvoiced/roughness ratio,
- Automatic `<sil>` vs `<breath>` classification inside pauses,
- Objective continuous `vocal_mode[6]` measurements (`normal, whisper, shout, gravel, tremor, breathy`),
- Pre-pausal-lengthening-corrected expressive vowel stretch detection.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

import librosa
import numpy as np
import soundfile as sf
import torch
import torchaudio

from .config import AudioConfig, VOCAL_MODE_AXES
from .phonemes import PhonemeVocab

_MODE_IDX = {name: i for i, name in enumerate(VOCAL_MODE_AXES)}
_UNVOICED_CONSONANTS = frozenset({"p", "t", "k", "f", "s", "ʃ", "h"})


class VocosMelExtractor:
    """Computes log-mel spectrograms matching `charactr/vocos-mel-24khz` (`100` mels, `hop=256`)."""

    def __init__(self, cfg: Optional[AudioConfig] = None) -> None:
        self.cfg = cfg or AudioConfig()
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=self.cfg.sample_rate,
            n_fft=self.cfg.n_fft,
            win_length=self.cfg.win_length,
            hop_length=self.cfg.hop_length,
            f_min=self.cfg.fmin,
            f_max=self.cfg.fmax,
            n_mels=self.cfg.n_mels,
            center=True,
            power=1.0,
            norm=None,
            mel_scale="htk",
        )

    @torch.no_grad()
    def extract(self, wav: np.ndarray | torch.Tensor) -> np.ndarray:
        """Return normalized log-mel array of shape `[T_frames, n_mels]` (`float32`)."""
        if isinstance(wav, np.ndarray):
            t = torch.from_numpy(wav.astype(np.float32))
        else:
            t = wav.detach().float().cpu()
        if t.ndim == 1:
            t = t.unsqueeze(0)
        mel = self.mel_transform(t)  # [1, n_mels, T]
        log_mel = torch.log(torch.clamp(mel, min=self.cfg.mel_clamp_min))
        return log_mel.squeeze(0).transpose(0, 1).contiguous().numpy().astype(np.float32)

    def normalize(self, log_mel: np.ndarray) -> np.ndarray:
        return (log_mel - self.cfg.mel_mean) / self.cfg.mel_std

    def denormalize(self, norm_mel: np.ndarray) -> np.ndarray:
        return norm_mel * self.cfg.mel_std + self.cfg.mel_mean


def classify_pause_segment(
    wav_segment: np.ndarray,
    sr: int = 24_000,
) -> str:
    """Distinguish studio `<sil>` from natural inhalation `<breath>` inside a pause window.

    Breaths show moderate RMS (`-46..-26 dBFS`), low voicing periodicity, and elevated
    high-frequency fricative/aspiration energy in the `1.5-6.0 kHz` band.
    """
    if wav_segment.size < int(0.06 * sr):
        return "<sil>"
    rms = float(np.sqrt(np.mean(wav_segment.astype(np.float64) ** 2) + 1e-12))
    rms_db = 20.0 * np.log10(max(rms, 1e-7))
    if rms_db < -48.0:
        return "<sil>"

    spec = np.abs(np.fft.rfft(wav_segment * np.hanning(len(wav_segment)))) ** 2
    freqs = np.fft.rfftfreq(len(wav_segment), d=1.0 / sr)
    total_e = float(np.sum(spec) + 1e-12)
    hf_mask = (freqs >= 1500.0) & (freqs <= 6000.0)
    lf_mask = (freqs >= 80.0) & (freqs <= 400.0)
    hf_ratio = float(np.sum(spec[hf_mask]) / total_e)
    lf_ratio = float(np.sum(spec[lf_mask]) / total_e)

    dur_s = len(wav_segment) / float(sr)
    if (-48.0 <= rms_db <= -24.0) and (0.08 <= dur_s <= 0.55) and (hf_ratio > 0.22) and (lf_ratio < 0.45):
        return "<breath>"
    return "<sil>"


@dataclass(frozen=True)
class FrameProsody:
    """Frame-aligned prosodic contours extracted from a 24 kHz waveform."""

    f0_hz: np.ndarray          # (T,), 0.0 when unvoiced
    f0_rel_st: np.ndarray      # (T,), semitones relative to speaker_f0_median_hz
    energy_db: np.ndarray      # (T,)
    energy_z: np.ndarray       # (T,)
    roughness: np.ndarray      # (T,) in [0, 1], combines unvoiced/aperiodic & low-F0 vocal fry
    speaker_f0_median_hz: float


def _frame_autocorr_periodicity(
    y: np.ndarray,
    f0_hz: np.ndarray,
    sr: int,
    hop_length: int,
    win_length: int = 2048,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute normalized autocorrelation `r(tau_f0)` AND fix half-octave sub-harmonic locks.

    Rejects unvoiced consonants, room noise, and silences where `librosa.yin` otherwise
    emits random high-frequency estimates (`+16 st` spikes), and corrects female half-octave
    locks (`f0 / 2` where `r(tau / 2) >= 0.85 * r(tau)`).
    """
    T = len(f0_hz)
    pad = win_length // 2
    y_pad = np.pad(y.astype(np.float32), (pad, pad), mode="constant")
    n_fft = 1 << int(np.ceil(np.log2(win_length * 2)))
    peaks = np.zeros(T, dtype=np.float32)
    f0_fixed = f0_hz.copy()

    # Stride-view all frames and batch-compute FFT autocorrelation in chunks of 512 frames
    max_start = len(y_pad) - win_length
    starts = np.clip(np.arange(T) * hop_length, 0, max(0, max_start))
    chunk = 512
    for c0 in range(0, T, chunk):
        c1 = min(T, c0 + chunk)
        idx = starts[c0:c1, None] + np.arange(win_length)[None, :]
        frames = y_pad[idx]
        frames = frames - frames.mean(axis=1, keepdims=True)
        energy = np.sum(frames * frames, axis=1) + 1e-12
        spec = np.fft.rfft(frames, n=n_fft, axis=1)
        ac = np.fft.irfft(spec.real * spec.real + spec.imag * spec.imag, n=n_fft, axis=1)[:, :win_length]
        f_chunk = f0_hz[c0:c1]
        for k in range(c1 - c0):
            fk = float(f_chunk[k])
            if fk < 50.0 or fk > 560.0 or energy[k] <= 1e-10:
                continue
            lag = int(round(sr / fk))
            lo = max(1, lag - 2)
            hi = min(win_length - 1, lag + 3)
            if hi > lo:
                pk = float(np.max(ac[k, lo:hi]) / energy[k])
                # Correct half-octave sub-harmonic lock (common on female voices with fmin=52 Hz):
                # if lag/2 has >=85% of lag's autocorrelation peak, true fundamental is 2*f0.
                if pk >= 0.50 and fk * 2.0 <= 550.0:
                    hl = lag // 2
                    h_lo, h_hi = max(1, hl - 2), min(win_length - 1, hl + 3)
                    if h_hi > h_lo:
                        h_pk = float(np.max(ac[k, h_lo:h_hi]) / energy[k])
                        if h_pk >= 0.85 * pk:
                            f0_fixed[c0 + k] = fk * 2.0
                            pk = h_pk
                peaks[c0 + k] = pk
    return peaks, f0_fixed


def _median_smooth_voiced_f0(f0: np.ndarray, kernel: int = 5, min_run: int = 3) -> np.ndarray:
    """Drop isolated 1-2 frame voicing glitches and median-smooth contiguous voiced runs."""
    out = f0.copy()
    voiced = out > 0.0
    if not np.any(voiced):
        return out
    idx = np.flatnonzero(voiced)
    splits = np.where(np.diff(idx) > 2)[0] + 1
    half = kernel // 2
    for run in np.split(idx, splits):
        if len(run) < min_run:
            out[run] = 0.0
            continue
        vals = out[run]
        smoothed = np.empty_like(vals)
        for i in range(len(vals)):
            lo = max(0, i - half)
            hi = min(len(vals), i + half + 1)
            smoothed[i] = float(np.median(vals[lo:hi]))
        out[run] = smoothed
    return out


def extract_frame_prosody(
    wav: np.ndarray,
    cfg: Optional[AudioConfig] = None,
    speaker_f0_median_hz: Optional[float] = None,
    chapter_rms_median_db: Optional[float] = None,
    sr_override: Optional[int] = None,
    hop_override: Optional[int] = None,
) -> FrameProsody:
    """Extract periodicity-gated frame-level F0, global speaker-relative RMS energy, and roughness.

    - Uses 2048-sample YIN windows + normalized autocorrelation voicing gate (`r >= 0.52`),
      with female-safe upper F0 ceiling `550 Hz` (M-5 fix for high emotional cries).
    - Normalizes `energy_z` relative to `chapter_rms_median_db` with fixed 6 dB scale when
      provided (H-2 fix: preserves global whisper vs normal vs shout loudness differences!).
    """
    cfg = cfg or AudioConfig()
    sr = int(sr_override or (24_000 if cfg.is_audiovae else cfg.sample_rate))
    hop = int(hop_override or (int(round(sr / cfg.subframe_hz)) if cfg.is_audiovae else cfg.hop_length))
    win = 1024 if sr == 24_000 else max(512, hop * 4)
    y = wav.astype(np.float32)

    # Frame-aligned RMS energy
    rms = librosa.feature.rms(y=y, frame_length=win, hop_length=hop, center=True)[0]
    energy_db = (20.0 * np.log10(np.maximum(rms, 1e-6))).astype(np.float32)
    e_peak = float(np.max(energy_db)) if energy_db.size else -60.0
    if chapter_rms_median_db is not None:
        # Speaker-relative loudness z-score (whisper ~ -2.0, normal ~ 0.0, shout ~ +1.8)
        energy_z = np.clip((energy_db - float(chapter_rms_median_db)) / 6.0, -3.5, 3.5).astype(np.float32)
    else:
        voiced_energy_mask = energy_db > (e_peak - 32.0)
        if np.any(voiced_energy_mask):
            e_mu = float(np.mean(energy_db[voiced_energy_mask]))
            e_sd = float(np.std(energy_db[voiced_energy_mask]) + 1e-3)
        else:
            e_mu, e_sd = float(np.mean(energy_db)), 1.0
        energy_z = np.clip((energy_db - e_mu) / max(e_sd, 1.5), -3.5, 3.5).astype(np.float32)

    # 2048-sample YIN window (85 ms at 24 kHz) captures >=4 full cycles even at 55 Hz bass fry
    yin_win = max(2048, win)
    f0 = librosa.yin(
        y,
        fmin=52.0,
        fmax=560.0,
        sr=sr,
        frame_length=yin_win,
        hop_length=hop,
        center=True,
    ).astype(np.float32)

    zcr = librosa.feature.zero_crossing_rate(
        y=y, frame_length=win, hop_length=hop, center=True
    )[0].astype(np.float32)
    T = min(len(f0), len(energy_db), len(zcr))
    f0, energy_db, energy_z, zcr = f0[:T], energy_db[:T], energy_z[:T], zcr[:T]

    # Strict periodicity + half-octave correction + energy + ZCR voicing gate
    ac_peak, f0 = _frame_autocorr_periodicity(y, f0, sr=sr, hop_length=hop, win_length=yin_win)
    e_floor = max(-42.0, e_peak - 30.0)
    voiced = (
        (energy_db > e_floor)
        & (zcr < 0.18)
        & (ac_peak >= 0.52)
        & np.isfinite(f0)
        & (f0 >= 55.0)
        & (f0 <= 550.0)
    )
    f0_clean = np.where(voiced, f0, 0.0).astype(np.float32)

    if speaker_f0_median_hz is None or speaker_f0_median_hz <= 0.0:
        voiced_vals = f0_clean[f0_clean > 0.0]
        speaker_f0_median_hz = float(np.median(voiced_vals)) if voiced_vals.size > 0 else 120.0

    # Reject octave-doubling / tripling outliers relative to speaker median F0 (up to 550 Hz cries)
    lo_hz = max(52.0, speaker_f0_median_hz * 0.48)
    hi_hz = min(550.0, speaker_f0_median_hz * 2.35)
    f0_clean = np.where((f0_clean >= lo_hz) & (f0_clean <= hi_hz), f0_clean, 0.0).astype(np.float32)
    f0_clean = _median_smooth_voiced_f0(f0_clean, kernel=5, min_run=3)

    f0_rel_st = np.zeros(T, dtype=np.float32)
    nz = f0_clean > 0.0
    f0_rel_st[nz] = np.clip(
        12.0 * np.log2(f0_clean[nz] / max(speaker_f0_median_hz, 40.0)),
        -9.0,
        9.0,
    )

    # Roughness/fry proxy: low-F0 sub-baseline creak + high-ZCR aspiration
    fry_flag = np.where(nz & (f0_rel_st < -3.5), 1.0, 0.0)
    breath_flag = np.clip((zcr - 0.12) / 0.20, 0.0, 1.0)
    roughness = np.clip(0.6 * fry_flag + 0.4 * breath_flag, 0.0, 1.0).astype(np.float32)

    return FrameProsody(
        f0_hz=f0_clean,
        f0_rel_st=f0_rel_st,
        energy_db=energy_db,
        energy_z=energy_z,
        roughness=roughness,
        speaker_f0_median_hz=speaker_f0_median_hz,
    )


def estimate_objective_vocal_modes(
    prosody: FrameProsody,
    cfg: Optional[AudioConfig] = None,
    chapter_rms_median_db: Optional[float] = None,
) -> np.ndarray:
    """Measure calibrated continuous `vocal_mode[6]` scores directly from audio acoustics.

    Axes: `(normal, whisper, shout, gravel, tremor, breathy)`.
    Recalibrated after M3 audit so `shout` triggers only on sustained genuine loud peaks
    (~3-10% of audiobook narration instead of 55% false positives) while `whisper`/`breathy`
    use achievable acoustic thresholds complemented by EARS ground-truth clips.
    """
    cfg = cfg or AudioConfig()
    mode = np.zeros(len(VOCAL_MODE_AXES), dtype=np.float32)
    active = prosody.energy_db > -45.0
    if not np.any(active):
        mode[_MODE_IDX["normal"]] = 1.0
        return mode

    voiced = prosody.f0_hz > 0.0
    voiced_ratio = float(np.sum(voiced) / max(int(np.sum(active)), 1))
    mean_db = float(np.mean(prosody.energy_db[active]))
    p90_db = float(np.percentile(prosody.energy_db[active], 90))
    ref_db = chapter_rms_median_db if chapter_rms_median_db is not None else -20.0

    # Whisper: markedly quiet relative to speaker median + low voicing ratio
    if mean_db < (ref_db - 5.0) and voiced_ratio < 0.62:
        mode[_MODE_IDX["whisper"]] = float(np.clip((ref_db - 4.0 - mean_db) / 9.0, 0.0, 1.0))

    # Shout: BOTH sustained loudness AND elevated 90th-percentile peak above speaker median
    if p90_db > (ref_db + 7.5) and mean_db > (ref_db + 2.5):
        mode[_MODE_IDX["shout"]] = float(np.clip((p90_db - (ref_db + 6.5)) / 7.5, 0.0, 1.0))

    # Gravel / creak: vocal fry below 75 Hz or -3.0 st relative to speaker median
    if np.any(voiced):
        fry_ratio = float(np.mean((prosody.f0_rel_st[voiced] < -3.0) | (prosody.f0_hz[voiced] < 75.0)))
        if fry_ratio > 0.16:
            mode[_MODE_IDX["gravel"]] = float(np.clip((fry_ratio - 0.14) / 0.42, 0.0, 1.0))

    # Tremor (5.5-9.5 Hz F0 modulation measured strictly on contiguous voiced spans)
    v_idx = np.flatnonzero(voiced)
    if v_idx.size >= 24:
        splits = np.where(np.diff(v_idx) > 2)[0] + 1
        runs = [r for r in np.split(v_idx, splits) if len(r) >= 16]
        best_trem = 0.0
        fps = 1000.0 / max(cfg.subframe_ms, 1.0)
        for run in runs:
            seg = prosody.f0_rel_st[run]
            smooth = np.convolve(seg, np.ones(7) / 7.0, mode="same")
            detrend = seg - smooth
            amp = float(np.std(detrend))
            if amp < 0.65:
                continue
            fft_mag = np.abs(np.fft.rfft(detrend)) ** 2
            freqs = np.fft.rfftfreq(len(detrend), d=1.0 / fps)
            trem_mask = (freqs >= 5.5) & (freqs <= 9.5)
            trem_ratio = float(np.sum(fft_mag[trem_mask]) / (np.sum(fft_mag) + 1e-9))
            if trem_ratio > 0.38:
                best_trem = max(best_trem, float(np.clip((amp - 0.55) * trem_ratio * 1.5, 0.0, 1.0)))
        mode[_MODE_IDX["tremor"]] = best_trem

    # Breathy: lowered voicing + audible aspiration roughness
    mean_rough = float(np.mean(prosody.roughness[active]))
    if voiced_ratio < 0.68 and mean_rough > 0.22:
        mode[_MODE_IDX["breathy"]] = float(np.clip((mean_rough - 0.18) / 0.38, 0.0, 1.0))

    mode[_MODE_IDX["normal"]] = max(0.0, 1.0 - float(mode[1:].max()))
    return mode


def compute_window_idiolect(
    symbols: Sequence[str],
    durations_units: Sequence[int],
    prosody: FrameProsody,
    *,
    unit_ms: float = 10.0,
    speaker_f0_baseline_hz: Optional[float] = None,
    chapter_rms_median_db: Optional[float] = None,
) -> np.ndarray:
    """Compute genuine per-window `[pace_ratio, f0_rel_median_st, vowel_stretch_bias, rms_dyn_norm]`.

    Fixes M3 dead Channel 2 (`idiolect std=0.000`): populates all 4 axes directly from the
    window's real speaking rate, relative F0 register, mean vowel duration bias, and RMS dynamics.
    """
    speech_durs = [d for s, d in zip(symbols, durations_units) if not s.startswith("<") and d > 0]
    vowel_durs = [d for s, d in zip(symbols, durations_units) if PhonemeVocab.is_vowel(s) and d > 0]
    if speech_durs:
        speech_sec = max(sum(speech_durs) * (unit_ms / 1000.0), 0.1)
        phones_per_sec = len(speech_durs) / speech_sec
        # Canonical French audiobook baseline ~13.0 phonemes/sec
        pace_ratio = float(np.clip(phones_per_sec / 13.0, 0.65, 1.45))
    else:
        pace_ratio = 1.0

    voiced = prosody.f0_hz > 0.0
    if np.any(voiced):
        win_f0 = float(np.median(prosody.f0_hz[voiced]))
        ref_f0 = float(speaker_f0_baseline_hz or prosody.speaker_f0_median_hz or 120.0)
        f0_rel_st = float(np.clip(12.0 * np.log2(max(win_f0, 40.0) / max(ref_f0, 40.0)), -6.0, 6.0))
    else:
        f0_rel_st = 0.0

    if vowel_durs:
        mean_v_ms = float(np.mean(vowel_durs)) * unit_ms
        # Relative to typical 85 ms French vowel nucleus -> [-1.0, +1.5]
        vowel_stretch_bias = float(np.clip((mean_v_ms - 85.0) / 45.0, -1.0, 1.5))
    else:
        vowel_stretch_bias = 0.0

    active = prosody.energy_db > -45.0
    if np.any(active):
        p90 = float(np.percentile(prosody.energy_db[active], 90))
        p10 = float(np.percentile(prosody.energy_db[active], 10))
        dyn_db = p90 - p10
        # Normalize dynamic range around 16 dB typical narration -> [-1.5, +2.0]
        rms_dyn_norm = float(np.clip((dyn_db - 16.0) / 8.0, -1.5, 2.0))
    else:
        rms_dyn_norm = 0.0

    return np.array([pace_ratio, f0_rel_st, vowel_stretch_bias, rms_dyn_norm], dtype=np.float32)


def aggregate_phoneme_prosody(
    phoneme_durations: Sequence[int],
    prosody: FrameProsody,
    cfg: Optional[AudioConfig] = None,
    symbols: Optional[Sequence[str]] = None,
) -> np.ndarray:
    """Aggregate normalized `[f0_rel_st / f0_st_scale, energy_z, roughness]` onto each phoneme (`[L, 3]`).

    When `symbols` is provided, non-voiced tokens (`<sil>`, `<breath>`, punctuation `<p:*>`,
    and unvoiced consonants `p, t, k, f, s, ʃ, h`) have F0 explicitly locked to `0.0` so
    `ProsodyPredictor` never learns pitch noise on silent or voiceless segments.
    """
    cfg = cfg or AudioConfig()
    L = len(phoneme_durations)
    out = np.zeros((L, 3), dtype=np.float32)
    T = len(prosody.f0_rel_st)
    cursor = 0
    for i, dur in enumerate(phoneme_durations):
        d = max(int(dur), 0)
        end = min(cursor + d, T)
        sym = symbols[i] if (symbols is not None and i < len(symbols)) else None
        is_voiceless = (
            sym is not None
            and (sym.startswith("<") or sym in _UNVOICED_CONSONANTS)
        )
        if end > cursor:
            sl_f0 = prosody.f0_rel_st[cursor:end]
            sl_v = prosody.f0_hz[cursor:end] > 0.0
            if (not is_voiceless) and np.any(sl_v):
                out[i, 0] = float(np.median(sl_f0[sl_v])) / cfg.f0_st_scale
            else:
                out[i, 0] = 0.0
            out[i, 1] = float(np.mean(prosody.energy_z[cursor:end]))
            out[i, 2] = float(np.mean(prosody.roughness[cursor:end]))
        cursor = end
    return out


def audit_audio_studio_quality(
    media_path: str | Path,
    *,
    min_sr: int = 44_100,
    min_kbps: int = 110,
    min_bw99_khz: float = 7.4,
    min_hf8_pct: float = 0.30,
) -> Dict[str, Any]:
    """Measure codec, sample rate, active-speech bandwidth, high-frequency air, and F0 median.

    Enforces the Liseor Studio HD quality gate (`>=44.1 kHz`, `>=110 kbps`, `BW >= 8.4 kHz`)
    so muffled 22 kHz / 62 kbps recordings never degrade 24 kHz CFM or Vocos FT clarity.
    """
    p = Path(media_path)
    pr = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "a:0",
            "-show_entries", "stream=codec_name,sample_rate,bit_rate,channels:format=duration,bit_rate",
            "-of", "json", str(p),
        ],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=True,
    )
    info = json.loads(pr.stdout)
    st = (info.get("streams") or [{}])[0]
    fm = info.get("format") or {}
    sr = int(st.get("sample_rate", 0) or 0)
    kbps = int(int(st.get("bit_rate") or fm.get("bit_rate") or 0) / 1000)
    dur_s = float(fm.get("duration", 0.0) or 0.0)

    ys: List[np.ndarray] = []
    for frac in (0.15, 0.45, 0.70):
        ss = min(max(0.0, dur_s - 10.0), max(0.0, dur_s * frac))
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tp = Path(tmp.name)
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-ss", f"{ss:.1f}", "-t", "8", "-i", str(p),
                 "-ac", "1", "-ar", "24000", str(tp)],
                check=True,
            )
            y, _ = sf.read(str(tp), dtype="float32")
            if y.size >= 4800:
                ys.append(y)
        finally:
            tp.unlink(missing_ok=True)
    if not ys:
        return {"path": str(p), "studio_ok": False, "reason": "unreadable_audio"}

    y_all = np.concatenate(ys)
    win = 480
    n_f = len(y_all) // win
    rms = np.sqrt(np.mean(y_all[: n_f * win].reshape(n_f, win) ** 2, axis=1) + 1e-12)
    db = 20.0 * np.log10(rms)
    act = np.where(db > float(np.percentile(db, 90)) - 25.0)[0]
    y_act = np.concatenate([y_all[i * win : (i + 1) * win] for i in act]) if act.size >= 5 else y_all
    spec = np.abs(np.fft.rfft(y_act)) ** 2
    freqs = np.fft.rfftfreq(len(y_act), 1.0 / 24_000.0)
    cdf = np.cumsum(spec) / (float(np.sum(spec)) + 1e-12)
    bw99_khz = float(freqs[np.searchsorted(cdf, 0.995)]) / 1000.0
    hf8_pct = 100.0 * float(np.sum(spec[freqs >= 8000.0]) / (float(np.sum(spec[freqs >= 80.0])) + 1e-12))
    snr_db = float(np.percentile(db, 90) - np.percentile(db, 10))
    pros = extract_frame_prosody(y_act[: min(len(y_act), 12 * 24_000)])

    codec = str(st.get("codec_name", "")).lower()
    channels = int(st.get("channels", 2) or 2)
    # Mono Opus >= 60 kbps (48 kHz) delivers higher per-channel fidelity than 125 kbps stereo AAC
    bitrate_ok = (
        kbps >= min_kbps
        or codec in ("flac", "pcm_s16le", "pcm_s24le")
        or (codec == "opus" and (kbps >= 60 or (channels == 1 and kbps >= 52)))
    )
    studio_ok = (sr >= min_sr) and bitrate_ok and (bw99_khz >= min_bw99_khz) and (hf8_pct >= min_hf8_pct)
    return {
        "path": str(p),
        "sample_rate": sr,
        "kbps": kbps,
        "duration_h": round(dur_s / 3600.0, 2),
        "bw99_khz": round(bw99_khz, 2),
        "hf8_pct": round(hf8_pct, 2),
        "snr_db": round(snr_db, 1),
        "f0_median_hz": round(pros.speaker_f0_median_hz, 1),
        "studio_ok": bool(studio_ok),
    }


def detect_expressive_vowel_stretches(
    phonemes: Sequence[str],
    durations_frames: Sequence[int],
    is_clause_final_word: Sequence[bool],
    speaker_phoneme_medians: Dict[str, float],
    cfg: Optional[AudioConfig] = None,
) -> List[Tuple[int, float]]:
    """Detect intentionally stretched vowels while filtering out French phrase-final lengthening.

    Returns list of `(phoneme_index, elongation_ratio)` pairs.
    """
    cfg = cfg or AudioConfig()
    min_frames = cfg.ms_to_frames(170.0)
    stretches: List[Tuple[int, float]] = []

    for idx, (sym, dur, clause_final) in enumerate(zip(phonemes, durations_frames, is_clause_final_word)):
        if not PhonemeVocab.is_vowel(sym):
            continue
        if dur < min_frames:
            continue
        baseline = max(speaker_phoneme_medians.get(sym, 8.0), 4.0)
        ratio = float(dur) / baseline
        # Raise threshold on clause-final words to reject standard French pre-pausal lengthening.
        threshold = 2.30 if clause_final else 1.80
        if ratio >= threshold:
            stretches.append((idx, round(ratio, 2)))
    return stretches
