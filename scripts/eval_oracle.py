"""Closed-loop acoustic comparator against a studio Gold Oracle WAV (e.g. Gemini 3.8 Flash-Lite C3).

Computes objective prosodic, spectral, pitch, energy, and rhythm distances using WORLD DIO +
log-mel filterbanks + banded DTW so local TTS engines, WORLD/WSOLA transforms, and future LoRA
checkpoints can be ranked automatically before human ear auditing.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import wave

import numpy as np
import pyworld
from scipy import signal


def load_wav_mono(path: Path, target_sr: int = 24_000) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        n = wf.getnframes()
        raw = wf.readframes(n)
    if sw == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif sw == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f"Unsupported sample width {sw} in {path}")
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1)
    if sr != target_sr and len(data) > 0:
        g = math.gcd(sr, target_sr)
        data = signal.resample_poly(data, target_sr // g, sr // g)
        sr = target_sr
    return np.ascontiguousarray(data, dtype=np.float64), sr


def mel_filterbank(sr: int, n_fft: int, n_mels: int = 40, fmin: float = 60.0, fmax: float = 7600.0) -> np.ndarray:
    def hz_to_mel(f: np.ndarray | float) -> np.ndarray | float:
        return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)

    def mel_to_hz(m: np.ndarray) -> np.ndarray:
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    mels = np.linspace(hz_to_mel(fmin), hz_to_mel(min(fmax, sr / 2.0)), n_mels + 2)
    hz = mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for m in range(1, n_mels + 1):
        fl, fc, fr = bins[m - 1], bins[m], bins[m + 1]
        if fc > fl:
            fb[m - 1, fl:fc] = (np.arange(fl, fc) - fl) / (fc - fl)
        if fr > fc:
            fb[m - 1, fc:fr] = (fr - np.arange(fc, fr)) / (fr - fc)
    return fb


def extract_features(samples: np.ndarray, sr: int, hop_ms: float = 20.0) -> dict:
    # Trim outer silence below -42 dBFS
    thr = 10.0 ** (-42.0 / 20.0)
    nz = np.where(np.abs(samples) >= thr)[0]
    if len(nz) > 0:
        pad = int(sr * 0.03)
        samples = samples[max(0, nz[0] - pad) : min(len(samples), nz[-1] + pad)]

    dur_s = len(samples) / sr
    hop = int(round(sr * hop_ms / 1000.0))
    n_fft = 1024
    win = np.hanning(n_fft)

    # Frame-level RMS (dBFS), 40-band log-mel spectrogram, and HF spectral flatness (6-11 kHz)
    # to automatically catch vocoder buzz / D4C "friture" artifacts.
    n_frames = max(1, (len(samples) - n_fft) // hop + 1)
    rms_db = np.empty(n_frames, dtype=np.float64)
    fb = mel_filterbank(sr, n_fft, n_mels=40)
    log_mel = np.empty((n_frames, 40), dtype=np.float64)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    hf_bins = (freqs >= 6000.0) & (freqs <= min(11000.0, sr / 2.0))
    hf_flatness = np.empty(n_frames, dtype=np.float64)

    for i in range(n_frames):
        s0 = i * hop
        frame = samples[s0 : s0 + n_fft]
        if len(frame) < n_fft:
            frame = np.pad(frame, (0, n_fft - len(frame)))
        r = math.sqrt(float(np.mean(frame * frame)) + 1e-12)
        rms_db[i] = 20.0 * math.log10(max(r, 1e-6))
        spec = np.abs(np.fft.rfft(frame * win)) ** 2
        mel_e = np.maximum(fb @ spec, 1e-10)
        log_mel[i] = 10.0 * np.log10(mel_e)
        hf_s = np.maximum(spec[hf_bins], 1e-12)
        hf_flatness[i] = float(np.exp(np.mean(np.log(hf_s))) / np.mean(hf_s))

    # Active speech fraction & pause ratio (> -36 dBFS)
    active_mask = rms_db > -36.0
    active_secs = float(np.sum(active_mask)) * (hop_ms / 1000.0)
    pause_ratio = max(0.0, min(1.0, 1.0 - active_secs / max(dur_s, 1e-6)))

    # WORLD DIO + StoneMask F0 tracking at identical hop_ms
    f0_raw, t = pyworld.dio(samples, sr, f0_floor=55.0, f0_ceil=480.0, frame_period=hop_ms)
    f0 = pyworld.stonemask(samples, f0_raw, t, sr)
    m = min(len(f0), n_frames)
    f0 = f0[:m]
    rms_db = rms_db[:m]
    log_mel = log_mel[:m]
    active_mask = active_mask[:m]

    voiced = f0 > 55.0
    if np.any(voiced):
        med_f0 = float(np.median(f0[voiced]))
        f0_st = np.where(voiced, 12.0 * np.log2(np.maximum(f0, 1.0) / med_f0), np.nan)
        f0_p10, f0_p90 = np.nanpercentile(f0_st, [10, 90])
        f0_range_st = float(f0_p90 - f0_p10)
    else:
        med_f0 = 0.0
        f0_st = np.full_like(f0, np.nan)
        f0_range_st = 0.0

    # Normalize log-mel per-clip mean (removes constant mic gain offset, keeps spectral shape)
    active_mel = log_mel[active_mask] if np.any(active_mask) else log_mel
    mel_mean = np.mean(active_mel, axis=0, keepdims=True)
    log_mel_norm = log_mel - mel_mean

    hf_flat_med = float(np.median(hf_flatness[:m][active_mask])) if np.any(active_mask) else 0.0

    return {
        "dur_s": dur_s,
        "active_secs": active_secs,
        "pause_ratio": pause_ratio,
        "med_f0_hz": med_f0,
        "f0_range_st": f0_range_st,
        "hf_flatness": hf_flat_med,
        "rms_db": rms_db,
        "f0_st": f0_st,
        "log_mel": log_mel_norm,
        "active_mask": active_mask,
        "hop_ms": hop_ms,
    }


def banded_dtw(ref_seq: np.ndarray, cand_seq: np.ndarray, band_frac: float = 0.18) -> list[tuple[int, int]]:
    """Fast Sakoe-Chiba banded DTW on downsampled (~100 ms) feature frames."""
    n, m = len(ref_seq), len(cand_seq)
    band = max(12, int(max(n, m) * band_frac) + abs(n - m))
    inf = 1e18
    dp = np.full((n + 1, m + 1), inf, dtype=np.float64)
    ptr = np.zeros((n + 1, m + 1), dtype=np.uint8)
    dp[0, 0] = 0.0

    # Precompute pairwise L2 distance only inside band
    for i in range(1, n + 1):
        center = int(round(i * m / max(n, 1)))
        j0 = max(1, center - band)
        j1 = min(m, center + band)
        diffs = cand_seq[j0 - 1 : j1] - ref_seq[i - 1]
        dists = np.sqrt(np.mean(diffs * diffs, axis=1))
        for k, j in enumerate(range(j0, j1 + 1)):
            c_diag = dp[i - 1, j - 1]
            c_up = dp[i - 1, j]
            c_left = dp[i, j - 1]
            if c_diag <= c_up and c_diag <= c_left:
                dp[i, j] = dists[k] + c_diag
                ptr[i, j] = 1
            elif c_up <= c_left:
                dp[i, j] = dists[k] + c_up
                ptr[i, j] = 2
            else:
                dp[i, j] = dists[k] + c_left
                ptr[i, j] = 3

    path: list[tuple[int, int]] = []
    i, j = n, m
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        p = ptr[i, j]
        if p == 1:
            i -= 1
            j -= 1
        elif p == 2:
            i -= 1
        else:
            j -= 1
    path.reverse()
    return path


def downsample_features(feat: dict, factor: int = 5) -> dict:
    n = len(feat["rms_db"]) // factor
    if n < 2:
        return feat
    lim = n * factor
    rms = feat["rms_db"][:lim].reshape(n, factor).mean(axis=1)
    mel = feat["log_mel"][:lim].reshape(n, factor, -1).mean(axis=1)
    f0_blk = feat["f0_st"][:lim].reshape(n, factor)
    with np.errstate(all="ignore"):
        f0 = np.nanmedian(f0_blk, axis=1)
    act = feat["active_mask"][:lim].reshape(n, factor).mean(axis=1) > 0.4
    return {"rms_db": rms, "log_mel": mel, "f0_st": f0, "active_mask": act, "dt_s": feat["hop_ms"] * factor / 1000.0}


def compare_against_oracle(oracle_path: Path, cand_path: Path, total_alnum_chars: int = 1620) -> dict:
    ref_wav, sr = load_wav_mono(oracle_path)
    cand_wav, _ = load_wav_mono(cand_path, target_sr=sr)

    ref_f = extract_features(ref_wav, sr)
    cand_f = extract_features(cand_wav, sr)

    ref_ds = downsample_features(ref_f, factor=5)  # 100 ms steps
    cand_ds = downsample_features(cand_f, factor=5)

    # Combine normalized mel (first 16 bands) + relative RMS for robust cross-render DTW alignment
    ref_dtw = np.hstack([ref_ds["log_mel"][:, :16] / 8.0, (ref_ds["rms_db"][:, None] + 25.0) / 12.0])
    cand_dtw = np.hstack([cand_ds["log_mel"][:, :16] / 8.0, (cand_ds["rms_db"][:, None] + 25.0) / 12.0])
    path = banded_dtw(ref_dtw, cand_dtw)

    mel_errs = []
    rms_errs = []
    f0_pairs = []
    # Track worst 5-second windows along oracle timeline
    win_mel: dict[int, list[float]] = {}

    for ri, ci in path:
        if ref_ds["active_mask"][ri] or cand_ds["active_mask"][ci]:
            m_err = float(np.sqrt(np.mean((ref_ds["log_mel"][ri] - cand_ds["log_mel"][ci]) ** 2)))
            mel_errs.append(m_err)
            rms_errs.append(abs(float(ref_ds["rms_db"][ri] - cand_ds["rms_db"][ci])))
            bucket = int((ri * ref_ds["dt_s"]) // 5.0) * 5
            win_mel.setdefault(bucket, []).append(m_err)
            rf, cf = ref_ds["f0_st"][ri], cand_ds["f0_st"][ci]
            if np.isfinite(rf) and np.isfinite(cf):
                f0_pairs.append((float(rf), float(cf)))

    mel_dist_db = float(np.mean(mel_errs)) if mel_errs else 99.0
    rms_mae_db = float(np.mean(rms_errs)) if rms_errs else 99.0

    if len(f0_pairs) >= 10:
        arr = np.asarray(f0_pairs)
        f0_rmse_st = float(np.sqrt(np.mean((arr[:, 0] - arr[:, 1]) ** 2)))
        std_r, std_c = float(np.std(arr[:, 0])), float(np.std(arr[:, 1]))
        f0_corr = float(np.corrcoef(arr[:, 0], arr[:, 1])[0, 1]) if std_r > 1e-4 and std_c > 1e-4 else 0.0
    else:
        f0_rmse_st, f0_corr = 9.9, 0.0

    dur_err_pct = 100.0 * abs(cand_f["dur_s"] - ref_f["dur_s"]) / max(ref_f["dur_s"], 1e-6)
    ref_art_cps = total_alnum_chars / max(ref_f["active_secs"], 0.1)
    cand_art_cps = total_alnum_chars / max(cand_f["active_secs"], 0.1)
    art_cps_delta = cand_art_cps - ref_art_cps
    pause_delta_pp = 100.0 * (cand_f["pause_ratio"] - ref_f["pause_ratio"])
    f0_range_ratio = cand_f["f0_range_st"] / max(ref_f["f0_range_st"], 0.5)

    # High-frequency buzz / vocoder friture penalty (6-11 kHz spectral flatness excess over oracle)
    hf_excess = max(0.0, cand_f["hf_flatness"] - ref_f["hf_flatness"])

    # Composite Oracle Proximity Score [0..100] (higher = closer to Gold C3 studio performance)
    s_mel = max(0.0, 100.0 - max(0.0, mel_dist_db - 2.0) * 8.5 - hf_excess * 45.0)
    s_f0 = max(0.0, 100.0 - f0_rmse_st * 11.0 + f0_corr * 25.0)
    s_f0 = min(100.0, s_f0)
    s_rms = max(0.0, 100.0 - rms_mae_db * 9.0)
    s_rhythm = max(0.0, 100.0 - dur_err_pct * 2.5 - abs(art_cps_delta) * 5.0 - abs(pause_delta_pp) * 1.2)
    s_expr = max(0.0, 100.0 - abs(f0_range_ratio - 1.0) * 65.0)
    composite = 0.30 * s_mel + 0.25 * s_f0 + 0.15 * s_rms + 0.15 * s_rhythm + 0.15 * s_expr

    worst_windows = sorted(
        ((t_s, round(float(np.mean(v)), 2)) for t_s, v in win_mel.items() if len(v) >= 5),
        key=lambda x: x[1],
        reverse=True,
    )[:4]

    return {
        "candidate": cand_path.name,
        "oracle": oracle_path.name,
        "composite_score": round(composite, 1),
        "mel_dist_db": round(mel_dist_db, 2),
        "hf_flatness": round(cand_f["hf_flatness"], 3),
        "oracle_hf_flatness": round(ref_f["hf_flatness"], 3),
        "f0_rmse_st": round(f0_rmse_st, 2),
        "f0_corr": round(f0_corr, 3),
        "f0_range_st": round(cand_f["f0_range_st"], 1),
        "oracle_f0_range_st": round(ref_f["f0_range_st"], 1),
        "f0_range_ratio": round(f0_range_ratio, 2),
        "rms_mae_db": round(rms_mae_db, 2),
        "dur_s": round(cand_f["dur_s"], 1),
        "oracle_dur_s": round(ref_f["dur_s"], 1),
        "dur_err_pct": round(dur_err_pct, 1),
        "art_cps": round(cand_art_cps, 1),
        "oracle_art_cps": round(ref_art_cps, 1),
        "pause_pct": round(100.0 * cand_f["pause_ratio"], 1),
        "oracle_pause_pct": round(100.0 * ref_f["pause_ratio"], 1),
        "med_f0_hz": round(cand_f["med_f0_hz"], 1),
        "oracle_med_f0_hz": round(ref_f["med_f0_hz"], 1),
        "worst_5s_windows_mel_db": worst_windows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Score candidate audiobook renders against a Gold Oracle WAV")
    ap.add_argument("--oracle", required=True, type=Path)
    ap.add_argument("--candidates", nargs="+", required=True, type=Path)
    ap.add_argument("--alnum-chars", type=int, default=1620)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    results = []
    for c in args.candidates:
        if not c.exists():
            continue
        res = compare_against_oracle(args.oracle, c, args.alnum_chars)
        results.append(res)

    results.sort(key=lambda r: r["composite_score"], reverse=True)
    print(f"=== Acoustic Oracle Eval vs {args.oracle.name} ===")
    for r in results:
        print(
            f"  [{r['composite_score']:5.1f}/100] {r['candidate']:<38s} | "
            f"Mel={r['mel_dist_db']:4.2f}dB HF={r['hf_flatness']:.2f}/{r['oracle_hf_flatness']:.2f} "
            f"F0_rmse={r['f0_rmse_st']:4.2f}st r={r['f0_corr']:+.2f} "
            f"F0rng={r['f0_range_st']:4.1f}/{r['oracle_f0_range_st']:4.1f}st RMS={r['rms_mae_db']:4.2f}dB "
            f"dur={r['dur_s']:5.1f}s({r['dur_err_pct']:4.1f}%) | worst={r['worst_5s_windows_mel_db'][:2]}"
        )
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Saved scorecard to {args.json_out}")


if __name__ == "__main__":
    main()
