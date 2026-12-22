"""Per-segment acoustic & timbre comparator between local TTS blocks and Gold Oracle WAV.

Reconstructs exact per-block boundaries, aligns the full candidate audio to the Gold Oracle via
banded DTW on log-mel frames, and computes per-segment pitch, spectral centroid, cepstral timbre
drift, rhythm, and segment-level oracle scores — plus a 1-second zoom around any requested timestamp.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import wave

import numpy as np
import pyworld
from scipy import fftpack, signal

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import eval_oracle  # noqa: E402
import praat_psola_output_rhythm as praat_mod  # noqa: E402


def compute_segment_acoustics(samples: np.ndarray, sr: int, hop_ms: float = 20.0) -> dict:
    """Extract F0, spectral centroid, cepstral timbre vector, RMS, and active rate for one slice."""
    if len(samples) < int(sr * 0.08):
        return {
            "dur_s": len(samples) / sr,
            "med_f0_hz": 0.0,
            "p90_f0_hz": 0.0,
            "centroid_hz": 0.0,
            "rms_db": -60.0,
            "mfcc_mean": np.zeros(13, dtype=np.float64),
            "voiced_frac": 0.0,
        }

    hop = int(round(sr * hop_ms / 1000.0))
    n_fft = 1024
    win = np.hanning(n_fft)
    fb = eval_oracle.mel_filterbank(sr, n_fft, n_mels=40)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)

    n_frames = max(1, (len(samples) - n_fft) // hop + 1)
    rms_db = np.empty(n_frames, dtype=np.float64)
    centroids = np.empty(n_frames, dtype=np.float64)
    log_mel = np.empty((n_frames, 40), dtype=np.float64)

    for i in range(n_frames):
        s0 = i * hop
        frame = samples[s0 : s0 + n_fft]
        if len(frame) < n_fft:
            frame = np.pad(frame, (0, n_fft - len(frame)))
        r = math.sqrt(float(np.mean(frame * frame)) + 1e-12)
        rms_db[i] = 20.0 * math.log10(max(r, 1e-6))
        mag = np.abs(np.fft.rfft(frame * win))
        spec = mag * mag
        centroids[i] = float(np.sum(freqs * mag) / max(float(np.sum(mag)), 1e-9))
        log_mel[i] = 10.0 * np.log10(np.maximum(fb @ spec, 1e-10))

    active = rms_db > -36.0
    if not np.any(active):
        active = np.ones(n_frames, dtype=bool)

    f0_raw, t = pyworld.dio(samples, sr, f0_floor=55.0, f0_ceil=480.0, frame_period=hop_ms)
    f0 = pyworld.stonemask(samples, f0_raw, t, sr)
    voiced = f0 > 55.0
    med_f0 = float(np.median(f0[voiced])) if np.any(voiced) else 0.0
    p90_f0 = float(np.percentile(f0[voiced], 90)) if np.any(voiced) else 0.0
    voiced_frac = float(np.mean(voiced))

    # DCT of active log-mel frames (skip C0 energy term -> C1..C13 capture vocal tract timbre)
    mfcc = fftpack.dct(log_mel[active], type=2, axis=1, norm="ortho")[:, 1:14]
    mfcc_mean = np.mean(mfcc, axis=0)

    return {
        "dur_s": len(samples) / sr,
        "med_f0_hz": med_f0,
        "p90_f0_hz": p90_f0,
        "centroid_hz": float(np.median(centroids[active])),
        "rms_db": float(np.median(rms_db[active])),
        "mfcc_mean": mfcc_mean,
        "voiced_frac": voiced_frac,
    }


def cosine_dist(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(1.0 - np.dot(a, b) / (na * nb))


def hz_diff_st(f0: float, ref_f0: float) -> float:
    if f0 <= 1.0 or ref_f0 <= 1.0:
        return 0.0
    return float(12.0 * math.log2(f0 / ref_f0))


def build_praat_block_spans(
    blocks: list[dict],
    clips_dir: Path,
    base_fr_art_cps: float = 19.8,
) -> tuple[list[dict], np.ndarray, int]:
    """Reproduce exact sample-accurate per-block spans for both raw clips and Praat output."""
    sr = 24_000
    stitched: list[np.ndarray] = []
    spans: list[dict] = []
    cursor_praat = 0
    cursor_raw = 0

    for blk in blocks:
        wav_path = clips_dir / f"block_{blk['block_id']:04d}.wav"
        raw, sr = praat_mod.load_wav(wav_path)
        trimmed = praat_mod.trim_silence(raw, sr)
        raw_dur = len(trimmed) / sr
        alnum = sum(c.isalnum() for c in blk["text"])
        act_s = praat_mod.measure_active_secs(trimmed, sr)
        actual_art_cps = alnum / act_s

        en_ratio = float(blk.get("en_art_rate_ratio", 1.0))
        target_art_cps = base_fr_art_cps * (en_ratio ** 0.85)
        dur_factor = max(0.88, min(1.22, actual_art_cps / max(target_art_cps, 8.0)))

        has_attr = bool(blk.get("has_attribution", False))
        if raw_dur < 2.5 and dur_factor < 1.0:
            dur_factor = 1.0

        pitch_st = 0.0
        if not has_attr:
            if blk["emotion"] == "fear" and blk.get("has_dialogue"):
                pitch_st = 0.5
            elif blk.get("has_dialogue") and "!" in blk["text"] and blk["emotion"] == "tense":
                pitch_st = 0.4

        transformed = praat_mod.praat_tdpsola_transform(trimmed, sr, dur_factor, pitch_st)
        aside = blk.get("parenthetical_aside")
        if aside:
            transformed = praat_mod.apply_parenthetical_aside_dip(transformed, sr, blk["text"], aside)

        target_db = float(blk.get("target_rms_db", -20.0))
        if blk.get("has_dialogue") and "!" in blk["text"] and not has_attr:
            target_db = min(-16.8, target_db + 0.8)
        mastered = praat_mod.master_block(transformed, sr, target_db)

        pre_n = int(sr * int(blk.get("pause_before_ms", 200)) / 1000.0)
        post_n = int(sr * int(blk.get("pause_after_ms", 200)) / 1000.0)

        p_start = cursor_praat + pre_n
        p_end = p_start + len(mastered)
        cursor_praat = p_end + post_n

        r_start = cursor_raw + pre_n
        r_end = r_start + len(trimmed)
        cursor_raw = r_end + post_n

        stitched.append(np.zeros(pre_n, dtype=np.float64))
        stitched.append(mastered)
        stitched.append(np.zeros(post_n, dtype=np.float64))

        spans.append(
            {
                "block_id": int(blk["block_id"]),
                "emotion": blk["emotion"],
                "has_dialogue": bool(blk.get("has_dialogue", False)),
                "has_attribution": has_attr,
                "en_art_rate_ratio": en_ratio,
                "praat_dur_factor": round(dur_factor, 3),
                "praat_pitch_st": round(pitch_st, 2),
                "text": blk["text"],
                "praat_start_s": p_start / sr,
                "praat_end_s": p_end / sr,
                "raw_start_s": r_start / sr,
                "raw_end_s": r_end / sr,
                "raw_samples": trimmed,
                "praat_samples": mastered,
            }
        )

    return spans, np.concatenate(stitched), sr


def align_timeline_to_oracle(cand_samples: np.ndarray, oracle_samples: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Return monotonic mapping arrays (cand_t_s, oracle_t_s) from banded DTW at 100ms hop."""
    cand_f = eval_oracle.extract_features(cand_samples, sr, hop_ms=20.0)
    orac_f = eval_oracle.extract_features(oracle_samples, sr, hop_ms=20.0)
    c_ds = eval_oracle.downsample_features(cand_f, factor=5)  # 100ms
    o_ds = eval_oracle.downsample_features(orac_f, factor=5)
    c_dtw = np.hstack([c_ds["log_mel"][:, :16] / 8.0, (c_ds["rms_db"][:, None] + 25.0) / 12.0])
    o_dtw = np.hstack([o_ds["log_mel"][:, :16] / 8.0, (o_ds["rms_db"][:, None] + 25.0) / 12.0])
    path = eval_oracle.banded_dtw(o_dtw, c_dtw, band_frac=0.14)
    o_idx = np.array([p[0] for p in path], dtype=np.float64) * o_ds["dt_s"]
    c_idx = np.array([p[1] for p in path], dtype=np.float64) * c_ds["dt_s"]
    return c_idx, o_idx


def map_time(t_s: float, c_times: np.ndarray, o_times: np.ndarray) -> float:
    return float(np.interp(t_s, c_times, o_times))


def compare_pair_mel_f0(cand_seg: np.ndarray, orac_seg: np.ndarray, sr: int) -> dict:
    """Compute segment-level DTW Mel distance, F0 RMSE, F0 corr, and RMS MAE."""
    if len(cand_seg) < int(sr * 0.25) or len(orac_seg) < int(sr * 0.25):
        return {"mel_db": 0.0, "f0_rmse_st": 0.0, "f0_corr": 0.0, "rms_mae_db": 0.0}
    cf = eval_oracle.extract_features(cand_seg, sr, hop_ms=20.0)
    of = eval_oracle.extract_features(orac_seg, sr, hop_ms=20.0)
    c_ds = eval_oracle.downsample_features(cf, factor=3)  # 60ms finer grid for single segments
    o_ds = eval_oracle.downsample_features(of, factor=3)
    cm, cf0, crms = c_ds["log_mel"], c_ds["f0_st"], c_ds["rms_db"]
    om, of0, orms = o_ds["log_mel"], o_ds["f0_st"], o_ds["rms_db"]
    c_dtw = np.hstack([cm[:, :16] / 8.0, (crms[:, None] + 25.0) / 12.0])
    o_dtw = np.hstack([om[:, :16] / 8.0, (orms[:, None] + 25.0) / 12.0])
    path = eval_oracle.banded_dtw(o_dtw, c_dtw, band_frac=0.35)
    oi = np.array([p[0] for p in path])
    ci = np.array([p[1] for p in path])
    mel_db = float(np.mean(np.sqrt(np.mean((cm[ci] - om[oi]) ** 2, axis=1))))
    both_v = np.isfinite(cf0[ci]) & np.isfinite(of0[oi])
    if np.sum(both_v) >= 5:
        f0_rmse = float(np.sqrt(np.mean((cf0[ci][both_v] - of0[oi][both_v]) ** 2)))
        f0_corr = float(np.corrcoef(cf0[ci][both_v], of0[oi][both_v])[0, 1])
        if not math.isfinite(f0_corr):
            f0_corr = 0.0
    else:
        f0_rmse, f0_corr = 0.0, 0.0
    rms_mae = float(np.mean(np.abs((crms[ci] - np.mean(crms[ci])) - (orms[oi] - np.mean(orms[oi])))))
    return {
        "mel_db": round(mel_db, 2),
        "f0_rmse_st": round(f0_rmse, 2),
        "f0_corr": round(f0_corr, 3),
        "rms_mae_db": round(rms_mae, 2),
    }


def trace_window(samples: np.ndarray, sr: int, start_s: float, end_s: float, win_s: float = 1.0) -> list[dict]:
    """Compute 1-second F0 and spectral centroid trace across a target window."""
    rows = []
    t = start_s
    while t < end_s - 0.1:
        s0 = max(0, int(t * sr))
        s1 = min(len(samples), int((t + win_s) * sr))
        ac = compute_segment_acoustics(samples[s0:s1], sr)
        rows.append(
            {
                "t_s": round(t, 1),
                "med_f0_hz": round(ac["med_f0_hz"], 1),
                "p90_f0_hz": round(ac["p90_f0_hz"], 1),
                "centroid_hz": round(ac["centroid_hz"], 0),
                "rms_db": round(ac["rms_db"], 1),
            }
        )
        t += win_s
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks-json", type=Path, required=True)
    ap.add_argument("--clips-dir", type=Path, required=True)
    ap.add_argument("--oracle-wav", type=Path, required=True)
    ap.add_argument("--anchors-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--zoom-s", type=float, default=59.0)
    args = ap.parse_args()

    blocks = json.loads(args.blocks_json.read_text(encoding="utf-8"))
    spans, praat_full, sr = build_praat_block_spans(blocks, args.clips_dir)
    oracle_full, sr_o = eval_oracle.load_wav_mono(args.oracle_wav, target_sr=sr)
    assert sr_o == sr

    # 1. Measure all reference anchors
    anchor_stats = {}
    for wav in sorted(args.anchors_dir.glob("*.wav")):
        x, _ = eval_oracle.load_wav_mono(wav, target_sr=sr)
        ac = compute_segment_acoustics(x, sr)
        anchor_stats[wav.stem] = ac

    neutral_anchor = anchor_stats.get("neutral")
    print("=== REFERENCE ANCHORS (anchors_clean) ===")
    for name, ac in anchor_stats.items():
        df0 = hz_diff_st(ac["med_f0_hz"], neutral_anchor["med_f0_hz"]) if neutral_anchor else 0.0
        td = cosine_dist(ac["mfcc_mean"], neutral_anchor["mfcc_mean"]) if neutral_anchor else 0.0
        print(
            f"  {name:<10s} | dur={ac['dur_s']:4.2f}s | F0={ac['med_f0_hz']:5.1f}Hz (p90={ac['p90_f0_hz']:5.1f}Hz, {df0:+5.2f}st) "
            f"| cent={ac['centroid_hz']:5.0f}Hz | timbre_dist={td:.4f}"
        )

    # 2. Global DTW alignment to map each A7 Praat block onto C4 Gold Oracle
    c_times, o_times = align_timeline_to_oracle(praat_full, oracle_full, sr)

    # First pass: compute per-block acoustics to get neutral narration baseline
    raw_acs = []
    praat_acs = []
    c4_acs = []
    c4_ranges = []
    for sp in spans:
        raw_ac = compute_segment_acoustics(sp["raw_samples"], sr)
        praat_ac = compute_segment_acoustics(sp["praat_samples"], sr)
        o0 = map_time(sp["praat_start_s"], c_times, o_times)
        o1 = map_time(sp["praat_end_s"], c_times, o_times)
        s0 = max(0, int(o0 * sr))
        s1 = min(len(oracle_full), int(o1 * sr))
        c4_seg = oracle_full[s0:s1]
        c4_ac = compute_segment_acoustics(c4_seg, sr)
        raw_acs.append(raw_ac)
        praat_acs.append(praat_ac)
        c4_acs.append(c4_ac)
        c4_ranges.append((o0, o1, c4_seg))

    neutral_idx = [i for i, sp in enumerate(spans) if sp["emotion"] == "neutral" and not sp["has_dialogue"]]
    base_a7_f0 = float(np.median([praat_acs[i]["med_f0_hz"] for i in neutral_idx if praat_acs[i]["med_f0_hz"] > 0]))
    base_a7_cent = float(np.median([praat_acs[i]["centroid_hz"] for i in neutral_idx]))
    base_a7_mfcc = np.mean([praat_acs[i]["mfcc_mean"] for i in neutral_idx], axis=0)

    base_c4_f0 = float(np.median([c4_acs[i]["med_f0_hz"] for i in neutral_idx if c4_acs[i]["med_f0_hz"] > 0]))
    base_c4_cent = float(np.median([c4_acs[i]["centroid_hz"] for i in neutral_idx]))
    base_c4_mfcc = np.mean([c4_acs[i]["mfcc_mean"] for i in neutral_idx], axis=0)

    print(
        f"\n=== CHAPTER NEUTRAL NARRATION BASELINE ({len(neutral_idx)} blocks) ===\n"
        f"  A7 Praat: F0={base_a7_f0:.1f}Hz, centroid={base_a7_cent:.0f}Hz\n"
        f"  C4 Gold : F0={base_c4_f0:.1f}Hz, centroid={base_c4_cent:.0f}Hz"
    )

    # 3. Full per-segment table
    results = []
    prev_f0 = base_a7_f0
    for i, sp in enumerate(spans):
        pa = praat_acs[i]
        ra = raw_acs[i]
        ca = c4_acs[i]
        o0, o1, c4_seg = c4_ranges[i]
        pair = compare_pair_mel_f0(sp["praat_samples"], c4_seg, sr)

        a7_df0 = hz_diff_st(pa["med_f0_hz"], base_a7_f0)
        raw_df0 = hz_diff_st(ra["med_f0_hz"], base_a7_f0)
        c4_df0 = hz_diff_st(ca["med_f0_hz"], base_c4_f0)
        f0_gap = a7_df0 - c4_df0
        step_df0 = hz_diff_st(pa["med_f0_hz"], prev_f0)
        prev_f0 = pa["med_f0_hz"] if pa["med_f0_hz"] > 0 else prev_f0

        a7_td = cosine_dist(pa["mfcc_mean"], base_a7_mfcc)
        c4_td = cosine_dist(ca["mfcc_mean"], base_c4_mfcc)
        a7_cent_pct = 100.0 * (pa["centroid_hz"] - base_a7_cent) / max(base_a7_cent, 1.0)
        c4_cent_pct = 100.0 * (ca["centroid_hz"] - base_c4_cent) / max(base_c4_cent, 1.0)
        dur_err_pct = 100.0 * (pa["dur_s"] - ca["dur_s"]) / max(ca["dur_s"], 0.1)

        flags = []
        if abs(a7_df0) >= 1.5:
            flags.append(f"PITCH({a7_df0:+.1f}st)")
        if abs(f0_gap) >= 1.8:
            flags.append(f"VS_C4_PITCH({f0_gap:+.1f}st)")
        if a7_td >= 0.045 or a7_cent_pct >= 18.0:
            flags.append(f"TIMBRE(td={a7_td:.3f},cent={a7_cent_pct:+.0f}%)")
        if pair["mel_db"] >= 11.0:
            flags.append(f"MEL({pair['mel_db']:.1f}dB)")

        results.append(
            {
                "block_id": sp["block_id"],
                "emotion": sp["emotion"],
                "has_dialogue": sp["has_dialogue"],
                "has_attribution": sp["has_attribution"],
                "praat_start_s": round(sp["praat_start_s"], 2),
                "praat_end_s": round(sp["praat_end_s"], 2),
                "c4_start_s": round(o0, 2),
                "c4_end_s": round(o1, 2),
                "a7_dur_s": round(pa["dur_s"], 2),
                "c4_dur_s": round(ca["dur_s"], 2),
                "dur_err_pct": round(dur_err_pct, 1),
                "raw_f0_hz": round(ra["med_f0_hz"], 1),
                "a7_f0_hz": round(pa["med_f0_hz"], 1),
                "a7_p90_hz": round(pa["p90_f0_hz"], 1),
                "c4_f0_hz": round(ca["med_f0_hz"], 1),
                "raw_df0_st": round(raw_df0, 2),
                "a7_df0_st": round(a7_df0, 2),
                "c4_df0_st": round(c4_df0, 2),
                "f0_gap_vs_c4_st": round(f0_gap, 2),
                "step_df0_st": round(step_df0, 2),
                "a7_centroid_hz": round(pa["centroid_hz"], 0),
                "c4_centroid_hz": round(ca["centroid_hz"], 0),
                "a7_cent_pct": round(a7_cent_pct, 1),
                "c4_cent_pct": round(c4_cent_pct, 1),
                "a7_timbre_dist": round(a7_td, 4),
                "c4_timbre_dist": round(c4_td, 4),
                "mel_db": pair["mel_db"],
                "f0_rmse_st": pair["f0_rmse_st"],
                "f0_corr": pair["f0_corr"],
                "rms_mae_db": pair["rms_mae_db"],
                "praat_dur_factor": sp["praat_dur_factor"],
                "praat_pitch_st": sp["praat_pitch_st"],
                "flags": flags,
                "text": sp["text"],
            }
        )

    print("\n=== SUMMARY BY EMOTION BUCKET (A7 Praat vs C4 Gold) ===")
    for emo in ["neutral", "tense", "ominous", "fear", "warm"]:
        sub = [r for r in results if r["emotion"] == emo]
        if not sub:
            continue
        print(
            f"  {emo:<8s} (n={len(sub):2d}) | A7_dF0={np.mean([r['a7_df0_st'] for r in sub]):+5.2f}st "
            f"vs C4_dF0={np.mean([r['c4_df0_st'] for r in sub]):+5.2f}st "
            f"| A7_cent={np.mean([r['a7_cent_pct'] for r in sub]):+5.1f}% vs C4_cent={np.mean([r['c4_cent_pct'] for r in sub]):+5.1f}% "
            f"| timbre_d={np.mean([r['a7_timbre_dist'] for r in sub]):.4f} vs {np.mean([r['c4_timbre_dist'] for r in sub]):.4f} "
            f"| Mel={np.mean([r['mel_db'] for r in sub]):4.2f}dB"
        )

    print("\n=== FLAGGED OUTLIER SEGMENTS (pitch / timbre / Mel breaks) ===")
    flagged = [r for r in results if r["flags"]]
    for r in flagged:
        kind = "DLG" if r["has_dialogue"] else "NAR"
        print(
            f"  B{r['block_id']:02d} [{r['praat_start_s']:5.1f}-{r['praat_end_s']:5.1f}s] {r['emotion']:<7s} {kind} | "
            f"A7={r['a7_f0_hz']:5.1f}Hz({r['a7_df0_st']:+4.1f}st, raw={r['raw_df0_st']:+4.1f}st) vs C4={r['c4_f0_hz']:5.1f}Hz({r['c4_df0_st']:+4.1f}st) "
            f"| cent={r['a7_cent_pct']:+4.0f}% td={r['a7_timbre_dist']:.3f} Mel={r['mel_db']:4.1f}dB | {' '.join(r['flags'])}\n"
            f"      \"{r['text'][:95]}\""
        )

    # 4. Zoom around user-reported timestamp (e.g. 59s)
    z = args.zoom_s
    print(f"\n=== ZOOM AROUND t={z:.1f}s (A7 Praat vs C4 Gold) ===")
    for r in results:
        if r["praat_end_s"] >= z - 12.0 and r["praat_start_s"] <= z + 12.0:
            kind = "DLG" if r["has_dialogue"] else "NAR"
            print(
                f"  B{r['block_id']:02d} [{r['praat_start_s']:5.1f}-{r['praat_end_s']:5.1f}s] (C4 {r['c4_start_s']:5.1f}-{r['c4_end_s']:5.1f}s) "
                f"{r['emotion']:<7s} {kind} | A7 F0={r['a7_f0_hz']:5.1f}Hz (p90={r['a7_p90_hz']:5.1f}Hz, {r['a7_df0_st']:+4.1f}st) "
                f"| Raw F0={r['raw_f0_hz']:5.1f}Hz | C4 F0={r['c4_f0_hz']:5.1f}Hz ({r['c4_df0_st']:+4.1f}st) "
                f"| A7 cent={r['a7_centroid_hz']:.0f}Hz ({r['a7_cent_pct']:+4.0f}%) td={r['a7_timbre_dist']:.3f}\n"
                f"      \"{r['text']}\""
            )

    print(f"\n=== 1-SECOND TRACE t={z-6:.0f}s..{z+6:.0f}s in A7 Praat ===")
    trace = trace_window(praat_full, sr, max(0.0, z - 6.0), min(len(praat_full) / sr, z + 6.0), win_s=1.0)
    for row in trace:
        df0 = hz_diff_st(row["med_f0_hz"], base_a7_f0) if row["med_f0_hz"] > 0 else 0.0
        mark = " <-- 59s" if abs(row["t_s"] - z) < 0.6 else ""
        print(
            f"  t={row['t_s']:5.1f}s | F0={row['med_f0_hz']:5.1f}Hz (p90={row['p90_f0_hz']:5.1f}Hz, {df0:+4.1f}st) "
            f"| cent={row['centroid_hz']:5.0f}Hz | rms={row['rms_db']:5.1f}dB{mark}"
        )

    out_payload = {
        "anchors": {
            k: {kk: (vv.tolist() if isinstance(vv, np.ndarray) else round(vv, 4)) for kk, vv in v.items()}
            for k, v in anchor_stats.items()
        },
        "neutral_baseline": {
            "a7_f0_hz": round(base_a7_f0, 2),
            "a7_centroid_hz": round(base_a7_cent, 1),
            "c4_f0_hz": round(base_c4_f0, 2),
            "c4_centroid_hz": round(base_c4_cent, 1),
        },
        "segments": results,
        "zoom_trace_1s": trace,
    }
    args.out_json.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full per-segment JSON to {args.out_json}")


if __name__ == "__main__":
    main()
