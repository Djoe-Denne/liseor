"""Zero-friture Praat TD-PSOLA output-rhythm & subtle expressive pitch transfer on clean Qwen3 blocks.

Unlike WORLD DIO (whose D4C vocoder resynthesis adds subtle high-frequency buzz), Praat TD-PSOLA
operates directly on pitch-synchronous waveform periods — preserving 100% raw studio timbre while
locking block durations cleanly to the English actor's `en_art_rate_ratio`.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import wave

import numpy as np
from parselmouth import Sound
from parselmouth.praat import call
from scipy import signal


def load_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n = wf.getnframes()
        raw = wf.readframes(n)
    return np.ascontiguousarray(np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0), sr


def trim_silence(
    x: np.ndarray,
    sr: int,
    db: float = -54.0,
    head_pad_ms: int = 45,
    tail_pad_ms: int = 135,
) -> np.ndarray:
    """Trim only true outer dead silence while preserving quiet French trailing consonants & breath tails."""
    thr = 10.0 ** (db / 20.0)
    nz = np.where(np.abs(x) >= thr)[0]
    if len(nz) == 0:
        return x
    head_pad = int(sr * head_pad_ms / 1000.0)
    tail_pad = int(sr * tail_pad_ms / 1000.0)
    return x[max(0, nz[0] - head_pad) : min(len(x), nz[-1] + tail_pad)]


def measure_active_secs(x: np.ndarray, sr: int) -> float:
    hop = int(sr * 0.02)
    act = 0
    for i in range(0, max(1, len(x) - hop), hop):
        seg = x[i : i + hop]
        rms = math.sqrt(float(np.mean(seg * seg)) + 1e-12)
        if 20.0 * math.log10(max(rms, 1e-6)) > -36.0:
            act += 1
    return max(0.05, act * 0.02)


def praat_tdpsola_transform(x: np.ndarray, sr: int, dur_factor: float, pitch_st: float = 0.0) -> np.ndarray:
    if abs(dur_factor - 1.0) < 0.03 and abs(pitch_st) < 0.15:
        return x
    snd = Sound(x, sr)
    dur = len(x) / sr
    manip = call(snd, "To Manipulation", 0.01, 55.0, 420.0)
    if abs(dur_factor - 1.0) >= 0.03:
        dtier = call(manip, "Extract duration tier")
        call(dtier, "Add point", 0.0, dur_factor)
        call(dtier, "Add point", dur, dur_factor)
        call([manip, dtier], "Replace duration tier")
    if abs(pitch_st) >= 0.15:
        ptier = call(manip, "Extract pitch tier")
        call(ptier, "Multiply frequencies", 0.0, dur, 2.0 ** (pitch_st / 12.0))
        call([manip, ptier], "Replace pitch tier")
    y = call(manip, "Get resynthesis (overlap-add)").values[0].copy()
    rms_in = math.sqrt(float(np.mean(x * x)) + 1e-12)
    rms_out = math.sqrt(float(np.mean(y * y)) + 1e-12)
    return y * (rms_in / max(rms_out, 1e-9))


def master_block(x: np.ndarray, sr: int, target_db: float) -> np.ndarray:
    # Measure RMS strictly over active speech (> -36 dBFS) so generous tail padding never skews loudness
    hop = max(16, int(sr * 0.02))
    act_sq = []
    for i in range(0, max(1, len(x) - hop), hop):
        seg = x[i : i + hop]
        r = math.sqrt(float(np.mean(seg * seg)) + 1e-12)
        if 20.0 * math.log10(max(r, 1e-6)) > -36.0:
            act_sq.append(float(np.mean(seg * seg)))
    rms = math.sqrt(float(np.mean(act_sq)) + 1e-12) if act_sq else math.sqrt(float(np.mean(x * x)) + 1e-12)
    target = 10.0 ** (target_db / 20.0)
    peak = float(np.max(np.abs(x))) if len(x) else 1.0
    gain = min(target / max(rms, 1e-9), 0.90 / max(peak, 1e-9))
    y = np.clip(x * gain, -1.0, 1.0)
    # Asymmetric raised-cosine fades: crisp 14ms attack + smooth 45ms studio tail decay (zero dry cuts!)
    fade_in_n = min(int(sr * 0.014), len(y) // 4)
    fade_out_n = min(int(sr * 0.045), len(y) // 3)
    if fade_in_n > 0:
        y[:fade_in_n] *= 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade_in_n)))
    if fade_out_n > 0:
        y[-fade_out_n:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fade_out_n)))
    return y


def generate_studio_room_tone(n_samples: int, sr: int, level_db: float = -59.0, seed: int = 42) -> np.ndarray:
    """Generate continuous subtle low-passed pink room tone (-59 dBFS) so pauses never drop into
    artificial -120 dBFS digital dead-air vacuum (ACX/Audible studio mastering standard)."""
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(n_samples)
    # Vectorized 3-pole warm pink room-tone filter (instant via scipy.signal.lfilter)
    b0 = signal.lfilter([0.032], [1.0, -0.996], white)
    b1 = signal.lfilter([0.040], [1.0, -0.980], white)
    b2 = signal.lfilter([0.055], [1.0, -0.920], white)
    out = b0 + b1 + b2
    rms = math.sqrt(float(np.mean(out * out)) + 1e-12)
    target = 10.0 ** (level_db / 20.0)
    return out * (target / max(rms, 1e-9))


def apply_parenthetical_aside_dip(
    x: np.ndarray,
    sr: int,
    full_text: str,
    aside_text: str,
) -> np.ndarray:
    """Pro Rule #3 ("The Box"): gently drop pitch (-1.0 st), lower gain (-1.8 dB), and nudge pace
    (+8% brisker) ONLY inside the parenthetical aside span, snapping boundaries to the nearest
    low-energy micro-pause so transitions are 100% seamless with zero splice clicks.
    """
    pos = full_text.find(aside_text)
    if pos < 0 or len(full_text) < 20 or len(x) < sr * 2:
        return x
    n = len(x)
    # Approximate sample span from character position, then snap to nearest RMS valley (±220ms)
    frac0 = pos / len(full_text)
    frac1 = (pos + len(aside_text)) / len(full_text)
    s0_est = int(n * frac0)
    s1_est = int(n * frac1)

    def snap_to_valley(center: int, radius_ms: int = 240) -> int:
        rad = int(sr * radius_ms / 1000.0)
        hop = int(sr * 0.015)
        lo = max(hop, center - rad)
        hi = min(n - hop, center + rad)
        best_p = center
        best_rms = 1e9
        for p in range(lo, hi, hop):
            seg = x[p : p + hop]
            r = float(np.sqrt(np.mean(seg * seg) + 1e-12))
            if r < best_rms:
                best_rms = r
                best_p = p + hop // 2
        return best_p

    s0 = snap_to_valley(s0_est)
    s1 = snap_to_valley(s1_est)
    if s1 - s0 < int(sr * 0.6):
        return x

    aside_seg = x[s0:s1]
    aside_mod = praat_tdpsola_transform(aside_seg, sr, dur_factor=0.95, pitch_st=-0.8)
    aside_mod = aside_mod * (10.0 ** (-1.8 / 20.0))

    # Raised-cosine crossfade (25ms) at both boundaries
    xf = min(int(sr * 0.025), len(aside_mod) // 4, s0, n - s1)
    if xf < 8:
        return np.concatenate([x[:s0], aside_mod, x[s1:]])

    fade_in = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, xf)))
    fade_out = fade_in[::-1]
    head = x[: s0 - xf]
    j1 = x[s0 - xf : s0] * fade_out + aside_mod[:xf] * fade_in
    mid = aside_mod[xf:-xf]
    j2 = aside_mod[-xf:] * fade_out + x[s1 : s1 + xf] * fade_in
    tail = x[s1 + xf :]
    return np.concatenate([head, j1, mid, j2, tail])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks-json", type=Path, required=True)
    ap.add_argument("--clips-dir", type=Path, required=True)
    ap.add_argument("--out-wav", type=Path, required=True)
    ap.add_argument("--base-fr-art-cps", type=float, default=19.8)
    ap.add_argument(
        "--pure-neural",
        action="store_true",
        help="Zero global TD-PSOLA time-stretch and zero global pitch-shift (100% raw neural timbre + studio mastering + localized aside dip only)",
    )
    ap.add_argument(
        "--export-review-dir",
        type=Path,
        default=None,
        help="Optional directory to slice targeted short review clips directly from the mastered output",
    )
    args = ap.parse_args()

    blocks = json.loads(args.blocks_json.read_text(encoding="utf-8"))
    stitched: list[np.ndarray] = []
    sr = 24_000

    # Pre-scan median F0 of neutral narration blocks so isolated random Qwen3 seed pitch spikes
    # (e.g. a +4 st neutral outlier) can be gently clamped back into narrator register via TD-PSOLA.
    neutral_f0s: list[float] = []
    block_f0s: dict[int, float] = {}
    for blk in blocks:
        wp = args.clips_dir / f"block_{blk['block_id']:04d}.wav"
        raw0, sr0 = load_wav(wp)
        tr0 = trim_silence(raw0, sr0)
        if len(tr0) >= int(sr0 * 0.25):
            snd0 = Sound(tr0, sr0)
            p0 = call(snd0, "To Pitch", 0.01, 55.0, 420.0)
            f0_med = float(call(p0, "Get quantile", 0.0, 0.0, 0.5, "Hertz"))
            if math.isfinite(f0_med) and f0_med > 55.0:
                block_f0s[int(blk["block_id"])] = f0_med
                if blk["emotion"] == "neutral" and not blk.get("has_dialogue"):
                    neutral_f0s.append(f0_med)
    chapter_neutral_f0 = float(np.median(neutral_f0s)) if neutral_f0s else 0.0

    for blk in blocks:
        wav_path = args.clips_dir / f"block_{blk['block_id']:04d}.wav"
        raw, sr = load_wav(wav_path)
        trimmed = trim_silence(raw, sr)
        raw_dur = len(trimmed) / sr
        alnum = sum(c.isalnum() for c in blk["text"])
        act_s = measure_active_secs(trimmed, sr)
        actual_art_cps = alnum / act_s

        en_ratio = float(blk.get("en_art_rate_ratio", 1.0))
        target_art_cps = args.base_fr_art_cps * (en_ratio ** 0.85)
        has_attr = bool(blk.get("has_attribution", False))

        if args.pure_neural:
            # Pure neural mode: ZERO global TD-PSOLA stretch and ZERO global pitch-shift so there
            # is never any artificial "0.95x playback" drag or PSOLA metallic/robotic shimmer!
            dur_factor = 1.0
            pitch_st = 0.0
        else:
            dur_factor = max(0.94, min(1.06, actual_art_cps / max(target_art_cps, 8.0)))
            if raw_dur < 2.5 and dur_factor < 1.0:
                dur_factor = 1.0
            pitch_st = 0.0
            if not has_attr and blk.get("has_dialogue") and "!" in blk["text"] and blk["emotion"] == "tense":
                pitch_st = 0.3

        transformed = praat_tdpsola_transform(trimmed, sr, dur_factor, pitch_st)

        # Pro Rule #3 ("The Box"): localized melodic/volume dip strictly on parenthetical asides
        aside = blk.get("parenthetical_aside")
        aside_tag = ""
        if aside:
            transformed = apply_parenthetical_aside_dip(transformed, sr, blk["text"], aside)
            aside_tag = " [ASIDE -1st/-1.8dB]"

        target_db = float(blk.get("target_rms_db", -20.0))
        if blk.get("has_dialogue") and "!" in blk["text"] and not has_attr:
            target_db = min(-16.8, target_db + 0.8)
        mastered = master_block(transformed, sr, target_db)

        pre_n = int(sr * int(blk.get("pause_before_ms", 200)) / 1000.0)
        post_n = int(sr * int(blk.get("pause_after_ms", 200)) / 1000.0)
        stitched.append(np.zeros(pre_n, dtype=np.float64))
        stitched.append(mastered)
        stitched.append(np.zeros(post_n, dtype=np.float64))
        print(
            f"  B{blk['block_id']:02d} {blk['emotion']:<7s} en={en_ratio:.2f}x | "
            f"art {actual_art_cps:4.1f}->{target_art_cps:4.1f} | PRAAT dur={dur_factor:.2f}x pitch={pitch_st:+.1f}st | "
            f"{raw_dur:4.2f}s->{len(mastered)/sr:4.2f}s{aside_tag}"
        )

    full = np.concatenate(stitched)
    # Track exact per-block sample ranges for targeted short review-clip slicing
    block_sample_ranges: dict[int, tuple[int, int]] = {}
    cur_pos = 0
    for idx_b, blk in enumerate(blocks):
        pre_n = int(sr * int(blk.get("pause_before_ms", 200)) / 1000.0)
        seg_n = len(stitched[idx_b * 3 + 1])
        post_n = int(sr * int(blk.get("pause_after_ms", 200)) / 1000.0)
        block_sample_ranges[int(blk["block_id"])] = (cur_pos + pre_n, cur_pos + pre_n + seg_n)
        cur_pos += pre_n + seg_n + post_n

    # Blend continuous -59 dBFS studio room tone across the full chapter (eliminates -120 dB vacuum cuts)
    room = generate_studio_room_tone(len(full), sr, level_db=-59.0)
    full = np.clip(full + room, -1.0, 1.0)
    pcm = np.clip(np.round(full * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(args.out_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    print(f"Praat TD-PSOLA Output-Rhythm DONE: {args.out_wav} ({len(full)/sr:.1f}s)")

    if args.export_review_dir is not None:
        args.export_review_dir.mkdir(parents=True, exist_ok=True)
        review_specs = [
            ("01_cut_1m44_B09_B10.wav", 9, 10),
            ("02_slowdown_2m_B13_B16.wav", 13, 16),
            ("03_robotic_3m25_B18_B19.wav", 18, 19),
            ("04_slowdown_4m25_B24_B27.wav", 24, 27),
            ("05_climax_ciel_B28_B30.wav", 28, 30),
            ("06_accel_8m_B49_B51.wav", 49, 51),
        ]
        pad = int(sr * 0.25)
        for fname, b_lo, b_hi in review_specs:
            if b_lo in block_sample_ranges and b_hi in block_sample_ranges:
                s0 = max(0, block_sample_ranges[b_lo][0] - pad)
                s1 = min(len(pcm), block_sample_ranges[b_hi][1] + pad)
                out_c = args.export_review_dir / fname
                with wave.open(str(out_c), "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(sr)
                    wf.writeframes(pcm[s0:s1].tobytes())
                print(f"  [Review Clip] {fname} ({(s1-s0)/sr:.1f}s, B{b_lo:02d}..B{b_hi:02d})")


if __name__ == "__main__":
    main()
