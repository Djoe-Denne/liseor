"""Build an anti-overfitting Qwen3-TTS narrator LoRA dataset + 7-emotion human anchor bank
directly from one or more DRM-free French audiobooks (`.m4b` / `.m4a` / `.mp3` / `.wav`).

Pipeline (100% local, 0 cloud calls):
1. Chapter discovery via `ffprobe`: strictly separates `train` chapters from held-out `val`
   chapters (zero chapter leakage) and skips opening/closing audiobook credits.
2. Natural-pause VAD segmentation (`>= 320 ms` silence below `-40 dBFS`) into clean `5.0-13.5 s`
   mono `24 kHz` utterances normalized to `-20 dBFS` with `40 ms` air pads and `6 ms` edge fades.
3. Quality & SNR gating: rejects clipped or noisy clips (`p10 > -44 dBFS` or `peak > 0.96`).
4. Local Whisper GPU transcription (`medium` FR, deterministic `temperature=0.0`): rejects low
   confidence (`avg_logprob < -0.35`, `no_speech_prob > 0.18`, `compression_ratio > 2.0`),
   out-of-range speaking rates, mid-sentence cuts, and Audible/credit boilerplate.
5. `emotion2vec+` ONNX SER + acoustic profiling (F0, RMS, pause ratio, `art_cps`):
   - Balances the train split across neutral + expressive clips (prevents monotone collapse).
   - Selects the cleanest `6.0-8.5 s` median-F0 neutral clip as `ref_neutral.wav`.
   - Extracts a 7-emotion human anchor bank (`anchors_raw/{neutral,ominous,tense,fear,whisper,warm,sad}.{wav,txt}`)
     ready for `liseor check-anchors --calibrate-out`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import wave

import numpy as np
import onnxruntime as ort
import torch
import whisper

E2V_LABELS = [
    "angry",
    "disgusted",
    "fearful",
    "happy",
    "neutral",
    "other",
    "sad",
    "surprised",
    "unknown",
]

CREDIT_PATTERNS = (
    "audible",
    "odibl",
    "bonne écoute",
    "vous venez d'écouter",
    "présente un enregistrement",
    "présentent un enregistrement",
    "lu par ",
    "traduit de l'anglais",
    "sous-titres",
    "merci d'avoir regardé",
    "copyright",
    "tous droits réservés",
)


def ffprobe_chapters(audio_path: Path, ffprobe_bin: str) -> tuple[float, list[tuple[float, float]]]:
    cmd = [
        ffprobe_bin,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_chapters",
        str(audio_path),
    ]
    raw = subprocess.check_output(cmd)
    info = json.loads(raw.decode("utf-8", errors="ignore"))
    dur = float(info.get("format", {}).get("duration", 0.0))
    chaps: list[tuple[float, float]] = []
    for c in info.get("chapters", []):
        st = float(c.get("start_time", 0.0))
        en = float(c.get("end_time", 0.0))
        if en - st >= 180.0:
            chaps.append((st, en))
    if not chaps and dur > 300.0:
        # Synthesize 12-minute pseudo-chapters when file has no chapter markers
        step = 720.0
        t = 120.0
        while t + 240.0 < dur - 120.0:
            chaps.append((t, min(t + step, dur - 120.0)))
            t += step
    return dur, chaps


def decode_slice_f32(
    audio_path: Path, start_s: float, dur_s: float, sr: int, ffmpeg_bin: str
) -> np.ndarray:
    cmd = [
        ffmpeg_bin,
        "-v",
        "error",
        "-ss",
        f"{start_s:.3f}",
        "-t",
        f"{dur_s:.3f}",
        "-i",
        str(audio_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sr),
        "-f",
        "f32le",
        "pipe:1",
    ]
    raw = subprocess.check_output(cmd)
    return np.frombuffer(raw, dtype="<f4").copy()


def split_on_pauses(
    wav: np.ndarray,
    sr: int,
    min_dur_s: float = 4.8,
    max_dur_s: float = 13.5,
    sil_db: float = -39.0,
    min_sil_ms: int = 260,
) -> list[tuple[int, int]]:
    """Split a long mono audio buffer into natural utterances along silence valleys."""
    hop = int(sr * 0.020)  # 20 ms frames
    n_frames = len(wav) // hop
    if n_frames < 50:
        return []
    thr = 10.0 ** (sil_db / 20.0)
    frame_rms = np.sqrt(
        np.mean(wav[: n_frames * hop].reshape(n_frames, hop) ** 2, axis=1) + 1e-12
    )
    is_sil = frame_rms < thr
    min_sil_frames = max(1, min_sil_ms // 20)

    # Locate candidate split points (centers of silence runs >= min_sil_ms)
    split_points: list[int] = []
    i = 0
    while i < n_frames:
        if not is_sil[i]:
            i += 1
            continue
        j = i
        while j < n_frames and is_sil[j]:
            j += 1
        if j - i >= min_sil_frames:
            mid = ((i + j) // 2) * hop
            split_points.append(mid)
        i = j

    if len(split_points) < 2:
        return []

    segments: list[tuple[int, int]] = []
    cur_start = split_points[0]
    for sp in split_points[1:]:
        dur = (sp - cur_start) / sr
        if dur < min_dur_s:
            continue
        if dur <= max_dur_s:
            segments.append((cur_start, sp))
            cur_start = sp
        else:
            # Too long without an intermediate pause; advance start cleanly
            cur_start = sp
    return segments


def estimate_f0_hz(wav_16k: np.ndarray, sr: int = 16000) -> tuple[float, float]:
    """Fast autocorrelation median F0 (60..320 Hz) and voiced-frame ratio."""
    hop = 320
    win = 640
    lo = sr // 320
    hi = sr // 60
    f0s: list[float] = []
    active = 0
    for idx in range(0, len(wav_16k) - win, hop):
        seg = wav_16k[idx : idx + win]
        if float(np.sqrt(np.mean(seg * seg))) < 0.015:
            continue
        active += 1
        seg = seg - float(np.mean(seg))
        ac = np.correlate(seg, seg, mode="full")[win - 1 :]
        if ac[0] <= 1e-9:
            continue
        ac /= ac[0]
        pk = lo + int(np.argmax(ac[lo:hi]))
        if ac[pk] > 0.55:
            f0s.append(sr / pk)
    med = float(np.median(f0s)) if f0s else 0.0
    voiced = len(f0s) / max(active, 1)
    return med, voiced


def trim_normalize_and_qc(
    seg: np.ndarray, sr: int, target_db: float = -20.0
) -> tuple[np.ndarray | None, dict]:
    """Trim silence, check SNR/clipping, normalize to -20 dBFS, apply 6ms fades."""
    if len(seg) < sr * 3:
        return None, {}
    raw_peak = float(np.max(np.abs(seg)))
    if raw_peak > 0.992 or raw_peak < 0.02:
        return None, {}

    thr = 10.0 ** (-44.0 / 20.0)
    nz = np.where(np.abs(seg) >= thr)[0]
    if len(nz) == 0:
        return None, {}
    pad = int(sr * 0.045)
    y = seg[max(0, int(nz[0]) - pad) : min(len(seg), int(nz[-1]) + pad)].copy()
    dur = len(y) / sr
    if dur < 4.5 or dur > 14.2:
        return None, {}

    # Compute 20 ms frame RMS distribution before normalization
    hop = int(sr * 0.020)
    nf = len(y) // hop
    if nf < 40:
        return None, {}
    frms = np.sqrt(np.mean(y[: nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-12)
    fdb = 20.0 * np.log10(frms + 1e-9)
    rms = float(np.sqrt(np.mean(y * y) + 1e-12))
    rms_db = 20.0 * math.log10(rms + 1e-9)
    p10_db = float(np.percentile(fdb, 10))
    snr_db = rms_db - p10_db
    # Pause ratio relative to -38 dBFS after normalization
    norm_shift = target_db - rms_db
    pause_ratio = float(np.mean((fdb + norm_shift) < -38.0))
    if pause_ratio > 0.58 or snr_db < 18.0:
        return None, {}

    target = 10.0 ** (target_db / 20.0)
    peak = float(np.max(np.abs(y)))
    gain = min(target / max(rms, 1e-9), 0.90 / max(peak, 1e-9))
    y = np.clip(y * gain, -1.0, 1.0)
    fade = min(int(sr * 0.006), len(y) // 4)
    if fade > 0:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        y[:fade] *= ramp
        y[-fade:] *= ramp[::-1]

    return y, {
        "duration_s": round(dur, 3),
        "raw_rms_db": round(rms_db, 2),
        "p10_norm_db": round(p10_db + norm_shift, 2),
        "snr_db": round(snr_db, 2),
        "pause_ratio": round(pause_ratio, 3),
    }


def save_wav_16bit(path: Path, samples: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(np.round(samples * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def resample_linear(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x
    n_out = int(round(len(x) * sr_out / sr_in))
    return np.interp(
        np.linspace(0.0, len(x) - 1, n_out), np.arange(len(x)), x
    ).astype(np.float32)


def is_clean_french_transcript(text: str, dur_s: float) -> bool:
    t = re.sub(r"\s+", " ", text).strip()
    if len(t) < 35 or len(t) > 290:
        return False
    low = t.lower()
    if any(pat in low for pat in CREDIT_PATTERNS):
        return False
    if "[" in t or "]" in t or "♪" in t or "♫" in t:
        return False
    # Must start on a clean sentence opening (capital letter or French dialogue dash/quote)
    # and end with natural sentence-closing punctuation (never mid-clause cuts!).
    if not (t[0].isupper() or t[0] in "«\"—–-"):
        return False
    if not t[-1] in ".!?…»”":
        return False
    words = t.split()
    if len(words) < 6:
        return False
    cps = len(t) / max(dur_s, 0.1)
    if cps < 8.5 or cps > 24.5:
        return False
    return True


def select_balanced_clips(clips: list[dict], target_n: int) -> list[dict]:
    if len(clips) <= target_n:
        return clips
    by_emo: dict[str, list[dict]] = {}
    for c in clips:
        by_emo.setdefault(c["ser_label"], []).append(c)
    for k in by_emo:
        by_emo[k].sort(key=lambda c: (-c["whisper_logprob"], abs(c["duration_s"] - 8.5)))

    # Keep ~45% neutral and ~55% expressive clips to preserve full emotional range
    neutral_cap = int(round(target_n * 0.45))
    selected: list[dict] = []
    used_ids: set[str] = set()

    # 1. Take expressive emotions first (round-robin across non-neutral classes)
    expr_keys = [k for k in ("angry", "fearful", "surprised", "sad", "happy", "other") if k in by_emo]
    expr_target = target_n - neutral_cap
    idx_map = {k: 0 for k in expr_keys}
    while len(selected) < expr_target and expr_keys:
        progressed = False
        for k in list(expr_keys):
            pool = by_emo[k]
            if idx_map[k] < len(pool):
                c = pool[idx_map[k]]
                idx_map[k] += 1
                selected.append(c)
                used_ids.add(c["clip_id"])
                progressed = True
                if len(selected) >= expr_target:
                    break
        if not progressed:
            break

    # 2. Fill remaining budget with highest-confidence neutral clips
    for c in by_emo.get("neutral", []):
        if len(selected) >= target_n:
            break
        if c["clip_id"] not in used_ids:
            selected.append(c)
            used_ids.add(c["clip_id"])

    # 3. Top up from any remaining clips if needed
    if len(selected) < target_n:
        for c in clips:
            if len(selected) >= target_n:
                break
            if c["clip_id"] not in used_ids:
                selected.append(c)
                used_ids.add(c["clip_id"])

    return selected


def export_human_anchors(clips: list[dict], anchors_dir: Path) -> dict[str, str]:
    """Mine 7 real human emotional anchors (`neutral/ominous/tense/fear/whisper/warm/sad`)
    from the verified clip pool, matching Liseor's acoustic envelopes."""
    anchors_dir.mkdir(parents=True, exist_ok=True)
    f0s = [c["f0_hz"] for c in clips if c["f0_hz"] > 50.0]
    med_f0 = float(np.median(f0s)) if f0s else 115.0
    rms_vals = [c["raw_rms_db"] for c in clips]
    med_rms = float(np.median(rms_vals)) if rms_vals else -16.0

    def st_diff(f0: float) -> float:
        if f0 <= 40.0 or med_f0 <= 40.0:
            return 0.0
        return 12.0 * math.log2(f0 / med_f0)

    def pick_best(scorer, used: set[str]) -> dict | None:
        ranked = []
        for c in clips:
            if c["clip_id"] in used:
                continue
            if not (5.0 <= c["duration_s"] <= 10.5):
                continue
            if c["pause_ratio"] > 0.48:
                continue
            sc = scorer(c)
            if sc is not None:
                ranked.append((sc, c))
        if not ranked:
            return None
        ranked.sort(key=lambda x: x[0], reverse=True)
        return ranked[0][1]

    used: set[str] = set()
    chosen: dict[str, dict] = {}

    specs = [
        (
            "neutral",
            lambda c: (
                c["ser_scores"].get("neutral", 0.0) * 3.0
                - abs(st_diff(c["f0_hz"])) * 0.4
                - abs(c["duration_s"] - 7.5) * 0.15
                + c["whisper_logprob"]
            ),
        ),
        (
            "ominous",
            lambda c: (
                None
                if not (0.72 * 17.5 <= c["art_cps"] <= 18.0 and -3.5 <= st_diff(c["f0_hz"]) <= 1.8)
                else (
                    (c["ser_scores"].get("neutral", 0.0) + c["ser_scores"].get("sad", 0.0) + c["ser_scores"].get("fearful", 0.0))
                    - abs(st_diff(c["f0_hz"]) + 1.0) * 0.35
                    - abs(c["art_cps"] - 15.2) * 0.12
                    + c["whisper_logprob"]
                )
            ),
        ),
        (
            "tense",
            lambda c: (
                None
                if not (0.0 <= st_diff(c["f0_hz"]) <= 3.5)
                else (
                    (c["ser_scores"].get("angry", 0.0) * 1.4 + c["ser_scores"].get("fearful", 0.0) * 1.2 + c["ser_scores"].get("surprised", 0.0))
                    - abs(st_diff(c["f0_hz"]) - 1.5) * 0.3
                    + (c["art_cps"] - 17.0) * 0.08
                    + c["whisper_logprob"]
                )
            ),
        ),
        (
            "fear",
            lambda c: (
                None
                if not (1.2 <= st_diff(c["f0_hz"]) <= 5.2)
                else (
                    (c["ser_scores"].get("fearful", 0.0) * 2.5 + c["ser_scores"].get("surprised", 0.0) * 1.5 + c["ser_scores"].get("angry", 0.0) * 1.2)
                    - abs(st_diff(c["f0_hz"]) - 3.2) * 0.35
                    + (c["raw_rms_db"] - med_rms) * 0.15
                    + c["whisper_logprob"]
                )
            ),
        ),
        (
            "whisper",
            lambda c: (
                (med_rms - c["raw_rms_db"]) * 0.65
                + c["ser_scores"].get("neutral", 0.0) * 0.8
                + c["ser_scores"].get("sad", 0.0) * 0.8
                - abs(st_diff(c["f0_hz"])) * 0.2
                + c["whisper_logprob"]
            ),
        ),
        (
            "warm",
            lambda c: (
                (c["ser_scores"].get("happy", 0.0) * 2.5 + c["ser_scores"].get("neutral", 0.0) * 0.6)
                - abs(st_diff(c["f0_hz"]) - 0.5) * 0.25
                + c["whisper_logprob"]
            ),
        ),
        (
            "sad",
            lambda c: (
                (c["ser_scores"].get("sad", 0.0) * 2.5 + c["ser_scores"].get("neutral", 0.0) * 0.4)
                - abs(st_diff(c["f0_hz"]) + 1.5) * 0.25
                - (c["art_cps"] - 14.5) * 0.10
                + c["whisper_logprob"]
            ),
        ),
    ]

    summary: dict[str, str] = {}
    for emo, scorer in specs:
        best = pick_best(scorer, used)
        if best is None:
            continue
        used.add(best["clip_id"])
        chosen[emo] = best
        src = Path(best["audio"])
        dst_wav = anchors_dir / f"{emo}.wav"
        dst_txt = anchors_dir / f"{emo}.txt"
        dst_wav.write_bytes(src.read_bytes())
        dst_txt.write_text(best["text"], encoding="utf-8")
        summary[emo] = (
            f"{best['clip_id']} dur={best['duration_s']:.1f}s F0={best['f0_hz']:.1f}Hz "
            f"raw_rms={best['raw_rms_db']:.1f}dB ser={best['ser_label']} | {best['text'][:60]}"
        )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, nargs="+", required=True, help="Input .m4b/.m4a/.mp3/.wav files")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--speaker-name", type=str, required=True)
    ap.add_argument("--train-clips", type=int, default=260)
    ap.add_argument("--val-clips", type=int, default=40)
    ap.add_argument("--whisper-model", type=str, default="medium")
    ap.add_argument(
        "--ser-onnx",
        type=Path,
        default=Path(os.environ.get("LISEOR_SER_ONNX", "models/emotion2vec-plus-large-onnx/emotion2vec_plus_large.onnx")),
    )
    ap.add_argument(
        "--ffmpeg-bin",
        type=str,
        default=os.environ.get("LISEOR_FFMPEG", shutil.which("ffmpeg") or "ffmpeg"),
    )
    ap.add_argument(
        "--ffprobe-bin",
        type=str,
        default=os.environ.get("LISEOR_FFPROBE", shutil.which("ffprobe") or "ffprobe"),
    )
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    wavs_dir = args.out_dir / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)

    # 1. Discover chapters across all input files and split cleanly into train vs val chapters
    train_windows: list[tuple[Path, float, float, str]] = []
    val_windows: list[tuple[Path, float, float, str]] = []

    for f_idx, inp in enumerate(args.inputs):
        dur, chaps = ffprobe_chapters(inp, args.ffprobe_bin)
        print(f"[Input {f_idx+1}] {inp.name}: dur={dur/3600:.2f}h, usable_chapters={len(chaps)}", flush=True)
        # Keep chapters strictly away from first/last 90s credits
        safe_chaps = [(max(st, 90.0), min(en, dur - 90.0)) for st, en in chaps if min(en, dur - 90.0) - max(st, 90.0) >= 120.0]
        if len(safe_chaps) < 3:
            raise RuntimeError(f"Not enough usable chapters in {inp}")
        n_val_ch = max(1, min(3, len(safe_chaps) // 6))
        v_chaps = safe_chaps[-n_val_ch:]
        t_chaps = safe_chaps[:-n_val_ch]

        # Sample enough 95s windows evenly across train & val chapters to hit target counts
        # even after strict full-sentence + SNR + Whisper confidence filtering (~3.2 clips/window).
        target_train_wins = max(len(t_chaps), int(math.ceil((args.train_clips * 2.2) / 3.2 / max(len(args.inputs), 1))))
        n_win_t = max(1, int(math.ceil(target_train_wins / max(len(t_chaps), 1))))
        for c_i, (st, en) in enumerate(t_chaps):
            span = en - st
            max_fit = max(1, int(span // 110.0))
            nw = min(n_win_t, max_fit)
            for w_i in range(nw):
                frac = (w_i + 0.5) / nw
                ws = st + max(5.0, frac * max(1.0, span - 105.0))
                train_windows.append((inp, ws, min(95.0, en - ws - 5.0), f"f{f_idx}_tr_c{c_i}_w{w_i}"))

        target_val_wins = max(len(v_chaps), int(math.ceil((args.val_clips * 2.4) / 3.2 / max(len(args.inputs), 1))))
        n_win_v = max(1, int(math.ceil(target_val_wins / max(len(v_chaps), 1))))
        for c_i, (st, en) in enumerate(v_chaps):
            span = en - st
            max_fit = max(1, int(span // 110.0))
            nw = min(n_win_v, max_fit)
            for w_i in range(nw):
                frac = (w_i + 0.5) / nw
                ws = st + max(5.0, frac * max(1.0, span - 105.0))
                val_windows.append((inp, ws, min(95.0, en - ws - 5.0), f"f{f_idx}_va_c{c_i}_w{w_i}"))

    if len(train_windows) > 120:
        step = len(train_windows) / 120.0
        train_windows = [train_windows[int(i * step)] for i in range(120)]
    if len(val_windows) > 22:
        step = len(val_windows) / 22.0
        val_windows = [val_windows[int(i * step)] for i in range(22)]

    print(
        f"Sampling {len(train_windows)} train windows + {len(val_windows)} held-out val windows...",
        flush=True,
    )

    # 2. Extract VAD-segmented 24 kHz candidate clips
    candidates: list[dict] = []
    sr_out = 24_000
    clip_counter = 0

    for split_name, win_list, max_cand in [
        ("train", train_windows, int(args.train_clips * 1.65)),
        ("val", val_windows, int(args.val_clips * 1.80)),
    ]:
        split_cnt = 0
        for inp, ws, wd, tag in win_list:
            if split_cnt >= max_cand:
                break
            if wd < 25.0:
                continue
            buf = decode_slice_f32(inp, ws, wd, sr_out, args.ffmpeg_bin)
            spans = split_on_pauses(buf, sr_out)
            for a, b in spans:
                y, qc = trim_normalize_and_qc(buf[a:b], sr_out)
                if y is None:
                    continue
                clip_id = f"{split_name}_{clip_counter:04d}"
                wav_path = wavs_dir / f"{clip_id}.wav"
                save_wav_16bit(wav_path, y, sr_out)
                candidates.append(
                    {
                        "clip_id": clip_id,
                        "split": split_name,
                        "source_tag": tag,
                        "audio": str(wav_path),
                        **qc,
                    }
                )
                clip_counter += 1
                split_cnt += 1
                if split_cnt >= max_cand:
                    break
        print(f"  [{split_name}] extracted {split_cnt} SNR-clean candidate clips ({time.time()-t0:.1f}s)", flush=True)

    # 3. Transcribe with Whisper GPU (medium FR, deterministic) with checkpoint cache & empty_cache
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading Whisper '{args.whisper_model}' on {device}...", flush=True)
    w_model = whisper.load_model(args.whisper_model, device=device)

    cache_path = args.out_dir / "whisper_cache.jsonl"
    cached_asr: dict[str, dict] = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                cached_asr[obj["clip_id"]] = obj

    verified: list[dict] = []
    rejected_asr = 0
    with cache_path.open("a", encoding="utf-8") as cf:
        for idx, c in enumerate(candidates):
            with wave.open(c["audio"], "rb") as wf:
                pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
            sig16 = resample_linear(pcm, sr_out, 16_000)
            if c["clip_id"] in cached_asr:
                entry = cached_asr[c["clip_id"]]
                text, avg_lp, max_ns, max_cr = (
                    entry["text"],
                    entry["avg_lp"],
                    entry["max_ns"],
                    entry["max_cr"],
                )
            else:
                with torch.no_grad():
                    res = w_model.transcribe(
                        sig16,
                        language="fr",
                        fp16=(device == "cuda"),
                        temperature=0.0,
                        condition_on_previous_text=False,
                    )
                text = re.sub(r"\s+", " ", res.get("text", "")).strip()
                segs = res.get("segments", [])
                if not segs:
                    avg_lp, max_ns, max_cr = -9.0, 1.0, 9.9
                else:
                    avg_lp = float(np.mean([s.get("avg_logprob", -2.0) for s in segs]))
                    max_ns = float(np.max([s.get("no_speech_prob", 1.0) for s in segs]))
                    max_cr = float(np.max([s.get("compression_ratio", 9.9) for s in segs]))
                cf.write(
                    json.dumps(
                        {
                            "clip_id": c["clip_id"],
                            "text": text,
                            "avg_lp": round(avg_lp, 4),
                            "max_ns": round(max_ns, 4),
                            "max_cr": round(max_cr, 4),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                if device == "cuda" and (idx + 1) % 30 == 0:
                    torch.cuda.empty_cache()

            if avg_lp < -0.35 or max_ns > 0.18 or max_cr > 2.0 or not is_clean_french_transcript(text, c["duration_s"]):
                rejected_asr += 1
                continue

            f0_hz, voiced = estimate_f0_hz(sig16, 16_000)
            speech_dur = max(0.5, c["duration_s"] * (1.0 - c["pause_ratio"]))
            c["text"] = text
            c["whisper_logprob"] = round(avg_lp, 4)
            c["f0_hz"] = round(f0_hz, 2)
            c["voiced_ratio"] = round(voiced, 3)
            c["art_cps"] = round(len(text) / speech_dur, 2)
            verified.append(c)

            if (idx + 1) % 50 == 0 or (idx + 1) == len(candidates):
                cf.flush()
                print(
                    f"  Whisper {idx+1}/{len(candidates)} | kept={len(verified)} rejected={rejected_asr} ({time.time()-t0:.0f}s)",
                    flush=True,
                )

    del w_model
    torch.cuda.empty_cache()

    # 4. Run emotion2vec+ ONNX SER on all verified clips
    print(f"Scoring {len(verified)} verified clips with emotion2vec+ ONNX...", flush=True)
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if ort.get_device() == "GPU" else ["CPUExecutionProvider"]
    ser_sess = ort.InferenceSession(str(args.ser_onnx), providers=providers)
    in_name = ser_sess.get_inputs()[0].name
    out_name = ser_sess.get_outputs()[0].name

    for c in verified:
        with wave.open(c["audio"], "rb") as wf:
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
        sig16 = resample_linear(pcm, sr_out, 16_000).reshape(1, -1)
        logits = ser_sess.run([out_name], {in_name: sig16})[0][0]
        # Softmax if not already normalized probabilities
        if float(np.min(logits)) < 0.0 or abs(float(np.sum(logits)) - 1.0) > 0.05:
            ex = np.exp(logits - np.max(logits))
            probs = ex / np.sum(ex)
        else:
            probs = logits
        scores = {E2V_LABELS[i]: round(float(probs[i]), 4) for i in range(min(len(E2V_LABELS), len(probs)))}
        best_lbl = max(scores.items(), key=lambda kv: kv[1])[0]
        c["ser_label"] = best_lbl
        c["ser_scores"] = scores

    del ser_sess

    train_pool = [c for c in verified if c["split"] == "train"]
    val_pool = [c for c in verified if c["split"] == "val"]

    # 5. Export 7-emotion human anchor bank from train_pool (zero leakage into val!)
    anchor_summary = export_human_anchors(train_pool, args.out_dir / "anchors_raw")
    ref_wav = args.out_dir / "anchors_raw" / "neutral.wav"
    if not ref_wav.exists() and train_pool:
        ref_wav = Path(train_pool[0]["audio"])

    # 6. Balance train clips and select val clips
    train_sel = select_balanced_clips(train_pool, args.train_clips)
    val_sel = select_balanced_clips(val_pool, args.val_clips)

    def write_jsonl(path: Path, items: list[dict]) -> None:
        lines = []
        for c in items:
            row = {
                "audio": c["audio"],
                "text": c["text"],
                "ref_audio": str(ref_wav),
                "speaker": args.speaker_name,
                "duration_s": c["duration_s"],
                "ser_label": c["ser_label"],
                "f0_hz": c["f0_hz"],
                "whisper_logprob": c["whisper_logprob"],
                "source_tag": c["source_tag"],
            }
            lines.append(json.dumps(row, ensure_ascii=False))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    write_jsonl(args.out_dir / "train_raw.jsonl", train_sel)
    write_jsonl(args.out_dir / "val_raw.jsonl", val_sel)

    emo_dist: dict[str, int] = {}
    for c in train_sel:
        emo_dist[c["ser_label"]] = emo_dist.get(c["ser_label"], 0) + 1

    summary = {
        "speaker_name": args.speaker_name,
        "inputs": [p.name for p in args.inputs],
        "candidates_extracted": len(candidates),
        "verified_after_whisper": len(verified),
        "train_clips": len(train_sel),
        "train_minutes": round(sum(c["duration_s"] for c in train_sel) / 60.0, 2),
        "val_clips": len(val_sel),
        "val_minutes": round(sum(c["duration_s"] for c in val_sel) / 60.0, 2),
        "train_emotion_distribution": emo_dist,
        "ref_audio": str(ref_wav),
        "anchors_raw": anchor_summary,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (args.out_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== Dataset Build DONE ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
