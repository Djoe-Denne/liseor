"""100%-coverage CTC Forced Alignment (`torchaudio.pipelines.MMS_FA`) & Micro-Prosody Forensics:
Cloud (Gemini) vs Local (Qwen3-TTS).

Performs exact Viterbi CTC forced alignment on EVERY French word (zero dropped words!) with
20 ms frame resolution, refined by 10 ms acoustic RMS valley detection and YIN-like F0 tracking.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata
import wave
from pathlib import Path

import numpy as np
import torch
import torchaudio


def to_mms_word(w: str) -> str:
    s = unicodedata.normalize("NFKD", w.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.replace("œ", "oe").replace("æ", "ae")
    return re.sub(r"[^a-z]", "", s)


def load_wav_mono(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    return x, sr


def frame_rms_db(x: np.ndarray, sr: int, hop_ms: float = 10.0) -> tuple[np.ndarray, float]:
    hop = max(1, int(sr * hop_ms / 1000.0))
    n_f = len(x) // hop
    frames = x[: n_f * hop].reshape(n_f, hop)
    rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    return 20.0 * np.log10(rms), hop / sr


def track_f0_hz(x: np.ndarray, sr: int, hop_ms: float = 15.0) -> tuple[np.ndarray, np.ndarray]:
    win = int(sr * 0.040)
    hop = int(sr * hop_ms / 1000.0)
    min_lag = int(sr / 360.0)
    max_lag = int(sr / 58.0)
    times, f0s = [], []
    for i in range(0, max(0, len(x) - win), hop):
        seg = x[i : i + win]
        if np.sqrt(np.mean(seg**2) + 1e-12) < 0.015:
            times.append(i / sr)
            f0s.append(np.nan)
            continue
        seg = seg - np.mean(seg)
        ac = np.correlate(seg, seg, mode="full")[win - 1 :]
        ac0 = ac[0] + 1e-12
        sub = ac[min_lag:max_lag]
        k = int(np.argmax(sub))
        times.append(i / sr)
        f0s.append(sr / (min_lag + k) if sub[k] / ac0 > 0.48 else np.nan)
    return np.array(times), np.array(f0s)


def measure_acoustic_gap_ms(
    rms_db: np.ndarray,
    hop_s: float,
    t_end: float,
    t_next_start: float,
    silence_thresh_db: float = -38.0,
) -> float:
    lo_t = max(0.0, min(t_end, t_next_start) - 0.06)
    hi_t = max(t_end, t_next_start) + 0.06
    i0 = max(0, int(lo_t / hop_s))
    i1 = min(len(rms_db), int(hi_t / hop_s) + 1)
    if i1 <= i0:
        return max(0.0, (t_next_start - t_end) * 1000.0)
    seg = rms_db[i0:i1] < silence_thresh_db
    best = cur = 0
    for v in seg:
        if v:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best * hop_s * 1000.0


@dataclass
class AlignedToken:
    raw: str
    norm: str
    punct_after: str
    start_s: float
    end_s: float
    dur_ms: float
    gap_after_ms: float
    ctc_gap_ms: float
    f0_med_hz: float
    f0_end_slope_st: float
    rms_db: float


def align_mms_fa(
    bundle,
    model,
    tokenizer,
    aligner,
    wav_path: Path,
    ref_text: str,
    device: str,
) -> tuple[list[AlignedToken], dict]:
    x, sr = load_wav_mono(wav_path)
    rms_arr, hop_s = frame_rms_db(x, sr, 10.0)
    f0_t, f0_hz = track_f0_hz(x, sr, 15.0)
    valid_f0 = f0_hz[~np.isnan(f0_hz)]
    global_med_f0 = float(np.median(valid_f0)) if len(valid_f0) else 100.0

    wav_t = torch.from_numpy(x).unsqueeze(0)
    if sr != bundle.sample_rate:
        wav_t = torchaudio.functional.resample(wav_t, sr, bundle.sample_rate)
    wav_t = wav_t.to(device)

    raw_tokens = [t for t in re.split(r"\s+", ref_text.strip()) if to_mms_word(t)]
    mms_words = [to_mms_word(t) for t in raw_tokens]

    with torch.inference_mode():
        emission, _ = model(wav_t)
    tokens = tokenizer(mms_words)
    word_spans = aligner(emission[0].cpu(), tokens)

    # Frame-to-second scale
    ratio = (len(x) / sr) / emission.shape[1]

    def word_prosody(st: float, en: float) -> tuple[float, float, float]:
        mask = (f0_t >= st) & (f0_t <= en) & (~np.isnan(f0_hz))
        wf = f0_hz[mask]
        if len(wf) >= 2:
            med = float(np.median(wf))
            half = max(1, len(wf) // 2)
            slope = float(12.0 * np.log2(np.median(wf[half:]) / max(1e-3, np.median(wf[:half]))))
        elif len(wf) == 1:
            med, slope = float(wf[0]), 0.0
        else:
            med, slope = np.nan, 0.0
        r0 = max(0, int(st / hop_s))
        r1 = min(len(rms_arr), int(en / hop_s) + 1)
        wrms = float(np.median(rms_arr[r0:r1])) if r1 > r0 else -60.0
        return med, slope, wrms

    aligned: list[AlignedToken] = []
    for idx, (raw_tok, norm_tok, spans) in enumerate(zip(raw_tokens, mms_words, word_spans)):
        st = spans[0].start * ratio
        en = spans[-1].end * ratio
        if idx + 1 < len(word_spans):
            nxt_st = word_spans[idx + 1][0].start * ratio
            ctc_gap_ms = max(0.0, (nxt_st - en) * 1000.0)
            ac_gap_ms = measure_acoustic_gap_ms(rms_arr, hop_s, en, nxt_st)
        else:
            ctc_gap_ms = ac_gap_ms = 0.0
        m_p = re.search(r"([,;:.!?—]+)$", raw_tok)
        punct = m_p.group(1) if m_p else ""
        f0_m, f0_sl, w_rms = word_prosody(st, en)
        aligned.append(
            AlignedToken(
                raw=raw_tok,
                norm=norm_tok,
                punct_after=punct,
                start_s=st,
                end_s=en,
                dur_ms=max(10.0, (en - st) * 1000.0),
                gap_after_ms=ac_gap_ms,
                ctc_gap_ms=ctc_gap_ms,
                f0_med_hz=f0_m,
                f0_end_slope_st=f0_sl,
                rms_db=w_rms,
            )
        )

    valid_st = 12.0 * np.log2(valid_f0 / global_med_f0) if len(valid_f0) else np.array([0.0])
    w_rmss = [t.rms_db for t in aligned if t.rms_db > -45]
    speech_dur_s = sum(t.dur_ms for t in aligned) / 1000.0
    total_dur_s = len(x) / sr
    stats = {
        "total_dur_s": total_dur_s,
        "speech_dur_s": speech_dur_s,
        "pause_pct": (1.0 - speech_dur_s / max(total_dur_s, 1e-3)) * 100.0,
        "words": len(aligned),
        "f0_med_hz": global_med_f0,
        "f0_std_st": float(np.std(valid_st)),
        "f0_iqr_st": float(np.percentile(valid_st, 75) - np.percentile(valid_st, 25)),
        "f0_p90_p10_st": float(np.percentile(valid_st, 90) - np.percentile(valid_st, 10)),
        "word_rms_p90_p10_db": float(np.percentile(w_rmss, 90) - np.percentile(w_rmss, 10))
        if len(w_rmss) >= 4
        else 0.0,
    }
    return aligned, stats


def compare_pair(bundle, model, tokenizer, aligner, label: str, cloud_wav: Path, local_wav: Path, ref_text: str, device: str) -> None:
    print(f"\n==================== {label} ====================")
    c_toks, c_st = align_mms_fa(bundle, model, tokenizer, aligner, cloud_wav, ref_text, device)
    l_toks, l_st = align_mms_fa(bundle, model, tokenizer, aligner, local_wav, ref_text, device)

    print(
        f"  CLOUD : dur={c_st['total_dur_s']:.1f}s (speech={c_st['speech_dur_s']:.1f}s, pauses={c_st['pause_pct']:.0f}%) | "
        f"{c_st['words']} words | F0={c_st['f0_med_hz']:.1f}Hz (std={c_st['f0_std_st']:.2f}st, IQR={c_st['f0_iqr_st']:.2f}st, p90-p10={c_st['f0_p90_p10_st']:.2f}st) | "
        f"wordRMS spread={c_st['word_rms_p90_p10_db']:.1f}dB"
    )
    print(
        f"  LOCAL : dur={l_st['total_dur_s']:.1f}s (speech={l_st['speech_dur_s']:.1f}s, pauses={l_st['pause_pct']:.0f}%) | "
        f"{l_st['words']} words | F0={l_st['f0_med_hz']:.1f}Hz (std={l_st['f0_std_st']:.2f}st, IQR={l_st['f0_iqr_st']:.2f}st, p90-p10={l_st['f0_p90_p10_st']:.2f}st) | "
        f"wordRMS spread={l_st['word_rms_p90_p10_db']:.1f}dB"
    )

    punct_c = {"period": [], "comma": [], "none": []}
    punct_l = {"period": [], "comma": [], "none": []}
    cloud_more = []
    local_more = []

    for i in range(len(c_toks) - 1):
        ct, lt = c_toks[i], l_toks[i]
        nxt = c_toks[i + 1].raw
        pcat = (
            "period"
            if any(p in ct.punct_after for p in ".!?")
            else ("comma" if any(p in ct.punct_after for p in ",;:—") else "none")
        )
        cg = max(ct.gap_after_ms, ct.ctc_gap_ms)
        lg = max(lt.gap_after_ms, lt.ctc_gap_ms)
        punct_c[pcat].append(cg)
        punct_l[pcat].append(lg)
        diff = cg - lg
        if cg >= 90 and diff >= 80:
            cloud_more.append((diff, ct.raw, nxt, pcat, cg, lg))
        elif lg >= 90 and -diff >= 80:
            local_more.append((-diff, ct.raw, nxt, pcat, cg, lg))

    print("\n  --- Mean pause duration by syntactic boundary (100% of words) ---")
    for cat in ("period", "comma", "none"):
        mc = float(np.mean(punct_c[cat])) if punct_c[cat] else 0.0
        ml = float(np.mean(punct_l[cat])) if punct_l[cat] else 0.0
        nc = sum(v >= 90 for v in punct_c[cat])
        nl = sum(v >= 90 for v in punct_l[cat])
        print(
            f"    {cat:<7} (n={len(punct_c[cat]):2d}): CLOUD mean={mc:5.0f}ms ({nc:2d} >=90ms) | LOCAL mean={ml:5.0f}ms ({nl:2d} >=90ms)"
        )

    cloud_more.sort(reverse=True)
    print("\n  --- Pauses in GEMINI that LOCAL skipped/shortened (Δ >= 80ms) ---")
    for diff, w1, w2, pcat, cg, lg in cloud_more[:18]:
        print(f"    [{pcat:<6}] '{w1}' | '{w2}' -> Cloud={cg:4.0f}ms vs Local={lg:4.0f}ms (Δ={diff:+4.0f}ms)")

    local_more.sort(reverse=True)
    print("\n  --- Pauses in LOCAL where GEMINI flowed smoothly (Δ >= 80ms) ---")
    for diff, w1, w2, pcat, cg, lg in local_more[:12]:
        print(f"    [{pcat:<6}] '{w1}' | '{w2}' -> Cloud={cg:4.0f}ms vs Local={lg:4.0f}ms (Local +{diff:.0f}ms)")

    # Word emphasis (duration normalized by each clip's overall speech speed)
    rate_scale = c_st["speech_dur_s"] / max(l_st["speech_dur_s"], 1e-3)
    emph = []
    for ct, lt in zip(c_toks, l_toks):
        if len(ct.norm) < 4:
            continue
        rr = (ct.dur_ms / max(lt.dur_ms, 20.0)) / rate_scale
        if rr >= 1.32:
            cf = 12 * np.log2(ct.f0_med_hz / c_st["f0_med_hz"]) if not np.isnan(ct.f0_med_hz) else 0.0
            lf = 12 * np.log2(lt.f0_med_hz / l_st["f0_med_hz"]) if not np.isnan(lt.f0_med_hz) else 0.0
            emph.append((rr, ct.raw, ct.dur_ms, lt.dur_ms, cf, lf))
    emph.sort(key=lambda t: -t[0])
    print("\n  --- Key words GEMINI stretches for weight (rate-normalized >= 1.32x) ---")
    for rr, raw, cd, ld, cf, lf in emph[:12]:
        print(f"    '{raw:<18}' norm={rr:.2f}x | Cloud={cd:4.0f}ms ({cf:+4.1f}st) vs Local={ld:4.0f}ms ({lf:+4.1f}st)")

    # Intonation slope on commas vs periods
    for ptype, chars in [("comma/clause (,;—)", ",;—"), ("sentence end (.!?)", ".!?")]:
        c_sl = [t.f0_end_slope_st for t in c_toks if any(c in t.punct_after for c in chars)]
        l_sl = [t.f0_end_slope_st for t in l_toks if any(c in t.punct_after for c in chars)]
        if c_sl and l_sl:
            print(
                f"  Intonation slope on {ptype} (n={len(c_sl)}): CLOUD mean={np.mean(c_sl):+.2f}st (pos={sum(v>0 for v in c_sl)}/{len(c_sl)}) | "
                f"LOCAL mean={np.mean(l_sl):+.2f}st (pos={sum(v>0 for v in l_sl)}/{len(l_sl)})"
            )


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(
        description="Compare micro-prosody (pauses, intonation slopes, RMS) between reference and candidate WAVs via MMS_FA CTC forced alignment."
    )
    ap.add_argument("--label", type=str, default="Pair Comparison")
    ap.add_argument("--ref-wav", type=Path, required=True, help="Reference WAV (e.g. cloud studio render)")
    ap.add_argument("--cand-wav", type=Path, required=True, help="Candidate WAV (e.g. local Qwen3-TTS render)")
    ap.add_argument("--text-file", type=Path, required=True, help="Plain-text UTF-8 French transcript for both WAVs")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    bundle = torchaudio.pipelines.MMS_FA
    model = bundle.get_model(with_star=False).to(args.device)
    tokenizer = bundle.get_tokenizer()
    aligner = bundle.get_aligner()
    text = args.text_file.read_text(encoding="utf-8").strip()

    compare_pair(
        bundle,
        model,
        tokenizer,
        aligner,
        args.label,
        args.ref_wav,
        args.cand_wav,
        text,
        args.device,
    )


if __name__ == "__main__":
    main()
