"""Phase 1 LoRA Distillation Dataset Builder (0 VRAM, pure HTTP via gemini-3.8-flash-lite-tts).

Builds a ~20-25 minute studio-grade French literary audiobook dataset from *La Guerre des Mondes*
Chapters 1, 3, 4, 5, 6 (keeping Chapter 2 100% HELD OUT for honest evaluation against C4/A7!).

Each clip is 1-3 cohesive sentences (~5-11s, 85-185 chars) with:
- Exact verbatim French text (zero ASR alignment truncation errors!)
- Explicit inline style prefix tag (`[neutral]`, `[ominous]`, `[tense]`, `[panicked]`, `[casual]`,
  `[whisper]`, `[aside]`) so the fine-tuned Qwen3-TTS LoRA learns BOTH locked French literary
  timbre/diction (e-muets, liaisons) AND native obedience to inline acting tags!
- Automatic 429 rate-limit backoff + full `--resume` caching + duration/RMS sanity QC.
- Outputs `train_raw.jsonl` in exact `QwenLM/Qwen3-TTS/finetuning/prepare_data.py` format!
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
from pathlib import Path
import re
import time
import urllib.error
import urllib.request
import wave

import numpy as np


def load_api_key(env_file: Path) -> str:
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip() == "GEMINI_API_KEY":
            return v.strip().strip('"').strip("'")
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("GEMINI_API_KEY not found")
    return key


def sanitize_fr(text: str) -> str:
    t = text.replace("\r\n", "\n").replace("\r", "\n")
    t = re.sub(r"\s+", " ", t).strip()
    t = t.replace("--", " — ").replace("  ", " ")
    return t


def split_into_training_clips(chapter_files: list[Path], max_clips: int) -> list[dict]:
    """Segment held-in chapters into clean 80-190 char clips and assign balanced acting tags."""
    raw_units: list[tuple[str, str]] = []
    for p in chapter_files:
        txt = p.read_text(encoding="utf-8")
        paras = [sanitize_fr(x) for x in re.split(r"\n\s*\n", txt) if sanitize_fr(x)]
        # Skip chapter header lines
        for para in paras[1:]:
            if len(para) < 25:
                continue
            # Split into sentences cleanly while preserving punctuation
            sents = [s.strip() for s in re.split(r"(?<=[.!?»])\s+", para) if s.strip()]
            buf = ""
            for s in sents:
                if not buf:
                    buf = s
                elif len(buf) + 1 + len(s) <= 185:
                    buf = f"{buf} {s}"
                else:
                    if 65 <= len(buf) <= 230:
                        raw_units.append((p.stem, buf))
                    buf = s
            if 65 <= len(buf) <= 230:
                raw_units.append((p.stem, buf))

    # Classify each unit into balanced pro-narration buckets
    buckets: dict[str, list[tuple[str, str]]] = {
        "neutral": [],
        "ominous": [],
        "tense": [],
        "panicked": [],
        "casual": [],
        "aside": [],
        "whisper": [],
    }
    for ch, txt in raw_units:
        low = txt.lower()
        has_quote = "«" in txt or '"' in txt or "—" in txt[:3] or "cria" in low or "dit-" in low or "fit-" in low
        has_aside = " — " in txt and txt.count(" — ") >= 2
        if has_aside:
            buckets["aside"].append((ch, txt))
        elif any(k in low for k in ("terreur", "horreur", "effroi", "panique", "mon dieu", "ciel!", "sauvez", "fuyez", "flamme", "feu", "cria")):
            buckets["panicked"].append((ch, txt))
        elif any(k in low for k in ("chuchot", "basse voix", "murmur", "silence", "immobile", "sombre", "nuit", "étrange", "mystère", "sinistre", "lueur", "ombre")):
            if any(k in low for k in ("chuchot", "basse voix", "murmur")):
                buckets["whisper"].append((ch, txt))
            else:
                buckets["ominous"].append((ch, txt))
        elif "!" in txt or any(k in low for k in ("soudain", "tout à coup", "courut", "courir", "alarme", "danger", "bruit", "explosion", "choc", "foule")):
            buckets["tense"].append((ch, txt))
        elif has_quote or "?" in txt:
            buckets["casual"].append((ch, txt))
        else:
            buckets["neutral"].append((ch, txt))

    # Target balanced literary audiobook mix totaling `max_clips` (~150 clips -> ~22 min)
    quotas = {
        "neutral": int(max_clips * 0.36),
        "tense": int(max_clips * 0.18),
        "ominous": int(max_clips * 0.14),
        "panicked": int(max_clips * 0.12),
        "casual": int(max_clips * 0.10),
        "aside": int(max_clips * 0.06),
        "whisper": max_clips,  # fill remainder from whisper/neutral
    }

    selected: list[dict] = []
    used: set[str] = set()
    for tag in ("aside", "whisper", "panicked", "ominous", "tense", "casual", "neutral"):
        q = quotas[tag] if tag != "whisper" else max(8, int(max_clips * 0.05))
        pool = buckets[tag]
        step = max(1, len(pool) // max(q, 1))
        taken = 0
        for ch, txt in pool[::step]:
            if txt in used:
                continue
            used.add(txt)
            selected.append({"chapter": ch, "tag": tag, "text": txt})
            taken += 1
            if taken >= q or len(selected) >= max_clips:
                break

    # Top up from neutral/tense if under max_clips
    for tag in ("neutral", "tense", "ominous"):
        for ch, txt in buckets[tag]:
            if len(selected) >= max_clips:
                break
            if txt not in used:
                used.add(txt)
                selected.append({"chapter": ch, "tag": tag, "text": txt})

    return selected[:max_clips]


TAG_TO_GEMINI_CUE = {
    "neutral": "calm measured literary French audiobook narration, natural steady pace, warm clear diction",
    "ominous": "slow heavy ominous awe and creeping suspense, deliberate weighted literary pacing with dramatic beats",
    "tense": "tense focused dramatic urgency, brisk engaging storytelling pace, alert vocal tension",
    "panicked": "raw breathless panic and alarm, urgent shaken anxious delivery, heightened fearful pitch",
    "casual": "calm casual conversational everyday French tone, relaxed natural delivery",
    "whisper": "soft hushed intimate whisper close to microphone, quiet restrained breath",
    "aside": "calm literary narration with slightly lower faster understated parenthetical aside on the em-dash clause",
}


def decode_wav_bytes(data: bytes) -> tuple[np.ndarray, int]:
    if len(data) >= 44 and data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        sr = int.from_bytes(data[24:28], "little")
        pos = 12
        while pos + 8 <= len(data):
            cid = data[pos : pos + 4]
            csz = int.from_bytes(data[pos + 4 : pos + 8], "little")
            if cid == b"data":
                pcm = data[pos + 8 : pos + 8 + csz]
                return np.frombuffer(pcm, dtype="<i2").astype(np.float64) / 32768.0, sr
            pos += 8 + csz + (csz & 1)
    return np.frombuffer(data, dtype="<i2").astype(np.float64) / 32768.0, 24_000


def trim_and_save_24k(samples: np.ndarray, sr: int, path: Path, target_db: float = -20.0) -> float:
    thr = 10.0 ** (-42.0 / 20.0)
    nz = np.where(np.abs(samples) >= thr)[0]
    if len(nz) > 0:
        pad = int(sr * 0.04)
        samples = samples[max(0, nz[0] - pad) : min(len(samples), nz[-1] + pad)]
    rms = math.sqrt(float(np.mean(samples * samples)) + 1e-12)
    target = 10.0 ** (target_db / 20.0)
    peak = float(np.max(np.abs(samples))) if len(samples) else 1.0
    gain = min(target / max(rms, 1e-9), 0.90 / max(peak, 1e-9))
    y = np.clip(samples * gain, -1.0, 1.0)
    fade = min(int(sr * 0.006), len(y) // 4)
    if fade > 0:
        r = np.linspace(0.0, 1.0, fade)
        y[:fade] *= r
        y[-fade:] *= r[::-1]
    pcm = np.clip(np.round(y * 32767.0), -32768, 32767).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return len(y) / sr


def synthesize_gemini(api_key: str, model: str, voice: str, prompt_text: str) -> tuple[np.ndarray, int]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = json.dumps({
        "contents": [{"role": "user", "parts": [{"text": prompt_text}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {
                "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}},
                "languageCode": "fr-FR",
            },
        },
    }).encode("utf-8")

    for attempt in range(6):
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
            b64 = obj["candidates"][0]["content"]["parts"][0]["inlineData"]["data"]
            raw = base64.b64decode(b64)
            return decode_wav_bytes(raw)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 503) and attempt < 5:
                wait_s = 12 + attempt * 8
                print(f"    [HTTP {e.code}] retry {attempt+1}/5 after {wait_s}s...", flush=True)
                time.sleep(wait_s)
                continue
            raise
    raise RuntimeError("Exhausted Gemini TTS retries")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chapters-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--ref-wav", type=Path, required=True)
    ap.add_argument("--env-file", type=Path, required=True)
    ap.add_argument("--model", type=str, default="gemini-3.8-flash-lite-tts")
    ap.add_argument("--voice", type=str, default="Charon")
    ap.add_argument("--max-clips", type=int, default=140)
    ap.add_argument("--min-delay-s", type=float, default=1.2)
    ap.add_argument("--cached-only", action="store_true", help="Emit train_raw.jsonl from already-cached WAVs without making API calls")
    args = ap.parse_args()

    api_key = "" if args.cached_only else load_api_key(args.env_file)
    # Strictly hold out Chapter 2 (`ch02_fr.txt`) for honest unseen validation!
    ch_files = [
        args.chapters_dir / f"ch{c:02d}_fr.txt"
        for c in (1, 3, 4, 5, 6, 7)
        if (args.chapters_dir / f"ch{c:02d}_fr.txt").exists()
    ]
    clips = split_into_training_clips(ch_files, args.max_clips)

    tag_counts: dict[str, int] = {}
    for c in clips:
        tag_counts[c["tag"]] = tag_counts.get(c["tag"], 0) + 1
    print(f"Prepared {len(clips)} held-in training clips (Ch2 100% HELD OUT): {tag_counts}", flush=True)

    wavs_dir = args.out_dir / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)
    # Copy single fixed ref_audio into dataset root (official Qwen3-TTS recommendation!)
    ref_dst = args.out_dir / "ref_charon_neutral.wav"
    if not ref_dst.exists():
        ref_dst.write_bytes(args.ref_wav.read_bytes())

    jsonl_entries = []
    total_dur = 0.0
    skipped = 0
    t_start = time.time()

    for idx, item in enumerate(clips):
        wav_path = wavs_dir / f"utt_{idx:04d}_{item['tag']}.wav"
        tag = item["tag"]
        txt = item["text"]
        alnum = sum(c.isalnum() for c in txt)

        if wav_path.exists() and wav_path.stat().st_size > 4096:
            with wave.open(str(wav_path), "rb") as wf:
                dur = wf.getnframes() / wf.getframerate()
            cached = True
        elif args.cached_only:
            continue
        else:
            cue = TAG_TO_GEMINI_CUE[tag]
            prompt = f"[{cue}] {txt}"
            t0 = time.time()
            samples, sr = synthesize_gemini(api_key, args.model, args.voice, prompt)
            tdb = -22.5 if tag == "whisper" else (-18.8 if tag == "panicked" else -20.0)
            dur = trim_and_save_24k(samples, sr, wav_path, target_db=tdb)
            cached = False
            elapsed = time.time() - t0
            if elapsed < args.min_delay_s:
                time.sleep(args.min_delay_s - elapsed)

        # Duration sanity QC: reject runaway/truncated clips (normal French: 7..28 gross car/s)
        cps = alnum / max(dur, 0.1)
        if dur < 1.8 or dur > 18.0 or cps < 6.5 or cps > 29.0:
            skipped += 1
            print(f"  [SKIP {idx+1:03d}/{len(clips)}] {tag:<8s} dur={dur:4.1f}s cps={cps:4.1f} (sanity fail)", flush=True)
            continue

        total_dur += dur
        # Embed explicit inline style tag into training text so LoRA learns tag-conditioned acting!
        jsonl_entries.append({
            "audio": str(wav_path.resolve()),
            "text": f"[{tag}] {txt}",
            "raw_text": txt,
            "tag": tag,
            "chapter": item["chapter"],
            "duration_s": round(dur, 2),
            "ref_audio": str(ref_dst.resolve()),
        })
        if (idx + 1) % 10 == 0 or idx + 1 == len(clips) or not cached:
            print(
                f"  [{idx+1:03d}/{len(clips)}] {tag:<8s} | {dur:4.1f}s ({cps:4.1f} car/s) | "
                f"tot={total_dur/60:4.1f}m | {'CACHED' if cached else 'LIVE  '} | {txt[:46]}",
                flush=True,
            )

    raw_jsonl = args.out_dir / "train_raw.jsonl"
    with open(raw_jsonl, "w", encoding="utf-8") as f:
        for row in jsonl_entries:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        f"\nDATASET DONE: {len(jsonl_entries)} clean clips ({total_dur/60:.1f} min, {skipped} skipped) "
        f"in {time.time()-t_start:.1f}s -> {raw_jsonl}",
        flush=True,
    )


if __name__ == "__main__":
    main()
