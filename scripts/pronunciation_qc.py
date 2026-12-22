"""Automatic French Pronunciation QC Gate using local Whisper (`base` on CUDA).

Checks every rendered block WAV in `--clips-dir` against its exact French text in `blocks.json`,
computing normalized French character error rate (CER) to catch pronunciation glitches
(e.g. `"cylindre"`, `"incandescent"`, `"observée"`) automatically before stitching!
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import unicodedata

import torch
import whisper


def norm_fr(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks-json", type=Path, required=True)
    ap.add_argument("--clips-dir", type=Path, required=True)
    ap.add_argument("--model", type=str, default="base")
    ap.add_argument("--max-cer", type=float, default=0.18)
    ap.add_argument("--purge-failed", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = whisper.load_model(args.model, device=device)
    blocks = json.loads(args.blocks_json.read_text(encoding="utf-8"))

    print(f"=== French Pronunciation QC Gate (whisper-{args.model} on {device}, max_cer={args.max_cer:.0%}) ===")
    failed = []
    cers = []
    for blk in blocks:
        wav_path = args.clips_dir / f"block_{blk['block_id']:04d}.wav"
        if not wav_path.exists():
            continue
        res = model.transcribe(str(wav_path), language="fr", fp16=(device == "cuda"))
        hyp = norm_fr(res["text"])
        ref = norm_fr(blk["text"])
        cer = levenshtein(ref, hyp) / max(len(ref), 1)
        cers.append(cer)
        status = "PASS" if cer <= args.max_cer else "FAIL"
        if status == "FAIL":
            failed.append((blk["block_id"], cer, ref, hyp, wav_path))
        print(f"  B{blk['block_id']:02d} CER={cer*100:4.1f}% [{status}] | ref='{ref[:48]}' | hyp='{hyp[:48]}'")

    mean_cer = (sum(cers) / len(cers)) if cers else 0.0
    print(f"Summary: {len(cers)-len(failed)}/{len(cers)} PASS (mean CER={mean_cer*100:.1f}%)")
    if failed and args.purge_failed:
        for bid, cer, _, _, wp in failed:
            print(f"  Purging B{bid:02d} (CER={cer*100:.1f}%) for automatic retry -> {wp.name}")
            wp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
