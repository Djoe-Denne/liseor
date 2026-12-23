"""ECAPA-TDNN Speaker Authentication + Qwen3-TTS 12Hz Audio Code Preparation.

Runs inside `qwen3_lora_venv`:
1. Loads `Qwen3-TTS-12Hz-1.7B-Base`'s built-in `speaker_encoder` (`ECAPA-TDNN`) to compute
   every clip's voice embedding, derives the narrator's normalized centroid, and rejects any
   clip whose cosine similarity drops below `--min-cosine` (default `0.72`) — eliminating
   jingles, editorial credits, or guest voices automatically.
2. Encodes authenticated `train_raw.jsonl` and `val_raw.jsonl` into `12 Hz` discrete speech
   codec tokens (`audio_codes`) via `Qwen3TTSTokenizer` -> `train_with_codes.jsonl` and
   `val_with_codes.jsonl`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import librosa
import numpy as np
import soundfile as sf
import torch


def load_24k_mono(path: str) -> np.ndarray:
    wav, sr = sf.read(path, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 24_000:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=24_000)
    return wav.astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen-repo", type=Path, required=True)
    ap.add_argument("--base-model-path", type=Path, required=True)
    ap.add_argument("--tokenizer-path", type=Path, required=True)
    ap.add_argument("--dataset-dir", type=Path, required=True)
    ap.add_argument("--min-cosine", type=float, default=0.72)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    t0 = time.time()
    sys.path.insert(0, str(args.qwen_repo))
    from qwen_tts import Qwen3TTSTokenizer
    from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel

    train_in = args.dataset_dir / "train_raw.jsonl"
    val_in = args.dataset_dir / "val_raw.jsonl"
    train_rows = [json.loads(l) for l in train_in.read_text(encoding="utf-8").splitlines() if l.strip()]
    val_rows = (
        [json.loads(l) for l in val_in.read_text(encoding="utf-8").splitlines() if l.strip()]
        if val_in.exists()
        else []
    )
    all_rows = train_rows + val_rows
    print(
        f"[PrepareCodes] Authenticating {len(train_rows)} train + {len(val_rows)} val clips via ECAPA-TDNN...",
        flush=True,
    )

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # 1. ECAPA-TDNN speaker identity gate using Qwen3-TTS's built-in speaker_encoder
    qwen = Qwen3TTSModel.from_pretrained(
        str(args.base_model_path),
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model = qwen.model.to(device)
    model.eval()

    embeddings: list[np.ndarray] = []
    with torch.no_grad():
        for row in all_rows:
            wav = load_24k_mono(row["audio"])
            emb = model.extract_speaker_embedding(audio=wav, sr=24_000)
            v = emb.detach().float().cpu().numpy().reshape(-1)
            v = v / (np.linalg.norm(v) + 1e-9)
            embeddings.append(v)

    # Centroid from train split only
    train_embs = np.stack(embeddings[: len(train_rows)], axis=0)
    centroid = train_embs.mean(axis=0)
    centroid = centroid / (np.linalg.norm(centroid) + 1e-9)

    cosines = [float(np.dot(e, centroid)) for e in embeddings]
    keep_train: list[dict] = []
    keep_val: list[dict] = []
    rej_train = 0
    rej_val = 0
    for idx, (row, cos) in enumerate(zip(all_rows, cosines)):
        row["ecapa_cosine"] = round(cos, 4)
        if idx < len(train_rows):
            if cos >= args.min_cosine:
                keep_train.append(row)
            else:
                rej_train += 1
        else:
            if cos >= args.min_cosine:
                keep_val.append(row)
            else:
                rej_val += 1

    print(
        f"  ECAPA-TDNN gate (cos >= {args.min_cosine:.2f}): "
        f"median={np.median(cosines):.3f}, p05={np.percentile(cosines, 5):.3f}, min={min(cosines):.3f} | "
        f"train kept={len(keep_train)} (rej={rej_train}), val kept={len(keep_val)} (rej={rej_val})",
        flush=True,
    )

    del model, qwen
    torch.cuda.empty_cache()

    # 2. Encode 12 Hz discrete audio codes with Qwen3TTSTokenizer
    print(f"Encoding 12Hz speech codes via {args.tokenizer_path}...", flush=True)
    tok = Qwen3TTSTokenizer.from_pretrained(str(args.tokenizer_path), device_map="cuda:0")

    def encode_and_save(rows: list[dict], out_path: Path) -> None:
        out_lines: list[str] = []
        for i in range(0, len(rows), args.batch_size):
            batch = rows[i : i + args.batch_size]
            paths = [r["audio"] for r in batch]
            res = tok.encode(paths)
            for code, row in zip(res.audio_codes, batch):
                row["audio_codes"] = code.cpu().tolist()
                out_lines.append(json.dumps(row, ensure_ascii=False))
        out_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")

    encode_and_save(keep_train, args.dataset_dir / "train_with_codes.jsonl")
    if keep_val:
        encode_and_save(keep_val, args.dataset_dir / "val_with_codes.jsonl")

    print(
        f"[PrepareCodes] DONE in {time.time()-t0:.1f}s -> "
        f"{len(keep_train)} train + {len(keep_val)} val coded clips",
        flush=True,
    )


if __name__ == "__main__":
    main()
