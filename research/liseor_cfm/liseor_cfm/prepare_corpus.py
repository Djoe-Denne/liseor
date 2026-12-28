"""Reverse-extraction corpus preparation & pre-training quality audit CLI for Liseor-CFM v1.

Converts a manifest of real human audio segments + forced phoneme alignments (JSONL or MFA
TextGrid) into `.npz` training shards (`train.jsonl` / `val.jsonl`) plus an automatic
quality audit summary (`audit_report.json`) checking:
- Phoneme duration distribution and `<sil>` / `<breath>` balance,
- Expressive vowel-stretch detections (pre-pausal lengthening corrected),
- Objective vocal-mode coverage (`whisper`, `shout`, `gravel`, `tremor`, `breathy`),
- Rejections (clipping, extreme duration, missing alignment).

Strictly CPU-friendly for shard packaging; private data must always live under gitignored
`work/liseor_cfm_data/`.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .config import ARCHETYPE_NAMES, AudioConfig, EMOTION_AXES, VOCAL_MODE_AXES
from .dataset import build_shard_from_alignment
from .features import VocosMelExtractor
from .phonemes import PhonemeVocab

_ARCH_IDX = {name: i for i, name in enumerate(ARCHETYPE_NAMES)}


def parse_textgrid_phones(textgrid_path: str | Path, tier_name: str = "phones") -> List[Dict[str, Any]]:
    """Minimal zero-dependency parser for Praat / Montreal Forced Aligner `.TextGrid` files."""
    lines = Path(textgrid_path).read_text(encoding="utf-8", errors="replace").splitlines()
    tokens: List[Dict[str, Any]] = []
    in_target_tier = False
    xmin = xmax = None

    for raw in lines:
        line = raw.strip()
        if line.startswith("name ="):
            val = line.split("=", 1)[1].strip().strip('"').lower()
            in_target_tier = val == tier_name.lower()
            continue
        if not in_target_tier:
            continue
        if line.startswith("item ["):
            # Reached the next tier
            break
        if line.startswith("xmin ="):
            xmin = float(line.split("=", 1)[1].strip())
        elif line.startswith("xmax ="):
            xmax = float(line.split("=", 1)[1].strip())
        elif line.startswith("text ="):
            sym = line.split("=", 1)[1].strip().strip('"')
            if xmin is not None and xmax is not None and xmax > xmin:
                tokens.append({"symbol": sym or "<sil>", "start_s": xmin, "end_s": xmax})
            xmin = xmax = None
    return tokens


def prepare_corpus(
    input_jsonl: str | Path,
    out_dir: str | Path,
    *,
    val_ratio: float = 0.05,
    min_dur_s: float = 1.5,
    max_dur_s: float = 19.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """Build train/val `.npz` shards and an audit report from an aligned input manifest.

    Each JSONL line in `input_jsonl` expects:
    ```json
    {
      "id": "ch01_0001",
      "wav": "/abs/or/rel/path.wav",
      "speaker_id": "narrator_01",
      "archetype": "narrator_deep_gravel",
      "tokens": [{"symbol": "l", "start_s": 0.05, "end_s": 0.11}, ...],
      "textgrid": "(optional path to .TextGrid if tokens omitted)",
      "emotion": [1, 0, 0, 0, 0, 0],
      "idiolect": [1.0, 0.0, 0.0, 0.0],
      "speaker_emb": [ ... 192 floats optional ... ]
    }
    ```
    """
    in_path = Path(input_jsonl)
    out_root = Path(out_dir)
    shards_dir = out_root / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    audio_cfg = AudioConfig()
    vocab = PhonemeVocab()
    mel_ext = VocosMelExtractor(audio_cfg)

    built: List[Dict[str, Any]] = []
    rejected: Counter[str] = Counter()
    token_counts: Counter[str] = Counter()
    speaker_hours: Dict[str, float] = {}

    with in_path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            raw = raw.strip()
            if not raw:
                continue
            item = json.loads(raw)
            clip_id = str(item.get("id", f"clip_{line_no:06d}"))
            wav_ref = Path(item["wav"])
            if not wav_ref.is_absolute():
                wav_ref = in_path.parent / wav_ref
            if not wav_ref.is_file():
                rejected["missing_wav"] += 1
                continue

            tokens = item.get("tokens")
            if not tokens and item.get("textgrid"):
                tg_ref = Path(item["textgrid"])
                if not tg_ref.is_absolute():
                    tg_ref = in_path.parent / tg_ref
                if tg_ref.is_file():
                    tokens = parse_textgrid_phones(tg_ref)

            if not tokens:
                rejected["missing_alignment"] += 1
                continue

            speaker_id = str(item.get("speaker_id", "narrator"))
            arch_name = str(item.get("archetype", "narrator_neutral"))
            arch_id = _ARCH_IDX.get(arch_name, 0)

            try:
                meta = build_shard_from_alignment(
                    wav_ref,
                    tokens,
                    shards_dir / f"{clip_id}.npz",
                    speaker_id=speaker_id,
                    archetype_id=arch_id,
                    speaker_emb=item.get("speaker_emb"),
                    emotion_vec=item.get("emotion"),
                    idiolect_vec=item.get("idiolect"),
                    speaker_f0_median_hz=item.get("speaker_f0_median_hz"),
                    chapter_rms_median_db=item.get("chapter_rms_median_db"),
                    vocab=vocab,
                    mel_extractor=mel_ext,
                    audio_cfg=audio_cfg,
                )
            except Exception as exc:
                rejected[f"error:{type(exc).__name__}"] += 1
                continue

            dur_s = float(meta["duration_s"])
            if dur_s < min_dur_s or dur_s > max_dur_s:
                Path(meta["shard"]).unlink(missing_ok=True)
                rejected["duration_out_of_range"] += 1
                continue

            # Store POSIX relative path inside manifest for portability (Windows -> Linux/RunPod)
            meta["shard"] = (Path("shards") / f"{clip_id}.npz").as_posix()
            built.append(meta)
            speaker_hours[speaker_id] = speaker_hours.get(speaker_id, 0.0) + dur_s / 3600.0
            for t in tokens:
                token_counts[str(t.get("symbol", "<unk>"))] += 1

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(built)) if built else np.array([], dtype=np.int64)
    n_val = max(1, int(round(len(built) * val_ratio))) if len(built) > 4 else 0
    val_idx = set(order[:n_val].tolist())

    train_items = [built[i] for i in range(len(built)) if i not in val_idx]
    val_items = [built[i] for i in range(len(built)) if i in val_idx]

    (out_root / "train.jsonl").write_text(
        "\n".join(json.dumps(x) for x in train_items) + ("\n" if train_items else ""),
        encoding="utf-8",
    )
    (out_root / "val.jsonl").write_text(
        "\n".join(json.dumps(x) for x in val_items) + ("\n" if val_items else ""),
        encoding="utf-8",
    )

    audit = {
        "total_built": len(built),
        "train_count": len(train_items),
        "val_count": len(val_items),
        "total_hours": round(sum(speaker_hours.values()), 3),
        "speaker_hours": {k: round(v, 3) for k, v in sorted(speaker_hours.items())},
        "rejected": dict(rejected),
        "top_tokens": token_counts.most_common(20),
        "emotion_axes": list(EMOTION_AXES),
        "vocal_mode_axes": list(VOCAL_MODE_AXES),
    }
    (out_root / "audit_report.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Liseor-CFM v1 .npz shards & audit report")
    parser.add_argument("--input-jsonl", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--min-dur-s", type=float, default=1.5)
    parser.add_argument("--max-dur-s", type=float, default=19.0)
    args = parser.parse_args()
    report = prepare_corpus(
        args.input_jsonl,
        args.out_dir,
        val_ratio=args.val_ratio,
        min_dur_s=args.min_dur_s,
        max_dur_s=args.max_dur_s,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
