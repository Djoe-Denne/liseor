"""Clean fake voiced `<sil>` gaps from `.npz` shards so `<sil>` represents 100% pure silence.

When `MMS_FA` leaves 20-100 ms of voiced vowel tails between consecutive words, labeling those
gaps `<sil>` causes the model to sing/drag the previous vowel across explicit `<sil:600ms>` pauses.
With Matcha-TTS MAS alignment enabled in `LiseorCFM`, we strip all voiced/short inter-word `<sil>`
tokens and retain `<sil>` strictly on true acoustic silences (`energy_z <= -1.8`, `dur >= 14`
frames, plus true silent leading/trailing pads).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from .phonemes import PhonemeVocab


def clean_dataset_silences(
    src_dir: str | Path,
    dst_dir: str | Path,
    *,
    min_internal_sil_frames: int = 14,   # ~150 ms genuine pause
    max_sil_energy_z: float = -1.8,      # strictly quiet silence (rejects voiced tails)
    max_edge_sil_energy_z: float = -1.4,
) -> Dict[str, Any]:
    src = Path(src_dir)
    dst = Path(dst_dir)
    (dst / "shards").mkdir(parents=True, exist_ok=True)

    vocab = PhonemeVocab()
    sil_id = vocab.sil_id

    stats = {
        "shards_total": 0,
        "sil_before": 0,
        "sil_after": 0,
        "sil_dropped": 0,
        "sil_after_mean_energy_z": 0.0,
        "sil_after_voiced_pct": 0.0,
    }
    sil_en_after: List[float] = []
    sil_voiced_after: List[bool] = []

    for split_name in ("train.jsonl", "val.jsonl"):
        src_manifest = src / split_name
        if not src_manifest.is_file():
            continue
        out_lines: List[str] = []
        with src_manifest.open("r", encoding="utf-8-sig") as f:
            for raw in f:
                raw = raw.strip()
                if not raw:
                    continue
                item = json.loads(raw)
                rel = item["shard"].replace("\\", "/")
                src_npz = src / rel
                dst_npz = dst / rel
                dst_npz.parent.mkdir(parents=True, exist_ok=True)

                with np.load(src_npz) as d:
                    mel = d["mel"]
                    tids = d["token_ids"]
                    durs = d["durations"]
                    pros = d["prosody"].astype(np.float32)
                    emos = d["emotions"]
                    modes = d["vocal_modes"]
                    idio = d["idiolect"]
                    spk = d["speaker_emb"]
                    arch = d["archetype_id"]

                L = len(tids)
                keep: List[int] = []
                for i in range(L):
                    tid = int(tids[i])
                    if tid != sil_id:
                        keep.append(i)
                        continue
                    stats["sil_before"] += 1
                    is_edge = (i == 0) or (i == L - 1)
                    dur_i = int(durs[i])
                    en_i = float(pros[i, 1])
                    # Keep ONLY genuinely quiet silence tokens
                    if is_edge and dur_i >= 4 and en_i <= max_edge_sil_energy_z:
                        if not keep or int(tids[keep[-1]]) != sil_id:
                            keep.append(i)
                            continue
                    elif (not is_edge) and dur_i >= min_internal_sil_frames and en_i <= max_sil_energy_z:
                        if not keep or int(tids[keep[-1]]) != sil_id:
                            keep.append(i)
                            continue
                    stats["sil_dropped"] += 1

                if len(keep) < 4:
                    continue
                idx_arr = np.asarray(keep, dtype=np.int64)
                new_tids = tids[idx_arr]
                new_durs = durs[idx_arr].copy()
                # Rescale fallback durations to sum to mel frames cleanly (MAS computes true durs)
                T = mel.shape[0]
                if len(new_tids) > T:
                    continue
                scale = float(T) / max(float(new_durs.sum()), 1.0)
                new_durs = np.maximum(1, np.round(new_durs * scale).astype(np.int32))
                diff = T - int(new_durs.sum())
                new_durs[-1] = max(1, int(new_durs[-1]) + diff)

                new_pros = pros[idx_arr]
                for k_i, tid in enumerate(new_tids):
                    if int(tid) == sil_id:
                        stats["sil_after"] += 1
                        sil_en_after.append(float(new_pros[k_i, 1]))
                        sil_voiced_after.append(abs(float(new_pros[k_i, 0])) > 1e-4)

                np.savez_compressed(
                    dst_npz,
                    mel=mel,
                    token_ids=new_tids,
                    durations=new_durs,
                    prosody=new_pros.astype(np.float16),
                    emotions=emos[idx_arr],
                    vocal_modes=modes[idx_arr],
                    idiolect=idio,
                    speaker_emb=spk,
                    archetype_id=arch,
                )
                item["shard"] = rel
                item["num_tokens"] = int(len(new_tids))
                out_lines.append(json.dumps(item))
                stats["shards_total"] += 1

        (dst / split_name).write_text("\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8")

    if sil_en_after:
        stats["sil_after_mean_energy_z"] = round(float(np.mean(sil_en_after)), 3)
        stats["sil_after_voiced_pct"] = round(100.0 * float(np.mean(sil_voiced_after)), 1)
    (dst / "clean_audit.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Purge voiced inter-word <sil> tokens from Liseor-CFM shards.")
    ap.add_argument("--src-dir", type=Path, required=True)
    ap.add_argument("--dst-dir", type=Path, required=True)
    args = ap.parse_args()
    print(json.dumps(clean_dataset_silences(args.src_dir, args.dst_dir), indent=2))


if __name__ == "__main__":
    main()
