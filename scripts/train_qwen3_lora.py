"""Phase 2 PEFT LoRA Trainer for Qwen3-TTS-12Hz-1.7B-Base (RTX 3090 24GB, ~4-6 GiB VRAM).

Adapted cleanly from official `QwenLM/Qwen3-TTS/finetuning/sft_12hz.py` with:
- PEFT LoRA (`r=16`, `alpha=32`, `dropout=0.08`) on `talker` attention + MLP projections
- Gradient checkpointing + `bitsandbytes` 8-bit AdamW + `bf16` + `sdpa` (native Windows support!)
- Safe community-verified learning rate (`lr=2e-6`, avoiding `2e-5` EOS runaway bugs)
- Held-out chapter validation loss (`--val-jsonl`) + automatic `lora_adapter_best/` + early stopping
  to prevent voice/cadence overfitting on single-author audiobooks
- Re-usable `--merge-only <adapter_dir>` mode to export Pure-Rust `merged_base_rust/model.safetensors`
  at any `--merge-scale` (`0.35 / 0.50 / 0.70 / 1.00`) in ~10s without retraining!
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import bitsandbytes as bnb
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import save_file
import torch
from torch.utils.data import DataLoader
from transformers import AutoConfig


def compute_batch_loss(model, batch, device) -> tuple[torch.Tensor, torch.Tensor]:
    input_ids = batch["input_ids"].to(device)
    codec_ids = batch["codec_ids"].to(device)
    ref_mels = batch["ref_mels"].to(device=device, dtype=torch.bfloat16)
    text_embedding_mask = batch["text_embedding_mask"].to(device)
    codec_embedding_mask = batch["codec_embedding_mask"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    codec_0_labels = batch["codec_0_labels"].to(device)
    codec_mask = batch["codec_mask"].to(device)

    with torch.no_grad():
        speaker_embedding = model.speaker_encoder(ref_mels).detach()

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        talker_inner = model.talker.base_model.model
        input_text_ids = input_ids[:, :, 0]
        input_codec_ids = input_ids[:, :, 1]

        input_text_embedding = (
            talker_inner.model.text_embedding(input_text_ids) * text_embedding_mask
        )
        input_codec_embedding = (
            talker_inner.model.codec_embedding(input_codec_ids) * codec_embedding_mask
        )
        input_codec_embedding[:, 6, :] = speaker_embedding

        input_embeddings = input_text_embedding + input_codec_embedding
        for i in range(1, 16):
            codec_i_emb = talker_inner.code_predictor.get_input_embeddings()[i - 1](
                codec_ids[:, :, i]
            )
            input_embeddings = input_embeddings + codec_i_emb * codec_mask.unsqueeze(-1)

        outputs = model.talker(
            inputs_embeds=input_embeddings[:, :-1, :],
            attention_mask=attention_mask[:, :-1],
            labels=codec_0_labels[:, 1:],
            output_hidden_states=True,
        )
        hidden_states = outputs.hidden_states[0][-1]
        talker_hidden = hidden_states[codec_mask[:, :-1]]
        talker_codec = codec_ids[codec_mask]
        _, sub_loss = talker_inner.forward_sub_talker_finetune(talker_codec, talker_hidden)
        loss = outputs.loss + 0.3 * sub_loss

    return loss, speaker_embedding


@torch.no_grad()
def evaluate_val_loss(model, val_loader: DataLoader, device) -> float:
    was_training = model.training
    model.eval()
    total_loss = 0.0
    n_steps = 0
    for batch in val_loader:
        loss, _ = compute_batch_loss(model, batch, device)
        total_loss += float(loss.item())
        n_steps += 1
    if was_training:
        model.train()
    return total_loss / max(n_steps, 1)


def scale_peft_lora(peft_model, merge_scale: float) -> None:
    if abs(merge_scale - 1.0) < 1e-6:
        return
    for module in peft_model.modules():
        scaling = getattr(module, "scaling", None)
        if isinstance(scaling, dict):
            for k in list(scaling.keys()):
                scaling[k] = float(scaling[k]) * float(merge_scale)


def export_merged_rust_checkpoint(
    init_model_path: Path,
    model,
    merged_dir: Path,
    merge_scale: float,
) -> None:
    shutil.copytree(
        init_model_path,
        merged_dir,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns(".cache"),
    )
    scale_peft_lora(model.talker, merge_scale)
    model.talker = model.talker.merge_and_unload()
    state_dict = {k: v.detach().to("cpu").contiguous() for k, v in model.state_dict().items()}
    save_file(state_dict, str(merged_dir / "model.safetensors"))
    print(
        f"Exported merged Pure-Rust Base safetensors (merge_scale={merge_scale:.2f}) to {merged_dir}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--qwen-repo",
        type=Path,
        required=True,
        help="Path to local checkout of QwenLM/Qwen3-TTS containing finetuning/dataset.py",
    )
    ap.add_argument("--init-model-path", type=Path, required=True)
    ap.add_argument("--train-jsonl", type=Path, default=None)
    ap.add_argument(
        "--val-jsonl",
        type=Path,
        default=None,
        help="Optional held-out chapter JSONL for per-epoch val_loss & early stopping",
    )
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--speaker-name", type=str, default="narrator_fr")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=2e-6)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.08)
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--patience", type=int, default=2, help="Early-stopping patience on val_loss")
    ap.add_argument(
        "--merge-scale",
        type=float,
        default=0.50,
        help="LoRA scaling multiplier applied ONLY during merge_and_unload (0.35-1.0)",
    )
    ap.add_argument(
        "--merge-only",
        type=Path,
        default=None,
        help="Skip training and re-export merged_base_rust from an existing LoRA adapter dir",
    )
    ap.add_argument(
        "--merged-subdir",
        type=str,
        default="merged_base_rust",
        help="Subdirectory name under --output-dir for merged Pure-Rust safetensors",
    )
    args = ap.parse_args()

    sys.path.insert(0, str(args.qwen_repo / "finetuning"))
    from dataset import TTSDataset
    from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel

    if args.merge_only is not None:
        print(f"Merge-only mode: loading base={args.init_model_path} + adapter={args.merge_only}", flush=True)
        qwen3tts = Qwen3TTSModel.from_pretrained(
            str(args.init_model_path),
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        model = qwen3tts.model.to("cpu")
        model.talker = PeftModel.from_pretrained(model.talker, str(args.merge_only))
        args.output_dir.mkdir(parents=True, exist_ok=True)
        export_merged_rust_checkpoint(
            args.init_model_path,
            model,
            args.output_dir / args.merged_subdir,
            args.merge_scale,
        )
        return

    if args.train_jsonl is None:
        raise SystemExit("--train-jsonl is required unless --merge-only is set")

    device = torch.device("cuda:0")
    free_gb, tot_gb = [b / (1024**3) for b in torch.cuda.mem_get_info(device)]
    print(f"GPU VRAM before load: free={free_gb:.2f} GiB / total={tot_gb:.2f} GiB", flush=True)
    if free_gb < 7.0:
        print(
            f"WARNING: Only {free_gb:.2f} GiB free VRAM (< 7.0 GiB recommended for 1.7B BF16 LoRA).",
            flush=True,
        )

    qwen3tts = Qwen3TTSModel.from_pretrained(
        str(args.init_model_path),
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    config = AutoConfig.from_pretrained(str(args.init_model_path))
    model = qwen3tts.model.to(device)

    for p in model.parameters():
        p.requires_grad = False

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model.talker = get_peft_model(model.talker, lora_cfg)
    if hasattr(model.talker, "enable_input_require_grads"):
        model.talker.enable_input_require_grads()
    if hasattr(model.talker.base_model.model, "config"):
        model.talker.base_model.model.config.use_cache = False
    if hasattr(model.talker.base_model.model, "gradient_checkpointing_enable"):
        model.talker.base_model.model.gradient_checkpointing_enable()

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(
        f"LoRA attached ({args.speaker_name}): {trainable/1e6:.2f}M trainable / {total/1e6:.1f}M total "
        f"({100*trainable/total:.2f}%) | r={args.lora_r} alpha={args.lora_alpha} dropout={args.lora_dropout} "
        f"wd={args.weight_decay} lr={args.lr}",
        flush=True,
    )

    train_data = [
        json.loads(line)
        for line in args.train_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    dataset = TTSDataset(train_data, qwen3tts.processor, config)
    loader = DataLoader(dataset, batch_size=1, shuffle=True, collate_fn=dataset.collate_fn)

    val_loader = None
    if args.val_jsonl is not None and args.val_jsonl.exists():
        val_data = [
            json.loads(line)
            for line in args.val_jsonl.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if val_data:
            val_ds = TTSDataset(val_data, qwen3tts.processor, config)
            val_loader = DataLoader(
                val_ds, batch_size=1, shuffle=False, collate_fn=val_ds.collate_fn
            )
            print(f"Loaded {len(train_data)} train clips + {len(val_data)} held-out val clips", flush=True)
    else:
        print(f"Loaded {len(train_data)} train clips (no val split)", flush=True)

    optimizer = bnb.optim.AdamW8bit(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_adapter_dir = args.output_dir / "lora_adapter_best"
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improve = 0
    history: list[dict] = []

    if val_loader is not None:
        base_val = evaluate_val_loss(model, val_loader, device)
        print(f"=== Epoch 0 (base) | val_loss={base_val:.4f} ===", flush=True)
        history.append({"epoch": 0, "train_loss": None, "val_loss": base_val})

    model.train()
    t_all = time.time()

    for epoch in range(args.epochs):
        ep_loss = 0.0
        n_steps = 0
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(loader):
            raw_loss, _ = compute_batch_loss(model, batch, device)
            loss = raw_loss / args.grad_accum
            loss.backward()
            ep_loss += float(raw_loss.item())
            n_steps += 1

            if (step + 1) % args.grad_accum == 0 or (step + 1) == len(loader):
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            if step == 0 and epoch == 0:
                alloc_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
                print(
                    f"  [Step 1 OK] loss={float(raw_loss.item()):.4f} | peak_vram={alloc_gb:.2f} GiB",
                    flush=True,
                )

            if (step + 1) % 40 == 0 or (step + 1) == len(loader):
                print(
                    f"  Epoch {epoch+1}/{args.epochs} | Step {step+1}/{len(loader)} | "
                    f"Loss={ep_loss/n_steps:.4f} | elapsed={time.time()-t_all:.0f}s",
                    flush=True,
                )

        mean_train = ep_loss / max(n_steps, 1)
        val_loss = None
        if val_loader is not None:
            val_loss = evaluate_val_loss(model, val_loader, device)
            improved = val_loss < best_val_loss - 1e-4
            marker = ""
            if improved:
                best_val_loss = val_loss
                best_epoch = epoch + 1
                epochs_without_improve = 0
                best_adapter_dir.mkdir(parents=True, exist_ok=True)
                model.talker.save_pretrained(str(best_adapter_dir))
                marker = " [NEW BEST]"
            else:
                epochs_without_improve += 1
                marker = f" [no improve {epochs_without_improve}/{args.patience}]"
            print(
                f"=== Epoch {epoch+1}/{args.epochs} DONE | train_loss={mean_train:.4f} | "
                f"val_loss={val_loss:.4f}{marker} ===",
                flush=True,
            )
        else:
            print(
                f"=== Epoch {epoch+1}/{args.epochs} DONE | train_loss={mean_train:.4f} ===",
                flush=True,
            )

        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": round(mean_train, 5),
                "val_loss": round(val_loss, 5) if val_loss is not None else None,
                "elapsed_s": round(time.time() - t_all, 1),
            }
        )

        if (epoch + 1) in (2, 4) and (epoch + 1) < args.epochs:
            mid_dir = args.output_dir / f"lora_adapter_ep{epoch+1}"
            mid_dir.mkdir(parents=True, exist_ok=True)
            model.talker.save_pretrained(str(mid_dir))

        if val_loader is not None and epochs_without_improve >= args.patience:
            print(
                f"Early stopping triggered at epoch {epoch+1} (best epoch={best_epoch}, "
                f"best_val_loss={best_val_loss:.4f})",
                flush=True,
            )
            break

    adapter_last = args.output_dir / "lora_adapter_last"
    model.talker.save_pretrained(str(adapter_last))
    (args.output_dir / "train_history.json").write_text(
        json.dumps(
            {
                "speaker_name": args.speaker_name,
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss if best_val_loss < float("inf") else None,
                "merge_scale": args.merge_scale,
                "history": history,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Export merged Pure-Rust safetensors from `lora_adapter_best` when val split was active!
    chosen_adapter = best_adapter_dir if (best_epoch > 0 and best_adapter_dir.exists()) else adapter_last
    print(f"Merging chosen adapter: {chosen_adapter} (best_epoch={best_epoch})", flush=True)
    del model, qwen3tts, optimizer
    torch.cuda.empty_cache()

    qwen3tts_merge = Qwen3TTSModel.from_pretrained(
        str(args.init_model_path),
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model_merge = qwen3tts_merge.model.to("cpu")
    model_merge.talker = PeftModel.from_pretrained(model_merge.talker, str(chosen_adapter))
    export_merged_rust_checkpoint(
        args.init_model_path,
        model_merge,
        args.output_dir / args.merged_subdir,
        args.merge_scale,
    )


if __name__ == "__main__":
    main()
