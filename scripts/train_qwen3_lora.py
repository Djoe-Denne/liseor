"""Phase 2 PEFT LoRA Trainer for Qwen3-TTS-12Hz-1.7B-Base (RTX 3090 24GB, ~10-12GB VRAM).

Adapted cleanly from official `QwenLM/Qwen3-TTS/finetuning/sft_12hz.py` with:
- PEFT LoRA (`r=16`, `alpha=32`) on `talker` attention + MLP projections (`q/k/v/o/gate/up/down_proj`)
- Gradient checkpointing + `bitsandbytes` 8-bit AdamW + `bf16` + `sdpa` (native Windows support!)
- Safe community-verified learning rate (`lr=2e-6`, avoiding `2e-5` EOS runaway bugs)
- Automatic `merge_and_unload()` back to a 100% standard `model.safetensors` checkpoint readable
  natively by our Pure-Rust Candle `audiobook-tts` engine (ZERO Python at runtime)!
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time

import bitsandbytes as bnb
from peft import LoraConfig, get_peft_model
from safetensors.torch import save_file
import torch
from torch.utils.data import DataLoader
from transformers import AutoConfig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--qwen-repo",
        type=Path,
        required=True,
        help="Path to local checkout of QwenLM/Qwen3-TTS containing finetuning/dataset.py",
    )
    ap.add_argument("--init-model-path", type=Path, required=True)
    ap.add_argument("--train-jsonl", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--speaker-name", type=str, default="charon_fr")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-6)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--merge-scale", type=float, default=0.50, help="LoRA alpha scale on merge (0.35-1.0)")
    args = ap.parse_args()

    sys.path.insert(0, str(args.qwen_repo / "finetuning"))
    from dataset import TTSDataset
    from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel

    device = torch.device("cuda:0")
    free_gb, tot_gb = [b / (1024**3) for b in torch.cuda.mem_get_info(device)]
    print(f"GPU VRAM before load: free={free_gb:.2f} GiB / total={tot_gb:.2f} GiB", flush=True)
    if free_gb < 9.5:
        print(
            f"WARNING: Only {free_gb:.2f} GiB free VRAM (< 9.5 GiB recommended for 1.7B BF16 LoRA). "
            f"Free VRAM on RTX 3090 to avoid WDDM slowdown or OOM!",
            flush=True,
        )

    qwen3tts = Qwen3TTSModel.from_pretrained(
        str(args.init_model_path),
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    config = AutoConfig.from_pretrained(str(args.init_model_path))
    model = qwen3tts.model.to(device)

    # Freeze base weights and attach LoRA adapters cleanly to the Talker transformer
    for p in model.parameters():
        p.requires_grad = False

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=int(round(args.lora_alpha * args.merge_scale)),
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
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
    print(f"LoRA attached: {trainable/1e6:.2f}M trainable / {total/1e6:.1f}M total ({100*trainable/total:.2f}%)", flush=True)

    train_data = [json.loads(line) for line in args.train_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    dataset = TTSDataset(train_data, qwen3tts.processor, config)
    loader = DataLoader(dataset, batch_size=1, shuffle=True, collate_fn=dataset.collate_fn)

    optimizer = bnb.optim.AdamW8bit(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
    )

    target_speaker_embedding = None
    model.train()
    t_all = time.time()

    for epoch in range(args.epochs):
        ep_loss = 0.0
        n_steps = 0
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(loader):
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
                if target_speaker_embedding is None:
                    target_speaker_embedding = speaker_embedding.clone()

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                talker_inner = model.talker.base_model.model
                input_text_ids = input_ids[:, :, 0]
                input_codec_ids = input_ids[:, :, 1]

                input_text_embedding = talker_inner.model.text_embedding(input_text_ids) * text_embedding_mask
                input_codec_embedding = talker_inner.model.codec_embedding(input_codec_ids) * codec_embedding_mask
                input_codec_embedding[:, 6, :] = speaker_embedding

                input_embeddings = input_text_embedding + input_codec_embedding
                for i in range(1, 16):
                    codec_i_emb = talker_inner.code_predictor.get_input_embeddings()[i - 1](codec_ids[:, :, i])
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
                loss = (outputs.loss + 0.3 * sub_loss) / args.grad_accum

            loss.backward()
            ep_loss += float(loss.item() * args.grad_accum)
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
                    f"  [Step 1 OK] loss={float(loss.item() * args.grad_accum):.4f} | "
                    f"peak_vram={alloc_gb:.2f} GiB",
                    flush=True,
                )

            if (step + 1) % 20 == 0 or (step + 1) == len(loader):
                print(
                    f"  Epoch {epoch+1}/{args.epochs} | Step {step+1}/{len(loader)} | "
                    f"Loss={ep_loss/n_steps:.4f} | elapsed={time.time()-t_all:.0f}s",
                    flush=True,
                )

        print(f"=== Epoch {epoch+1}/{args.epochs} DONE | mean_loss={ep_loss/max(n_steps,1):.4f} ===", flush=True)
        if (epoch + 1) == 4 and args.epochs > 4:
            mid_dir = args.output_dir / "lora_adapter_ep4"
            mid_dir.mkdir(parents=True, exist_ok=True)
            model.talker.save_pretrained(str(mid_dir))
            print(f"Saved mid-training LoRA checkpoint to {mid_dir}", flush=True)

    # Save LoRA adapter separately AND export merged Pure-Rust Base checkpoint (`model.safetensors`)!
    args.output_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = args.output_dir / "lora_adapter"
    model.talker.save_pretrained(str(adapter_dir))
    print(f"Saved LoRA adapter to {adapter_dir}", flush=True)

    merged_dir = args.output_dir / "merged_base_rust"
    shutil.copytree(
        args.init_model_path,
        merged_dir,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("speech_tokenizer", ".cache"),
    )
    model.talker = model.talker.merge_and_unload()
    state_dict = {k: v.detach().to("cpu").contiguous() for k, v in model.state_dict().items()}
    save_file(state_dict, str(merged_dir / "model.safetensors"))
    print(f"Exported merged Pure-Rust Base safetensors to {merged_dir}", flush=True)


if __name__ == "__main__":
    main()
