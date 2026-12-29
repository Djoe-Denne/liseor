"""Training loop for Liseor-CFM v2 (AudioVAE v2 48 kHz + legacy Mel 24 kHz compatible).

Hardened after 3-agent audit:
- C-2 fix: deterministic seeded evaluation over full val set (up to 64 batches), preserving
  `ema_model.eval()` state and exact `train_cfg` loss weights + generative contrast telemetry.
- H-7 fix: loads & validates checkpoint `model_config` BEFORE writing `model_config.json`,
  and persists/restores `best_val_loss` on resume.
- M-5 fix: `worker_init_fn` seeds `np.random` and `random` per worker process.
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import replace
import json
import math
from pathlib import Path
import random
import time
from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import ModelConfig, TrainConfig
from .dataset import LiseorCFMDataset, collate_cfm_batch, compute_and_save_latent_stats
from .model import LiseorCFM
from .phonemes import PhonemeVocab


def _worker_init_fn(worker_id: int) -> None:
    """M-5 fix: deterministically seed NumPy & stdlib RNG inside each DataLoader worker."""
    seed = int(torch.initial_seed() % (2**32))
    np.random.seed(seed)
    random.seed(seed)


def cosine_lr(step: int, warmup_steps: int, max_steps: int, lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return lr * float(step + 1) / float(max(warmup_steps, 1))
    progress = min(1.0, float(step - warmup_steps) / float(max(max_steps - warmup_steps, 1)))
    return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def update_ema(ema_model: LiseorCFM, model: LiseorCFM, decay: float) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


@torch.no_grad()
def evaluate(
    model: LiseorCFM,
    val_loader: DataLoader,
    device: torch.device,
    use_bf16: bool,
    *,
    train_cfg: Optional[TrainConfig] = None,
    max_batches: int = 64,
    use_mas: bool = False,
    seed: int = 42,
    run_gen_telemetry: bool = True,
) -> Dict[str, float]:
    """C-2 fix: deterministic full-val evaluation with exact loss weights + generative telemetry."""
    was_training = model.training
    model.eval()
    dur_w = train_cfg.duration_loss_weight if train_cfg is not None else 1.0
    pros_w = train_cfg.prosody_loss_weight if train_cfg is not None else 0.5

    # Save & deterministically seed RNG so val loss has near-zero Monte-Carlo variance
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(seed)

    totals = {
        "loss": 0.0,
        "loss_cfm": 0.0,
        "loss_spec": 0.0,
        "loss_prior": 0.0,
        "loss_dur": 0.0,
        "loss_prosody": 0.0,
    }
    n = 0
    gen_std_ratios = []
    gen_tgrad_ratios = []
    try:
        for idx, batch in enumerate(val_loader):
            if idx >= max_batches:
                break
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                losses = model.compute_loss(
                    batch,
                    duration_loss_weight=dur_w,
                    prosody_loss_weight=pros_w,
                    prefix_inpaint_prob=0.0,
                    use_mas=use_mas,
                )
            for k in totals:
                totals[k] += float(losses[k].item())
            n += 1

            # Generative validation telemetry on up to 4 val items (catches contrast collapse early!)
            if run_gen_telemetry and idx == 0:
                n_probe = min(4, int(batch["token_ids"].size(0)))
                for bi in range(n_probe):
                    L_b = int(batch["token_mask"][bi].sum().item())
                    T_b = int(batch["mel_mask"][bi].sum().item())
                    if L_b < 4 or T_b < 4:
                        continue
                    inp = {
                        "token_ids": batch["token_ids"][bi, :L_b],
                        "archetype_ids": batch["archetype_ids"][bi, :L_b],
                        "segment_kind_ids": batch["segment_kind_ids"][bi, :L_b],
                        "lang_ids": batch["lang_ids"][bi, :L_b],
                        "speaker_embs": batch["speaker_embs"][bi, :L_b],
                        "has_speaker_emb": batch["has_speaker_emb"][bi, :L_b],
                        "idiolects": batch["idiolects"][bi, :L_b],
                        "emotions": batch["emotions"][bi, :L_b],
                        "vocal_modes": batch["vocal_modes"][bi, :L_b],
                        "dur_overrides": batch["durations"][bi, :L_b],
                    }
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        out = model.synthesize(inp, nfe=12, seed=seed + bi)
                    gen_z = out["mel"][0].float()
                    gt_z = batch["mel"][bi, :T_b].float()
                    gt_std = float(gt_z.std().item())
                    if gt_std > 1e-4:
                        gen_std_ratios.append(float(gen_z.std().item()) / gt_std)
                    if gen_z.size(0) > 1 and gt_z.size(0) > 1:
                        gt_tg = float((gt_z[1:] - gt_z[:-1]).abs().mean().item())
                        if gt_tg > 1e-4:
                            gen_tgrad_ratios.append(float((gen_z[1:] - gen_z[:-1]).abs().mean().item()) / gt_tg)
    finally:
        torch.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state(cuda_state, device)
        if was_training:
            model.train()

    res = {k: v / max(n, 1) for k, v in totals.items()}
    if gen_std_ratios:
        res["z_std_ratio"] = round(float(np.mean(gen_std_ratios)), 4)
    if gen_tgrad_ratios:
        res["z_tgrad_ratio"] = round(float(np.mean(gen_tgrad_ratios)), 4)
    return res


def save_checkpoint(
    path: Path,
    step: int,
    model: LiseorCFM,
    ema_model: LiseorCFM,
    optimizer: torch.optim.Optimizer,
    model_cfg: ModelConfig,
    best_val_loss: float = float("inf"),
    no_improve_evals: int = 0,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "step": step,
            "best_val_loss": float(best_val_loss),
            "no_improve_evals": int(no_improve_evals),
            "model": model.state_dict(),
            "ema_model": ema_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "model_config": model_cfg.to_dict(),
        },
        path,
    )


def _attach_latent_stats_if_needed(model_cfg: ModelConfig, train_manifest: str | Path) -> ModelConfig:
    """Attach per-channel `latent_mean`/`latent_std` from `latent_stats.json` (or compute if absent)."""
    if not model_cfg.audio.is_audiovae:
        return model_cfg
    if model_cfg.audio.latent_mean is not None and model_cfg.audio.latent_std is not None:
        return model_cfg
    stats_path = Path(train_manifest).parent / "latent_stats.json"
    if stats_path.exists():
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
    else:
        stats = compute_and_save_latent_stats(train_manifest, out_json_path=stats_path)
    new_audio = replace(
        model_cfg.audio,
        latent_mean=tuple(float(x) for x in stats["mean"]),
        latent_std=tuple(float(x) for x in stats["std"]),
    )
    return replace(model_cfg, audio=new_audio)


def save_ema_inference_checkpoint(
    path: Path,
    step: int,
    ema_model: LiseorCFM,
    model_cfg: ModelConfig,
    best_val_loss: float = float("inf"),
) -> None:
    """Save compact EMA-only inference weights (~440 MB fp32 for 110M) for fast sync & local Studio UI."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "step": step,
            "best_val_loss": float(best_val_loss),
            "ema_model": ema_model.state_dict(),
            "model_config": model_cfg.to_dict(),
        },
        tmp_path,
    )
    tmp_path.replace(path)


def train(
    train_manifest: str | Path,
    out_dir: str | Path,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    val_manifest: Optional[str | Path] = None,
    resume_from: Optional[str | Path] = None,
    init_weights_from: Optional[str | Path] = None,
    device_str: str = "auto",
    preload_ram: bool = False,
    compile_model: bool = False,
    use_mas: bool = False,
    early_stop_patience: int = 0,
    early_stop_min_step: int = 0,
) -> Path:
    torch.manual_seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)
    random.seed(train_cfg.seed)
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    use_bf16 = train_cfg.precision == "bf16" and device.type == "cuda"
    if device.type == "cuda":
        torch.set_num_threads(min(4, max(1, torch.get_num_threads())))
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    # H-7 fix: load & validate checkpoint config BEFORE writing model_config.json or building model!
    if resume_from and init_weights_from:
        raise ValueError("Cannot pass both resume_from and init_weights_from")
    resume_ckpt: Optional[Dict[str, object]] = None
    init_ckpt: Optional[Dict[str, object]] = None
    src_ckpt_path = resume_from or init_weights_from
    if src_ckpt_path:
        loaded_ckpt = torch.load(src_ckpt_path, map_location=device, weights_only=False)
        if "model_config" in loaded_ckpt and isinstance(loaded_ckpt["model_config"], dict):
            ckpt_cfg = ModelConfig.from_dict(loaded_ckpt["model_config"])
            if ckpt_cfg.audio.target_type != model_cfg.audio.target_type:
                raise ValueError(
                    f"Checkpoint target_type={ckpt_cfg.audio.target_type!r} mismatches requested "
                    f"model_cfg.audio.target_type={model_cfg.audio.target_type!r}"
                )
            model_cfg = ckpt_cfg
        if resume_from:
            resume_ckpt = loaded_ckpt
        else:
            init_ckpt = loaded_ckpt

    model_cfg = _attach_latent_stats_if_needed(model_cfg, train_manifest)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    model_cfg.save_json(out_path / "model_config.json")

    train_ds = LiseorCFMDataset(
        train_manifest,
        cond_cfg=model_cfg.cond,
        audio_cfg=model_cfg.audio,
        max_audio_frames=train_cfg.max_audio_frames,
        is_train=True,
        preload_ram=preload_ram,
    )
    if len(train_ds) == 0:
        raise ValueError(f"Empty training dataset: {train_manifest}")

    eff_workers = 0 if preload_ram else train_cfg.num_workers
    dl_kwargs: Dict[str, object] = dict(
        batch_size=train_cfg.batch_size,
        shuffle=True,
        num_workers=eff_workers,
        collate_fn=collate_cfm_batch,
        pin_memory=(device.type == "cuda"),
        drop_last=len(train_ds) >= train_cfg.batch_size,
    )
    if eff_workers > 0:
        dl_kwargs["worker_init_fn"] = _worker_init_fn
        dl_kwargs["persistent_workers"] = True
        dl_kwargs["prefetch_factor"] = 4
    train_loader = DataLoader(train_ds, **dl_kwargs)

    val_loader = None
    if val_manifest:
        val_ds = LiseorCFMDataset(
            val_manifest,
            cond_cfg=model_cfg.cond,
            audio_cfg=model_cfg.audio,
            max_audio_frames=train_cfg.max_audio_frames,
            is_train=False,
            preload_ram=preload_ram,
        )
        if len(val_ds) > 0:
            val_loader = DataLoader(
                val_ds,
                batch_size=train_cfg.batch_size,
                shuffle=False,
                num_workers=0,
                collate_fn=collate_cfm_batch,
            )

    raw_model = LiseorCFM(model_cfg).to(device)
    ema_model = copy.deepcopy(raw_model).eval()
    opt_kwargs: Dict[str, object] = dict(
        lr=train_cfg.lr,
        weight_decay=train_cfg.weight_decay,
        betas=(0.9, 0.98),
    )
    if device.type == "cuda":
        opt_kwargs["fused"] = True
    optimizer = torch.optim.AdamW(raw_model.parameters(), **opt_kwargs)

    start_step = 0
    best_val_loss = float("inf")
    no_improve_evals = 0
    if resume_ckpt is not None:
        raw_model.load_state_dict(resume_ckpt["model"])  # type: ignore[arg-type]
        ema_model.load_state_dict(resume_ckpt["ema_model"])  # type: ignore[arg-type]
        ema_model.eval()
        optimizer.load_state_dict(resume_ckpt["optimizer"])  # type: ignore[arg-type]
        start_step = int(resume_ckpt["step"])  # type: ignore[arg-type]
        best_val_loss = float(resume_ckpt.get("best_val_loss", float("inf")))  # type: ignore[arg-type]
        no_improve_evals = int(resume_ckpt.get("no_improve_evals", 0))  # type: ignore[arg-type]
    elif init_ckpt is not None:
        init_sd = init_ckpt.get("ema_model") or init_ckpt.get("model") or init_ckpt
        raw_model.load_state_dict(init_sd)  # type: ignore[arg-type]
        ema_model.load_state_dict(init_sd)  # type: ignore[arg-type]
        ema_model.eval()
        print(f"[liseor-cfm] Warm-start initialized weights from {init_weights_from} (fresh step=0 & optimizer)", flush=True)

    model = raw_model
    if compile_model and device.type == "cuda":
        try:
            raw_model.estimate_vector_field = torch.compile(raw_model.estimate_vector_field, dynamic=True)  # type: ignore[method-assign]
            print("[liseor-cfm] torch.compile enabled on estimate_vector_field (dynamic=True)", flush=True)
        except Exception as exc:
            print(f"[liseor-cfm] torch.compile skipped ({exc})", flush=True)

    metrics_log = out_path / "metrics.jsonl"
    print(
        f"[liseor-cfm] Training on {device} (target={model_cfg.audio.target_type}, bf16={use_bf16}, preload_ram={preload_ram}, "
        f"fused_adam={device.type == 'cuda'}) | params={raw_model.parameter_count() / 1e6:.2f}M | samples={len(train_ds)} | "
        f"bs={train_cfg.batch_size}x{train_cfg.grad_accum_steps} | start_step={start_step} -> {train_cfg.max_steps}",
        flush=True,
    )

    model.train()
    step = start_step
    t0 = time.time()
    t_log = t0
    data_iter = iter(train_loader)

    while step < train_cfg.max_steps:
        optimizer.zero_grad(set_to_none=True)
        lr_now = cosine_lr(step, train_cfg.warmup_steps, train_cfg.max_steps, train_cfg.lr, train_cfg.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        acc = {
            "loss": 0.0,
            "loss_cfm": 0.0,
            "loss_spec": 0.0,
            "loss_prior": 0.0,
            "loss_dur": 0.0,
            "loss_prosody": 0.0,
        }
        for _ in range(train_cfg.grad_accum_steps):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                batch = next(data_iter)
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                losses = model.compute_loss(
                    batch,
                    duration_loss_weight=train_cfg.duration_loss_weight,
                    prosody_loss_weight=train_cfg.prosody_loss_weight,
                    prefix_inpaint_prob=train_cfg.prefix_inpaint_prob,
                    prefix_min_frames=train_cfg.prefix_min_frames,
                    prefix_max_frames=train_cfg.prefix_max_frames,
                    use_mas=use_mas,
                )
                scaled = losses["loss"] / float(train_cfg.grad_accum_steps)
            scaled.backward()
            for k in acc:
                acc[k] += float(losses[k].item()) / float(train_cfg.grad_accum_steps)

        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), train_cfg.grad_clip_norm)
        optimizer.step()
        update_ema(ema_model, raw_model, train_cfg.ema_decay)
        step += 1

        if step % train_cfg.log_every == 0 or step == train_cfg.max_steps:
            now = time.time()
            elapsed = now - t0
            steps_per_s = train_cfg.log_every / max(now - t_log, 1e-3)
            t_log = now
            rec = {
                "step": step,
                "lr": round(lr_now, 7),
                "elapsed_s": round(elapsed, 1),
                "steps_per_s": round(steps_per_s, 2),
                **{k: round(v, 4) for k, v in acc.items()},
            }
            with metrics_log.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec) + "\n")
            print(
                f"step {step:6d}/{train_cfg.max_steps} ({steps_per_s:5.2f} it/s) | lr={lr_now:.2e} | "
                f"loss={acc['loss']:.4f} (cfm={acc['loss_cfm']:.4f} spec={acc['loss_spec']:.4f} "
                f"prior={acc['loss_prior']:.4f} dur={acc['loss_dur']:.4f} pros={acc['loss_prosody']:.4f})",
                flush=True,
            )

        if val_loader is not None and step % train_cfg.val_every == 0:
            val_metrics = evaluate(
                ema_model,
                val_loader,
                device,
                use_bf16,
                train_cfg=train_cfg,
                use_mas=use_mas,
            )
            print(f"  [val step {step}] {val_metrics}", flush=True)
            with metrics_log.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps({"step": step, "event": "val", **val_metrics}) + "\n")
            val_score = (
                val_metrics["loss_cfm"]
                + 0.25 * val_metrics["loss_spec"]
                + 0.5 * val_metrics["loss_dur"]
            )
            if val_score < best_val_loss:
                best_val_loss = val_score
                no_improve_evals = 0
                save_checkpoint(
                    out_path / "ckpt_best.pt",
                    step,
                    raw_model,
                    ema_model,
                    optimizer,
                    model_cfg,
                    best_val_loss=best_val_loss,
                    no_improve_evals=no_improve_evals,
                )
                save_ema_inference_checkpoint(
                    out_path / "ckpt_best_ema.pt",
                    step,
                    ema_model,
                    model_cfg,
                    best_val_loss=best_val_loss,
                )
                print(f"  [BEST step {step}] val_score={val_score:.4f} (saved ckpt_best.pt + ckpt_best_ema.pt)", flush=True)
            else:
                if step >= early_stop_min_step:
                    no_improve_evals += 1
                if early_stop_patience > 0 and step >= early_stop_min_step and no_improve_evals >= early_stop_patience:
                    print(
                        f"  [EARLY_STOP step {step}] val_score={val_score:.4f} did not beat best={best_val_loss:.4f} "
                        f"for {no_improve_evals} consecutive evals (patience={early_stop_patience}). Stopping cleanly.",
                        flush=True,
                    )
                    break

        if step % train_cfg.save_every == 0 or step == train_cfg.max_steps:
            save_checkpoint(
                out_path / f"ckpt_step_{step:07d}.pt",
                step,
                raw_model,
                ema_model,
                optimizer,
                model_cfg,
                best_val_loss=best_val_loss,
                no_improve_evals=no_improve_evals,
            )

    final_ckpt = out_path / "ckpt_final.pt"
    save_checkpoint(
        final_ckpt,
        step,
        raw_model,
        ema_model,
        optimizer,
        model_cfg,
        best_val_loss=best_val_loss,
        no_improve_evals=no_improve_evals,
    )
    return final_ckpt


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Liseor-CFM v2")
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--val-manifest", default=None)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument(
        "--preset",
        choices=("audiovae_v2", "tiny_audiovae_test", "default", "unet_hifi", "small_m1", "tiny_test"),
        default="audiovae_v2",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=120_000)
    parser.add_argument("--warmup-steps", type=int, default=2_000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--prefix-inpaint-prob", type=float, default=0.5)
    parser.add_argument("--val-every", type=int, default=2_000)
    parser.add_argument("--save-every", type=int, default=5_000)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--preload-ram", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--use-mas", action="store_true")
    parser.add_argument("--early-stop-patience", type=int, default=0)
    parser.add_argument("--early-stop-min-step", type=int, default=0)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--init-weights", default=None, help="Warm-start weights from EMA/model ckpt with fresh optimizer & step=0")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    args = parser.parse_args()

    vocab_size = len(PhonemeVocab())
    if args.preset == "audiovae_v2":
        m_cfg = ModelConfig.audiovae_v2(vocab_size=vocab_size)
    elif args.preset == "tiny_audiovae_test":
        m_cfg = ModelConfig.tiny_audiovae_test(vocab_size=vocab_size)
    elif args.preset == "small_m1":
        m_cfg = ModelConfig.small_m1(vocab_size=vocab_size)
    elif args.preset == "unet_hifi":
        m_cfg = ModelConfig.unet_hifi(vocab_size=vocab_size)
    elif args.preset == "tiny_test":
        m_cfg = ModelConfig.tiny_test(vocab_size=vocab_size)
    else:
        m_cfg = ModelConfig(vocab_size=vocab_size)
    if args.dropout is not None:
        m_cfg = replace(m_cfg, dropout=float(args.dropout))

    t_cfg = TrainConfig(
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        max_steps=args.max_steps,
        warmup_steps=args.warmup_steps,
        lr=args.lr,
        weight_decay=args.weight_decay,
        ema_decay=args.ema_decay,
        prefix_inpaint_prob=args.prefix_inpaint_prob,
        val_every=args.val_every,
        save_every=args.save_every,
        log_every=args.log_every,
        precision=args.precision,
    )
    train(
        train_manifest=args.train_manifest,
        val_manifest=args.val_manifest,
        out_dir=args.out_dir,
        model_cfg=m_cfg,
        train_cfg=t_cfg,
        resume_from=args.resume,
        init_weights_from=args.init_weights,
        device_str=args.device,
        preload_ram=args.preload_ram,
        compile_model=args.compile,
        use_mas=args.use_mas,
        early_stop_patience=args.early_stop_patience,
        early_stop_min_step=args.early_stop_min_step,
    )


if __name__ == "__main__":
    main()
