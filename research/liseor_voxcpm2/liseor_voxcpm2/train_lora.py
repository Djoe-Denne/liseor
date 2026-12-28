"""BF16 Multi-Turn LoRA Trainer & Unseen-Voice Mono-Reader Evaluation Suite for Liseor x VoxCPM2.

Trains LoRA adapters (`base_lm + residual_lm + Local DiT + proj`) directly on pre-encoded
48 kHz AudioVAE v2 multi-turn scenes while keeping:
  - `audio_vae` (100% frozen, offloaded to CPU in FP32 during training, NEVER truncated to BF16!)
  - `feat_encoder` & `enc_to_lm_proj` (`VoxCPMLocEnc` speaker reference encoder — 100% frozen!)
  - `base_lm.embed_tokens` (100% frozen!)

Fixes implemented from audit:
- CRIT-01: `cast_model_for_inference_preserving_vae_fp32` preserves native FP32 `AudioVAEV2` weights.
- CRIT-02: Explicit `default_lora_scale=0.0` in 2-step Studio VoiceDesign anchor generation.
- CRIT-03: Unified default `r=32, alpha=64` across API & CLI + mandatory `lora_config.json` sidecar.
- CRIT-04: Safe finite zero `diff_loss` guard in `forward_efficient` when `active_mask` is empty.
- HIGH-05: Replaced broken `_build_book2_dag_turns` with `dag_bridge.compile_chapter_dag_to_mono_turns`.
- HIGH-06: Cast `LoRALinear.scaling` buffer to `base_dtype` (eliminates BF16->FP32 promotion).
- LOW-02: Guard empty train/val datasets & tie CUDA BF16 autocast to `model.config.dtype`.
- Bug #8: Uses upgraded multi-seed 48 kHz Studio 78–80yo elderly anchor selector (single continuous anchor).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

from einops import rearrange
import numpy as np
from safetensors.torch import save_file
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset
from voxcpm.model.voxcpm2 import LoRAConfig, VoxCPM2Model

from .dag_bridge import MonoReaderCompileOptions, compile_chapter_dag_to_mono_turns
from .multiturn_engine import (
    PackedTurnTrainInput,
    cast_model_for_inference_preserving_vae_fp32,
    collate_multiturn_batch,
    generate_multiturn_scene,
    pack_multiturn_sequence,
)
from .tag_grammar import SceneTurnSpec

LORA_CONFIG_FILENAME = "lora_config.json"
LORA_SCHEMA_VERSION = 1


class PreEncodedMultiTurnDataset(Dataset):
    """RAM-cached pre-encoded AudioVAE multi-turn dataset for VoxCPM2 LoRA training."""

    def __init__(self, manifest_jsonl: Path, max_seq_len: int = 1600, preload_ram: bool = True) -> None:
        self.root = manifest_jsonl.parent
        self.max_seq_len = max_seq_len
        self.entries = [
            json.loads(line)
            for line in manifest_jsonl.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.entries = [e for e in self.entries if int(e.get("seq_len", 0)) <= max_seq_len]
        self._cache: Dict[int, Dict[str, Any]] = {}
        if preload_ram:
            for idx in range(len(self.entries)):
                self._cache[idx] = self._load_raw(idx)

    def _load_raw(self, idx: int) -> Dict[str, Any]:
        e = self.entries[idx]
        z = np.load(self.root / e["scene_npz"])
        ref_p = np.asarray(z["ref_patches"], dtype=np.float16)
        turns: List[PackedTurnTrainInput] = []
        for k, tr in enumerate(e["turns"]):
            a_p = np.asarray(z[f"turn_{k}_patches"], dtype=np.float16)
            cp_key = f"turn_{k}_cond_patch"
            cp = np.asarray(z[cp_key], dtype=np.float16) if cp_key in z.files else None
            turns.append(
                PackedTurnTrainInput(
                    text_ids=list(tr["text_ids"]),
                    audio_patches=a_p,
                    cond_patch_override=cp,
                )
            )
        return {"ref_patches": ref_p, "turns": turns}

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        raw = self._cache[idx] if idx in self._cache else self._load_raw(idx)
        return pack_multiturn_sequence(raw["ref_patches"], raw["turns"], device="cpu")


def default_liseor_lora_config(r: int = 32, alpha: int = 64, dropout: float = 0.05) -> LoRAConfig:
    """Canonical Liseor LoRA configuration (unified `r=32, alpha=64` across API & CLI)."""
    return LoRAConfig(
        enable_lm=True,
        enable_dit=True,
        enable_proj=True,
        r=r,
        alpha=alpha,
        dropout=dropout,
        target_modules_lm=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        target_modules_dit=["q_proj", "v_proj", "k_proj", "o_proj"],
        target_proj_modules=["lm_to_dit_proj", "res_to_dit_proj", "fusion_concat_proj"],
    )


def save_lora_checkpoint(
    model: VoxCPM2Model,
    ckpt_dir: Path,
    lora_cfg: LoRAConfig,
    *,
    step: int = 0,
    base_model_id: str = "openbmb/VoxCPM2",
) -> Path:
    """Save `lora_weights.safetensors` alongside mandatory `lora_config.json` sidecar (CRIT-03)."""
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    weights_path = ckpt_dir / "lora_weights.safetensors"
    save_file(model.get_lora_state_dict(), str(weights_path))
    meta = {
        "schema_version": LORA_SCHEMA_VERSION,
        "enable_lm": bool(lora_cfg.enable_lm),
        "enable_dit": bool(lora_cfg.enable_dit),
        "enable_proj": bool(lora_cfg.enable_proj),
        "r": int(lora_cfg.r),
        "alpha": int(lora_cfg.alpha),
        "dropout": float(lora_cfg.dropout),
        "target_modules_lm": list(lora_cfg.target_modules_lm),
        "target_modules_dit": list(lora_cfg.target_modules_dit),
        "target_proj_modules": list(lora_cfg.target_proj_modules),
        "effective_scaling": float(lora_cfg.alpha) / float(max(1, lora_cfg.r)),
        "trained_step": int(step),
        "base_model_id": str(base_model_id),
    }
    (ckpt_dir / LORA_CONFIG_FILENAME).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return weights_path


def load_liseor_lora_config(
    lora_path: Path,
    *,
    inference_dropout: float = 0.0,
    legacy_fallback_config: Optional[LoRAConfig] = None,
) -> LoRAConfig:
    """Load `LoRAConfig` strictly from sidecar `lora_config.json` (never silently guessing `alpha`)."""
    p = Path(lora_path)
    cfg_dir = p if p.is_dir() else p.parent
    cfg_file = cfg_dir / LORA_CONFIG_FILENAME
    if cfg_file.is_file():
        raw = json.loads(cfg_file.read_text(encoding="utf-8"))
        return LoRAConfig(
            enable_lm=bool(raw.get("enable_lm", True)),
            enable_dit=bool(raw.get("enable_dit", True)),
            enable_proj=bool(raw.get("enable_proj", True)),
            r=int(raw["r"]),
            alpha=int(raw["alpha"]),
            dropout=float(inference_dropout),
            target_modules_lm=list(raw["target_modules_lm"]),
            target_modules_dit=list(raw["target_modules_dit"]),
            target_proj_modules=list(raw["target_proj_modules"]),
        )
    if legacy_fallback_config is not None:
        return legacy_fallback_config.model_copy(update={"dropout": float(inference_dropout)})
    raise FileNotFoundError(
        f"Missing {LORA_CONFIG_FILENAME} in {cfg_dir}. Pass explicit legacy_fallback_config "
        f"(e.g. r=32, alpha=64 for Marche 1 CLI checkpoints) to load legacy weights safely."
    )


def load_lora_weights_verified(
    model: VoxCPM2Model,
    lora_path: Path,
    expected_cfg: LoRAConfig,
) -> Tuple[List[str], List[str]]:
    """Load LoRA weights and assert zero skipped keys and exact rank parity."""
    loaded, skipped = model.load_lora_weights(str(lora_path))
    if skipped:
        raise ValueError(f"LoRA checkpoint mismatch: {len(skipped)} skipped keys (sample: {skipped[:5]})")
    if not loaded:
        raise ValueError(f"No LoRA weights loaded from {lora_path}")
    for mod in model._iter_lora_modules():
        if mod.lora_A is not None and int(mod.lora_A.shape[0]) != int(expected_cfg.r):
            raise ValueError(f"Loaded LoRA rank {mod.lora_A.shape[0]} != config r={expected_cfg.r}")
    return loaded, skipped


def prepare_model_for_lora_training(model: VoxCPM2Model, device: str) -> List[torch.nn.Parameter]:
    """Cast frozen backbone to model dtype (BF16 on CUDA, FP32 on CPU), keep LoRA master params FP32, and verify freeze invariants."""
    dev = torch.device(device)
    use_bf16 = dev.type == "cuda" and model.config.dtype == "bfloat16"
    base_dtype = torch.bfloat16 if use_bf16 else torch.float32

    # Offload AudioVAE to CPU in FP32 during training (saves ~1.5 GB VRAM; latents are pre-encoded!)
    if model.audio_vae is not None:
        model.audio_vae.requires_grad_(False)
        model.audio_vae.to("cpu", dtype=torch.float32)

    trainable: List[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if "audio_vae" in name:
            param.requires_grad = False
            continue
        if "lora_" in name:
            assert "feat_encoder" not in name and "enc_to_lm_proj" not in name and "embed_tokens" not in name, (
                f"Forbidden LoRA target would drift speaker cloning: {name}"
            )
            param.data = param.data.to(device=dev, dtype=torch.float32)
            param.requires_grad = True
            trainable.append(param)
        else:
            param.data = param.data.to(device=dev, dtype=base_dtype)
            param.requires_grad = False

    # Move buffers to target device; cast `scaling` to `base_dtype` so BF16 autocast never promotes LoRA outputs to FP32 (HIGH-06)!
    for b_name, buf in model.named_buffers():
        if "audio_vae" in b_name:
            continue
        if buf.is_floating_point():
            buf.data = buf.data.to(device=dev, dtype=base_dtype)
        else:
            buf.data = buf.data.to(device=dev)

    model.device = str(dev)
    model.config.device = str(dev)
    if not use_bf16:
        model.config.dtype = "float32"
    return trainable


def forward_efficient(
    model: VoxCPM2Model,
    batch: Dict[str, torch.Tensor],
    *,
    progress: float = 0.0,
) -> Dict[str, torch.Tensor]:
    """Memory-optimal equivalent of `VoxCPM2Model.forward`: runs 12-layer LocalDiT ONLY on `loss_mask == 1` tokens."""
    dev = torch.device(model.device)
    dtype = model._dtype()

    text_tokens = batch["text_tokens"].to(dev, dtype=torch.long)
    text_mask = batch["text_mask"].to(dev, dtype=dtype)
    audio_feats = batch["audio_feats"].to(dev, dtype=dtype)
    audio_mask = batch["audio_mask"].to(dev, dtype=dtype)
    loss_mask = batch["loss_mask"].to(dev, dtype=dtype)
    labels = batch["labels"].to(dev, dtype=torch.long)

    with torch.no_grad():
        feat_embed = model.enc_to_lm_proj(model.feat_encoder(audio_feats))

    scale_emb = getattr(model.config.lm_config, "scale_emb", 1.0) if getattr(model.config.lm_config, "use_mup", False) else 1.0
    text_embed = model.base_lm.embed_tokens(text_tokens) * scale_emb
    combined_embed = text_mask.unsqueeze(-1) * text_embed + audio_mask.unsqueeze(-1) * feat_embed

    enc_outputs, _ = model.base_lm(inputs_embeds=combined_embed, is_causal=True)
    enc_outputs = enc_outputs.to(dtype)
    enc_outputs = model.fsq_layer(enc_outputs) * audio_mask.unsqueeze(-1) + enc_outputs * text_mask.unsqueeze(-1)
    lm_hidden = torch.cat((torch.zeros_like(enc_outputs[:, 0:1, :]), enc_outputs[:, :-1, :]), dim=1)

    residual_inputs = model.fusion_concat_proj(torch.cat((enc_outputs, audio_mask.unsqueeze(-1) * feat_embed), dim=-1))
    residual_outputs, _ = model.residual_lm(inputs_embeds=residual_inputs, is_causal=True)
    residual_outputs = residual_outputs.to(dtype)
    residual_hidden = torch.cat((torch.zeros_like(residual_outputs[:, 0:1, :]), residual_outputs[:, :-1, :]), dim=1)

    dit_hidden = torch.cat((model.lm_to_dit_proj(lm_hidden), model.res_to_dit_proj(residual_hidden)), dim=-1)
    dit_hidden_flat = rearrange(dit_hidden, "b t c -> (b t) c")

    feat_gt_flat = rearrange(audio_feats, "b t p d -> (b t) p d")
    feat_cond = torch.cat((torch.zeros_like(audio_feats[:, 0:1, ...]), audio_feats[:, :-1, ...]), dim=1)
    feat_cond_flat = rearrange(feat_cond, "b t p d -> (b t) p d")

    # Guard CRIT-04: if a batch has zero active target audio patches (`loss_mask == 0` everywhere),
    # return finite zero diff_loss connected to the grad graph instead of crashing or returning NaN!
    active_mask = batch["loss_mask"].reshape(-1).to(dev) > 0
    if bool(active_mask.any().item()):
        dit_h_act = dit_hidden_flat[active_mask]
        gt_act = feat_gt_flat[active_mask].transpose(1, 2).contiguous()
        cond_act = feat_cond_flat[active_mask].transpose(1, 2).contiguous()
        diff_loss = model.feat_decoder.compute_loss(
            gt_act,
            dit_h_act,
            cond=cond_act,
            tgt_mask=None,
            progress=progress,
        )
    else:
        diff_loss = dit_hidden_flat.sum() * 0.0

    stop_logits = model.stop_head(model.stop_actn(model.stop_proj(lm_hidden)))
    stop_losses = model.stop_loss(stop_logits.transpose(1, 2), labels)
    denom = torch.clamp(loss_mask.sum(), min=1.0)
    stop_loss = (stop_losses * loss_mask).sum() / denom

    return {"loss/diff": diff_loss, "loss/stop": stop_loss}


@torch.no_grad()
def evaluate_val_loss(
    model: VoxCPM2Model,
    val_loader: Optional[DataLoader],
    device: str,
    use_amp_bf16: bool,
    max_batches: int = 40,
) -> Dict[str, float]:
    del device
    if val_loader is None or len(val_loader) == 0:
        return {"val_diff": 0.0, "val_stop": 0.0, "val_total": 0.0}
    model.eval()
    diff_sum = 0.0
    stop_sum = 0.0
    n = 0
    for b_idx, batch in enumerate(val_loader):
        if max_batches > 0 and b_idx >= max_batches:
            break
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp_bf16):
            out = forward_efficient(model, batch, progress=0.5)
        diff_sum += float(out["loss/diff"].detach().item())
        stop_sum += float(out["loss/stop"].detach().item())
        n += 1
    model.train()
    denom = max(1, n)
    d_avg = diff_sum / denom
    s_avg = stop_sum / denom
    return {"val_diff": round(d_avg, 5), "val_stop": round(s_avg, 5), "val_total": round(d_avg + s_avg, 5)}


def select_vram_safe_batch_config(vram_gb: float, effective_batch: int = 16) -> Tuple[int, int]:
    """Choose `(batch_size, grad_accum)` preserving `effective_batch` without OOM at `max_seq_len=1536`."""
    eff = max(1, int(effective_batch))
    if vram_gb >= 44.0:
        bs = 4
    elif vram_gb >= 28.0:
        bs = 2
    else:
        bs = 1
    bs = min(bs, eff)
    ga = max(1, (eff + bs - 1) // bs)
    return bs, ga


def _update_early_stopping(
    val_total: float,
    best_val: float,
    no_improve_evals: int,
    patience: int,
) -> Tuple[bool, float, int, bool]:
    """Return `(improved, new_best_val, new_no_improve_evals, should_stop)`."""
    if val_total < best_val:
        return True, val_total, 0, False
    nxt = no_improve_evals + 1
    should_stop = patience > 0 and nxt >= patience
    return False, best_val, nxt, should_stop


@torch.inference_mode()
def run_unseen_mono_evaluation(
    model: VoxCPM2Model,
    *,
    unseen_ref_wav: Path,
    out_dir: Path,
    dag_scenes_json: Optional[Path] = None,
    secondary_ref_wav: Optional[Path] = None,
    secondary_ref_label: str = "v07_male_literary (Référence théâtrale, 1 ancre unique)",
    lora_cfg: Optional[LoRAConfig] = None,
) -> Dict[str, Any]:
    """Render the unseen-voice Mono-Reader 48 kHz benchmark scenes and emit UI metadata."""
    from .eval_debridled import (
        DEFAULT_ELDERLY_78_80_FEMALE_INSTRUCTION,
        build_studio_voicedesign_anchor,
    )

    # CRIT-01 fix: cast LM/DiT/LoRA cleanly while keeping AudioVAEV2 in native FP32!
    cast_model_for_inference_preserving_vae_fp32(model, model.device)

    eval_dir = out_dir / "eval_wavs"
    anchors_dir = out_dir / "anchors"
    eval_dir.mkdir(parents=True, exist_ok=True)
    anchors_dir.mkdir(parents=True, exist_ok=True)
    sr = int(model.sample_rate)

    # Step 0 for Track 02: Single continuous 48 kHz Studio VoiceDesign anchor for 78–80yo elderly woman (Bug #8 + CRIT-02!)
    elderly_anchor_path = anchors_dir / "cast_anchor_elderly_79f_studio48k.wav"
    _, elderly_qc = build_studio_voicedesign_anchor(
        model,
        instruction=DEFAULT_ELDERLY_78_80_FEMALE_INSTRUCTION,
        sample_text=(
            "Approchez donc près de l'âtre, mes enfants... mes vieux os ne supportent plus "
            "le vent d'hiver, et ma voix fatigue avant la tombée du soir."
        ),
        out_wav_path=elderly_anchor_path,
        candidate_seeds=[107, 211, 307, 419, 523, 631],
        gender="female",
        cfg_value=2.4,
    )

    suites: List[Dict[str, Any]] = [
        {
            "file": "01_m2_unseen_v09_scene_inline_4tours.wav",
            "title": "01 — Scène continue Mono-Lecteur (v09 HORS-ENTRAÎNEMENT) : 4 tours + horloge 640ms + « vaste » étiré + murmure",
            "mode": "Mono-Lecteur Continu KV-Cache + LoRA (v09 UNSEEN)",
            "ref": str(unseen_ref_wav),
            "anchor_label": "v09_male_dark (UNSEEN, 1 ancre unique)",
            "cfg": 2.0,
            "strict_clock": True,
            "turns": [
                SceneTurnSpec(
                    text="La pluie glacée fouettait les pavés de la cour.",
                    instruction="narration calme et posée, ambiance sombre",
                    segment_kind="narration",
                    dynamic_level="normal",
                    is_paragraph_start=True,
                ),
                SceneTurnSpec(
                    text="« Ne bouge pas, recrue ! »",
                    instruction="voix rauque qui aboie violemment avec rage, chute grave finale",
                    segment_kind="dialogue",
                    speaker_id="sergeant",
                    dynamic_level="shout",
                    cfg_override=2.4,
                    exact_pause_before_ms=640,
                ),
                SceneTurnSpec(
                    text="souffla le sergent devant le vaste hall sombre.",
                    instruction="incise narrative plus basse et rapide, en étirant très longuement le mot « vaste »",
                    segment_kind="attribution",
                    dynamic_level="soft",
                    cfg_override=2.25,
                    stretched_word="vaste",
                ),
                SceneTurnSpec(
                    text="« Quelque chose approche dans l'ombre... »",
                    instruction="chuchotement étouffé et pressé sous tension",
                    segment_kind="dialogue",
                    speaker_id="sergeant",
                    dynamic_level="whisper",
                    cfg_override=2.3,
                    exact_pause_before_ms=320,
                ),
            ],
        },
        {
            "file": "02_m2_casting_studio48k_vieille_femme_79ans.wav",
            "title": "02 — Casting Studio 48 kHz (1 seule ancre continue) : Vieille femme 78–80 ans voix cassée + murmure d'effroi",
            "mode": "1-Anchor Studio VoiceDesign 78–80yo -> LoRA Continu",
            "ref": str(elderly_anchor_path),
            "anchor_label": f"elderly_79f_studio48k (seed={elderly_qc['selected_seed']}, hf={elderly_qc['hf_clarity_db']} dB)",
            "cfg": 2.1,
            "strict_clock": True,
            "turns": [
                SceneTurnSpec(
                    text="Ma vieille gorge est usée par la fumée et les hivers, mon petit...",
                    instruction="voix très âgée cassée et chevrotante, débit lent et posé",
                    segment_kind="dialogue",
                    speaker_id="elderly_woman",
                    dynamic_level="normal",
                ),
                SceneTurnSpec(
                    text="Fermez la porte tout de suite... S'ils aperçoivent la moindre lueur, nous sommes tous perdus !",
                    instruction="voix très âgée cassée, chuchotement étouffé et pressé, prise de panique",
                    segment_kind="dialogue",
                    speaker_id="elderly_woman",
                    dynamic_level="whisper",
                    cfg_override=2.3,
                    exact_pause_before_ms=480,
                ),
            ],
        },
        {
            "file": "03_m2_unseen_v09_aboie_dynamique_2clauses.wav",
            "title": "03 — Dynamique intra-réplique (v09 UNSEEN) : Aboiement 2 clauses avec pause interne & chute grave sur « bras ! »",
            "mode": "LoRA Cadence FR Continue (v09 UNSEEN)",
            "ref": str(unseen_ref_wav),
            "anchor_label": "v09_male_dark (UNSEEN, 1 ancre unique)",
            "cfg": 2.2,
            "strict_clock": True,
            "turns": [
                SceneTurnSpec(
                    text="Ne bouge pas, recrue !",
                    instruction="voix rauque qui aboie violemment avec rage, débit rapide et pressant, chute grave finale",
                    segment_kind="dialogue",
                    speaker_id="sergeant",
                    dynamic_level="shout",
                    cfg_override=2.4,
                ),
                SceneTurnSpec(
                    text="Pose cette lame immédiatement ou je te brise le bras !",
                    instruction="hurle à pleins poumons avec fureur, débit rapide et tranchant, chute grave finale",
                    segment_kind="dialogue",
                    speaker_id="sergeant",
                    dynamic_level="shout",
                    cfg_override=2.45,
                    exact_pause_before_ms=320,
                ),
            ],
        },
        {
            "file": "04_m2_unseen_v09_hurle_continu_et_contamination.wav",
            "title": "04 — Hurlement continu sans coupure & Contamination Narrateur (v09 UNSEEN)",
            "mode": "Généralisation Sémantique + Contamination (v09 UNSEEN)",
            "ref": str(unseen_ref_wav),
            "anchor_label": "v09_male_dark (UNSEEN, 1 ancre unique)",
            "cfg": 2.1,
            "strict_clock": True,
            "turns": [
                SceneTurnSpec(
                    text="Le brouillard glacial montait lentement des marais silencieux.",
                    instruction="récit crépusculaire calme au souffle lourd",
                    segment_kind="narration",
                    dynamic_level="normal",
                    is_paragraph_start=True,
                ),
                SceneTurnSpec(
                    text="« Il est juste derrière la grille ! Courez, pour l'amour du ciel, courez ! »",
                    instruction="hurle à pleins poumons d'une voix étranglée d'épouvante, à bout d'air",
                    segment_kind="dialogue",
                    speaker_id="scout",
                    dynamic_level="shout",
                    cfg_override=2.45,
                    exact_pause_before_ms=480,
                ),
                SceneTurnSpec(
                    text="Ses doigts tremblants glissèrent sur le verrou rouillé tandis que des pas lourds faisaient craquer les marches.",
                    instruction="narration tendue gagnée par la peur, souffle court et débit rapide",
                    segment_kind="narration",
                    dynamic_level="intense",
                    exact_pause_before_ms=280,
                ),
            ],
        },
        {
            "file": "05_m2_unseen_v09_ab_etirement_vaste.wav",
            "title": "05 — Preuve A/B Étirement Mot Cible (v09 UNSEEN) : « vaste » normal puis « vaste » étiré dans le même flux",
            "mode": "Contrôle Mot Étiré Continu (v09 UNSEEN)",
            "ref": str(unseen_ref_wav),
            "anchor_label": "v09_male_dark (UNSEEN, 1 ancre unique)",
            "cfg": 2.0,
            "strict_clock": True,
            "turns": [
                SceneTurnSpec(
                    text="Ils traversèrent un vaste couloir de pierre froide.",
                    instruction="narration calme et posée",
                    segment_kind="narration",
                    dynamic_level="normal",
                ),
                SceneTurnSpec(
                    text="Puis ils débouchèrent dans un vaste sanctuaire englouti par les ténèbres.",
                    instruction="narration ample et sombre, en étirant très longuement le mot « vaste »",
                    segment_kind="narration",
                    dynamic_level="normal",
                    cfg_override=2.3,
                    exact_pause_before_ms=640,
                    stretched_word="vaste",
                ),
            ],
        },
    ]

    # Compile real Rust ChapterDag scenes cleanly via `dag_bridge.py` (HIGH-05 fix!)
    if dag_scenes_json is not None and dag_scenes_json.is_file():
        spec_doc = json.loads(dag_scenes_json.read_text(encoding="utf-8"))
        if isinstance(spec_doc, dict) and "scenes" in spec_doc:
            cast_bible = spec_doc.get("cast_bible")
            glossary = spec_doc.get("pronunciation_glossary")
            for sc_item in spec_doc["scenes"]:
                if "nodes" in sc_item:
                    plan = compile_chapter_dag_to_mono_turns(
                        sc_item,
                        cast_bible=cast_bible,
                        pronunciation_glossary=glossary,
                        options=MonoReaderCompileOptions(),
                    )
                    turns_sc = plan.turns
                else:
                    turns_sc = [
                        SceneTurnSpec(
                            text=str(t["text"]),
                            instruction=str(t.get("instruction", "")),
                            segment_kind=str(t.get("segment_kind", "narration")),
                            exact_pause_before_ms=t.get("exact_pause_before_ms"),
                            stretched_word=t.get("stretched_word"),
                            speaker_id=str(t.get("speaker_id", "narrator")),
                            dynamic_level=str(t.get("dynamic_level", "normal")),
                            cfg_override=t.get("cfg_override"),
                        )
                        for t in (sc_item.get("turns") or [])
                    ]
                if turns_sc:
                    suites.append(
                        {
                            "file": sc_item["file"],
                            "title": sc_item.get("title", sc_item["file"]),
                            "mode": "DAG Rust Auto -> Mono-Lecteur Continu VoxCPM2 (v09 UNSEEN)",
                            "ref": str(unseen_ref_wav),
                            "anchor_label": "v09_male_dark (UNSEEN, 1 ancre unique)",
                            "cfg": 2.0,
                            "strict_clock": True,
                            "turns": turns_sc,
                        }
                    )
                    if secondary_ref_wav is not None and secondary_ref_wav.is_file():
                        stem = Path(sc_item["file"]).stem
                        ext = Path(sc_item["file"]).suffix or ".wav"
                        suites.append(
                            {
                                "file": f"{stem}_v07_theatrical{ext}",
                                "title": f"{sc_item.get('title', sc_item['file'])} [Plafond théâtral v07]",
                                "mode": "DAG Rust Auto -> Mono-Lecteur Continu VoxCPM2 (v07 Théâtral)",
                                "ref": str(secondary_ref_wav),
                                "anchor_label": secondary_ref_label,
                                "cfg": 2.0,
                                "strict_clock": True,
                                "turns": turns_sc,
                            }
                        )
        elif isinstance(spec_doc, list):
            for item in spec_doc:
                turns_sc = [
                    SceneTurnSpec(
                        text=str(t["text"]),
                        instruction=str(t.get("instruction", "")),
                        segment_kind=str(t.get("segment_kind", "narration")),
                        exact_pause_before_ms=t.get("exact_pause_before_ms"),
                        stretched_word=t.get("stretched_word"),
                    )
                    for t in (item.get("turns") or [])
                ]
                if turns_sc:
                    suites.append(
                        {
                            "file": item["file"],
                            "title": item.get("title", item["file"]),
                            "mode": "DAG Rust Auto -> Mono-Lecteur Continu VoxCPM2 (v09 UNSEEN)",
                            "ref": str(unseen_ref_wav),
                            "anchor_label": "v09_male_dark (UNSEEN, 1 ancre unique)",
                            "cfg": 2.0,
                            "strict_clock": True,
                            "turns": turns_sc,
                        }
                    )

    compiled: Dict[str, Any] = {}
    telemetry: List[Dict[str, Any]] = []
    lora_label = (
        f"r={lora_cfg.r}, alpha={lora_cfg.alpha} (scaling={lora_cfg.alpha / max(1, lora_cfg.r):.2f}x)"
        if lora_cfg is not None
        else "LoRA"
    )

    for idx_s, sc in enumerate(suites):
        torch.manual_seed(42 + idx_s)
        t_s0 = time.time()
        res = generate_multiturn_scene(
            model,
            sc["turns"],
            reference_wav_path=sc["ref"],
            default_lora_scale=1.0,
            cfg_value=float(sc["cfg"]),
            inference_timesteps=14,
            enforce_exact_pause_clock=bool(sc["strict_clock"]),
            apply_dynamic_envelope=True,
            max_kv_turns=14,
            kv_overlap_turns=4,
        )
        wav = res["wav"]
        dur_s = round(float(wav.size) / float(sr), 2)
        sf.write(str(eval_dir / sc["file"]), wav, sr, subtype="PCM_16")
        dt_s = time.time() - t_s0

        turn_dbs = [float(sp["active_rms_dbfs"]) for sp in res["turn_spans"]]
        dyn_range = round(max(turn_dbs) - min(turn_dbs), 1) if len(turn_dbs) >= 2 else 0.0
        pause_errs = [abs(int(pt["est_error_ms"])) for pt in res["pause_clock_telemetry"]]
        max_pause_err = max(pause_errs) if pause_errs else 0
        print(
            f"[EVAL M2] {sc['file']} -> {dur_s:.2f}s ({len(sc['turns'])} turns, 1 VAE pass, "
            f"dyn={dyn_range:.1f} dB, max_pause_err={max_pause_err} ms) in {dt_s:.2f}s",
            flush=True,
        )

        cfgs_used = [float(sp["cfg_value"]) for sp in res["turn_spans"]]
        cfg_str = f"{min(cfgs_used):.2f}" if (not cfgs_used or abs(max(cfgs_used) - min(cfgs_used)) < 1e-3) else f"{min(cfgs_used):.2f}..{max(cfgs_used):.2f}"

        blocks = []
        for sp, tr in zip(res["turn_spans"], sc["turns"]):
            pt = sp.get("pause_clock")
            pause_str = (
                f"{pt['requested_ms']}ms -> ~{pt['delivered_est_ms']}ms (err {pt['est_error_ms']:+d}ms)"
                if pt
                else ("—" if not tr.exact_pause_before_ms else f"{tr.exact_pause_before_ms}ms")
            )
            blocks.append(
                {
                    "speaker_id": tr.speaker_id,
                    "voice_key": sc["anchor_label"],
                    "archetype": sc["mode"],
                    "segment_kind": tr.segment_kind,
                    "lang": "fr",
                    "num_tokens": sp["patches"],
                    "text": tr.text,
                    "display_text": sp["display_text"],
                    "idiolect": {
                        "span_s": f"{sp['start_s']:.2f}s -> {sp['end_s']:.2f}s ({sp['patches']}p / {sp['frames_25hz']}f)",
                        "active_rms_dbfs": sp["active_rms_dbfs"],
                        "post_gain_db": sp["post_gain_db"],
                        "pause_clock": pause_str,
                        "kv_evicted_before": bool(sp["kv_evicted_before"]),
                    },
                    "emotions": {"instruction_fr": f"({tr.instruction})" if tr.instruction else "(aucune)"},
                    "vocal_modes": {
                        "dynamic_level": tr.dynamic_level,
                        "cfg": sp["cfg_value"],
                        "stretched_word": tr.stretched_word or "—",
                    },
                    "track_a": (
                        f"TOUR #{sp['turn_index'] + 1} [speaker={tr.speaker_id} | dyn={tr.dynamic_level} | "
                        f"cfg={sp['cfg_value']:.2f} | rms={sp['active_rms_dbfs']} dBFS ({sp['post_gain_db']:+.1f} dB)] :\n"
                        f"{sp['prompt_verbatim']}"
                    ),
                }
            )

        telemetry.append(
            {
                "file": sc["file"],
                "duration_s": dur_s,
                "anchors_used": 1,
                "vae_passes": res["vae_scene_decode_passes"],
                "hard_breaks": res["hard_breaks"],
                "kv_evictions": len(res["kv_evictions"]),
                "turn_dbs": turn_dbs,
                "dyn_range_db": dyn_range,
                "max_pause_err_ms": max_pause_err,
            }
        )
        compiled[sc["file"]] = {
            "engine": "liseor_voxcpm2_mono",
            "file": sc["file"],
            "title": sc["title"],
            "mode": sc["mode"],
            "duration_s": dur_s,
            "source_text": " ".join(t.display_text or t.text for t in sc["turns"]),
            "target_type": "VoxCPM2 + Liseor Mono-Reader Continuous LoRA",
            "sample_rate": sr,
            "single_anchor": sc["anchor_label"],
            "vae_passes": res["vae_scene_decode_passes"],
            "hard_breaks": res["hard_breaks"],
            "kv_evictions": len(res["kv_evictions"]),
            "lora_summary": lora_label,
            "voice_map": {"single_anchor": sc["anchor_label"]},
            "inference": {
                "solver": "Continuous KV-Cache + 40ms Latent Clock + 1 AudioVAE v2 48k Pass",
                "nfe": 14,
                "guidance_mode": "CFG-Zero* + Adaptive C1 Envelope",
                "cfg_scale": cfg_str,
                "temperature": 1.0,
                "sway_coef": 1.0,
                "seed": 42 + idx_s,
            },
            "compiled_prompts": [
                {
                    "window_id": "continuous_mono_kv_scene",
                    "total_tokens": res["total_patches"],
                    "subframe_ms": 160,
                    "blocks": blocks,
                }
            ],
        }

    (eval_dir / "compiled_prompts.json").write_text(json.dumps(compiled, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "telemetry_report.json").write_text(json.dumps(telemetry, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "model_config.json").write_text(
        json.dumps(
            {
                "model": f"Liseor-Director x VoxCPM2 Mono-Reader ({lora_label})",
                "audio": {"target_type": "VoxCPM2_AudioVAE_v2_48k", "sample_rate": sr},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {"num_eval_tracks": len(suites)}


def train_lora(
    *,
    data_dir: Path,
    out_dir: Path,
    model_path_or_id: str = "openbmb/VoxCPM2",
    unseen_ref_wav: Optional[Path] = None,
    secondary_ref_wav: Optional[Path] = None,
    dag_scenes_json: Optional[Path] = None,
    max_steps: int = 1400,
    batch_size: int = 4,
    grad_accum: int = 4,
    auto_vram_batch: bool = False,
    lr: float = 1.0e-4,
    lora_r: int = 32,
    lora_alpha: int = 64,
    eval_every: int = 200,
    early_stopping_patience: int = 2,
    max_seq_len: int = 1536,
    device: str = "cuda",
) -> Dict[str, Any]:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    if auto_vram_batch and torch.device(device).type == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(torch.device(device))
        vram_gb = float(props.total_memory) / float(1024 ** 3)
        eff_bs = max(1, batch_size * grad_accum)
        batch_size, grad_accum = select_vram_safe_batch_config(vram_gb, effective_batch=eff_bs)
        print(
            f"[TRAIN] Auto-VRAM batching ({props.name}, {vram_gb:.1f} GiB) -> "
            f"batch_size={batch_size} x grad_accum={grad_accum} (effective={batch_size * grad_accum})",
            flush=True,
        )
    if not Path(model_path_or_id).is_dir():
        from huggingface_hub import snapshot_download

        local_model_dir = snapshot_download(repo_id=model_path_or_id)
    else:
        local_model_dir = model_path_or_id

    lora_cfg = default_liseor_lora_config(r=lora_r, alpha=lora_alpha)
    print(
        f"[TRAIN] Loading VoxCPM2Model from {local_model_dir} (r={lora_r}, alpha={lora_alpha}, "
        f"scaling={lora_alpha / max(1, lora_r):.2f}x)...",
        flush=True,
    )
    model = VoxCPM2Model.from_local(
        local_model_dir,
        optimize=False,
        training=True,
        device=device,
        lora_config=lora_cfg,
    )
    trainable_params = prepare_model_for_lora_training(model, device=device)
    n_trainable = sum(p.numel() for p in trainable_params)
    print(f"[TRAIN] Trainable LoRA params: {n_trainable / 1e6:.2f}M (AudioVAE + LocEnc + embed_tokens FROZEN)", flush=True)

    train_ds = PreEncodedMultiTurnDataset(data_dir / "train_scenes.jsonl", max_seq_len=max_seq_len, preload_ram=True)
    val_ds = PreEncodedMultiTurnDataset(data_dir / "val_scenes.jsonl", max_seq_len=max_seq_len, preload_ram=True)
    if len(train_ds) == 0:
        raise ValueError(f"Training dataset is empty after max_seq_len={max_seq_len} filter: {data_dir / 'train_scenes.jsonl'}")
    print(f"[TRAIN] Preloaded {len(train_ds)} train scenes + {len(val_ds)} val scenes in RAM", flush=True)

    collate = lambda b: collate_multiturn_batch(b, max_len=max_seq_len)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate, drop_last=len(train_ds) >= batch_size)
    val_loader = (
        DataLoader(val_ds, batch_size=min(batch_size, len(val_ds)), shuffle=False, collate_fn=collate)
        if len(val_ds) > 0
        else None
    )

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    warmup_steps = min(120, max(10, max_steps // 10))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
        return 0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp_bf16 = torch.device(device).type == "cuda" and model.config.dtype == "bfloat16"

    val0 = evaluate_val_loss(model, val_loader, device, use_amp_bf16)
    print(f"[VAL step=0] {val0}", flush=True)
    best_val = val0["val_total"]
    best_step = 0
    no_improve_evals = 0
    stopped_early = False
    history: List[Dict[str, Any]] = [{"step": 0, **val0}]

    best_dir = out_dir / "lora_best"
    final_dir = out_dir / "lora_final"
    save_lora_checkpoint(model, best_dir, lora_cfg, step=0, base_model_id=model_path_or_id)
    print(f"[BEST_CKPT_SAVED] step=0 val_total={best_val:.5f} dir={best_dir}", flush=True)

    model.train()
    step = 0
    micro = 0
    train_iter = iter(train_loader)
    running_diff = 0.0
    running_stop = 0.0
    steps_since_log = 0
    t_step0 = time.time()

    optimizer.zero_grad(set_to_none=True)
    while step < max_steps:
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        prog = float(step) / float(max(1, max_steps))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp_bf16):
            out = forward_efficient(model, batch, progress=prog)
            loss_diff = out["loss/diff"]
            loss_stop = out["loss/stop"]
            loss = (loss_diff + loss_stop) / float(grad_accum)

        loss.backward()
        running_diff += float(loss_diff.detach().item()) / float(grad_accum)
        running_stop += float(loss_stop.detach().item()) / float(grad_accum)
        micro += 1

        if micro % grad_accum == 0:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0).item())
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            steps_since_log += 1

            if step % 25 == 0 or step == 1:
                dt = time.time() - t_step0
                cur_lr = scheduler.get_last_lr()[0]
                denom_log = float(max(1, steps_since_log))
                print(
                    f"[STEP {step:4d}/{max_steps}] diff={running_diff/denom_log:.4f} | "
                    f"stop={running_stop/denom_log:.4f} | gnorm={grad_norm:.3f} | lr={cur_lr:.2e} | dt={dt:.1f}s",
                    flush=True,
                )
                running_diff = 0.0
                running_stop = 0.0
                steps_since_log = 0
                t_step0 = time.time()

            if step % eval_every == 0 or step == max_steps:
                vm = evaluate_val_loss(model, val_loader, device, use_amp_bf16)
                improved, best_val, no_improve_evals, should_stop = _update_early_stopping(
                    vm["val_total"], best_val, no_improve_evals, early_stopping_patience
                )
                if improved:
                    best_step = step
                    save_lora_checkpoint(model, best_dir, lora_cfg, step=step, base_model_id=model_path_or_id)
                    print(f"[BEST_CKPT_SAVED] step={step} val_total={best_val:.5f} dir={best_dir}", flush=True)
                rec = {"step": step, **vm, "best": improved, "no_improve_evals": no_improve_evals}
                history.append(rec)
                print(
                    f"[VAL step={step}] {vm} {'*BEST*' if improved else f'(no_improve={no_improve_evals}/{early_stopping_patience})'}",
                    flush=True,
                )
                if should_stop and step < max_steps:
                    stopped_early = True
                    print(
                        f"[TRAIN] Early stopping triggered at step={step} "
                        f"(patience={early_stopping_patience}, best_step={best_step}, best_val={best_val:.5f})",
                        flush=True,
                    )
                    break

    save_lora_checkpoint(model, final_dir, lora_cfg, step=step, base_model_id=model_path_or_id)
    load_lora_weights_verified(model, best_dir, lora_cfg)

    eval_summary: Dict[str, Any] = {}
    if unseen_ref_wav is not None and unseen_ref_wav.is_file():
        eval_summary = run_unseen_mono_evaluation(
            model,
            unseen_ref_wav=unseen_ref_wav,
            out_dir=out_dir,
            dag_scenes_json=dag_scenes_json,
            secondary_ref_wav=secondary_ref_wav,
            lora_cfg=lora_cfg,
        )

    train_report = {
        "max_steps": max_steps,
        "completed_steps": step,
        "stopped_early": stopped_early,
        "early_stopping_patience": early_stopping_patience,
        "best_step": best_step,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "trainable_params_m": round(n_trainable / 1e6, 3),
        "best_val_total": best_val,
        "val_history": history,
        "elapsed_s": round(time.time() - t0, 1),
        **eval_summary,
    }
    (out_dir / "train_report.json").write_text(json.dumps(train_report, indent=2), encoding="utf-8")
    print("[TRAIN] COMPLETE | M2_LORA_SUCCESS", flush=True)
    return train_report


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Liseor x VoxCPM2 Mono-Reader Multi-Turn LoRA.")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model-id", default="openbmb/VoxCPM2")
    ap.add_argument("--unseen-ref-wav", type=Path, default=None)
    ap.add_argument("--secondary-ref-wav", type=Path, default=None)
    ap.add_argument("--dag-scenes-json", type=Path, default=None)
    ap.add_argument("--max-steps", type=int, default=1400)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--auto-vram-batch", action="store_true")
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--early-stopping-patience", type=int, default=2)
    ap.add_argument("--max-seq-len", type=int, default=1536)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    train_lora(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        model_path_or_id=args.model_id,
        unseen_ref_wav=args.unseen_ref_wav,
        secondary_ref_wav=args.secondary_ref_wav,
        dag_scenes_json=args.dag_scenes_json,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        auto_vram_batch=args.auto_vram_batch,
        lr=args.lr,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        eval_every=args.eval_every,
        early_stopping_patience=args.early_stopping_patience,
        max_seq_len=args.max_seq_len,
        device=args.device,
    )


if __name__ == "__main__":
    main()
