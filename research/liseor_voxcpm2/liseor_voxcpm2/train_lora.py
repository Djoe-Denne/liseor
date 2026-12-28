"""BF16 Multi-Turn LoRA trainer & Unseen-Voice Evaluation Suite for Liseor x VoxCPM2.

Trains LoRA adapters (`base_lm + residual_lm + Local DiT + proj`) directly on
pre-encoded 48 kHz AudioVAE v2 multi-turn scenes while keeping:
  - `audio_vae` (100% frozen, offloaded to CPU during training to save ~1.5 GB VRAM)
  - `feat_encoder` (`VoxCPMLocEnc` speaker reference encoder — 100% frozen!)
  - `base_lm.embed_tokens` (100% frozen!)
so zero-shot speaker cloning and open-vocabulary semantic embeddings never drift.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence

from einops import rearrange
import numpy as np
from safetensors.torch import save_file
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset
from voxcpm.model.voxcpm2 import LoRAConfig, VoxCPM2Model

from .multiturn_engine import (
    PackedTurnTrainInput,
    collate_multiturn_batch,
    generate_multiturn_scene,
    pack_multiturn_sequence,
)
from .tag_grammar import SceneTurnSpec, compile_turn_instruction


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
            turns.append(PackedTurnTrainInput(text_ids=list(tr["text_ids"]), audio_patches=a_p))
        return {"ref_patches": ref_p, "turns": turns}

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        raw = self._cache[idx] if idx in self._cache else self._load_raw(idx)
        return pack_multiturn_sequence(raw["ref_patches"], raw["turns"], device="cpu")


def default_liseor_lora_config(r: int = 32, alpha: int = 32, dropout: float = 0.05) -> LoRAConfig:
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


def prepare_model_for_lora_training(model: VoxCPM2Model, device: str) -> List[torch.nn.Parameter]:
    """Cast frozen backbone to model dtype (BF16 on CUDA, FP32 on CPU), keep LoRA master params FP32, and verify freeze invariants."""
    dev = torch.device(device)
    use_bf16 = dev.type == "cuda" and model.config.dtype == "bfloat16"
    base_dtype = torch.bfloat16 if use_bf16 else torch.float32

    # Offload AudioVAE to CPU during training (saves ~1.5 GB GPU VRAM; latents are pre-encoded!)
    if model.audio_vae is not None:
        model.audio_vae.requires_grad_(False)
        model.audio_vae.to("cpu", dtype=torch.float32)

    trainable: List[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if "audio_vae" in name:
            param.requires_grad = False
            continue
        if "lora_" in name:
            # Verify speaker reference encoder (`feat_encoder` / `enc_to_lm_proj`) and token embeddings are NEVER touched!
            assert "feat_encoder" not in name and "enc_to_lm_proj" not in name and "embed_tokens" not in name, (
                f"Forbidden LoRA target would drift speaker cloning: {name}"
            )
            param.data = param.data.to(device=dev, dtype=torch.float32)
            param.requires_grad = True
            trainable.append(param)
        else:
            param.data = param.data.to(device=dev, dtype=base_dtype)
            param.requires_grad = False

    # Move buffers (RoPE caches, LoRA scaling buffers, FSQ buffers) to target device
    for b_name, buf in model.named_buffers():
        if "audio_vae" in b_name:
            continue
        if buf.is_floating_point():
            buf.data = buf.data.to(device=dev, dtype=base_dtype if "scaling" not in b_name else torch.float32)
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
    """Memory-optimal equivalent of `VoxCPM2Model.forward`: skips running 12-layer LocalDiT on `loss_mask == 0` tokens."""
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

    # Run 12-layer LocalDiT ONLY on active target audio patches (`loss_mask == 1`), cutting DiT VRAM & FLOPs ~50%!
    active_mask = batch["loss_mask"].reshape(-1).to(dev) > 0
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

    stop_logits = model.stop_head(model.stop_actn(model.stop_proj(lm_hidden)))
    stop_losses = model.stop_loss(stop_logits.transpose(1, 2), labels)
    denom = torch.clamp(loss_mask.sum(), min=1.0)
    stop_loss = (stop_losses * loss_mask).sum() / denom

    return {"loss/diff": diff_loss, "loss/stop": stop_loss}


@torch.no_grad()
def evaluate_val_loss(
    model: VoxCPM2Model,
    val_loader: DataLoader,
    device: str,
    use_amp_bf16: bool,
    max_batches: int = 40,
) -> Dict[str, float]:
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


def _build_book2_dag_turns(dag_window: Dict[str, Any], seed: int = 7) -> List[SceneTurnSpec]:
    """Compile a Rust `audiobook-dag` JSON window into continuous `SceneTurnSpec` turns."""
    nodes = dag_window.get("nodes") or []
    turns: List[SceneTurnSpec] = []
    for idx, nd in enumerate(nodes):
        txt = str(nd.get("text") or "").strip()
        if not txt:
            continue
        sk = str(nd.get("kind") or nd.get("segment_kind") or "narration").lower()
        if "monologue" in sk:
            sk = "internal_monologue"
        elif "attrib" in sk or "incise" in sk:
            sk = "attribution"
        elif "dial" in sk:
            sk = "dialogue"
        else:
            sk = "narration"

        # Propagate nearby dialogue emotion to narrator (contamination rule)
        contam = None
        if sk == "narration":
            for nb_i in (idx - 1, idx + 1):
                if 0 <= nb_i < len(nodes):
                    nb_t = str(nodes[nb_i].get("text") or "")
                    if "!" in nb_t:
                        contam = "fear" if any(w in nb_t.lower() for w in ("pitié", "peur", "fuyez", "mort", "attention")) else "anger"

        emo: Dict[str, float] = {}
        modes: Dict[str, float] = {}
        low = txt.lower()
        if any(w in low for w in ("chuchot", "murmur", "souffl", "baissé")):
            modes["whisper"] = 0.80
            emo["tense"] = 0.50
        elif "!" in txt and any(w in low for w in ("pitié", "lâchez", "au secours", "reculez")):
            emo["fear"] = 0.80
            modes["tremble"] = 0.60
            modes["breathy"] = 0.55
        elif "!" in txt:
            emo["anger"] = 0.70
            modes["shout"] = 0.65

        pause_ms = int(nd.get("pause_before_ms") or (380 if idx > 0 and sk == "dialogue" else 220 if idx > 0 else 0))
        stretch_w = "Pitié" if "pitié" in low and "!" in txt else None

        inst = compile_turn_instruction(
            segment_kind=sk,
            emotions=emo,
            vocal_modes=modes,
            ends_with_excl="!" in txt,
            ends_with_question="?" in txt,
            final_f0_slope_st=-1.8 if ("!" in txt and not emo.get("fear")) else (1.8 if "?" in txt else 0.0),
            leading_pause_ms=pause_ms if idx > 0 else 0,
            stretched_word=stretch_w,
            stretch_ratio=1.9 if stretch_w else 1.0,
            narrator_contamination=contam,
            seed=seed + idx * 19,
        )
        turns.append(
            SceneTurnSpec(
                text=txt,
                instruction=inst,
                segment_kind=sk,
                exact_pause_before_ms=pause_ms if (idx > 0 and pause_ms >= 280) else None,
                stretched_word=stretch_w,
            )
        )
    return turns


@torch.inference_mode()
def run_m1_unseen_evaluation(
    model: VoxCPM2Model,
    *,
    unseen_ref_wav: Path,
    out_dir: Path,
    book2_scenes_json: Optional[Path] = None,
) -> Dict[str, Any]:
    """Render the 7 Marche 1 unseen-voice benchmark scenes at 48 kHz and write UI metadata."""
    dev = torch.device(model.device)
    model.eval()
    # Cast backbone + LoRA cleanly to model inference dtype (`bfloat16` on CUDA) and restore AudioVAE on GPU!
    inf_dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    model.config.dtype = "bfloat16" if dev.type == "cuda" else "float32"
    model.to(device=dev, dtype=inf_dtype)
    model.audio_vae = model.audio_vae.to(device=dev, dtype=torch.float32).eval()
    model.base_lm.setup_cache(1, model.config.max_length, model.device, inf_dtype)
    model.residual_lm.setup_cache(1, model.config.max_length, model.device, inf_dtype)

    eval_dir = out_dir / "eval_wavs"
    eval_dir.mkdir(parents=True, exist_ok=True)
    sr = int(model.sample_rate)

    # Step 0 for Track 02: 2-step Voice Design casting for 75yo cracked elderly woman!
    # First generate a VOICED creaky elderly anchor (0 whisper, full vocal-fold creak!) with LoRA TEMPORARILY DISABLED
    # so vanilla VoxCPM2's 1.8M-hour VoiceDesign prior creates the pure aged timbre, then re-enable LoRA for acting!
    elderly_anchor_path = out_dir / "cast_anchor_elderly_75f.wav"
    model.set_lora_enabled(False)
    torch.manual_seed(107)
    aged_anchor_res = generate_multiturn_scene(
        model,
        [
            SceneTurnSpec(
                text="Approchez donc près de l'âtre, mes enfants... mes vieux os ne supportent plus le vent d'hiver.",
                instruction="75岁苍老沙哑老妇人，嗓音干涩苍老颤抖，语速缓慢低沉, a 75-year-old elderly grandmother with a very old, cracked, hoarse creaky voice and dry vocal fry, speaking slowly",
                segment_kind="dialogue",
            )
        ],
        reference_wav_path=None,
        cfg_value=2.4,
        inference_timesteps=14,
    )
    aged_wav = aged_anchor_res["wav"]
    pk = float(np.max(np.abs(aged_wav))) if aged_wav.size else 1.0
    if pk > 0.01:
        aged_wav = aged_wav * min(1.0, 0.90 / pk)
    sf.write(str(elderly_anchor_path), aged_wav, sr, subtype="PCM_16")
    model.set_lora_enabled(True)

    suites: List[Dict[str, Any]] = [
        {
            "file": "01_m1_unseen_v09_scene_inline_4tours.wav",
            "title": "01 — Revanche directe du 06 (Voix v09 100 % HORS-ENTRAÎNEMENT) : 4 tours continus + pause 600ms + vaste étiré + murmure",
            "mode": "Multi-Turn KV-Cache + LoRA (v09 UNSEEN)",
            "ref": str(unseen_ref_wav),
            "cfg": 2.0,
            "strict_clock": True,
            "turns": [
                SceneTurnSpec(
                    text="La pluie glacée fouettait les pavés de la cour.",
                    instruction="narration calme et posée, ambiance sombre",
                    segment_kind="narration",
                ),
                SceneTurnSpec(
                    text="« Ne bouge pas, recrue ! »",
                    instruction="pause de 640ms, voix rauque qui aboie sèchement avec fureur, chute grave finale",
                    segment_kind="dialogue",
                    exact_pause_before_ms=640,
                ),
                SceneTurnSpec(
                    text="souffla le sergent devant le vaste hall sombre.",
                    instruction="incise narrative plus basse et rapide, en étirant longuement le mot « vaste »",
                    segment_kind="attribution",
                    stretched_word="vaste",
                ),
                SceneTurnSpec(
                    text="« Quelque chose approche dans l'ombre... »",
                    instruction="pause de 320ms, chuchotement étouffé et pressé sous tension",
                    segment_kind="dialogue",
                    exact_pause_before_ms=320,
                ),
            ],
        },
        {
            "file": "02_m1_casting_2temps_vieille_femme_cassée.wav",
            "title": "02 — Correction du 02 (Casting 2-temps) : Vieille femme 75 ans voix cassée (voix parlée + murmure d'effroi)",
            "mode": "2-Step VoiceDesign -> LoRA Multi-Turn",
            "ref": str(elderly_anchor_path),
            "cfg": 2.1,
            "strict_clock": True,
            "turns": [
                SceneTurnSpec(
                    text="Ma vieille gorge est usée par la fumée et les hivers, mon petit...",
                    instruction="voix âgée cassée et chevrotante, débit lent et posé",
                    segment_kind="dialogue",
                ),
                SceneTurnSpec(
                    text="Fermez la porte tout de suite... S'ils aperçoivent la moindre lueur, nous sommes tous perdus !",
                    instruction="pause de 480ms, voix âgée cassée, chuchotement étouffé et pressé, prise de panique",
                    segment_kind="dialogue",
                    exact_pause_before_ms=480,
                ),
            ],
        },
        {
            "file": "03_m1_unseen_v09_aboie_chute_grave.wav",
            "title": "03 — Correction du 05 (v09 UNSEEN) : Aboiement furieux avec chute grave finale sur « bras ! »",
            "mode": "LoRA Cadence FR (v09 UNSEEN)",
            "ref": str(unseen_ref_wav),
            "cfg": 2.1,
            "strict_clock": True,
            "turns": [
                SceneTurnSpec(
                    text="Ne bouge pas, recrue ! Pose cette lame immédiatement ou je te brise le bras !",
                    instruction="voix rauque qui aboie sèchement avec fureur, débit rapide et tranchant, chute grave finale",
                    segment_kind="dialogue",
                )
            ],
        },
        {
            "file": "04_m1_unseen_v09_synonymes_inconnus_contamination.wav",
            "title": "04 — Test Rapprochement Sémantique Pur & Contamination Narrateur (formulations JAMAIS vues à l'entraînement)",
            "mode": "Généralisation Sémantique + Contamination (v09 UNSEEN)",
            "ref": str(unseen_ref_wav),
            "cfg": 2.1,
            "strict_clock": True,
            "turns": [
                SceneTurnSpec(
                    text="Le brouillard glacial montait lentement des marais silencieux.",
                    instruction="récit crépusculaire calme au souffle lourd",
                    segment_kind="narration",
                ),
                SceneTurnSpec(
                    text="« Il est juste derrière la grille ! Courez, pour l'amour du ciel, courez ! »",
                    instruction="pause de 480ms, glapit d'une voix étranglée d'épouvante, à bout d'air",
                    segment_kind="dialogue",
                    exact_pause_before_ms=480,
                ),
                SceneTurnSpec(
                    text="Ses doigts tremblants glissèrent sur le verrou rouillé tandis que des pas lourds faisaient craquer les marches.",
                    instruction="narration contaminée par l'effroi du personnage, souffle court et débit nerveux",
                    segment_kind="narration",
                ),
            ],
        },
        {
            "file": "05_m1_unseen_v09_ab_etirement_vaste.wav",
            "title": "05 — Preuve A/B Étirement Mot Cible (v09 UNSEEN) : « vaste » normal puis « vaste » étiré dans le même flux",
            "mode": "Contrôle Mot Étiré (v09 UNSEEN)",
            "ref": str(unseen_ref_wav),
            "cfg": 2.0,
            "strict_clock": True,
            "turns": [
                SceneTurnSpec(
                    text="Ils traversèrent un vaste couloir de pierre froide.",
                    instruction="narration calme et posée",
                    segment_kind="narration",
                ),
                SceneTurnSpec(
                    text="Puis ils débouchèrent dans un vaste sanctuaire englouti par les ténèbres.",
                    instruction="pause de 640ms, narration ample et sombre, en étirant longuement le mot « vaste »",
                    segment_kind="narration",
                    exact_pause_before_ms=640,
                    stretched_word="vaste",
                ),
            ],
        },
    ]

    # Add real unseen Book 2 Rust DAG scenes if provided!
    if book2_scenes_json is not None and book2_scenes_json.is_file():
        b2_data = json.loads(book2_scenes_json.read_text(encoding="utf-8"))
        for b2_item in b2_data:
            turns = [
                SceneTurnSpec(
                    text=t["text"],
                    instruction=t["instruction"],
                    segment_kind=t.get("segment_kind", "narration"),
                    exact_pause_before_ms=t.get("exact_pause_before_ms"),
                    stretched_word=t.get("stretched_word"),
                )
                for t in b2_item["turns"]
            ]
            suites.append(
                {
                    "file": b2_item["file"],
                    "title": b2_item["title"],
                    "mode": "DAG Rust Auto -> VoxCPM2 LoRA (v09 UNSEEN)",
                    "ref": str(unseen_ref_wav),
                    "cfg": 2.0,
                    "strict_clock": True,
                    "turns": turns,
                }
            )

    compiled: Dict[str, Any] = {}
    for idx_s, sc in enumerate(suites):
        torch.manual_seed(42 + idx_s)
        t_s0 = time.time()
        res = generate_multiturn_scene(
            model,
            sc["turns"],
            reference_wav_path=sc["ref"],
            cfg_value=float(sc["cfg"]),
            inference_timesteps=12,
            enforce_exact_pause_clock=bool(sc["strict_clock"]),
        )
        wav = res["wav"]
        peak = float(np.max(np.abs(wav))) if wav.size else 0.0
        if peak > 0.96:
            wav = wav * (0.94 / peak)
        dur_s = round(float(wav.size) / float(sr), 2)
        sf.write(str(eval_dir / sc["file"]), wav, sr, subtype="PCM_16")
        dt_s = time.time() - t_s0
        print(f"[EVAL M1] {sc['file']} -> {dur_s:.2f}s ({len(sc['turns'])} turns) in {dt_s:.2f}s", flush=True)

        blocks = []
        for sp, tr in zip(res["turn_spans"], sc["turns"]):
            blocks.append(
                {
                    "speaker_id": "elderly_75f_2step" if "vieille" in sc["file"] else "v09_male_dark (UNSEEN)",
                    "archetype": sc["mode"],
                    "segment_kind": tr.segment_kind,
                    "lang": "fr",
                    "num_tokens": sp["patches"],
                    "text": tr.text,
                    "idiolect": {
                        "span_s": f"{sp['start_s']:.2f}s -> {sp['end_s']:.2f}s ({sp['patches']} patches)",
                        "pause_clock_ms": tr.exact_pause_before_ms or 0,
                    },
                    "emotions": {"instruction_fr": f"({tr.instruction})"},
                    "vocal_modes": {"stretched_word": tr.stretched_word or "—"},
                    "track_a": f"TOUR #{sp['turn_index'] + 1} ENVOYÉ DANS LE KV-CACHE :\n{tr.formatted_prompt()}",
                }
            )
        compiled[sc["file"]] = {
            "file": sc["file"],
            "title": sc["title"],
            "mode": sc["mode"],
            "duration_s": dur_s,
            "source_text": " ".join(t.text for t in sc["turns"]),
            "target_type": "VoxCPM2 + Liseor Multi-Turn LoRA",
            "sample_rate": sr,
            "voice_map": {"reader": "Ancre 2-temps 75 ans" if "vieille" in sc["file"] else "v09_male_dark (100% HORS-ENTRAÎNEMENT)"},
            "inference": {
                "solver": "Interleaved KV-Cache + Single AudioVAE 48k",
                "nfe": 12,
                "guidance_mode": "CFG-Zero* + Sway",
                "cfg_scale": sc["cfg"],
                "temperature": 1.0,
                "sway_coef": 1.0,
                "seed": 42 + idx_s,
            },
            "compiled_prompts": [
                {
                    "window_id": "continuous_kv_scene",
                    "total_tokens": res["total_patches"],
                    "subframe_ms": 160,
                    "blocks": blocks,
                }
            ],
        }

    (eval_dir / "compiled_prompts.json").write_text(json.dumps(compiled, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "model_config.json").write_text(
        json.dumps(
            {
                "model": "Liseor-Director x VoxCPM2 (LoRA r=32 multi-turn)",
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
    book2_scenes_json: Optional[Path] = None,
    max_steps: int = 1600,
    batch_size: int = 4,
    grad_accum: int = 4,
    lr: float = 1.0e-4,
    lora_r: int = 32,
    lora_alpha: int = 32,
    eval_every: int = 200,
    max_seq_len: int = 1536,
    device: str = "cuda",
) -> Dict[str, Any]:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    if not Path(model_path_or_id).is_dir():
        from huggingface_hub import snapshot_download

        local_model_dir = snapshot_download(repo_id=model_path_or_id)
    else:
        local_model_dir = model_path_or_id

    lora_cfg = default_liseor_lora_config(r=lora_r, alpha=lora_alpha)
    print(f"[TRAIN] Loading VoxCPM2Model from {local_model_dir} (r={lora_r}, alpha={lora_alpha})...", flush=True)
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
    print(f"[TRAIN] Preloaded {len(train_ds)} train scenes + {len(val_ds)} val scenes in RAM", flush=True)

    collate = lambda b: collate_multiturn_batch(b, max_len=max_seq_len)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate, drop_last=len(train_ds) >= batch_size)
    val_loader = DataLoader(val_ds, batch_size=min(batch_size, max(1, len(val_ds))), shuffle=False, collate_fn=collate)

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    warmup_steps = min(120, max(10, max_steps // 10))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
        return 0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp_bf16 = torch.device(device).type == "cuda"

    val0 = evaluate_val_loss(model, val_loader, device, use_amp_bf16)
    print(f"[VAL step=0] {val0}", flush=True)
    best_val = val0["val_total"]
    history: List[Dict[str, Any]] = [{"step": 0, **val0}]

    best_dir = out_dir / "lora_best"
    final_dir = out_dir / "lora_final"
    best_dir.mkdir(parents=True, exist_ok=True)
    final_dir.mkdir(parents=True, exist_ok=True)
    save_file(model.get_lora_state_dict(), str(best_dir / "lora_weights.safetensors"))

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
                improved = vm["val_total"] < best_val
                if improved:
                    best_val = vm["val_total"]
                    save_file(model.get_lora_state_dict(), str(best_dir / "lora_weights.safetensors"))
                rec = {"step": step, **vm, "best": improved}
                history.append(rec)
                print(f"[VAL step={step}] {vm} {'*BEST*' if improved else ''}", flush=True)

    save_file(model.get_lora_state_dict(), str(final_dir / "lora_weights.safetensors"))
    # Reload best LoRA checkpoint before running unseen-voice 48 kHz evaluation!
    model.load_lora_weights(str(best_dir))

    eval_summary: Dict[str, Any] = {}
    if unseen_ref_wav is not None and unseen_ref_wav.is_file():
        eval_summary = run_m1_unseen_evaluation(
            model,
            unseen_ref_wav=unseen_ref_wav,
            out_dir=out_dir,
            book2_scenes_json=book2_scenes_json,
        )

    train_report = {
        "max_steps": max_steps,
        "trainable_params_m": round(n_trainable / 1e6, 3),
        "best_val_total": best_val,
        "val_history": history,
        "elapsed_s": round(time.time() - t0, 1),
        **eval_summary,
    }
    (out_dir / "train_report.json").write_text(json.dumps(train_report, indent=2), encoding="utf-8")
    print("[TRAIN] COMPLETE | M1_LORA_SUCCESS", flush=True)
    return train_report


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Liseor x VoxCPM2 Multi-Turn LoRA & evaluate on unseen voice.")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model-id", default="openbmb/VoxCPM2")
    ap.add_argument("--unseen-ref-wav", type=Path, default=None)
    ap.add_argument("--book2-scenes-json", type=Path, default=None)
    ap.add_argument("--max-steps", type=int, default=1600)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--max-seq-len", type=int, default=1536)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    train_lora(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        model_path_or_id=args.model_id,
        unseen_ref_wav=args.unseen_ref_wav,
        book2_scenes_json=args.book2_scenes_json,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        eval_every=args.eval_every,
        max_seq_len=args.max_seq_len,
        device=args.device,
    )


if __name__ == "__main__":
    main()
