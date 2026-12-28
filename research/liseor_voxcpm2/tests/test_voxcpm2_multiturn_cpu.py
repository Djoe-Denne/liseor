"""CPU-only QA & bit-exact training/inference parity tests for Liseor x VoxCPM2."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from safetensors.torch import save_file
import torch
import torch.nn as nn
from einops import rearrange
from voxcpm.model.voxcpm2 import VoxCPM2Model, VoxCPMConfig, VoxCPMDitConfig, VoxCPMEncoderConfig
from voxcpm.modules.locdit import CfmConfig
from voxcpm.modules.minicpm4 import MiniCPM4Config

RESEARCH_VOX = Path(__file__).resolve().parents[1]
if str(RESEARCH_VOX) not in sys.path:
    sys.path.insert(0, str(RESEARCH_VOX))

from liseor_voxcpm2.dataset_builder import build_voxcpm2_multiturn_dataset, load_voxcpm2_tokenizer  # noqa: E402
from liseor_voxcpm2.multiturn_engine import (  # noqa: E402
    PackedTurnTrainInput,
    collate_multiturn_batch,
    generate_multiturn_scene,
    pack_multiturn_sequence,
)
from liseor_voxcpm2.tag_grammar import SceneTurnSpec, compile_turn_instruction  # noqa: E402
from liseor_voxcpm2.train_lora import (  # noqa: E402
    PreEncodedMultiTurnDataset,
    default_liseor_lora_config,
    forward_efficient,
    prepare_model_for_lora_training,
)


class _DummyTokenizer:
    """Deterministic char-level stub wrapping real LlamaTokenizerFast interface for fast CPU model tests."""

    vocab: dict = {}

    def __call__(self, text: str):
        return [200 + (ord(c) % 300) for c in text]

    def encode(self, text: str, add_special_tokens: bool = False):
        return [200 + (ord(c) % 300) for c in text]


class _DummyAudioVAE(nn.Module):
    def __init__(self, latent_dim: int = 16) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.chunk_size = 640
        self.decode_chunk_size = 1920
        self.sample_rate = 16000
        self.out_sample_rate = 48000
        self.dummy = nn.Linear(latent_dim, latent_dim)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        b, _, t = z.shape
        return torch.zeros((b, 1, t * 120), dtype=torch.float32)


def _make_tiny_voxcpm2(lora: bool = True) -> VoxCPM2Model:
    torch.manual_seed(123)
    lm_cfg = MiniCPM4Config(
        bos_token_id=1,
        eos_token_id=2,
        hidden_size=64,
        intermediate_size=128,
        max_position_embeddings=1024,
        num_attention_heads=4,
        num_hidden_layers=2,
        num_key_value_heads=2,
        kv_channels=16,
        rms_norm_eps=1e-5,
        rope_theta=10000,
        vocab_size=600,
        use_mup=False,
        scale_emb=12.0,
        dim_model_base=64,
        scale_depth=1.4,
        rope_scaling={"type": "longrope", "long_factor": [1.0] * 8, "short_factor": [1.0] * 8, "original_max_position_embeddings": 1024},
    )
    cfg = VoxCPMConfig(
        lm_config=lm_cfg,
        patch_size=4,
        feat_dim=16,
        residual_lm_num_layers=2,
        residual_lm_no_rope=True,
        scalar_quantization_latent_dim=16,
        scalar_quantization_scale=5,
        encoder_config=VoxCPMEncoderConfig(hidden_dim=64, ffn_dim=128, num_heads=4, num_layers=2, kv_channels=16),
        dit_config=VoxCPMDitConfig(hidden_dim=64, ffn_dim=128, num_heads=4, num_layers=2, kv_channels=16, cfm_config=CfmConfig()),
        max_length=512,
        device="cpu",
        dtype="float32",
    )
    l_cfg = default_liseor_lora_config(r=4, alpha=4, dropout=0.0) if lora else None
    model = VoxCPM2Model(cfg, tokenizer=_DummyTokenizer(), audio_vae=_DummyAudioVAE(16), lora_config=l_cfg, device="cpu")
    model.text_tokenizer = _DummyTokenizer()
    return model


class TestLiseorVoxCPM2CPU(unittest.TestCase):
    def test_tag_grammar_and_glokta_rule(self) -> None:
        inst_bark = compile_turn_instruction(
            segment_kind="dialogue",
            emotions={"anger": 0.85},
            vocal_modes={"shout": 0.80, "gravel": 0.70},
            ends_with_excl=True,
            final_f0_slope_st=-2.2,
            leading_pause_ms=610,
            stretched_word="vaste",
            stretch_ratio=1.9,
            seed=3,
        )
        self.assertIn("600ms", inst_bark)
        self.assertIn("vaste", inst_bark)
        self.assertTrue(any(k in inst_bark for k in ("chute grave", "descendante")))

        # Glokta Rule: internal monologue must NOT emit shouting/raspy bark even with anger=0.85
        inst_mono = compile_turn_instruction(
            segment_kind="internal_monologue",
            emotions={"anger": 0.85},
            vocal_modes={"shout": 0.80, "gravel": 0.75},
            seed=3,
        )
        self.assertTrue(any(k in inst_mono for k in ("monologue", "pensée", "réflexion")))
        self.assertFalse(any(k in inst_mono for k in ("aboie", "hurle", "tonne", "éructe")))

    def test_bit_exact_multiturn_forward_vs_kvcache_inference_parity(self) -> None:
        model = _make_tiny_voxcpm2(lora=True).eval()
        rng = np.random.default_rng(7)
        ref_p = rng.standard_normal((5, 4, 16)).astype(np.float32) * 0.4
        turn_specs = [
            SceneTurnSpec(text="La pluie tombait.", instruction="narration calme"),
            SceneTurnSpec(text="« Ne bouge pas ! »", instruction="pause de 600ms, aboie sèchement"),
            SceneTurnSpec(text="souffla le garde.", instruction="incise basse, mot « vaste » étiré"),
        ]
        gt_patches = [
            rng.standard_normal((4, 4, 16)).astype(np.float32) * 0.4,
            rng.standard_normal((3, 4, 16)).astype(np.float32) * 0.4,
            rng.standard_normal((5, 4, 16)).astype(np.float32) * 0.4,
        ]

        # 1. Compute `dit_hidden` and `stop_logits` via training batch path (`pack_multiturn_sequence`)
        packed_turns = [
            PackedTurnTrainInput(text_ids=model.text_tokenizer(ts.formatted_prompt()), audio_patches=gp)
            for ts, gp in zip(turn_specs, gt_patches)
        ]
        sample = pack_multiturn_sequence(ref_p, packed_turns, patch_size=4, feat_dim=16, device="cpu")
        batch = collate_multiturn_batch([sample])

        with torch.no_grad():
            tt = batch["text_tokens"]
            tm = batch["text_mask"].float()
            af = batch["audio_feats"].float()
            am = batch["audio_mask"].float()
            lm_m = batch["loss_mask"]

            f_emb = model.enc_to_lm_proj(model.feat_encoder(af))
            t_emb = model.base_lm.embed_tokens(tt)
            comb = tm.unsqueeze(-1) * t_emb + am.unsqueeze(-1) * f_emb
            enc_out, _ = model.base_lm(inputs_embeds=comb, is_causal=True)
            enc_out = model.fsq_layer(enc_out) * am.unsqueeze(-1) + enc_out * tm.unsqueeze(-1)
            lm_h = torch.cat((torch.zeros_like(enc_out[:, 0:1, :]), enc_out[:, :-1, :]), dim=1)
            res_in = model.fusion_concat_proj(torch.cat((enc_out, am.unsqueeze(-1) * f_emb), dim=-1))
            res_out, _ = model.residual_lm(inputs_embeds=res_in, is_causal=True)
            res_h = torch.cat((torch.zeros_like(res_out[:, 0:1, :]), res_out[:, :-1, :]), dim=1)
            train_dit_h = torch.cat((model.lm_to_dit_proj(lm_h), model.res_to_dit_proj(res_h)), dim=-1)[0]
            train_stop_l = model.stop_head(model.stop_actn(model.stop_proj(lm_h)))[0]

            target_positions = (lm_m[0] == 1).nonzero(as_tuple=True)[0]
            train_dit_targets = train_dit_h[target_positions]
            train_stop_targets = train_stop_l[target_positions]

            # Verify continuous boundary `feat_cond` across Turn 0 -> Turn 1 -> Turn 2
            feat_cond = torch.cat((torch.zeros_like(af[:, 0:1, ...]), af[:, :-1, ...]), dim=1)[0]
            t1_first_pos = int(target_positions[4].item())
            t2_first_pos = int(target_positions[4 + 3].item())
            np.testing.assert_allclose(feat_cond[t1_first_pos].numpy(), gt_patches[0][-1], atol=1e-6)
            np.testing.assert_allclose(feat_cond[t2_first_pos].numpy(), gt_patches[1][-1], atol=1e-6)

        # 2. Compute `dit_hidden` and `stop_logits` via step-by-step continuous KV-cache inference engine!
        inf_res = generate_multiturn_scene(
            model,
            turn_specs,
            ref_patches_override=torch.from_numpy(ref_p),
            teacher_force_patches=[torch.from_numpy(x) for x in gt_patches],
        )
        inf_dit_targets = torch.cat(inf_res["dit_hiddens_per_turn"], dim=0)
        inf_stop_targets = torch.cat(inf_res["stop_logits_per_turn"], dim=0)

        max_dit_diff = float((train_dit_targets - inf_dit_targets).abs().max().item())
        max_stop_diff = float((train_stop_targets - inf_stop_targets).abs().max().item())
        self.assertLess(max_dit_diff, 1e-5, f"Multi-turn KV-cache dit_hidden mismatch: {max_dit_diff}")
        self.assertLess(max_stop_diff, 1e-5, f"Multi-turn KV-cache stop_logits mismatch: {max_stop_diff}")

        # 3. Verify rolling KV-cache window (`max_kv_turns=3, kv_overlap_turns=2`) runs cleanly across 7 turns!
        seven_turns = [
            SceneTurnSpec(text=f"Phrase numéro {j}.", instruction="narration calme", exact_pause_before_ms=320 if j == 2 else None)
            for j in range(7)
        ]
        roll_res = generate_multiturn_scene(
            model,
            seven_turns,
            ref_patches_override=torch.from_numpy(ref_p),
            inference_timesteps=2,
            max_patches_per_turn=4,
            max_kv_turns=3,
            kv_overlap_turns=2,
        )
        self.assertEqual(len(roll_res["turn_spans"]), 7)
        self.assertGreater(roll_res["wav"].size, 100)

    def test_lora_freeze_gradients_and_checkpoint_roundtrip(self) -> None:
        model = _make_tiny_voxcpm2(lora=True)
        trainable = prepare_model_for_lora_training(model, device="cpu")
        self.assertGreater(len(trainable), 10)

        # Verify speaker reference encoder, AudioVAE, and token embeddings have 0 trainable params
        for name, p in model.named_parameters():
            if any(k in name for k in ("audio_vae", "feat_encoder", "enc_to_lm_proj", "embed_tokens")):
                self.assertFalse(p.requires_grad, f"{name} must stay frozen!")

        rng = np.random.default_rng(11)
        s = pack_multiturn_sequence(
            rng.standard_normal((4, 4, 16)).astype(np.float32) * 0.2,
            [
                PackedTurnTrainInput(text_ids=[205, 210, 215], audio_patches=rng.standard_normal((3, 4, 16)).astype(np.float32) * 0.2),
                PackedTurnTrainInput(text_ids=[220, 225], audio_patches=rng.standard_normal((3, 4, 16)).astype(np.float32) * 0.2),
            ],
            patch_size=4,
            feat_dim=16,
        )
        batch = collate_multiturn_batch([s])
        opt = torch.optim.AdamW(trainable, lr=5e-3)
        model.train()
        opt.zero_grad()
        out = forward_efficient(model, batch, progress=0.2)
        loss = out["loss/diff"] + out["loss/stop"]
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()

        # Confirm gradients reach base_lm, residual_lm, DiT, and projection LoRA matrices
        grad_groups = {"base_lm": False, "residual_lm": False, "feat_decoder": False, "lm_to_dit_proj": False}
        for name, p in model.named_parameters():
            if p.requires_grad and p.grad is not None and float(p.grad.abs().max().item()) > 0.0:
                for gk in grad_groups:
                    if name.startswith(gk):
                        grad_groups[gk] = True
        for gk, ok in grad_groups.items():
            self.assertTrue(ok, f"No non-zero LoRA gradient reached {gk}!")

        opt.step()

        # Checkpoint save + reload roundtrip
        td = Path(tempfile.mkdtemp(prefix="voxcpm2_lora_test_"))
        try:
            ckpt_p = td / "lora_weights.safetensors"
            sd_before = model.get_lora_state_dict()
            save_file(sd_before, str(ckpt_p))
            model.reset_lora_weights()
            loaded, skipped = model.load_lora_weights(str(td))
            self.assertEqual(len(skipped), 0)
            self.assertEqual(len(loaded), len(sd_before))
            sd_after = model.get_lora_state_dict()
            for k in sd_before:
                self.assertTrue(torch.allclose(sd_before[k], sd_after[k], atol=1e-7))
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_real_shard_dataset_mini_smoke(self) -> None:
        shards_root = Path(os.environ.get("LISEOR_SHARDS_ROOT", "work/liseor_v2_shards"))
        packed_root = Path(os.environ.get("LISEOR_PACKED_BOOKS_ROOT", "work/packed_books"))
        if not (shards_root / "train.jsonl").is_file() or not packed_root.is_dir():
            self.skipTest("Local shards not mounted")
        td = Path(tempfile.mkdtemp(prefix="voxcpm2_ds_smoke_"))
        try:
            rep = build_voxcpm2_multiturn_dataset(
                shards_root=shards_root,
                packed_books_root=packed_root,
                out_dir=td,
                held_out_speakers=("v09_male_dark",),
                max_fr_hours=0.12,
                max_chapters_per_book=1,
            )
            self.assertGreater(rep["fr_match_rate_pct"], 92.0)
            self.assertNotIn("v09_male_dark", rep["speaker_hours"])
            self.assertGreater(rep["train_scenes"], 5)

            ds = PreEncodedMultiTurnDataset(td / "train_scenes.jsonl", preload_ram=True)
            b = collate_multiturn_batch([ds[0], ds[min(1, len(ds) - 1)]])
            self.assertTrue(torch.isfinite(b["audio_feats"]).all().item())
            # Every scene must have >= 1 stop flag (`label == 1`) masked inside `loss_mask == 1`
            self.assertGreater(int((b["labels"][0] * b["loss_mask"][0]).sum().item()), 0)
        finally:
            shutil.rmtree(td, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
