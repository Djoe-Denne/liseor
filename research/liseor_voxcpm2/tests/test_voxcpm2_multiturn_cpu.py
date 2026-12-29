"""CPU-only QA, regression, and bit-exact parity test suite for Liseor x VoxCPM2 (Mono-Reader Continuous)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from voxcpm.model.voxcpm2 import VoxCPM2Model, VoxCPMConfig, VoxCPMDitConfig, VoxCPMEncoderConfig
from voxcpm.modules.locdit import CfmConfig
from voxcpm.modules.minicpm4 import MiniCPM4Config

RESEARCH_VOX = Path(__file__).resolve().parents[1]
RESEARCH_CFM = Path(__file__).resolve().parents[2] / "liseor_cfm"
for _p in (RESEARCH_VOX, RESEARCH_CFM):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from liseor_cfm.build_listening_page import build_listening_page  # noqa: E402
from liseor_cfm.config import EMOTION_AXES, VOCAL_MODE_AXES  # noqa: E402
from liseor_cfm.ears_ingest import CURATED_EARS_CLIPS  # noqa: E402
from liseor_cfm.phonemes import PhonemeVocab  # noqa: E402

from liseor_voxcpm2.dag_bridge import (  # noqa: E402
    MonoReaderCompileOptions,
    PronunciationGlossary,
    apply_fr_proper_noun_respelling,
    compile_chapter_dag_to_mono_turns,
)
from liseor_voxcpm2.dataset_builder import (  # noqa: E402
    _build_chapter_phone_index,
    _recover_window_words_and_spans,
    build_voxcpm2_multiturn_dataset,
    classify_verbatim_french_segment_kind,
    compile_calibrated_subturns,
    compute_speaker_calibration_stats,
    split_words_into_raw_subturns,
)
from liseor_voxcpm2.derived_anchors import (  # noqa: E402
    DEFAULT_ANCHOR_PRESETS,
    build_derived_anchor_bank,
    select_anchor_key_for_turn,
)
from liseor_voxcpm2.eval_debridled import (  # noqa: E402
    analyze_studio_anchor_acoustics,
    build_studio_voicedesign_anchor,
    select_best_studio_anchor_candidate,
)
from liseor_voxcpm2.multiturn_engine import (  # noqa: E402
    AUDIO_END_ID,
    PackedTurnTrainInput,
    apply_c1_soft_knee_limiter,
    apply_continuous_dynamic_envelope,
    build_verified_silence_patch,
    cast_model_for_inference_preserving_vae_fp32,
    collate_multiturn_batch,
    compute_safe_max_patches,
    generate_multiturn_scene,
    pack_multiturn_sequence,
    set_lora_scale,
)
from liseor_voxcpm2.synthesis_port import (  # noqa: E402
    CosyVoice3SeedVCAdapter,
    HybridRoutedSynthesisAdapter,
    SceneSynthesisRequest,
    SeedVC44kAdapter,
    SynthesisBackendPort,
    VoiceConversionPort,
    VoxCPM2HybridDerivedAdapter,
    build_english_acting_prompt,
    build_vivid_french_acting_prompt,
)
from liseor_voxcpm2.tag_grammar import (  # noqa: E402
    SceneTurnSpec,
    compile_turn_instruction,
    sanitize_spoken_text,
)
from liseor_voxcpm2.train_lora import (  # noqa: E402
    LORA_CONFIG_FILENAME,
    PreEncodedMultiTurnDataset,
    _update_early_stopping,
    default_liseor_lora_config,
    forward_efficient,
    load_liseor_lora_config,
    load_lora_weights_verified,
    prepare_model_for_lora_training,
    save_lora_checkpoint,
    select_vram_safe_batch_config,
)


class _DummyTokenizer:
    """Deterministic char-level tokenizer matching LlamaTokenizerFast interface for fast CPU tests."""

    vocab: dict = {}

    def __call__(self, text: str):
        return [200 + (ord(c) % 300) for c in text]

    def encode(self, text: str, add_special_tokens: bool = False):
        return [200 + (ord(c) % 300) for c in text]


class _SpyAudioVAE(nn.Module):
    """Realistic 48 kHz counting spy AudioVAE v2 (`1 frame = 40 ms = 1920 samples`).

    - High-norm latent frames decode to a 220 Hz sine (`~ -14 dBFS`, speech proxy).
    - Low-norm latent frames (`rms < 0.15`) decode to `-62 dBFS` room-tone floor (silence proxy).
    - Tracks `decode_calls` and `encode_calls` for verifying single-pass decoding & silence fallback.
    """

    def __init__(self, latent_dim: int = 16) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.chunk_size = 640
        self.decode_chunk_size = 1920  # 40 ms @ 48 kHz
        self.sample_rate = 16000
        self.out_sample_rate = 48000
        self.weight_probe = nn.Linear(latent_dim, latent_dim)
        self.decode_calls: int = 0
        self.encode_calls: int = 0

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        self.decode_calls += 1
        b, _d, t_frames = z.shape
        out = torch.zeros((b, 1, t_frames * self.decode_chunk_size), dtype=torch.float32, device=z.device)
        t_axis = torch.arange(self.decode_chunk_size, dtype=torch.float32, device=z.device) / float(self.out_sample_rate)
        tone = 0.25 * torch.sin(2.0 * np.pi * 220.0 * t_axis)
        quiet = 0.0005 * torch.sin(2.0 * np.pi * 60.0 * t_axis)
        for bi in range(b):
            for fi in range(t_frames):
                frm_rms = float(z[bi, :, fi].float().pow(2).mean().sqrt().item())
                amp_wave = tone * min(2.0, frm_rms / 0.5) if frm_rms >= 0.15 else quiet
                s0 = fi * self.decode_chunk_size
                out[bi, 0, s0 : s0 + self.decode_chunk_size] = amp_wave
        return out

    def encode(self, wav: torch.Tensor, sr: int) -> torch.Tensor:
        del sr
        self.encode_calls += 1
        b, n_samp = wav.shape
        n_frames = max(1, n_samp // self.chunk_size)
        rms = float(wav.float().pow(2).mean().sqrt().item())
        scale = 0.02 if rms < 0.01 else 0.7
        return torch.full((b, self.latent_dim, n_frames), scale, dtype=torch.float32, device=wav.device)


class _CallableModule(nn.Module):
    """Wrap a callable as an `nn.Module` so PyTorch allows swapping child submodules in tests."""

    def __init__(self, fn) -> None:
        super().__init__()
        self._fn = fn

    def forward(self, *args, **kwargs):
        return self._fn(*args, **kwargs)


class _DeterministicTestG2P:
    """Offline G2P stub mapping each alphabetic word to distinct valid IPA symbols from `PhonemeVocab`."""

    def __init__(self) -> None:
        vocab = PhonemeVocab()
        self._vowels = [s for s in vocab.id_to_sym if vocab.is_vowel(s) and not s.startswith("<")][:8]
        self._consonants = [
            s for s in vocab.id_to_sym
            if (not vocab.is_vowel(s)) and (not s.startswith("<")) and len(s) == 1
        ][:14]

    def phonemize_words(self, text: str):
        out = []
        for m in re.finditer(r"([A-Za-zÀ-ÖØ-öø-ÿœŒæÆ'’\-]+)([.,!?;:…»\"”]*)", text):
            surf = m.group(1)
            punct = m.group(2)
            # Build deterministic 3-phone signature (`C V C`) unique per word
            h = sum((idx + 1) * ord(ch.lower()) for idx, ch in enumerate(surf))
            c1 = self._consonants[h % len(self._consonants)]
            v1 = self._vowels[(h // 7) % len(self._vowels)]
            c2 = self._consonants[(h // 19) % len(self._consonants)]
            out.append(SimpleNamespace(surface=surf, phonemes=[c1, v1, c2], trailing_punct=punct))
        return out


def _make_tiny_voxcpm2(
    *,
    lora: bool = True,
    use_mup: bool = True,
    scale_emb: float = 12.0,
    max_length: int = 512,
    lora_r: int = 4,
    lora_alpha: int = 8,
    nonzero_lora_b: bool = True,
) -> VoxCPM2Model:
    torch.manual_seed(123)
    lm_cfg = MiniCPM4Config(
        bos_token_id=1,
        eos_token_id=2,
        hidden_size=64,
        intermediate_size=128,
        max_position_embeddings=max(max_length, 512),
        num_attention_heads=4,
        num_hidden_layers=2,
        num_key_value_heads=2,
        kv_channels=16,
        rms_norm_eps=1e-5,
        rope_theta=10000,
        vocab_size=600,
        use_mup=use_mup,
        scale_emb=scale_emb,
        dim_model_base=64,
        scale_depth=1.4,
        rope_scaling={
            "type": "longrope",
            "long_factor": [1.0] * 8,
            "short_factor": [1.0] * 8,
            "original_max_position_embeddings": max(max_length, 512),
        },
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
        max_length=max_length,
        device="cpu",
        dtype="float32",
    )
    l_cfg = default_liseor_lora_config(r=lora_r, alpha=lora_alpha, dropout=0.0) if lora else None
    model = VoxCPM2Model(cfg, tokenizer=_DummyTokenizer(), audio_vae=_SpyAudioVAE(16), lora_config=l_cfg, device="cpu")
    model.text_tokenizer = _DummyTokenizer()
    if lora and nonzero_lora_b:
        # Seed non-zero lora_B so LoRA scaling, forward parity, and checkpoint roundtrips are non-trivial!
        with torch.no_grad():
            g = torch.Generator().manual_seed(777)
            for mod in model._iter_lora_modules():
                if mod.lora_B is not None:
                    mod.lora_B.normal_(0.0, 0.05, generator=g)
    return model


class TestLiseorVoxCPM2CPU(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. Tag Grammar: Glokta Rule, Shout vs Firm, Tremor, EARS Stems, Parens
    # ------------------------------------------------------------------
    def test_tag_grammar_glokta_shout_vs_firm_tremor_ears_and_parens(self) -> None:
        # True high-energy shout emits shout vocabulary, stretched word, downward cadence, NEVER `(pause de Xms)`!
        inst_shout = compile_turn_instruction(
            segment_kind="dialogue",
            emotions={"anger": 0.85},
            vocal_modes={"shout": 0.85, "gravel": 0.70},
            rms_rel_db=5.5,
            ends_with_excl=True,
            final_f0_slope_st=-2.2,
            leading_pause_ms=640,
            stretched_word="vaste",
            stretch_ratio=2.1,
            seed=3,
        )
        self.assertNotIn("pause", inst_shout.lower(), "Pause timing must live in 40 ms latent clock, not prompt text!")
        self.assertNotIn("640", inst_shout)
        self.assertIn("vaste", inst_shout)
        self.assertTrue(any(k in inst_shout for k in ("hurle", "aboie", "crie", "tonne")))
        self.assertTrue(any(k in inst_shout for k in ("chute grave", "descendante")))

        # Bug #3: calm +2.5 dB narration with mild anger/excl must emit firm/assertive, NEVER shout!
        inst_firm = compile_turn_instruction(
            segment_kind="narration",
            emotions={"anger": 0.35},
            vocal_modes={"shout": 0.05},
            rms_rel_db=2.5,
            ends_with_excl=True,
            seed=5,
        )
        self.assertFalse(any(k in inst_firm for k in ("hurle", "aboie", "crie à pleine", "tonne")), f"False positive shout: {inst_firm}")
        self.assertTrue(any(k in inst_firm for k in ("ferme", "sèche", "dur", "pressante")), f"Expected firm register: {inst_firm}")

        # HIGH-02: canonical VOCAL_MODE_AXES key "tremor" activates fear/tremor vocabulary
        inst_tremor = compile_turn_instruction(
            segment_kind="dialogue",
            emotions={"tense": 0.35},
            vocal_modes={"tremor": 0.75},
            seed=2,
        )
        self.assertTrue(any(k in inst_tremor for k in ("chevrotante", "tremblant", "peur", "fébrile")), f"tremor ignored: {inst_tremor}")

        # Glokta Rule: InternalMonologue suppresses shout, gravel, elderly creak, F0 shift, and character_cue
        inst_mono = compile_turn_instruction(
            segment_kind="internal_monologue",
            emotions={"anger": 0.85},
            vocal_modes={"shout": 0.85, "gravel": 0.80},
            f0_shift_st=-3.0,
            is_elderly_cracked=True,
            character_cue="en incarnant le personnage d'une voix bourrue et rocailleuse",
            seed=3,
        )
        self.assertTrue(any(k in inst_mono for k in ("monologue", "pensée", "réflexion")))
        for forbidden in ("aboie", "hurle", "tonne", "rocailleuse", "âgée", "grave", "incarnant"):
            self.assertNotIn(forbidden, inst_mono.lower(), f"Glokta Rule violated ({forbidden}): {inst_mono}")

        # HIGH-04: Every curated EARS stem produces non-empty semantically aligned tags; amusement is warm, NOT ironic!
        for stem in CURATED_EARS_CLIPS:
            inst_e = compile_turn_instruction(segment_kind="dialogue", ears_clip_stem=stem, seed=11)
            self.assertTrue(len(inst_e) > 5, f"Empty EARS instruction for {stem}")
        inst_amuse = compile_turn_instruction(segment_kind="dialogue", ears_clip_stem="emo_amusement_sentences", seed=1)
        self.assertTrue(any(k in inst_amuse for k in ("amusée", "sourire", "enjoué", "souriant")), f"Amusement misclassified: {inst_amuse}")
        self.assertNotIn("ironique", inst_amuse)
        self.assertNotIn("sarcasme", inst_amuse)
        inst_pain = compile_turn_instruction(segment_kind="dialogue", ears_clip_stem="emo_pain_sentences", seed=1)
        self.assertTrue(any(k in inst_pain for k in ("douleur", "souffrance", "angoisse")), f"Pain missed: {inst_pain}")

        # Single leading `(...)` guarantee: spoken text strips HTML & converts inline/outer parens cleanly
        self.assertEqual(sanitize_spoken_text("<i>(« Pitié », j'en ai assez.)</i>"), "« Pitié », j'en ai assez.")
        self.assertEqual(sanitize_spoken_text("Il recula (sans un bruit) vers la porte."), "Il recula, sans un bruit, vers la porte.")
        ts = SceneTurnSpec(text="Oui (dit-il) !", instruction="(ton ferme)")
        fp = ts.formatted_prompt()
        self.assertEqual(fp.count("("), 1)
        self.assertEqual(fp.count(")"), 1)
        self.assertEqual(fp, "(ton ferme) Oui, dit-il!")

    # ------------------------------------------------------------------
    # 2. `forward_efficient` Parity vs Real `VoxCPM2Model.forward` (use_mup=True, Padded B=2, Empty Mask)
    # ------------------------------------------------------------------
    def test_forward_efficient_parity_mup_padded_and_empty_mask(self) -> None:
        model = _make_tiny_voxcpm2(lora=True, use_mup=True, scale_emb=12.0, nonzero_lora_b=True)
        prepare_model_for_lora_training(model, device="cpu")
        model.train()

        rng = np.random.default_rng(42)
        s1 = pack_multiturn_sequence(
            rng.standard_normal((4, 4, 16)).astype(np.float32) * 0.3,
            [
                PackedTurnTrainInput(text_ids=[205, 210, 215], audio_patches=rng.standard_normal((3, 4, 16)).astype(np.float32) * 0.3),
                PackedTurnTrainInput(text_ids=[220, 225], audio_patches=rng.standard_normal((2, 4, 16)).astype(np.float32) * 0.3),
            ],
            patch_size=4,
            feat_dim=16,
        )
        # Shorter sample -> padded inside batch `B=2`!
        s2 = pack_multiturn_sequence(
            rng.standard_normal((3, 4, 16)).astype(np.float32) * 0.3,
            [
                PackedTurnTrainInput(text_ids=[230, 235], audio_patches=rng.standard_normal((2, 4, 16)).astype(np.float32) * 0.3),
            ],
            patch_size=4,
            feat_dim=16,
        )
        batch = collate_multiturn_batch([s1, s2])

        # Reference: real upstream `VoxCPM2Model.forward`
        # Note: compute_loss samples random CFM noise/time; seed RNG identically and compare loss/stop + deterministic grad flow,
        # and verify compute_loss matches when tgt_mask selects the exact same active rows by running deterministic noise stub!
        orig_compute_loss = model.feat_decoder.compute_loss

        def _det_compute_loss(x1, mu, cond, tgt_mask=None, progress=0.0):
            del progress
            # Deterministic quadratic flow surrogate matching upstream's tgt_mask weighting exactness
            per_tok = (x1 - cond).pow(2).mean(dim=(1, 2)) + mu.pow(2).mean(dim=-1)
            if tgt_mask is not None:
                if tgt_mask.ndim == 3:
                    m = tgt_mask.mean(dim=(1, 2)).to(per_tok.dtype)
                elif tgt_mask.ndim == 2:
                    m = tgt_mask.mean(dim=-1).to(per_tok.dtype)
                else:
                    m = tgt_mask.reshape(-1).to(per_tok.dtype)
                return (per_tok * m).sum() / torch.clamp(m.sum(), min=1.0)
            return per_tok.mean()

        model.feat_decoder.compute_loss = _det_compute_loss
        try:
            model.zero_grad()
            out_ref = model.forward(
                text_tokens=batch["text_tokens"],
                text_mask=batch["text_mask"],
                audio_feats=batch["audio_feats"],
                audio_mask=batch["audio_mask"],
                loss_mask=batch["loss_mask"],
                position_ids=batch["position_ids"],
                labels=batch["labels"],
                progress=0.3,
            )
            (out_ref["loss/diff"] + out_ref["loss/stop"]).backward()
            grads_ref = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad and p.grad is not None}

            model.zero_grad()
            out_eff = forward_efficient(model, batch, progress=0.3)
            (out_eff["loss/diff"] + out_eff["loss/stop"]).backward()
            grads_eff = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad and p.grad is not None}

            self.assertAlmostEqual(float(out_ref["loss/diff"]), float(out_eff["loss/diff"]), places=5)
            self.assertAlmostEqual(float(out_ref["loss/stop"]), float(out_eff["loss/stop"]), places=5)
            self.assertEqual(set(grads_ref.keys()), set(grads_eff.keys()))
            for pname in grads_ref:
                diff_g = float((grads_ref[pname] - grads_eff[pname]).abs().max().item())
                self.assertLess(diff_g, 1e-5, f"Gradient mismatch on {pname}: {diff_g}")

            # Verify gradients reach ALL 6 LoRA target families (including res_to_dit_proj & fusion_concat_proj!)
            for family in ("base_lm", "residual_lm", "lm_to_dit_proj", "res_to_dit_proj", "fusion_concat_proj"):
                has_nz = any(n.startswith(family) and float(g.abs().max().item()) > 0.0 for n, g in grads_eff.items())
                self.assertTrue(has_nz, f"Zero LoRA gradient on {family}")
        finally:
            model.feat_decoder.compute_loss = orig_compute_loss

        # Verify real UnifiedCFM `compute_loss` with ALL-ZERO `loss_mask` returns finite zero loss (CRIT-04 fix!)
        empty_batch = {k: v.clone() for k, v in batch.items()}
        empty_batch["loss_mask"].zero_()
        model.zero_grad()
        out_empty = forward_efficient(model, empty_batch, progress=0.1)
        self.assertTrue(torch.isfinite(out_empty["loss/diff"]).item())
        self.assertTrue(torch.isfinite(out_empty["loss/stop"]).item())
        self.assertAlmostEqual(float(out_empty["loss/diff"].item()), 0.0, places=6)
        (out_empty["loss/diff"] + out_empty["loss/stop"]).backward()

    # ------------------------------------------------------------------
    # 3. Bit-Exact Multi-Turn Forward vs KV-Cache Parity (use_mup=True + cond_patch_override)
    # ------------------------------------------------------------------
    def test_bit_exact_multiturn_forward_vs_kvcache_parity_mup_and_cond_override(self) -> None:
        model = _make_tiny_voxcpm2(lora=True, use_mup=True, scale_emb=12.0, nonzero_lora_b=True).eval()
        rng = np.random.default_rng(7)
        ref_p = rng.standard_normal((5, 4, 16)).astype(np.float32) * 0.4
        sil_cond = rng.standard_normal((1, 4, 16)).astype(np.float32) * 0.05
        turn_specs = [
            SceneTurnSpec(text="La pluie tombait.", instruction="narration calme"),
            SceneTurnSpec(text="« Ne bouge pas ! »", instruction="voix rauque qui aboie", exact_pause_before_ms=640),
            SceneTurnSpec(text="souffla le garde.", instruction="incise basse, en étirant longuement le mot « vaste »"),
        ]
        gt_patches = [
            rng.standard_normal((4, 4, 16)).astype(np.float32) * 0.4,
            rng.standard_normal((3, 4, 16)).astype(np.float32) * 0.4,
            rng.standard_normal((5, 4, 16)).astype(np.float32) * 0.4,
        ]
        cond_overrides = [None, sil_cond, None]

        packed_turns = [
            PackedTurnTrainInput(
                text_ids=model.text_tokenizer(ts.formatted_prompt()),
                audio_patches=gp,
                cond_patch_override=co,
            )
            for ts, gp, co in zip(turn_specs, gt_patches, cond_overrides)
        ]
        sample = pack_multiturn_sequence(ref_p, packed_turns, patch_size=4, feat_dim=16, device="cpu")
        batch = collate_multiturn_batch([sample])

        # Capture exact `dit_hidden` and `cond` tensors passed INSIDE real `VoxCPM2Model.forward`!
        captured: dict = {}
        orig_cl = model.feat_decoder.compute_loss
        orig_sl = model.stop_loss

        def _capture_cl(x1, mu, cond, tgt_mask=None, progress=0.0):
            captured["dit_h"] = mu.detach().clone()
            captured["cond"] = cond.detach().clone()
            return orig_cl(x1, mu, cond, tgt_mask=tgt_mask, progress=progress)

        def _capture_sl(logits_bt, labels):
            captured["stop_logits"] = logits_bt.transpose(1, 2).detach().clone()
            return orig_sl(logits_bt, labels)

        model.feat_decoder.compute_loss = _capture_cl
        model.stop_loss = _CallableModule(_capture_sl)
        try:
            with torch.no_grad():
                model.forward(
                    text_tokens=batch["text_tokens"],
                    text_mask=batch["text_mask"],
                    audio_feats=batch["audio_feats"],
                    audio_mask=batch["audio_mask"],
                    loss_mask=batch["loss_mask"],
                    position_ids=batch["position_ids"],
                    labels=batch["labels"],
                )
        finally:
            model.feat_decoder.compute_loss = orig_cl
            model.stop_loss = orig_sl

        target_pos = (batch["loss_mask"][0] == 1).nonzero(as_tuple=True)[0]
        train_dit_targets = captured["dit_h"][target_pos]
        train_stop_targets = captured["stop_logits"][0][target_pos]
        train_cond_targets = captured["cond"][target_pos].transpose(1, 2)  # [N_target, P, D]

        # Verify Turn 1 patch 0 received `sil_cond` override and Turn 2 patch 0 received Turn 1's last patch!
        np.testing.assert_allclose(train_cond_targets[4].numpy(), sil_cond[0], atol=1e-6)
        np.testing.assert_allclose(train_cond_targets[4 + 3].numpy(), gt_patches[1][-1], atol=1e-6)

        inf_res = generate_multiturn_scene(
            model,
            turn_specs,
            ref_patches_override=torch.from_numpy(ref_p),
            teacher_force_patches=[torch.from_numpy(x) for x in gt_patches],
            teacher_force_cond_overrides=[torch.from_numpy(x) if x is not None else None for x in cond_overrides],
        )
        inf_dit_targets = torch.cat(inf_res["dit_hiddens_per_turn"], dim=0)
        inf_stop_targets = torch.cat(inf_res["stop_logits_per_turn"], dim=0)

        self.assertLess(float((train_dit_targets - inf_dit_targets).abs().max().item()), 1e-5)
        self.assertLess(float((train_stop_targets - inf_stop_targets).abs().max().item()), 1e-5)

    # ------------------------------------------------------------------
    # 4. Turn-Boundary-Safe Collation Truncation (CRIT-04)
    # ------------------------------------------------------------------
    def test_collate_turn_boundary_safe_truncation(self) -> None:
        rng = np.random.default_rng(13)
        s = pack_multiturn_sequence(
            rng.standard_normal((4, 4, 16)).astype(np.float32) * 0.2,
            [
                PackedTurnTrainInput(text_ids=[201, 202, 203], audio_patches=rng.standard_normal((4, 4, 16)).astype(np.float32) * 0.2),
                PackedTurnTrainInput(text_ids=[204, 205, 206], audio_patches=rng.standard_normal((5, 4, 16)).astype(np.float32) * 0.2),
            ],
            patch_size=4,
            feat_dim=16,
        )
        full_len = int(s["text_tokens"].size(0))
        # Truncate mid-Turn 1 -> must snap cleanly back to end of Turn 0 (`[102]`), preserving stop flag!
        b_cut = collate_multiturn_batch([s], max_len=full_len - 3)
        lm = b_cut["loss_mask"][0]
        lbl = b_cut["labels"][0]
        tt = b_cut["text_tokens"][0]
        # Exactly 1 complete turn retained -> 4 active patches and 1 stop flag on the last active patch
        self.assertEqual(int(lm.sum().item()), 4)
        self.assertEqual(int((lbl * lm).sum().item()), 1)
        last_active = int((lm == 1).nonzero(as_tuple=True)[0][-1].item())
        self.assertEqual(int(lbl[last_active].item()), 1)
        self.assertEqual(int(tt[last_active + 1].item()), AUDIO_END_ID)

        # Truncate below Turn 0 -> zero active loss_mask and zero dangling unstopped audio patches!
        b_tiny = collate_multiturn_batch([s], max_len=10)
        self.assertEqual(int(b_tiny["loss_mask"].sum().item()), 0)
        self.assertEqual(int(b_tiny["labels"].sum().item()), 0)

    # ------------------------------------------------------------------
    # 5. Subframe (10ms) -> Patch (160ms) Boundary Splitting + Calibration + Verbatim Quotes
    # ------------------------------------------------------------------
    def test_subframe_patch_splitting_f0_pace_rms_calibration_and_verbatim_quotes(self) -> None:
        # Verbatim dialogue + `-t-il` attribution classification (CRIT-07)
        self.assertEqual(classify_verbatim_french_segment_kind("« Halte là ! »"), "dialogue")
        self.assertEqual(classify_verbatim_french_segment_kind("— Approche."), "dialogue")
        self.assertEqual(classify_verbatim_french_segment_kind("cria-t-il soudain."), "attribution")
        self.assertEqual(classify_verbatim_french_segment_kind("» souffla-t-elle."), "attribution")
        self.assertEqual(classify_verbatim_french_segment_kind("songea-t-il amèrement."), "internal_monologue")

        # Synthetic 2-sentence window with a clean 480 ms pause between word 3 (end=110u) and word 4 (start=158u)
        emo_z = np.zeros((len(EMOTION_AXES),), dtype=np.float32)
        mode_z = np.zeros((len(VOCAL_MODE_AXES),), dtype=np.float32)
        words = [
            {"surface": "La", "punct": "", "text": "La", "char_start": 0, "char_end": 2, "leading_quote_or_dash": False,
             "sil_start_u": 0, "speech_start_u": 0, "speech_end_u": 25, "lead_pause_ms": 0, "vowel_ms": 80, "n_vowels": 1,
             "speech_ms": 250, "n_phones": 2, "f0_mean_st": None, "rms_db": -1.0, "emo_vec": emo_z, "mode_vec": mode_z, "shard_seg_kind_id": 0},
            {"surface": "pluie", "punct": "", "text": "pluie", "char_start": 3, "char_end": 8, "leading_quote_or_dash": False,
             "sil_start_u": 25, "speech_start_u": 25, "speech_end_u": 65, "lead_pause_ms": 0, "vowel_ms": 90, "n_vowels": 1,
             "speech_ms": 400, "n_phones": 4, "f0_mean_st": -3.0, "rms_db": 0.0, "emo_vec": emo_z, "mode_vec": mode_z, "shard_seg_kind_id": 0},
            {"surface": "tombe", "punct": ".", "text": "tombe.", "char_start": 9, "char_end": 15, "leading_quote_or_dash": False,
             "sil_start_u": 65, "speech_start_u": 65, "speech_end_u": 110, "lead_pause_ms": 0, "vowel_ms": 85, "n_vowels": 1,
             "speech_ms": 450, "n_phones": 4, "f0_mean_st": -3.2, "rms_db": 0.0, "emo_vec": emo_z, "mode_vec": mode_z, "shard_seg_kind_id": 0},
            # 480 ms silence gap (`110u -> 158u`), then dialogue opening with `«`!
            {"surface": "Vite", "punct": "!", "text": "Vite!", "char_start": 18, "char_end": 24, "leading_quote_or_dash": True,
             "sil_start_u": 110, "speech_start_u": 158, "speech_end_u": 195, "lead_pause_ms": 480, "vowel_ms": 90, "n_vowels": 1,
             "speech_ms": 370, "n_phones": 3, "f0_mean_st": 3.5, "rms_db": 6.0, "emo_vec": emo_z, "mode_vec": mode_z, "shard_seg_kind_id": 1},
            {"surface": "reculez", "punct": "!", "text": "reculez!", "char_start": 25, "char_end": 35, "leading_quote_or_dash": False,
             "sil_start_u": 195, "speech_start_u": 195, "speech_end_u": 250, "lead_pause_ms": 0, "vowel_ms": 180, "n_vowels": 2,
             "speech_ms": 550, "n_phones": 6, "f0_mean_st": 3.8, "rms_db": 6.5, "emo_vec": emo_z, "mode_vec": mode_z, "shard_seg_kind_id": 1},
        ]
        src_text = "La pluie tombe. « Vite ! reculez ! »"
        patches = np.arange(16 * 4 * 16, dtype=np.float32).reshape(16, 4, 16)
        raw = split_words_into_raw_subturns(words, patches, source_text=src_text)
        self.assertEqual(len(raw), 2)
        # Turn 0 ends at ceil(110/16) = 7 (1120 ms >= 1100 ms speech end -> 0 eaten syllables!)
        self.assertEqual(raw[0]["patch_span"], (0, 7))
        # Turn 1 starts at floor((158-4)/16) = 9 (1440 ms <= 1580 ms speech start -> 0 eaten onset AND no 480 ms baked silence!)
        self.assertEqual(raw[1]["patch_span"], (9, 16))
        self.assertIsNotNone(raw[1]["cond_patch_override"])
        np.testing.assert_allclose(raw[1]["cond_patch_override"], patches[8:9])
        # Verbatim guillemets preserved -> Turn 1 is classified as dialogue!
        self.assertIn("«", raw[1]["text"])
        self.assertEqual(raw[1]["segment_kind"], "dialogue")

        # Per-speaker calibration fixes Bugs #1, #2, #3 across a 20-turn speaker distribution
        synth_turns = []
        for i in range(20):
            synth_turns.append(
                {
                    **raw[0],
                    "phones_per_s": 8.5 + 0.35 * i,  # speaker median ~ 11.8 (NOT 13.5!)
                    "f0_shift_st": -3.0 + 0.32 * i,
                    "raw_rms_db": 2.0 + (0.0 if i < 18 else 6.0),  # +2.0 dB baseline offset!
                    "ends_with_excl": False,
                }
            )
        cal = compute_speaker_calibration_stats({"spk_a": synth_turns})
        compiled = compile_calibrated_subturns(synth_turns, spk_stats=cal["spk_a"], seed=7)
        slow_n = sum(1 for _, _, _, m in compiled if m["pace_band"] == "slow")
        fast_n = sum(1 for _, _, _, m in compiled if m["pace_band"] == "fast")
        low_f0_n = sum(1 for _, _, _, m in compiled if m["f0_register"] == "low")
        high_f0_n = sum(1 for _, _, _, m in compiled if m["f0_register"] == "high")
        self.assertEqual(slow_n, fast_n)
        self.assertGreaterEqual(slow_n, 2)
        self.assertEqual(low_f0_n, high_f0_n)
        self.assertGreaterEqual(low_f0_n, 2)

    # ------------------------------------------------------------------
    # 6. Offline End-to-End Dataset Build: Zero Leakage, Dedup, Calm Ref Pool, EARS Multi-Window & 2-Turn Contrast
    # ------------------------------------------------------------------
    def test_dataset_zero_leakage_dedup_calm_refs_and_ears_multiwindow(self) -> None:
        vocab = PhonemeVocab()
        g2p = _DeterministicTestG2P()
        td = Path(tempfile.mkdtemp(prefix="voxcpm2_synth_ds_"))
        try:
            shards_root = td / "shards_in"
            (shards_root / "shards").mkdir(parents=True)
            (shards_root / "transcripts").mkdir(parents=True)
            packed_root = td / "packed_books"
            packed_root.mkdir()
            out_dir = td / "out_ds"

            def _write_shard(rel: str, text: str, *, f0_raw: float = 0.0, rms_raw: float = 0.0, shout: float = 0.0, dur_u: int = 8) -> float:
                words = g2p.phonemize_words(text)
                tids, durs, pros, emos, modes, sks = [], [], [], [], [], []
                sil_id = vocab.sym_to_id["<sil>"]
                tids.append(sil_id)
                durs.append(6)
                pros.append([0.0, -3.0, 0.0])
                emos.append([0.0] * len(EMOTION_AXES))
                modes.append([0.0] * len(VOCAL_MODE_AXES))
                sks.append(0)
                for gw in words:
                    for ph in gw.phonemes:
                        tids.append(vocab.sym_to_id[ph])
                        durs.append(dur_u)
                        pros.append([f0_raw if vocab.is_vowel(ph) else 0.0, rms_raw, 0.0])
                        e_v = [0.0] * len(EMOTION_AXES)
                        m_v = [0.0] * len(VOCAL_MODE_AXES)
                        if shout > 0.5:
                            e_v[EMOTION_AXES.index("anger")] = 0.85
                            m_v[VOCAL_MODE_AXES.index("shout")] = shout
                        emos.append(e_v)
                        modes.append(m_v)
                        sks.append(1 if "«" in text else 0)
                tot_u = sum(durs)
                n_25hz = max(72, int(np.ceil(tot_u / 4.0)))
                mel = np.random.default_rng(abs(hash(rel)) % (2**31)).standard_normal((n_25hz, 64)).astype(np.float16) * 0.2
                np.savez_compressed(
                    shards_root / rel,
                    mel=mel,
                    token_ids=np.asarray(tids, dtype=np.int32),
                    durations=np.asarray(durs, dtype=np.int32),
                    prosody=np.asarray(pros, dtype=np.float32),
                    emotions=np.asarray(emos, dtype=np.float32),
                    vocal_modes=np.asarray(modes, dtype=np.float32),
                    segment_kinds=np.asarray(sks, dtype=np.int32),
                )
                return float(n_25hz) * 0.04

            train_rows = []
            val_rows = []
            # French speaker v01 with 2 chapters (ch00 -> train, ch01 -> val), plus held-out v09_male_dark!
            fr_ch0_sents = [
                "Le vent froid traverse la vallée silencieuse au matin.",
                "Les nuages glissent lentement au-dessus des collines sombres.",
                "« Avancez sans tarder ! » ordonna le capitaine devant la porte.",
                "Personne ne répondit dans le couloir glacial du fort.",
            ]
            fr_ch1_sents = [
                "La lanterne vacille contre le mur humide du bastion.",
                "Des pas rapides résonnent sous les voûtes anciennes.",
                "« Arrêtez tout ! » hurla le guetteur depuis la tour.",
            ]
            (shards_root / "transcripts" / "v01_ch00.txt").write_text(" ".join(fr_ch0_sents), encoding="utf-8")
            (shards_root / "transcripts" / "v01_ch01.txt").write_text(" ".join(fr_ch1_sents), encoding="utf-8")
            (shards_root / "transcripts" / "v09_male_dark_ch00.txt").write_text(" ".join(fr_ch0_sents), encoding="utf-8")

            for wi, s in enumerate(fr_ch0_sents):
                rel = f"shards/v01_b00_ch00_w{wi:04d}.npz"
                dur = _write_shard(rel, s, f0_raw=(-0.5 if wi == 0 else 0.5 if wi == 3 else 0.0), shout=(0.8 if wi == 2 else 0.0))
                row = {"shard": rel, "speaker_id": "v01", "chapter_index": 0, "duration_s": dur}
                train_rows.append(row)
                if wi == 0:
                    # Deliberate duplicate shard in val.jsonl to test deduplication!
                    val_rows.append(row)

            for wi, s in enumerate(fr_ch1_sents):
                rel = f"shards/v01_b00_ch01_w{wi:04d}.npz"
                dur = _write_shard(rel, s, shout=(0.8 if wi == 2 else 0.0))
                val_rows.append({"shard": rel, "speaker_id": "v01", "chapter_index": 1, "duration_s": dur})

            # Held-out speaker v09_male_dark MUST be 100% excluded!
            rel_ho = "shards/v09_male_dark_b00_ch00_w0000.npz"
            dur_ho = _write_shard(rel_ho, fr_ch0_sents[0])
            train_rows.append({"shard": rel_ho, "speaker_id": "v09_male_dark", "chapter_index": 0, "duration_s": dur_ho})

            # EARS speaker p001: 2 regular clips (for calm ref + Turn 0 contrast) + 1 multi-window loud clip (`w00` + `w01`)
            ears_reg_a = "The quiet river flows past green meadows every morning."
            ears_reg_b = "Gentle sunlight warms the stone bridge near the village."
            ears_loud_part1 = "Run straight toward the northern gate right now!"
            ears_loud_part2 = "Leave everything behind before the roof collapses!"
            ears_loud_full = f"{ears_loud_part1} {ears_loud_part2}"

            ears_rows = [
                ("shards/ears_p001_f01_regular_w00.npz", "f01_regular", ears_reg_a, 0.0),
                ("shards/ears_p001_f02_regular_w00.npz", "f02_regular", ears_reg_b, 0.0),
                ("shards/ears_p001_f03_loud_w00.npz", "f03_loud", ears_loud_part1, 0.9),
                ("shards/ears_p001_f03_loud_w01.npz", "f03_loud", ears_loud_part2, 0.9),
            ]
            for rel, ck, txt, sh in ears_rows:
                dur = _write_shard(rel, txt, shout=sh)
                row = {"shard": rel, "speaker_id": "ears_p001", "ears_clip": ck, "duration_s": dur}
                train_rows.append(row)
                # Duplicate EARS rows 3x just like real M1 manifest!
                train_rows.append(row)
                val_rows.append(row)

            (shards_root / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in train_rows), encoding="utf-8")
            (shards_root / "val.jsonl").write_text("".join(json.dumps(r) + "\n" for r in val_rows), encoding="utf-8")

            ears_meta = (
                {"f01_regular": ears_reg_a, "f02_regular": ears_reg_b, "f03_loud": ears_loud_full},
                {"p001": {"age": "36-45"}},
            )
            rep = build_voxcpm2_multiturn_dataset(
                shards_root=shards_root,
                packed_books_root=packed_root,
                out_dir=out_dir,
                held_out_speakers=("v09_male_dark",),
                max_fr_hours=2.0,
                max_ears_turn_share=0.50,
                tokenizer=_DummyTokenizer(),
                fr_g2p=g2p,
                en_g2p=g2p,
                ears_metadata_override=ears_meta,
            )

            self.assertGreaterEqual(rep["duplicate_shards_dropped"], 5)
            self.assertTrue(rep["zero_leakage"]["ok"], f"Leakage detected: {rep['zero_leakage']}")
            self.assertEqual(rep["zero_leakage"]["train_val_shard_overlap"], 0)
            self.assertEqual(rep["zero_leakage"]["self_reference_scenes"], 0)
            self.assertEqual(rep["zero_leakage"]["held_out_leaks"], 0)
            self.assertNotIn("v09_male_dark", rep["speaker_hours"])
            self.assertEqual(rep["train_qa"]["tag_frequencies"]["pause_text_leak"]["count"], 0)

            train_manifest = [json.loads(l) for l in (out_dir / "train_scenes.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            ears_scenes = [e for e in train_manifest if e["speaker_id"] == "ears_p001"]
            self.assertGreaterEqual(len(ears_scenes), 1)
            # EARS multi-window scenes must have 2 turns (regular -> loud) AND sub-window text must NOT contain full clip!
            for es in ears_scenes:
                self.assertEqual(es["num_turns"], 2)
                self.assertIn("regular", es["ref_shard"])
                self.assertNotIn(es["ref_shard"], es["source_shards"])
                t1_txt = es["turns"][1]["text"]
                self.assertFalse(
                    ("northern gate" in t1_txt and "roof collapses" in t1_txt),
                    f"CRIT-05 regression: full multi-window EARS transcript leaked into single sub-window: {t1_txt}",
                )
        finally:
            shutil.rmtree(td, ignore_errors=True)

    # ------------------------------------------------------------------
    # 7. Mono Continuous Engine: 1 AudioVAE Pass, 0 Hard Breaks, 40ms Pause Clock, C1 Limiter, FP32 VAE, LoRA Scale
    # ------------------------------------------------------------------
    def test_mono_continuous_single_decode_pause_clock_envelope_fp32_vae_and_lora_scale(self) -> None:
        model = _make_tiny_voxcpm2(lora=True, use_mup=True, scale_emb=12.0, nonzero_lora_b=True)
        cast_model_for_inference_preserving_vae_fp32(model, "cpu")
        self.assertEqual(model.audio_vae.weight_probe.weight.dtype, torch.float32)

        # Verify `build_verified_silence_patch` rejects a high-RMS voiced anchor and calls `audio_vae.encode`!
        voiced_ref = torch.full((4, 4, 16), 0.9, dtype=torch.float32)
        enc_before = model.audio_vae.encode_calls
        sil_p = build_verified_silence_patch(model, voiced_ref, 4, 16, torch.device("cpu"), torch.float32)
        self.assertEqual(model.audio_vae.encode_calls, enc_before + 1)
        self.assertLess(float(sil_p.abs().mean().item()), 0.1)

        # Deterministic feat_decoder stub:
        # Turn 0: 4 speech frames + 2 trailing quiet frames (80 ms tail)
        # Turn 1 (requests 640 ms pause): 0 leading quiet + 8 speech frames + 16 trailing quiet frames (640 ms tail!)
        # Turn 2 (requests 240 ms pause -> requires trimming!): 4 leading quiet (160 ms) + 8 speech frames
        speech_p = torch.full((1, 16, 4), 0.75, dtype=torch.float32)
        quiet_p = torch.full((1, 16, 4), 0.02, dtype=torch.float32)
        # Mixed patch: 2 speech frames + 2 quiet frames (80 ms trailing silence)
        tail80_p = torch.cat([torch.full((1, 16, 2), 0.75), torch.full((1, 16, 2), 0.02)], dim=-1)
        call_plan = [
            speech_p, tail80_p,  # Turn 0 (2 patches -> 80ms tail)
            speech_p, speech_p, quiet_p, quiet_p, quiet_p, quiet_p,  # Turn 1 (6 patches -> 640ms tail)
            quiet_p, speech_p, speech_p,  # Turn 2 (3 patches -> 160ms lead)
        ]
        stop_plan = [0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1]
        step_cursor = {"i": 0}

        def _fake_decoder(mu, patch_size, cond, n_timesteps, cfg_value):
            del mu, patch_size, cond, n_timesteps, cfg_value
            idx = min(step_cursor["i"], len(call_plan) - 1)
            return call_plan[idx]

        def _fake_stop_head(x):
            idx = min(step_cursor["i"], len(stop_plan) - 1)
            flag = stop_plan[idx]
            step_cursor["i"] += 1
            return torch.tensor([[0.0, 5.0]] if flag == 1 else [[5.0, 0.0]], dtype=x.dtype, device=x.device)

        model.feat_decoder = _CallableModule(_fake_decoder)
        model.stop_head = _CallableModule(_fake_stop_head)

        # Verify `default_lora_scale=None` preserves caller's active LoRA scaling (CRIT-02)
        set_lora_scale(model, 0.35)
        expected_s = [float(m.scaling.item()) for m in model._iter_lora_modules()]

        turns = [
            SceneTurnSpec(text="La pluie tombait.", instruction="narration calme", segment_kind="narration", dynamic_level="normal"),
            SceneTurnSpec(text="Halte !", instruction="hurle avec rage", segment_kind="dialogue", dynamic_level="shout", exact_pause_before_ms=640),
            SceneTurnSpec(text="Chut...", instruction="chuchotement étouffé", segment_kind="dialogue", dynamic_level="whisper", exact_pause_before_ms=240),
        ]
        res = generate_multiturn_scene(
            model,
            turns,
            ref_patches_override=voiced_ref,
            default_lora_scale=None,
            min_patches_per_turn=2,
            max_patches_per_turn=10,
            enforce_exact_pause_clock=True,
            apply_dynamic_envelope=True,
        )
        # LoRA scale preserved untouched when `default_lora_scale=None`
        after_s = [float(m.scaling.item()) for m in model._iter_lora_modules()]
        self.assertEqual(expected_s, after_s)

        # Strictly 1 continuous AudioVAE decode pass & 0 hard breaks!
        self.assertEqual(res["vae_scene_decode_passes"], 1)
        self.assertEqual(res["hard_breaks"], 0)
        self.assertEqual(len(res["turn_spans"]), 3)

        # Subtractive 40 ms pause clock: BOTH insert (+560ms -> 14 frames) and trim (-560ms -> -14 frames) achieve < 100 ms error!
        pt = res["pause_clock_telemetry"]
        self.assertEqual(len(pt), 2)
        self.assertGreater(pt[0]["delta_frames"], 0, f"Expected frame insertion for 80ms->640ms: {pt[0]}")
        self.assertLessEqual(abs(pt[0]["est_error_ms"]), 40)
        self.assertLess(pt[1]["delta_frames"], 0, f"Expected frame trimming for 800ms->240ms: {pt[1]}")
        self.assertLessEqual(abs(pt[1]["est_error_ms"]), 40)

        # Dynamic envelope made shout louder than narration & whisper quieter than narration
        d_narr = res["turn_spans"][0]["active_rms_dbfs"]
        d_shout = res["turn_spans"][1]["active_rms_dbfs"]
        d_whisp = res["turn_spans"][2]["active_rms_dbfs"]
        self.assertGreater(d_shout, d_narr)
        self.assertLess(d_whisp, d_narr)

        # C1 soft-knee limiter contract: strictly linear below 0.72, strictly bounded < 0.94, monotone
        ramp = np.linspace(-3.0, 3.0, 2001, dtype=np.float32)
        lim = apply_c1_soft_knee_limiter(ramp, knee=0.72, ceiling=0.94)
        lin_mask = np.abs(ramp) <= 0.72
        np.testing.assert_allclose(lim[lin_mask], ramp[lin_mask], atol=1e-7)
        self.assertLess(float(np.max(np.abs(lim))), 0.94)
        self.assertTrue(bool(np.all(np.diff(lim) >= -1e-7)))

        # Verify `default_lora_scale` restores in `finally:` even when generation raises!
        with mock.patch.object(model, "_encode_wav", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                generate_multiturn_scene(model, turns[:1], reference_wav_path="missing.wav", default_lora_scale=0.0)
        restored_s = [float(m.scaling.item()) for m in model._iter_lora_modules()]
        self.assertEqual(expected_s, restored_s)

    # ------------------------------------------------------------------
    # 8. Rolling KV-Cache: Max Length Guard + Calm Boundary Preference + Anti-Repetition
    # ------------------------------------------------------------------
    def test_rolling_kv_cache_max_length_guard_and_calm_boundaries(self) -> None:
        # Tiny max_length=160 forces kv_budget_guard eviction well before 8 turns complete (no IndexError!)
        model = _make_tiny_voxcpm2(lora=True, use_mup=True, scale_emb=12.0, max_length=160).eval()
        ref_p = torch.zeros((4, 4, 16), dtype=torch.float32)
        turns = [
            SceneTurnSpec(
                text=f"Phrase numéro {j}.",
                instruction="narration calme" if j % 2 == 0 else "hurle avec rage",
                segment_kind="narration" if j % 2 == 0 else "dialogue",
                dynamic_level="normal" if j % 2 == 0 else "shout",
                is_paragraph_start=(j % 4 == 0),
            )
            for j in range(8)
        ]
        res = generate_multiturn_scene(
            model,
            turns,
            ref_patches_override=ref_p,
            inference_timesteps=2,
            min_patches_per_turn=2,
            max_patches_per_turn=4,
            max_kv_turns=14,
            kv_overlap_turns=2,
        )
        self.assertEqual(len(res["turn_spans"]), 8)
        self.assertGreaterEqual(len(res["kv_evictions"]), 1)
        self.assertTrue(any(ev["reason"] == "kv_budget_guard" for ev in res["kv_evictions"]))
        self.assertEqual(res["vae_scene_decode_passes"], 1)

        # Post-shout stagnation guard stops a stuck identical-latent turn BEFORE `max_patches_per_turn`
        model_s = _make_tiny_voxcpm2(lora=False, max_length=512).eval()
        stuck_patch = torch.full((1, 16, 4), 0.5, dtype=torch.float32)
        model_s.feat_decoder = _CallableModule(lambda mu, patch_size, cond, n_timesteps, cfg_value: stuck_patch)
        model_s.stop_head = _CallableModule(lambda x: torch.tensor([[5.0, 0.0]], dtype=x.dtype, device=x.device))  # never stops!
        res_s = generate_multiturn_scene(
            model_s,
            [SceneTurnSpec(text="Non !", instruction="hurle", segment_kind="dialogue", dynamic_level="shout")],
            ref_patches_override=ref_p,
            min_patches_per_turn=2,
            max_patches_per_turn=50,
            ratio_cap=20.0,
        )
        self.assertLess(res_s["turn_spans"][0]["patches"], 20, "Stagnation guard must abort identical-patch loop!")

    # ------------------------------------------------------------------
    # 9. DAG Bridge: CastBible Incarnation, Glokta Rule, Clause Splits, Contamination, Glossary & FR Respelling
    # ------------------------------------------------------------------
    def test_dag_bridge_castbible_glokta_clauses_contamination_and_respelling(self) -> None:
        # PronunciationGlossary: UTF-8 BOM, wrapped `{"entries": ...}`, longest-key-first, case preservation
        bom_json = '\ufeff{"entries": {"_note": "skip", "Krel": "Krèle", "Krel-Vorn": "Krèle Vorne"}}'
        gloss = PronunciationGlossary.from_json_str(bom_json)
        rewritten, log = gloss.apply("KREL-VORN observa Krel.")
        self.assertEqual(rewritten, "KRÈLE VORNE observa Krèle.")
        self.assertEqual(len(log), 2)

        # Generic FR proper-noun respelling converts foreign hard `G+e` (`Gerd -> Guerd`) and `Sh` (`Sharak -> Charak`),
        # while NEVER mutating native French (`Georges`, `Gérard`, `Auberge`, `courage`)!
        out_txt, rw = apply_fr_proper_noun_respelling(
            "Gerd et Sharak rejoignent Georges, Gérard et l'Auberge avec courage.",
            cast_proper_nouns={"Gerd", "Sharak"},
            apply_generic_rules=True,
        )
        self.assertIn("Guerd", out_txt)
        self.assertIn("Charak", out_txt)
        self.assertIn("Georges", out_txt)
        self.assertIn("Gérard", out_txt)
        self.assertIn("Auberge", out_txt)
        self.assertIn("courage", out_txt)
        self.assertEqual(len(rw), 2)

        # Real Rust `ChapterDag` + `BookCastBible` schema (using canonical Rust snake_case serde variants!)
        cast_bible = {
            "book_title": "Synthetic Chronicle",
            "characters": [
                {
                    "character_id": "bram",
                    "canonical_name": "Bram Gerd",
                    "aliases": ["Gerd"],
                    "social_posture": "commanding",
                    "anatomy": {
                        "gender": "male",
                        "age_band": "middle_aged",
                        "physical_speech_traits": ["gravelly_raspy"],
                        "apply_to_internal_monologue": False,
                    },
                    "temperament": {"primary": "biting_gruff"},
                    "arc_modifiers": [],
                },
                {
                    "character_id": "corvis",
                    "canonical_name": "Corvis",
                    "aliases": [],
                    "social_posture": "mocking",
                    "anatomy": {
                        "gender": "male",
                        "age_band": "adult",
                        "physical_speech_traits": ["toothless_lisp"],
                        "apply_to_internal_monologue": False,
                    },
                    "temperament": {"primary": "sly"},
                    "arc_modifiers": [],
                },
            ],
            "vocal_sheets": [
                {
                    "character_id": "bram",
                    "placement": "chest_deep",
                    "grain": "gravelly",
                    "cadence": "unhurried",
                    "attitude": "colloquial_blunt",
                    "lora_archetype_tag": "arch_gruff_raspy",
                    "acting_cue": "deep gruff",
                },
                {
                    "character_id": "corvis",
                    "placement": "neutral",
                    "grain": "impaired_articulation",
                    "cadence": "unhurried",
                    "attitude": "deadpan_ironic",
                    "lora_archetype_tag": "arch_sardonic_lisp",
                    "acting_cue": "raspy sardonic",
                },
            ],
        }
        chapter_dag = {
            "scenes": [{"scene_id": 0, "perspective": "close_third"}],
            "nodes": [
                {
                    "node_id": 0,
                    "paragraph_id": 0,
                    "fr_text": "La pluie battait la cour autour de Gerd.",
                    "segment_kind": "narration",
                    "speaker_id": "narrator",
                    "directive": {"emotion": "neutral", "intensity": 0.45, "pacing": "normal"},
                    "word_emphases": [{"fr_word": "cour", "source_elongation_ratio": 1.9}],
                    "pause_before_ms": 0,
                    "pause_after_ms": 480,
                },
                {
                    "node_id": 1,
                    "paragraph_id": 1,
                    "fr_text": "Ne bouge pas, recrue ! Pose cette lame immédiatement ou je te brise le bras !",
                    "segment_kind": "dialogue",
                    "speaker_id": "bram",
                    "speech_verb": "aboya",
                    "directive": {"emotion": "anger", "intensity": 0.88, "pacing": "fast"},
                    "arbitration": {"resolved_emotion": "anger", "resolved_intensity": 0.88, "arousal_band": "high"},
                    "pause_before_ms": 480,
                    "pause_after_ms": 220,
                },
                {
                    "node_id": 2,
                    "paragraph_id": 2,
                    "fr_text": "Quelle perte de temps avec ces imbéciles.",
                    "segment_kind": "internal_monologue",
                    "speaker_id": "corvis",
                    "directive": {"emotion": "ironic", "intensity": 0.65, "pacing": "normal"},
                    "pause_before_ms": 380,
                    "pause_after_ms": 200,
                },
                {
                    "node_id": 3,
                    "paragraph_id": 3,
                    "fr_text": "Voilà qui est fascinant, vraiment.",
                    "segment_kind": "dialogue",
                    "speaker_id": "corvis",
                    "directive": {"emotion": "neutral", "intensity": 0.50, "pacing": "normal"},
                    "pause_before_ms": 350,
                    "pause_after_ms": 200,
                },
            ],
            "edges": [
                {"edge_type": "next_delivery", "from_node": 0, "to_node": 1, "transition": "paragraph_break", "pause_ms": 520},
            ],
        }
        plan = compile_chapter_dag_to_mono_turns(chapter_dag, cast_bible=cast_bible)

        # Node 1 has 2 sentences -> split into 2 sub-turns with internal pause (zero 240-char flattening!)
        self.assertEqual(len(plan.turns), 5)
        # Node 0: respelled `Gerd -> Guerd` (keeping `display_text` original), stretched word `"cour"`, contaminated by adjacent anger!
        t0 = plan.turns[0]
        self.assertIn("Guerd", t0.text)
        self.assertIn("Gerd", t0.display_text or "")
        self.assertEqual(t0.stretched_word, "cour")
        self.assertTrue(any(k in t0.instruction for k in ("sombre", "tendu", "tension")), f"Expected anger contamination: {t0.instruction}")

        # Node 1 sub-turns: edge pause 520ms on first clause, internal pause > 0 on second clause, Bram's deep gravelly incarnation!
        t1a, t1b = plan.turns[1], plan.turns[2]
        self.assertEqual(t1a.exact_pause_before_ms, 520)
        self.assertIsNotNone(t1b.exact_pause_before_ms)
        self.assertIn("voix plus grave", t1a.instruction)
        self.assertIn("bourrue", t1a.instruction)
        self.assertLessEqual(len(t1a.instruction), 120)
        self.assertEqual(t1a.dynamic_level, "shout")
        self.assertEqual(t1a.anchor_key, "shout")

        # Node 2: Corvis InternalMonologue obeys Glokta Rule (NO lisp/gravel, anchor_key=="narr"!)
        t2 = plan.turns[3]
        self.assertEqual(t2.segment_kind, "internal_monologue")
        self.assertNotIn("sifflante", t2.instruction)
        self.assertEqual(t2.anchor_key, "narr")

        # Node 3: Corvis spoken Dialogue receives raspy/sifflante + ironic vocal incarnation + char_raspy anchor!
        t3 = plan.turns[4]
        self.assertEqual(t3.segment_kind, "dialogue")
        self.assertIn("sifflante", t3.instruction)
        self.assertEqual(t3.anchor_key, "char_raspy")
        self.assertTrue(any(k in t3.instruction for k in ("ironique", "sarcastique", "sarcasme", "narquoise")))

    # ------------------------------------------------------------------
    # 10. Studio 78-80yo VoiceDesign Selector + `lora_config.json` Roundtrip (Bug #8 & CRIT-03)
    # ------------------------------------------------------------------
    def test_studio_voicedesign_selector_and_lora_config_roundtrip(self) -> None:
        sr = 48000
        dur = 5.0
        t = np.arange(int(sr * dur), dtype=np.float64) / float(sr)
        rng = np.random.default_rng(99)

        # Candidate 1 (vintage INA bandpass): low F0 harmonics only (< 2.5 kHz), zero HF air!
        vintage = sum((0.18 / k) * np.sin(2.0 * np.pi * (165.0 * k) * t) for k in range(1, 10)).astype(np.float32)

        # Candidate 2 (whispery white noise hiss): huge HF energy, near-zero voicedness!
        hiss = (rng.standard_normal(t.size) * 0.12).astype(np.float32)

        # Candidate 3 (studio 48 kHz 79yo female): voiced F0 ~ 168 Hz + mild aged roughness + controlled crisp studio air (-18 dB HF/mid)
        f0_t = 168.0 + 3.5 * np.sin(2.0 * np.pi * 5.2 * t)
        phase = 2.0 * np.pi * np.cumsum(f0_t) / float(sr)
        voiced_core = sum((0.22 / (k ** 0.9)) * np.sin(k * phase) for k in range(1, 14))
        hf_air = sum(0.012 * np.sin(2.0 * np.pi * freq * t) for freq in (5200.0, 6800.0, 8400.0, 10200.0))
        aged_rough = rng.standard_normal(t.size) * 0.032
        studio_aged = (voiced_core + hf_air + aged_rough).astype(np.float32)

        qc_vint = analyze_studio_anchor_acoustics(vintage, sr=sr, text_len=65, gender="female")
        qc_hiss = analyze_studio_anchor_acoustics(hiss, sr=sr, text_len=65, gender="female")
        qc_good = analyze_studio_anchor_acoustics(studio_aged, sr=sr, text_len=65, gender="female")

        self.assertFalse(qc_vint["passed_gates"], f"Vintage should fail HF gate: {qc_vint}")
        self.assertFalse(qc_hiss["passed_gates"], f"Hiss should fail voiced/HF gate: {qc_hiss}")
        self.assertTrue(qc_good["passed_gates"], f"Studio aged candidate should pass all gates: {qc_good}")

        best_sd, _best_wav, summary = select_best_studio_anchor_candidate(
            [(101, vintage), (202, hiss), (303, studio_aged)], sr=sr, text_len=65, gender="female"
        )
        self.assertEqual(best_sd, 303)
        self.assertTrue(summary["passed_all_gates"])

        # `lora_config.json` roundtrip: save non-default `r=4, alpha=12` (scaling=3.0), reload into fresh model, verify identical outputs!
        m1 = _make_tiny_voxcpm2(lora=True, use_mup=True, scale_emb=12.0, lora_r=4, lora_alpha=12, nonzero_lora_b=True).eval()
        td = Path(tempfile.mkdtemp(prefix="voxcpm2_lora_cfg_"))
        try:
            cfg_saved = default_liseor_lora_config(r=4, alpha=12, dropout=0.05)
            save_lora_checkpoint(m1, td, cfg_saved, step=120)
            self.assertTrue((td / LORA_CONFIG_FILENAME).is_file())

            loaded_cfg = load_liseor_lora_config(td, inference_dropout=0.0)
            self.assertEqual(loaded_cfg.r, 4)
            self.assertEqual(loaded_cfg.alpha, 12)
            self.assertEqual(loaded_cfg.dropout, 0.0)

            m2 = _make_tiny_voxcpm2(lora=True, use_mup=True, scale_emb=12.0, lora_r=loaded_cfg.r, lora_alpha=loaded_cfg.alpha, nonzero_lora_b=False).eval()
            loaded, skipped = load_lora_weights_verified(m2, td, loaded_cfg)
            self.assertEqual(len(skipped), 0)
            self.assertGreater(len(loaded), 10)
            for mod in m2._iter_lora_modules():
                self.assertAlmostEqual(float(mod.scaling.item()), 12.0 / 4.0, places=6)

            # Missing lora_config.json without explicit fallback MUST raise FileNotFoundError!
            empty_dir = td / "no_cfg"
            empty_dir.mkdir()
            with self.assertRaises(FileNotFoundError):
                load_liseor_lora_config(empty_dir)

            # Verify build_studio_voicedesign_anchor validates empty seeds
            with self.assertRaises(ValueError):
                build_studio_voicedesign_anchor(m2, instruction="test", sample_text="test", out_wav_path=td / "a.wav", candidate_seeds=[])

            # Verify VRAM auto-batching keeps effective_batch=16 across 80/48/32/24 GB GPUs
            self.assertEqual(select_vram_safe_batch_config(80.0, 16), (4, 4))
            self.assertEqual(select_vram_safe_batch_config(48.0, 16), (4, 4))
            self.assertEqual(select_vram_safe_batch_config(32.0, 16), (2, 8))
            self.assertEqual(select_vram_safe_batch_config(24.0, 16), (1, 16))

            # Verify early-stopping patience=2 triggers strictly on 2 consecutive non-improving evals
            imp, bv, ni, stop = _update_early_stopping(0.90, 1.00, 0, patience=2)
            self.assertEqual((imp, bv, ni, stop), (True, 0.90, 0, False))
            imp, bv, ni, stop = _update_early_stopping(0.91, bv, ni, patience=2)
            self.assertEqual((imp, bv, ni, stop), (False, 0.90, 1, False))
            imp, bv, ni, stop = _update_early_stopping(0.92, bv, ni, patience=2)
            self.assertEqual((imp, bv, ni, stop), (False, 0.90, 2, True))
        finally:
            shutil.rmtree(td, ignore_errors=True)

    # ------------------------------------------------------------------
    # 11. Listening UI (`build_listening_page.py`): Stale Cleanup, 1 Player/Card, SHA-256 `?v=`, Mono Trace, Escaping
    # ------------------------------------------------------------------
    def test_build_listening_page_cleanup_mount_single_player_and_mono_trace(self) -> None:
        td = Path(tempfile.mkdtemp(prefix="voxcpm2_ui_test_"))
        try:
            run_dir = td / "run"
            eval_dir = run_dir / "eval_wavs"
            eval_dir.mkdir(parents=True)
            web_root = td / "web"
            wavs_store = td / "wavs_store"
            wavs_store.mkdir(parents=True)

            # Pre-populate a STALE wav inside BOTH wavs_store AND a fallback mount dir!
            fallback_mount = web_root / "latest_wavs"
            fallback_mount.mkdir(parents=True)
            (fallback_mount / "stale_old_run.wav").write_bytes(b"RIFFstale")
            (wavs_store / "stale_store.wav").write_bytes(b"RIFFstale2")

            wav_a = eval_dir / "01_scene.wav"
            sf.write(str(wav_a), np.zeros((4800,), dtype=np.float32), 48000, subtype="PCM_16")
            compiled = {
                "01_scene.wav": {
                    "engine": "liseor_voxcpm2_mono",
                    "file": "01_scene.wav",
                    "title": "01 — Test <script>alert(1)</script>",
                    "mode": "Mono-Lecteur Continu",
                    "duration_s": 0.1,
                    "single_anchor": "v09_male_dark",
                    "vae_passes": 1,
                    "hard_breaks": 0,
                    "kv_evictions": 0,
                    "lora_summary": "r=32, alpha=64",
                    "inference": {"solver": "Continuous KV-Cache", "nfe": 14, "cfg_scale": "2.00", "seed": 42},
                    "compiled_prompts": [
                        {
                            "window_id": "continuous_mono_kv_scene",
                            "total_tokens": 12,
                            "subframe_ms": 160,
                            "blocks": [
                                {
                                    "speaker_id": "bram",
                                    "voice_key": "v09_male_dark",
                                    "archetype": "Mono-Lecteur",
                                    "segment_kind": "dialogue",
                                    "lang": "fr",
                                    "num_tokens": 12,
                                    "text": "Halte, Guerd !",
                                    "display_text": "Halte, Gerd !",
                                    "idiolect": {"active_rms_dbfs": -15.0, "post_gain_db": 2.0},
                                    "emotions": {"instruction_fr": "(hurle)"},
                                    "vocal_modes": {"dynamic_level": "shout"},
                                    "track_a": "(hurle) Halte, Guerd !",
                                }
                            ],
                        }
                    ],
                }
            }
            (eval_dir / "compiled_prompts.json").write_text(json.dumps(compiled), encoding="utf-8")

            idx_p = build_listening_page(run_dir, web_root=web_root, wavs_store_dir=wavs_store, run_label="Marche 2 QA")
            html1 = idx_p.read_text(encoding="utf-8")

            # Stale WAVs removed from BOTH effective mount dir and wavs_store (CRIT-10)!
            self.assertFalse((fallback_mount / "stale_old_run.wav").exists())
            self.assertFalse((wavs_store / "stale_store.wav").exists())
            self.assertTrue((fallback_mount / "01_scene.wav").is_file())

            # Strictly 1 <audio> player per card + HTML escaping + respelling badge
            self.assertEqual(html1.count("<audio "), 1)
            self.assertNotIn("<script>alert(1)</script>", html1)
            self.assertIn("&lt;script&gt;", html1)
            self.assertIn("Ancre unique : v09_male_dark", html1)
            self.assertIn("Guerd", html1)

            # Content-hash cache buster changes when audio bytes change even if mtime is forced identical (HIGH-09)!
            m1 = re.search(r"01_scene\.wav\?v=([0-9a-f]+)", html1)
            self.assertIsNotNone(m1)
            old_stat = wav_a.stat()
            sf.write(str(wav_a), np.full((4800,), 0.2, dtype=np.float32), 48000, subtype="PCM_16")
            os.utime(wav_a, (old_stat.st_atime, old_stat.st_mtime))
            build_listening_page(run_dir, web_root=web_root, wavs_store_dir=wavs_store, run_label="Marche 2 QA")
            html2 = idx_p.read_text(encoding="utf-8")
            m2 = re.search(r"01_scene\.wav\?v=([0-9a-f]+)", html2)
            self.assertIsNotNone(m2)
            self.assertNotEqual(m1.group(1), m2.group(1))
        finally:
            shutil.rmtree(td, ignore_errors=True)

    # ------------------------------------------------------------------
    # 12. Repo Hygiene Gate: Zero Personal Paths in Tracked VoxCPM2 / Build Scripts
    # ------------------------------------------------------------------
    def test_repo_hygiene_no_hardcoded_personal_paths(self) -> None:
        repo_root = Path(__file__).resolve().parents[3]
        targets = list((repo_root / "research" / "liseor_voxcpm2" / "liseor_voxcpm2").glob("*.py"))
        targets.append(repo_root / "scripts" / "build_m4b_lora_dataset.py")
        forbidden_patterns = ("C:\\Users\\", "C:/Users/", "H:\\models\\", "H:/models/", "D:\\liseor-work\\")
        for fp in targets:
            if not fp.is_file():
                continue
            txt = fp.read_text(encoding="utf-8")
            for pat in forbidden_patterns:
                self.assertNotIn(pat, txt, f"Hardcoded local path '{pat}' found in {fp.name}")

    # ------------------------------------------------------------------
    # 13. Same-Mic Derived Anchor Bank + Glokta Rule Routing
    # ------------------------------------------------------------------
    def test_derived_anchor_bank_and_glokta_routing(self) -> None:
        # Glokta Rule: internal_monologue ALWAYS routes to base "narr" unless explicitly overridden
        self.assertEqual(
            select_anchor_key_for_turn(segment_kind="internal_monologue", dynamic_level="soft", f0_shift_st=-2.8, gravel=0.8),
            "narr",
        )
        self.assertEqual(
            select_anchor_key_for_turn(
                segment_kind="internal_monologue",
                dynamic_level="soft",
                f0_shift_st=-2.8,
                gravel=0.8,
                apply_physical_on_monologue=True,
            ),
            "char_low",
        )
        self.assertEqual(select_anchor_key_for_turn(segment_kind="dialogue", dynamic_level="shout", f0_shift_st=-2.5), "shout")
        self.assertEqual(select_anchor_key_for_turn(segment_kind="dialogue", dynamic_level="whisper", f0_shift_st=2.5), "whisper")
        self.assertEqual(select_anchor_key_for_turn(segment_kind="dialogue", dynamic_level="normal", f0_shift_st=-2.5), "char_low")
        self.assertEqual(select_anchor_key_for_turn(segment_kind="dialogue", dynamic_level="normal", f0_shift_st=2.5), "char_high")
        self.assertEqual(select_anchor_key_for_turn(segment_kind="dialogue", dynamic_level="normal", f0_shift_st=-1.2, gravel=0.7), "char_raspy")

        # Synthesize a clean harmonic 110 Hz test anchor (1.5s @ 48 kHz) and verify derived F0 & RMS separation
        sr = 48000
        t = np.arange(int(1.5 * sr), dtype=np.float64) / float(sr)
        base_wav = sum((0.20 / k) * np.sin(2.0 * np.pi * (110.0 * k) * t) for k in range(1, 8)).astype(np.float32)
        td = Path(tempfile.mkdtemp(prefix="voxcpm2_derived_anc_"))
        try:
            src_p = td / "base_48k.wav"
            sf.write(str(src_p), base_wav, sr, subtype="PCM_16")
            manifest = build_derived_anchor_bank(src_p, td / "bank", prefix="synth", also_export_16k=True)
            self.assertEqual(set(manifest["anchors"].keys()), set(DEFAULT_ANCHOR_PRESETS.keys()))
            f0_low = manifest["anchors"]["char_low"]["median_f0_hz"]
            f0_narr = manifest["anchors"]["narr"]["median_f0_hz"]
            f0_high = manifest["anchors"]["char_high"]["median_f0_hz"]
            f0_shout = manifest["anchors"]["shout"]["median_f0_hz"]
            self.assertEqual(manifest["dsp_mode"], "pure_varispeed_zero_phase_vocoder")
            # Zero phase-vocoder + zero upward female formant shift on shout (exact base F0 preserved!)
            self.assertEqual(f0_shout, f0_narr)
            self.assertGreater(f0_narr, f0_low + 6.0)
            self.assertGreater(f0_high, f0_narr + 6.0)
            self.assertLess(
                manifest["anchors"]["whisper"]["active_rms_dbfs"],
                manifest["anchors"]["narr"]["active_rms_dbfs"] - 1.5,
            )
            for key, info in manifest["anchors"].items():
                self.assertTrue((td / "bank" / info["wav_48k"]).is_file())
                self.assertTrue((td / "bank" / info["wav_16k"]).is_file())
                y48, sr48 = sf.read(str(td / "bank" / info["wav_48k"]), dtype="float32")
                self.assertEqual(sr48, 48000)
                self.assertLessEqual(float(np.max(np.abs(y48))), 0.95)
        finally:
            shutil.rmtree(td, ignore_errors=True)

    # ------------------------------------------------------------------
    # 14. Anti-Gibberish Patch Clamp + Derived Anchor Pool + Hybrid LoRA + Runaway Retry
    # ------------------------------------------------------------------
    def test_anti_gibberish_clamp_derived_pool_and_hybrid_lora(self) -> None:
        # 6-char short utterance must be strictly bounded (~16 patches = 2.56s max, never 6-14s!)
        cap_short = compute_safe_max_patches("Mmm...", spoken_tok_len=6, max_patches_per_turn=500, ratio_cap=6.5)
        self.assertLessEqual(cap_short, 18)
        cap_stretch = compute_safe_max_patches("vaste", spoken_tok_len=5, stretched_word="vaste")
        self.assertGreater(cap_stretch, cap_short)

        # Derived anchor pool + hybrid LoRA scale switches cleanly on fresh KV while keeping 1 AudioVAE decode pass!
        model = _make_tiny_voxcpm2(lora=True, use_mup=True, scale_emb=12.0, max_length=256).eval()
        orig_scales = [float(m.scaling.item()) for m in model._iter_lora_modules()]
        pool = {
            "narr": torch.zeros((4, 4, 16), dtype=torch.float32),
            "char_low": torch.full((4, 4, 16), 0.1, dtype=torch.float32),
            "shout": torch.full((4, 4, 16), 0.2, dtype=torch.float32),
        }
        turns = [
            SceneTurnSpec(text="Le couloir était sombre.", instruction="narration calme", segment_kind="narration", dynamic_level="normal", anchor_key="narr"),
            SceneTurnSpec(text="Courez vite !", instruction="screaming in terror", segment_kind="dialogue", dynamic_level="shout", anchor_key="shout", exact_pause_before_ms=320),
            SceneTurnSpec(text="Recule maintenant.", instruction="voix grave", segment_kind="dialogue", dynamic_level="firm", anchor_key="char_low", exact_pause_before_ms=280),
        ]
        res = generate_multiturn_scene(
            model,
            turns,
            anchor_patches_pool=pool,
            hybrid_lora_scales={"shout": 0.0, "default": 0.45},
            inference_timesteps=2,
            min_patches_per_turn=2,
            max_patches_per_turn=6,
            enforce_exact_pause_clock=False,
        )
        self.assertEqual(res["vae_scene_decode_passes"], 1)
        self.assertEqual(res["hard_breaks"], 0)
        self.assertEqual([sp["anchor_key"] for sp in res["turn_spans"]], ["narr", "shout", "char_low"])
        self.assertEqual([sp["lora_scale"] for sp in res["turn_spans"]], [0.45, 0.0, 0.45])
        self.assertTrue(any("derived_anchor_switch" in ev["reason"] for ev in res["kv_evictions"]))
        # Original LoRA scales restored cleanly in `finally:`!
        restored = [float(m.scaling.item()) for m in model._iter_lora_modules()]
        self.assertEqual(orig_scales, restored)

        # Runaway retry fires once when a real turn (>= 12 patches) never emits stop_flag == 1
        model_r = _make_tiny_voxcpm2(lora=False, max_length=256).eval()
        rng_np = np.random.default_rng(7)
        step_counter = {"n": 0}

        def _non_stagnant_patch(mu, patch_size, cond, n_timesteps, cfg_value):
            step_counter["n"] += 1
            v = rng_np.standard_normal((1, 16, 4)).astype(np.float32) * 0.2
            return torch.from_numpy(v).to(mu.device)

        model_r.feat_decoder = _CallableModule(_non_stagnant_patch)
        model_r.stop_head = _CallableModule(lambda x: torch.tensor([[5.0, 0.0]], dtype=x.dtype, device=x.device))
        res_r = generate_multiturn_scene(
            model_r,
            [SceneTurnSpec(text="Attends ici un instant.", instruction="calme", segment_kind="dialogue")],
            ref_patches_override=pool["narr"],
            min_patches_per_turn=2,
            max_patches_per_turn=14,
            retry_on_runaway=True,
            enforce_exact_pause_clock=False,
        )
        self.assertEqual(res_r["runaway_retries"], 1)
        self.assertTrue(any(ev["reason"] == "runaway_retry_reset" for ev in res_r["kv_evictions"]))

    # ------------------------------------------------------------------
    # 15. Hexagonal Synthesis & Voice-Conversion Adapter Ports (CPU)
    # ------------------------------------------------------------------
    def test_hexagonal_synthesis_ports_and_adapters(self) -> None:
        # 15a. VoxCPM2HybridDerivedAdapter (default winner): EN on lora=0.0 shouts, FR on lora=0.45 calm
        model = _make_tiny_voxcpm2(lora=True, use_mup=True, scale_emb=12.0, max_length=256).eval()
        pool = {
            "narr": torch.zeros((4, 4, 16), dtype=torch.float32),
            "char_low": torch.full((4, 4, 16), 0.1, dtype=torch.float32),
            "shout": torch.full((4, 4, 16), 0.2, dtype=torch.float32),
        }
        vox_adapter = VoxCPM2HybridDerivedAdapter(model, anchor_patches_pool=pool)
        self.assertIsInstance(vox_adapter, SynthesisBackendPort)

        turns = (
            SceneTurnSpec(
                text="Le vent soufflait sur la lande.",
                instruction="narration calme et posée",
                instruction_en="speaking in French, calm steady audiobook narrator",
                segment_kind="narration",
                dynamic_level="normal",
                anchor_key="narr",
            ),
            SceneTurnSpec(
                text="Courez, vite !",
                instruction="hurle de terreur",
                instruction_en="speaking in French, screaming in sheer terror",
                instruction_vivid_fr="voix d'homme grave, hurlant de terreur à pleins poumons",
                segment_kind="dialogue",
                dynamic_level="shout",
                anchor_key="shout",
                exact_pause_before_ms=340,
            ),
            SceneTurnSpec(
                text="Reste derrière moi.",
                instruction="voix plus grave, bourrue",
                instruction_en="speaking in French, deep gravelly baritone voice",
                segment_kind="dialogue",
                dynamic_level="firm",
                anchor_key="char_low",
                exact_pause_before_ms=280,
            ),
        )
        req = SceneSynthesisRequest(
            scene_id="synth_port_test",
            turns=turns,
            inference_timesteps=2,
            enforce_exact_pause_clock=False,
        )
        res = vox_adapter.synthesize_scene(req)
        self.assertEqual(res.backend_id, "voxcpm2_hybrid_derived")
        self.assertEqual(res.metadata["vae_scene_decode_passes"], 1)
        self.assertEqual(res.metadata["hard_breaks"], 0)
        # Default VoxCPM2HybridDerivedAdapter uses 100% pure-French gender-locked vivid cue on lora=0.0 (ZERO foreign accent!)
        self.assertIn("narration calme", res.turn_spans[0]["instruction"])
        self.assertIn("voix d'homme grave", res.turn_spans[1]["instruction"])
        self.assertIn("hurlant de terreur", res.turn_spans[1]["instruction"])
        self.assertNotIn("speaking in French", res.turn_spans[1]["instruction"])
        self.assertIn("voix plus grave", res.turn_spans[2]["instruction"])
        self.assertEqual([sp["lora_scale"] for sp in res.turn_spans], [0.45, 0.0, 0.45])

        # 15b. SeedVC44kAdapter handles Python generator `return` (StopIteration.value) cleanly + CosyVoice3SeedVCAdapter
        captured_calls = []

        class _FakeSeedVCWrapper:
            def convert_voice(
                self,
                source,
                target,
                diffusion_steps=30,
                length_adjust=1.0,
                inference_cfg_rate=0.7,
                f0_condition=True,
                auto_f0_adjust=False,
                semi_tone_shift=0,
                stream_output=False,
            ):
                captured_calls.append({"f0": f0_condition, "auto": auto_f0_adjust, "shift": semi_tone_shift})
                if False:
                    yield None  # forces Python generator whose `return` lives in StopIteration.value!
                t_arr = np.linspace(0.0, 0.35, int(44100 * 0.35), dtype=np.float32)
                return (44100, 0.15 * np.sin(2.0 * np.pi * 120.0 * t_arr).astype(np.float32))

        vc_adapter = SeedVC44kAdapter(wrapper=_FakeSeedVCWrapper())
        self.assertIsInstance(vc_adapter, VoiceConversionPort)

        class _FakeCosyVoice3:
            sample_rate = 24000

            def inference_instruct2(self, text, instruct, ref_wav, stream=False):
                assert "<|endofprompt|>" in instruct
                amp = 0.35 if "screaming" in instruct else 0.10
                t_arr = np.linspace(0.0, 0.40, int(24000 * 0.40), dtype=np.float32)
                yield {"tts_speech": torch.from_numpy((amp * np.sin(2.0 * np.pi * 140.0 * t_arr)).astype(np.float32)).unsqueeze(0)}

        td = Path(tempfile.mkdtemp(prefix="liseor_port_test_"))
        try:
            ref_p = td / "v09_narr.wav"
            sf.write(str(ref_p), np.zeros((24000,), dtype=np.float32), 24000, subtype="PCM_16")
            cosy_vc_adapter = CosyVoice3SeedVCAdapter(cosyvoice_model=_FakeCosyVoice3(), voice_converter=vc_adapter)
            self.assertIsInstance(cosy_vc_adapter, SynthesisBackendPort)
            req_vc = SceneSynthesisRequest(scene_id="vc_test", turns=turns, base_reference_wav=ref_p)
            res_vc = cosy_vc_adapter.synthesize_scene(req_vc)
            self.assertEqual(res_vc.backend_id, "cosyvoice3_seedvc_44k")
            self.assertEqual(res_vc.sample_rate, 44100)
            self.assertEqual(len(res_vc.turn_spans), 3)
            self.assertEqual(len(captured_calls), 3)
            self.assertTrue(all(c["f0"] is True and c["auto"] is False for c in captured_calls))
            # Shout turn preserved louder RMS than calm narration!
            self.assertGreater(res_vc.turn_spans[1]["active_rms_dbfs"], res_vc.turn_spans[0]["active_rms_dbfs"] + 1.5)

            # 15c. HybridRoutedSynthesisAdapter routes ONLY `shout` to secondary port and matches primary SR!
            routed = HybridRoutedSynthesisAdapter(primary=vox_adapter, high_arousal=cosy_vc_adapter)
            res_rt = routed.synthesize_scene(
                SceneSynthesisRequest(
                    scene_id="routed_test",
                    turns=turns,
                    base_reference_wav=ref_p,
                    inference_timesteps=2,
                    enforce_exact_pause_clock=False,
                )
            )
            self.assertEqual(res_rt.sample_rate, vox_adapter.native_sample_rate)
            self.assertEqual(
                [sp["routed_backend"] for sp in res_rt.turn_spans],
                ["voxcpm2_hybrid_derived", "cosyvoice3_seedvc_44k", "voxcpm2_hybrid_derived"],
            )
        finally:
            shutil.rmtree(td, ignore_errors=True)

    # ------------------------------------------------------------------
    # 16. English Acting Prompt Builder + Glokta Rule Invariant
    # ------------------------------------------------------------------
    def test_english_acting_prompt_glokta_rule(self) -> None:
        p_mono = build_english_acting_prompt(
            segment_kind="internal_monologue",
            dynamic_level="soft",
            f0_shift_st=-2.8,
            gravel=0.8,
            is_elderly_cracked=True,
            apply_physical_on_monologue=False,
        )
        self.assertIn("internal thought", p_mono)
        self.assertNotIn("gravelly", p_mono)
        self.assertNotIn("elderly", p_mono)

        p_shout = build_english_acting_prompt(
            segment_kind="dialogue",
            dynamic_level="shout",
            emotions={"fear": 0.9},
            f0_shift_st=-2.4,
            gravel=0.7,
        )
        self.assertIn("screaming", p_shout)
        self.assertIn("terror", p_shout)

        # Pure-French gender-locked vivid acting prompt + adjacent attribution verb lookahead
        p_fr_shout = build_vivid_french_acting_prompt(
            segment_kind="dialogue",
            dynamic_level="shout",
            emotions={"fear": 0.9},
            gender="male",
        )
        self.assertIn("voix d'homme grave", p_fr_shout)
        self.assertIn("hurlant de terreur", p_fr_shout)
        self.assertNotIn("speaking", p_fr_shout)

        # Adjacent attribution verb lookahead: `grommela-t-il` demotes false shout; `cria-t-il` promotes shout; `persifla-t-il` unlocks theatrical irony!
        dag_att = {
            "nodes": [
                {"node_id": 0, "segment_kind": "dialogue", "fr_text": "C'est pour aujourd'hui ou pour demain ?", "speaker_id": "bram", "directive": {"emotion": "anger", "intensity": 0.85}},
                {"node_id": 1, "segment_kind": "attribution", "fr_text": "grommela-t-il.", "speaker_id": "narrator"},
                {"node_id": 2, "segment_kind": "dialogue", "fr_text": "Lâchez-moi !", "speaker_id": "valen", "directive": {"emotion": "fear", "intensity": 0.55}},
                {"node_id": 3, "segment_kind": "attribution", "fr_text": "cria-t-il en se redressant.", "speaker_id": "narrator"},
                {"node_id": 4, "segment_kind": "dialogue", "fr_text": "Occupez-vous de vos défauts.", "speaker_id": "valen", "directive": {"emotion": "neutral", "intensity": 0.50}},
                {"node_id": 5, "segment_kind": "attribution", "fr_text": "persifla-t-il d'un air hautain.", "speaker_id": "narrator"},
            ],
            "edges": [],
        }
        plan_att = compile_chapter_dag_to_mono_turns(dag_att)
        self.assertEqual(plan_att.turns[0].dynamic_level, "firm", "grommela-t-il must demote false shout!")
        self.assertEqual(plan_att.turns[2].dynamic_level, "shout", "cria-t-il must promote dialogue to shout!")
        self.assertEqual(plan_att.turns[4].dynamic_level, "theatrical", "persifla-t-il must unlock theatrical lora=0.0 irony!")
        self.assertIn("sarcastique", plan_att.turns[4].instruction_vivid_fr or "")



if __name__ == "__main__":
    unittest.main()
