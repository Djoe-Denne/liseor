"""CPU-only unit & integration tests for Liseor-CFM v1 (zero GPU usage)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

# Guarantee strict CPU execution before torch initializes anything.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import soundfile as sf
import torch

from liseor_cfm.config import AudioConfig, EMOTION_AXES, ModelConfig, TrainConfig, VOCAL_MODE_AXES
from liseor_cfm.dag_compiler import CharacterProfile, DagToScoreCompiler, DirectorPatch
from liseor_cfm.dataset import LiseorCFMDataset, build_shard_from_alignment, collate_cfm_batch
from liseor_cfm.features import (
    VocosMelExtractor,
    classify_pause_segment,
    detect_expressive_vowel_stretches,
)
from liseor_cfm.mas import monotonic_alignment_search
from liseor_cfm.model import LiseorCFM, decode_mel_to_wav, regulate_length_with_pos
from liseor_cfm.phonemes import FrenchG2P, LexicalDirector, PhonemeVocab
from liseor_cfm.prepare_corpus import parse_textgrid_phones, prepare_corpus
from liseor_cfm.train import train
from liseor_cfm.verify_suite import run_verification_suite

_EMO_IDX = {k: i for i, k in enumerate(EMOTION_AXES)}
_MODE_IDX = {k: i for i, k in enumerate(VOCAL_MODE_AXES)}


class TestLiseorCFMCPU(unittest.TestCase):
    def test_french_g2p_liaisons_and_overrides(self) -> None:
        g2p = FrenchG2P(backend="rules")
        words = g2p.phonemize_words("Les amis regardent ce vaste horizon.")
        self.assertEqual(words[0].surface, "Les")
        # Obligatory liaison: "Les amis" -> trailing /z/
        self.assertEqual(words[0].phonemes[-1], "z")
        vaste = [w for w in words if w.surface.lower() == "vaste"][0]
        self.assertEqual(vaste.phonemes, ("v", "a", "s", "t"))

        # Explicit DAG/LLM override
        overridden = g2p.phonemize_words("Kaelen avance.", word_overrides={"kaelen": ["k", "a", "ɛ", "l", "ɛ", "n"]})
        self.assertEqual(overridden[0].phonemes, ("k", "a", "ɛ", "l", "ɛ", "n"))

    def test_lexical_director_orthogonal_axes(self) -> None:
        director = LexicalDirector()
        # Orthogonal: fear + shout + tremor + breathy simultaneously
        proj = director.project("cri de peur, voix chevrotante et haletante")
        self.assertGreater(proj.emotion[_EMO_IDX["fear"]], 0.45)
        self.assertGreater(proj.vocal_mode[_MODE_IDX["shout"]], 0.80)
        self.assertGreater(proj.vocal_mode[_MODE_IDX["tremor"]], 0.80)
        self.assertGreater(proj.vocal_mode[_MODE_IDX["breathy"]], 0.80)

        # Lexical convergence: hurle / aboie / interjette all project onto shout
        for verb in ("hurle", "aboie", "interjette"):
            p = director.project(verb)
            self.assertGreater(p.vocal_mode[_MODE_IDX["shout"]], 0.70, msg=f"{verb} should activate shout")

    def test_dag_compiler_contamination_glokta_and_timings(self) -> None:
        compiler = DagToScoreCompiler(g2p=FrenchG2P(backend="rules"))
        cast = {
            "narrator": CharacterProfile("narrator", archetype="narrator_neutral"),
            "veteran": CharacterProfile(
                "veteran",
                archetype="male_veteran_gravel",
                f0_rel_median_st=-3.0,
                physical_gravel=0.85,
            ),
        }
        nodes = [
            {
                "node_id": 1,
                "fr_text": "Fuyez !",
                "segment_kind": "dialogue",
                "speaker_id": "veteran",
                "directive": {"emotion": "fear"},
            },
            {
                "node_id": 2,
                "fr_text": "souffla-t-il.",
                "segment_kind": "attribution",
                "speaker_id": "narrator",
                "directive": {"emotion": "neutral"},
                "pause_before_ms": 600,
            },
            {
                "node_id": 3,
                "fr_text": "Je dois tenir.",
                "segment_kind": "internal_monologue",
                "speaker_id": "veteran",
                "directive": {"emotion": "tense"},
            },
        ]
        plan = compiler.compile_nodes(
            nodes,
            cast=cast,
            perspective="close_third",
            patches=[DirectorPatch(node_id=2, breath_before_ms=180)],
        )

        # Verify 600 ms split cleanly into ~420 ms <sil> + ~180 ms <breath> right before node 2
        breath_indices = [i for i, s in enumerate(plan.steps) if s.symbol == "<breath>"]
        self.assertEqual(len(breath_indices), 1)
        b_idx = breath_indices[0]
        self.assertEqual(plan.steps[b_idx - 1].symbol, "<sil>")
        total_pause_ms = compiler.audio_cfg.frames_to_ms(
            (plan.steps[b_idx - 1].duration_override_frames or 0)
            + (plan.steps[b_idx].duration_override_frames or 0)
        )
        self.assertLessEqual(abs(total_pause_ms - 600.0), 15.0)

        # Verify narrator emotional contamination on incise while narrator timbre remains locked
        incise_steps = [s for s in plan.steps if s.speaker_id == "narrator" and s.symbol not in ("<sil>", "<breath>")]
        self.assertTrue(incise_steps)
        self.assertGreater(incise_steps[0].emotion[_EMO_IDX["fear"]], 0.40)

        # Verify Glokta Rule: veteran spoken dialogue has gravel & -3 st, monologue suppresses them
        vet_steps = [s for s in plan.steps if s.speaker_id == "veteran" and s.symbol not in ("<sil>", "<breath>")]
        first_dlg = vet_steps[0]
        last_mono = vet_steps[-1]
        self.assertAlmostEqual(float(first_dlg.idiolect[1]), -3.0, places=3)
        self.assertGreater(float(first_dlg.vocal_mode[_MODE_IDX["gravel"]]), 0.80)
        self.assertAlmostEqual(float(last_mono.idiolect[1]), 0.0, places=3)
        self.assertLess(float(last_mono.vocal_mode[_MODE_IDX["gravel"]]), 0.10)

    def test_pause_breath_and_stretch_detectors(self) -> None:
        sr = 24_000
        rng = np.random.default_rng(123)
        # Quiet studio silence
        sil_wav = rng.normal(0.0, 1e-4, size=int(0.30 * sr)).astype(np.float32)
        self.assertEqual(classify_pause_segment(sil_wav, sr=sr), "<sil>")

        # Synthetic inhalation (band-limited 2-5 kHz noise at -34 dBFS, 220 ms)
        raw = rng.normal(0.0, 1.0, size=int(0.22 * sr))
        spec = np.fft.rfft(raw)
        freqs = np.fft.rfftfreq(len(raw), d=1.0 / sr)
        spec[(freqs < 1800.0) | (freqs > 5500.0)] = 0.0
        breath_wav = np.fft.irfft(spec, n=len(raw)).astype(np.float32)
        breath_wav = breath_wav / (np.sqrt(np.mean(breath_wav ** 2)) + 1e-9) * (10.0 ** (-34.0 / 20.0))
        self.assertEqual(classify_pause_segment(breath_wav, sr=sr), "<breath>")

        # Pre-pausal lengthening rejection vs real stretch
        medians = {"a": 10.0, "i": 10.0}
        stretches = detect_expressive_vowel_stretches(
            phonemes=["v", "a", "s", "t", "p", "i", "r"],
            durations_frames=[6, 20, 6, 5, 6, 20, 6],  # both /a/ and /i/ are 2.0x median (213 ms)
            is_clause_final_word=[False, False, False, False, True, True, True],
            speaker_phoneme_medians=medians,
        )
        # Mid-clause /a/ (2.0x >= 1.8x) fires; clause-final /i/ (2.0x < 2.3x) is filtered out!
        self.assertEqual(stretches, [(1, 2.0)])

    def test_parameter_counts_and_model_forward_backward(self) -> None:
        vocab_size = len(PhonemeVocab())
        default_params = LiseorCFM(ModelConfig(vocab_size=vocab_size)).parameter_count()
        small_params = LiseorCFM(ModelConfig.small_m1(vocab_size=vocab_size)).parameter_count()
        self.assertGreater(default_params, 25_000_000)
        self.assertLess(default_params, 60_000_000)
        self.assertGreater(small_params, 10_000_000)
        self.assertLess(small_params, 25_000_000)

        cfg = ModelConfig.tiny_test(vocab_size=vocab_size)
        model = LiseorCFM(cfg)
        self.assertEqual(next(model.parameters()).device.type, "cpu")

        # Run full 5-test verification suite on CPU
        report = run_verification_suite(model, g2p_backend="rules")
        self.assertTrue(report.all_passed, msg=f"Verification failed: {report}")

    def test_dataset_shard_cross_speaker_and_mini_train_cpu(self) -> None:
        cfg = AudioConfig()
        sr = cfg.sample_rate
        t = np.linspace(0, 1.2, int(1.2 * sr), endpoint=False, dtype=np.float32)
        wav = (0.15 * np.sin(2.0 * np.pi * 130.0 * t)).astype(np.float32)

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            wav_path = td_path / "sample.wav"
            sf.write(wav_path, wav, sr)

            aligned = [
                {"symbol": "v", "start_s": 0.05, "end_s": 0.15},
                {"symbol": "a", "start_s": 0.15, "end_s": 0.35},
                {"symbol": "s", "start_s": 0.35, "end_s": 0.48},
                {"symbol": "t", "start_s": 0.48, "end_s": 0.60},
                {"symbol": "<sil>", "start_s": 0.60, "end_s": 1.15},
            ]
            manifest = td_path / "train.jsonl"
            mel_ext = VocosMelExtractor(cfg)
            entries = []
            for i in range(4):
                spk_emb = np.full(192, float(i + 1), dtype=np.float32)
                entry = build_shard_from_alignment(
                    wav_path,
                    aligned,
                    td_path / f"shard_{i}.npz",
                    speaker_id="spk_A",
                    archetype_id=1,
                    speaker_emb=spk_emb,
                    mel_extractor=mel_ext,
                    audio_cfg=cfg,
                )
                entries.append(entry)
            manifest.write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8")

            ds = LiseorCFMDataset(manifest, is_train=True)
            self.assertEqual(len(ds), 4)
            # Cross-platform Windows->Linux backslash manifest normalization
            resolved = ds._resolve_shard(r"shards\ch00_w0000.npz")
            self.assertEqual(resolved.name, "ch00_w0000.npz")
            self.assertEqual(resolved.parent.name, "shards")
            batch = collate_cfm_batch([ds[0], ds[1]])
            self.assertEqual(batch["mel"].shape[-1], cfg.n_mels)

            # Mini 2-step CPU training sanity check
            m_cfg = ModelConfig.tiny_test(vocab_size=len(PhonemeVocab()))
            t_cfg = TrainConfig(
                batch_size=2,
                grad_accum_steps=1,
                max_steps=2,
                warmup_steps=1,
                log_every=1,
                save_every=2,
                num_workers=0,
                precision="fp32",
            )
            ckpt_path = train(
                train_manifest=manifest,
                out_dir=td_path / "run_out",
                model_cfg=m_cfg,
                train_cfg=t_cfg,
                device_str="cpu",
            )
            self.assertTrue(ckpt_path.is_file())

            # Test mel->wav offline decode path
            model = LiseorCFM(m_cfg)
            wav_out, out_sr = decode_mel_to_wav(batch["mel"][0], m_cfg, vocos_model=None)
            self.assertEqual(out_sr, 24_000)
            self.assertGreater(len(wav_out), 1000)

    def test_prepare_corpus_and_textgrid_parser(self) -> None:
        cfg = AudioConfig()
        sr = cfg.sample_rate
        t = np.linspace(0, 2.0, int(2.0 * sr), endpoint=False, dtype=np.float32)
        wav = (0.12 * np.sin(2.0 * np.pi * 125.0 * t)).astype(np.float32)

        sample_tg = '''File type = "ooTextFile"
Object class = "TextGrid"
item [1]:
    name = "words"
item [2]:
    name = "phones"
    intervals [1]:
        xmin = 0.0
        xmax = 0.25
        text = ""
    intervals [2]:
        xmin = 0.25
        xmax = 0.65
        text = "v"
    intervals [3]:
        xmin = 0.65
        xmax = 1.25
        text = "a"
    intervals [4]:
        xmin = 1.25
        xmax = 1.95
        text = "s"
'''
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            sf.write(td_path / "clip.wav", wav, sr)
            tg_path = td_path / "clip.TextGrid"
            tg_path.write_text(sample_tg, encoding="utf-8")

            parsed = parse_textgrid_phones(tg_path)
            self.assertEqual(len(parsed), 4)
            self.assertEqual(parsed[0]["symbol"], "<sil>")
            self.assertEqual(parsed[2]["symbol"], "a")

            in_jsonl = td_path / "raw_in.jsonl"
            lines = [
                json.dumps({"id": f"c{i}", "wav": "clip.wav", "textgrid": "clip.TextGrid", "speaker_id": "narr"})
                for i in range(6)
            ]
            in_jsonl.write_text("\n".join(lines) + "\n", encoding="utf-8")

            audit = prepare_corpus(in_jsonl, td_path / "prepared", val_ratio=0.2)
            self.assertEqual(audit["total_built"], 6)
            self.assertEqual(audit["train_count"] + audit["val_count"], 6)
            self.assertTrue((td_path / "prepared" / "audit_report.json").is_file())

    def test_mas_exact_alignment_and_intra_phoneme_pos(self) -> None:
        # Synthetic 3-phoneme sequence with distinct spectral templates and known true durations [4, 10, 6]
        torch.manual_seed(0)
        D = 16
        mu = torch.tensor(
            [[[2.0] * D, [-2.0] * D, [0.5] * D]], dtype=torch.float32
        )  # [1, 3, D]
        true_durs = torch.tensor([[4, 10, 6]], dtype=torch.long)
        mel, _, pos = regulate_length_with_pos(mu, true_durs)

        # Verify IntraPhonemePosEnc arch: start=0, mid bell=1, end=1
        self.assertAlmostEqual(float(pos[0, 4, 0]), 0.0, places=4)
        self.assertAlmostEqual(float(pos[0, 13, 0]), 1.0, places=4)
        self.assertGreater(float(pos[0, 8, 1]), 0.90)  # peak of sin(pi*rel) near center of 10-frame phoneme

        # Verify MAS recovers exact [4, 10, 6] acoustic boundaries!
        recovered = monotonic_alignment_search(
            mu,
            mel + 0.05 * torch.randn_like(mel),
            torch.ones(1, 3, dtype=torch.bool),
            torch.ones(1, 20, dtype=torch.bool),
        )
        self.assertEqual(recovered[0].tolist(), [4, 10, 6])

    def test_wer_judge_zero_init_and_short_crop(self) -> None:
        from liseor_cfm.wer_judge import word_error_rate

        wer0, ed0, n0 = word_error_rate("C'est un monde vaste.", "c’est un monde vaste !")
        self.assertEqual((wer0, ed0, n0), (0.0, 0, 5))
        wer1, ed1, n1 = word_error_rate("La pluie glacée tomba.", "La pluie glacée resta.")
        self.assertAlmostEqual(wer1, 0.25, places=4)
        self.assertEqual((ed1, n1), (1, 4))

        # Verify zero-init ControlNet invariant: unseen emotion/mode axes contribute exact 0.0
        m_cfg = ModelConfig.tiny_test(vocab_size=len(PhonemeVocab()))
        m = LiseorCFM(m_cfg).eval()
        self.assertEqual(float(m.direction_bus.emotion_proj.weight.abs().max()), 0.0)
        self.assertEqual(float(m.direction_bus.mode_proj.weight.abs().max()), 0.0)
        self.assertEqual(float(m.direction_bus.speaker_proj.weight.abs().max()), 0.0)

        # Verify short-crop augmentation preserves sum(durations) == mel.shape[0] exactly
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            L = 64
            durs = np.full(L, 6, dtype=np.int32)
            T = int(durs.sum())
            np.savez_compressed(
                td_path / "long.npz",
                mel=np.zeros((T, m_cfg.audio.n_mels), dtype=np.float16),
                token_ids=np.full(L, 5, dtype=np.int32),
                durations=durs,
                prosody=np.zeros((L, 3), dtype=np.float16),
                emotions=np.zeros((L, 6), dtype=np.float16),
                vocal_modes=np.zeros((L, 6), dtype=np.float16),
                idiolect=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                speaker_emb=np.zeros(192, dtype=np.float32),
                archetype_id=np.int32(1),
            )
            man = td_path / "train.jsonl"
            man.write_text(json.dumps({"shard": "long.npz", "speaker_id": "s", "num_frames": T}) + "\n", encoding="utf-8")
            ds = LiseorCFMDataset(man, is_train=True, short_crop_prob=1.0)
            item = ds[0]
            self.assertLess(len(item["token_ids"]), L)
            self.assertEqual(int(item["durations"].sum().item()), int(item["mel"].shape[0]))

    def test_unet_hifi_snake_beta_rk2_and_vocos_ft_losses(self) -> None:
        from liseor_cfm.vocos_finetune import MultiResolutionFourierDiscriminator, MultiResolutionSTFTLoss

        vocab_size = len(PhonemeVocab())
        hifi_cfg = ModelConfig.unet_hifi(vocab_size=vocab_size)
        hifi_model = LiseorCFM(hifi_cfg)
        n_params = hifi_model.parameter_count()
        self.assertGreater(n_params, 50_000_000)
        self.assertLess(n_params, 95_000_000)

        # Tiny config with all Hi-Fi features enabled (SnakeBeta + U-Net skips + spectral_grad_weight + RK2)
        t_cfg = ModelConfig(
            vocab_size=vocab_size,
            d_model=64,
            enc_layers=2,
            enc_heads=4,
            enc_ff_mult=2,
            cfm_dim=64,
            cfm_layers=4,
            cfm_heads=4,
            cfm_ff_mult=2,
            dropout=0.0,
            default_nfe=4,
            use_snake_beta=True,
            use_unet_skips=True,
            spectral_grad_weight=0.25,
        )
        m = LiseorCFM(t_cfg)
        B, L, T = 2, 10, 40
        durs = torch.full((B, L), 4, dtype=torch.long)
        batch = {
            "mel": torch.randn(B, T, t_cfg.audio.n_mels),
            "mel_mask": torch.ones(B, T, dtype=torch.bool),
            "token_ids": torch.randint(4, 20, (B, L)),
            "token_mask": torch.ones(B, L, dtype=torch.bool),
            "durations": durs,
            "prosody": torch.randn(B, L, 3),
            "emotions": torch.zeros(B, L, len(EMOTION_AXES)),
            "vocal_modes": torch.zeros(B, L, 6),
            "idiolects": torch.tensor([1.0, 0.0, 0.0, 0.0]).view(1, 1, 4).expand(B, L, 4).clone(),
            "speaker_embs": torch.zeros(B, L, t_cfg.cond.speaker_emb_dim),
            "archetype_ids": torch.ones(B, L, dtype=torch.long),
        }
        losses = m.compute_loss(batch, use_mas=False)
        self.assertGreater(float(losses["loss_spec"].item()), 0.0)
        losses["loss"].backward()

        # Verify RK2 Midpoint synthesis & 5-test Go/No-Go suite on Hi-Fi model
        rep = run_verification_suite(m, g2p_backend="rules", nfe=4, solver="rk2")
        self.assertTrue(rep.all_passed, msg=f"Hi-Fi RK2 verification failed: {rep}")

        # Verify Vocos MR-STFT + Dual Discriminator (MPD 5-period + MRD 3-scale) forward/backward
        from liseor_cfm.vocos_finetune import VocosDualDiscriminator

        w_gt = torch.randn(2, 12_288)
        w_pr = (w_gt * 0.9 + 0.05 * torch.randn_like(w_gt)).requires_grad_(True)
        stft_l = MultiResolutionSTFTLoss()(w_pr, w_gt)
        dual = VocosDualDiscriminator()
        r_o, f_o, r_f, f_f = dual(w_gt, w_pr)
        self.assertEqual(len(r_o), 8)  # 5 MPD + 3 MRD
        loss_g = stft_l + sum(torch.relu(1.0 - f).mean() for f in f_o) / len(f_o)
        loss_g.backward()
        self.assertIsNotNone(w_pr.grad)
        self.assertTrue(torch.isfinite(w_pr.grad).all().item())

    def test_clean_f0_zero_unvoiced_outliers_and_glide_punct(self) -> None:
        from liseor_cfm.features import aggregate_phoneme_prosody, extract_frame_prosody
        from liseor_cfm.phonemes import _normalize_espeak_ipa, _starts_with_liaison_vowel, punct_to_token

        sr = 24_000
        rng = np.random.default_rng(7)
        # 0.5 s studio noise + 0.6 s clean 110 Hz harmonic tone + 0.5 s unvoiced high-freq hiss
        noise_sil = rng.normal(0.0, 1e-4, size=int(0.5 * sr)).astype(np.float32)
        t = np.linspace(0, 0.6, int(0.6 * sr), endpoint=False, dtype=np.float32)
        voiced_sig = (0.18 * np.sin(2.0 * np.pi * 110.0 * t) + 0.07 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
        hiss = rng.normal(0.0, 0.05, size=int(0.5 * sr)).astype(np.float32)
        hiss = np.diff(hiss, prepend=0.0).astype(np.float32)  # high-ZCR unvoiced fricative
        wav = np.concatenate([noise_sil, voiced_sig, hiss])

        pros = extract_frame_prosody(wav, speaker_f0_median_hz=110.0)
        # Zero +16 st outliers anywhere!
        self.assertLessEqual(float(np.max(np.abs(pros.f0_rel_st))), 9.0)
        # Silence & fricative tails must stay strictly unvoiced (0.0 Hz / 0.0 st)
        self.assertEqual(float(np.max(np.abs(pros.f0_rel_st[:40]))), 0.0)
        self.assertEqual(float(np.max(np.abs(pros.f0_rel_st[-40:]))), 0.0)
        # Voiced middle tracks ~110 Hz accurately (median near 0.0 st)
        mid_v = pros.f0_hz[55:95]
        self.assertGreater(float(np.mean(mid_v > 0.0)), 0.80)
        self.assertAlmostEqual(float(np.median(mid_v[mid_v > 0.0])), 110.0, delta=4.0)

        # Unvoiced consonants, <sil>, and <p:!> must ALWAYS get f0=0.0 in aggregate_phoneme_prosody
        agg = aggregate_phoneme_prosody([40, 20, 30, 1, 40], pros, symbols=["<sil>", "s", "a", "<p:!>", "k"])
        self.assertEqual(float(agg[0, 0]), 0.0)
        self.assertEqual(float(agg[1, 0]), 0.0)
        self.assertEqual(float(agg[3, 0]), 0.0)
        self.assertEqual(float(agg[4, 0]), 0.0)

        # French glide ɥ + aspirated h + prosodic punctuation tokens
        self.assertEqual(_normalize_espeak_ipa("plyi"), ["p", "l", "ɥ", "i"])
        self.assertEqual(_normalize_espeak_ipa("dəpyi"), ["d", "ə", "p", "ɥ", "i"])
        self.assertFalse(_starts_with_liaison_vowel("hisser"))
        self.assertFalse(_starts_with_liaison_vowel("heurter"))
        self.assertTrue(_starts_with_liaison_vowel("horizon"))
        self.assertEqual(punct_to_token("!"), "<p:!>")
        self.assertEqual(punct_to_token("?"), "<p:?>")
        self.assertEqual(punct_to_token(","), "<p:,>")
        self.assertEqual(punct_to_token("."), "<p:.>")

        # Legacy vocab_size=54 backward compatibility check
        legacy_cfg = ModelConfig.tiny_test(vocab_size=54)
        legacy_m = LiseorCFM(legacy_cfg)
        rep_legacy = run_verification_suite(legacy_m, g2p_backend="rules", nfe=4, solver="rk2")
        self.assertTrue(rep_legacy.all_passed)

    def test_multi_speaker_extractors_and_e2e_vocos_mpd_mrd_raw_wav(self) -> None:
        from types import SimpleNamespace
        from liseor_cfm.conditioning_extractors import (
            SpeakerEmbeddingExtractor,
            project_e2v_to_liseor_6axis,
            select_expressive_chapters,
        )
        from liseor_cfm.vocos_finetune import finetune_vocos, load_finetuned_vocos

        # 1. emotion2vec+ 9-class -> Liseor 6-axis mapping
        angry_9 = np.array([0.85, 0.05, 0.02, 0.01, 0.04, 0.01, 0.01, 0.01, 0.0], dtype=np.float32)
        e6 = project_e2v_to_liseor_6axis(angry_9)
        self.assertAlmostEqual(float(e6.sum()), 1.0, places=4)
        self.assertGreater(float(e6[_EMO_IDX["anger"]]), 0.65)

        # 2. Offline spectral speaker embedding extractor (L2-normalized 192-d, distinct across F0)
        spk_ext = SpeakerEmbeddingExtractor(backend="spectral", device="cpu")
        t16 = np.linspace(0, 1.5, 24_000, endpoint=False, dtype=np.float32)
        emb_m = spk_ext.extract((0.2 * np.sin(2 * np.pi * 95.0 * t16)).astype(np.float32))
        emb_f = spk_ext.extract((0.2 * np.sin(2 * np.pi * 200.0 * t16)).astype(np.float32))
        self.assertEqual(emb_m.shape, (192,))
        self.assertAlmostEqual(float(np.linalg.norm(emb_m)), 1.0, places=4)
        self.assertLess(float(np.dot(emb_m, emb_f)), 0.99)

        # 3. Expressive chapter selector picks high-dialogue chapters + narrative anchors within budget
        pairs = [
            (SimpleNamespace(duration_s=1800.0), SimpleNamespace(text="Il marchait lentement dans la plaine. " * 200), 140.0),
            (SimpleNamespace(duration_s=1800.0), SimpleNamespace(text="« Reculez ! » hurla-t-il. « Qui va là ? » murmura la garde ! " * 150), 145.0),
            (SimpleNamespace(duration_s=1800.0), SimpleNamespace(text="La route continuait sous les nuages gris. " * 200), 138.0),
            (SimpleNamespace(duration_s=1800.0), SimpleNamespace(text="« Non ! » cria-t-elle en tremblant. « Pourquoi ? » gronda le capitaine ! " * 150), 142.0),
        ]
        chosen = select_expressive_chapters(pairs, max_hours=1.0, narrative_ratio=0.30)
        self.assertEqual(len(chosen), 2)
        self.assertTrue(any("hurla" in ec.text or "cria" in ec.text for _, ec, _ in chosen))

        # 4. Full multi-speaker E2E CPU pipeline: punctuated shards + raw 24 kHz WAV -> tiny train -> Vocos FT v2 (MPD+MRD) -> multi-voice verify
        ac = AudioConfig()
        sr = ac.sample_rate
        t = np.linspace(0, 1.5, int(1.5 * sr), endpoint=False, dtype=np.float32)
        wav_m = (0.15 * np.sin(2.0 * np.pi * 95.0 * t)).astype(np.float32)
        wav_f = (0.15 * np.sin(2.0 * np.pi * 195.0 * t)).astype(np.float32)
        aligned = [
            {"symbol": "v", "start_s": 0.08, "end_s": 0.25},
            {"symbol": "a", "start_s": 0.25, "end_s": 0.60},
            {"symbol": "s", "start_s": 0.60, "end_s": 0.80},
            {"symbol": "t", "start_s": 0.80, "end_s": 1.00},
            {"symbol": "<p:!>", "start_s": 1.00, "end_s": 1.00},
            {"symbol": "<sil>", "start_s": 1.02, "end_s": 1.45},
        ]
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            mel_ext = VocosMelExtractor(ac)
            entries = []
            for idx, (sid, arch_id, w_arr, emb) in enumerate([
                ("v01_male", 1, wav_m, emb_m),
                ("v01_male", 1, wav_m, emb_m),
                ("v02_fem", 8, wav_f, emb_f),
                ("v02_fem", 8, wav_f, emb_f),
            ]):
                meta = build_shard_from_alignment(
                    f"s{idx}",
                    aligned,
                    td_p / f"s{idx}.npz",
                    speaker_id=sid,
                    archetype_id=arch_id,
                    speaker_emb=emb,
                    emotion_vec=e6,
                    mel_extractor=mel_ext,
                    audio_cfg=ac,
                    wav_array=w_arr,
                    raw_wav_out_path=td_p / f"raw_{idx}.wav",
                )
                # Verify exact frame alignment with `<p:!>` included
                with np.load(td_p / f"s{idx}.npz") as z:
                    self.assertEqual(int(z["durations"].sum()), int(z["mel"].shape[0]))
                self.assertTrue((td_p / f"raw_{idx}.wav").is_file())
                entries.append(meta)

            man = td_p / "train.jsonl"
            man.write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8")
            m_cfg = ModelConfig.tiny_test(vocab_size=len(PhonemeVocab()))
            t_cfg = TrainConfig(batch_size=2, grad_accum_steps=1, max_steps=2, warmup_steps=1, log_every=1, save_every=2, num_workers=0, precision="fp32")
            run_dir = td_p / "run"
            train(man, run_dir, m_cfg, t_cfg, device_str="cpu")

            bank = {
                "v01_male": {"archetype": "narrator_deep_gravel", "embedding": emb_m.tolist()},
                "v02_fem": {"archetype": "female_contralto_smoky", "embedding": emb_f.tolist()},
            }
            eval_dir = td_p / "eval_wavs"
            m_eval = LiseorCFM(m_cfg).eval()
            try:
                v_out = finetune_vocos(
                    run_dir,
                    man,
                    run_dir / "vocos_ft.pt",
                    num_shards=4,
                    max_steps=2,
                    batch_size=2,
                    crop_frames=32,
                    gan_warmup_steps=1,
                    device_str="cpu",
                    nfe=2,
                )
                self.assertTrue(v_out.is_file())
                _ = load_finetuned_vocos(v_out, device="cpu")
                rep = run_verification_suite(m_eval, g2p_backend="rules", wav_out_dir=eval_dir, use_vocos=True, vocos_ckpt=v_out, speaker_bank=bank, nfe=2, solver="rk2")
            except ImportError:
                rep = run_verification_suite(m_eval, g2p_backend="rules", wav_out_dir=eval_dir, use_vocos=False, speaker_bank=bank, nfe=2, solver="rk2")
            self.assertTrue(rep.all_passed, msg=f"Multi-speaker E2E failed: {rep}")
            self.assertTrue((eval_dir / "07_female_voice_showcase.wav").is_file())

    def test_qa_gate_g0_codec_roundtrip_detects_smoothing_and_band_drift(self) -> None:
        from liseor_cfm.qa_gates import audit_codec_roundtrip

        sr = 24_000
        rng = np.random.default_rng(0)
        t = np.linspace(0, 2.0, 2 * sr, endpoint=False, dtype=np.float32)
        # Rich synthetic voice-like harmonic signal + natural studio breath floor across 95 Hz .. 9 kHz
        raw = (
            0.20 * np.sin(2 * np.pi * 95.0 * t)
            + 0.14 * np.sin(2 * np.pi * 285.0 * t)
            + 0.12 * np.sin(2 * np.pi * 1200.0 * t)
            + 0.08 * np.sin(2 * np.pi * 4500.0 * t)
            + 0.04 * np.sin(2 * np.pi * 9000.0 * t)
            + 0.006 * rng.standard_normal(len(t))
        ).astype(np.float32)

        # Near-transparent reconstruction must PASS G0
        clean_rec = (raw * 0.995 + 0.0005 * rng.standard_normal(len(raw))).astype(np.float32)
        rep_ok = audit_codec_roundtrip(raw, clean_rec, sr=sr)
        self.assertTrue(rep_ok.passed, msg=rep_ok.summary_text())
        self.assertLess(rep_ok.metrics["lsd_db"], 0.4)

        # Band-skewed & smoothed reconstruction (simulating metallic vocoder + HF loss) must FAIL G0
        bad_rec = (
            0.05 * np.sin(2 * np.pi * 95.0 * t)
            + 0.35 * np.sin(2 * np.pi * 1200.0 * t)
        ).astype(np.float32)
        rep_bad = audit_codec_roundtrip(raw, bad_rec, sr=sr)
        self.assertFalse(rep_bad.passed)
        self.assertTrue(any("Sub-band" in f or "Log-spectral" in f for f in rep_bad.failures))

    def test_qa_gate_g2_and_g3_block_broken_shards_and_ood_tags(self) -> None:
        from liseor_cfm.qa_gates import audit_dataset_contract, audit_train_inference_parity

        vocab = PhonemeVocab()
        ac = AudioConfig()
        comp = DagToScoreCompiler(vocab=vocab, g2p=FrenchG2P("rules"), audio_cfg=ac, emit_punct_tokens=True)
        cast = {"lead": CharacterProfile("lead", archetype="female_young_bright", base_pace_ratio=1.18, f0_rel_median_st=1.8)}
        ood_plan = comp.compile_nodes(
            [
                {"node_id": 1, "fr_text": "Reculez vite, c'est dangereux.", "segment_kind": "dialogue", "speaker_id": "lead", "directive": {"emotion": "fear"}},
            ],
            cast=cast,
            patches=[DirectorPatch(node_id=1, stage_cues="murmure")],
            window_id="ood_test",
        )

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # 1. Broken dataset mimicking every M3 bug: no <p:!>/<p:?>, dead idiolect, shout=100%, whisper/breathy/tremor=0%
            bad_dir = td_p / "bad"
            bad_dir.mkdir()
            bad_entries = []
            toks_bad = np.array([vocab.sil_id, 5, 6, 7, vocab.sym_to_id["<p:.>"], vocab.sym_to_id["<p:,>"]], dtype=np.int32)
            durs = np.array([10, 8, 8, 8, 1, 1], dtype=np.int32)
            T = int(durs.sum())
            for i in range(6):
                sp = bad_dir / f"b{i}.npz"
                np.savez_compressed(
                    sp,
                    mel=np.zeros((T, ac.n_mels), dtype=np.float16),
                    token_ids=toks_bad,
                    durations=durs,
                    prosody=np.zeros((len(toks_bad), 3), dtype=np.float16),
                    emotions=np.broadcast_to(np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float16), (len(toks_bad), 6)).copy(),
                    vocal_modes=np.broadcast_to(np.array([[0.2, 0.0, 0.8, 0.2, 0.0, 0.0]], dtype=np.float16), (len(toks_bad), 6)).copy(),
                    idiolect=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                    speaker_emb=np.zeros(192, dtype=np.float32),
                    archetype_id=np.int32(1),
                )
                bad_entries.append({"shard": f"b{i}.npz", "speaker_id": "v01"})
            bad_man = bad_dir / "train.jsonl"
            bad_man.write_text("\n".join(json.dumps(e) for e in bad_entries) + "\n", encoding="utf-8")

            g2_bad = audit_dataset_contract(bad_man)
            self.assertFalse(g2_bad.passed)
            joined = "\n".join(g2_bad.failures)
            self.assertIn("LOW_TOKEN_COVERAGE", joined)
            self.assertIn("<p:!>", joined)
            self.assertIn("<p:?>", joined)
            self.assertIn("<breath>", joined)
            self.assertIn("FLAT_TARGET", joined)
            self.assertIn("DEAD_CHANNEL: idiolect.pace", joined)
            self.assertIn("CALIBRATION_OVERFLOW: vocal_mode.shout", joined)
            self.assertIn("DEAD_AXIS: vocal_mode.whisper", joined)
            self.assertIn("DEAD_AXIS: vocal_mode.breathy", joined)

            g3_bad = audit_train_inference_parity(g2_bad, [ood_plan])
            self.assertFalse(g3_bad.passed)
            g3_txt = "\n".join(g3_bad.failures)
            self.assertIn("OOD_DEAD_IDIOLECT", g3_txt)
            self.assertIn("OOD_VOCAL_MODE", g3_txt)

            # 2. Healthy dataset satisfying EVERY G2 + G3 contract must PASS both gates!
            good_dir = td_p / "good"
            good_dir.mkdir()
            # Token 8 = "a" (voiced vowel), 9 = "ɑ", 10 = "e", 11 = "ɛ"
            toks_good = np.array(
                [
                    vocab.sil_id,
                    vocab.breath_id,
                    vocab.sym_to_id["a"],
                    vocab.sym_to_id["e"],
                    vocab.sym_to_id["<p:,>"],
                    vocab.sym_to_id["i"],
                    vocab.sym_to_id["<p:!>"],
                    vocab.sym_to_id["o"],
                    vocab.sym_to_id["<p:?>"],
                    vocab.sym_to_id["<p:.>"],
                ],
                dtype=np.int32,
            )
            durs_g = np.array([10, 12, 8, 8, 1, 8, 1, 8, 1, 1], dtype=np.int32)
            Tg = int(durs_g.sum())
            good_entries = []
            rng = np.random.default_rng(11)
            emb_a = rng.standard_normal(192).astype(np.float32); emb_a /= np.linalg.norm(emb_a)
            emb_b = rng.standard_normal(192).astype(np.float32); emb_b /= np.linalg.norm(emb_b)
            emo_bank = [
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.1, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                [0.2, 0.0, 0.0, 0.8, 0.0, 0.0, 0.0],
                [0.1, 0.0, 0.0, 0.0, 0.9, 0.0, 0.0],
                [0.2, 0.0, 0.0, 0.0, 0.0, 0.8, 0.0],
                [0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.9],
            ]
            mode_bank = [
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.1, 0.9, 0.0, 0.0, 0.0, 0.7],
                [0.1, 0.0, 0.85, 0.4, 0.0, 0.0],
                [0.2, 0.0, 0.0, 0.8, 0.0, 0.0],
                [0.2, 0.0, 0.0, 0.0, 0.8, 0.0],
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ]
            for i in range(14):
                sp = good_dir / f"g{i}.npz"
                idio_v = np.array([0.85 + 0.03 * i, -1.5 + 0.25 * i, -0.1 + 0.03 * i, -0.5 + 0.1 * i], dtype=np.float32)
                e_v = np.array(emo_bank[i % len(emo_bank)], dtype=np.float16)
                m_v = np.array(mode_bank[i % len(mode_bank)], dtype=np.float16)
                pros_g = np.zeros((len(toks_good), 3), dtype=np.float16)
                # Realistic non-zero voiced F0 on vowels (indices 2, 3, 5, 7) and strict 0 on <sil>/<breath>/<p:*>
                for vi in (2, 3, 5, 7):
                    pros_g[vi, 0] = np.float16(-0.4 + 0.08 * i + 0.05 * vi)
                np.savez_compressed(
                    sp,
                    mel=rng.standard_normal((Tg, ac.n_mels)).astype(np.float16),
                    token_ids=toks_good,
                    durations=durs_g,
                    prosody=pros_g,
                    emotions=np.broadcast_to(e_v[None, :], (len(toks_good), len(EMOTION_AXES))).copy(),
                    vocal_modes=np.broadcast_to(m_v[None, :], (len(toks_good), 6)).copy(),
                    idiolect=idio_v,
                    speaker_emb=emb_a if i % 2 == 0 else emb_b,
                    archetype_id=np.int32(1 if i % 2 == 0 else 8),
                )
                good_entries.append({"shard": f"g{i}.npz", "speaker_id": "v01" if i % 2 == 0 else "v02"})
            good_man = good_dir / "train.jsonl"
            good_man.write_text("\n".join(json.dumps(e) for e in good_entries) + "\n", encoding="utf-8")

            g2_good = audit_dataset_contract(good_man, val_manifest=good_man, require_multi_speaker_separation=True)
            self.assertTrue(g2_good.passed, msg=g2_good.summary_text())
            g3_good = audit_train_inference_parity(g2_good, [ood_plan])
            self.assertTrue(g3_good.passed, msg=g3_good.summary_text())

    def test_qa_gate_g4_conditioning_gradients_and_f0_sensitivity(self) -> None:
        from liseor_cfm.qa_gates import audit_conditioning_gradients_and_sensitivity

        m_cfg = ModelConfig.tiny_test(vocab_size=len(PhonemeVocab()))
        m = LiseorCFM(m_cfg)
        rep = audit_conditioning_gradients_and_sensitivity(m, device="cpu", nfe=4)
        self.assertTrue(rep.passed, msg=rep.summary_text())
        for k, v in rep.metrics["grad_norms"].items():
            self.assertGreater(v, 0.0, msg=f"Zero gradient on {k}")

    def test_regression_french_spaced_exclamation_and_question_punct(self) -> None:
        """M3 bug #1 fixed: French spaced `! ? ; :` + NBSP/NNBSP emit `<p:!>`, `<p:?>`, and pauses."""
        g2p = FrenchG2P("rules")
        comp = DagToScoreCompiler(vocab=PhonemeVocab(), g2p=g2p, audio_cfg=AudioConfig.audiovae_48k(), emit_punct_tokens=True)
        plan = comp.compile_nodes(
            [
                {
                    "node_id": 1,
                    "fr_text": "Ouvrez cette porte tout de suite ! Vous entendez\u202f? Ils arrivent !",
                    "segment_kind": "dialogue",
                    "speaker_id": "narrator",
                    "directive": {"emotion": "anger"},
                }
            ],
            window_id="fr_spaced_punct",
        )
        syms = [st.symbol for st in plan.steps]
        self.assertIn("<p:!>", syms, msg=f"Missing <p:!> in {syms}")
        self.assertIn("<p:?>", syms, msg=f"Missing <p:?> in {syms}")
        # In AudioVAE v2, `<p:*>` occupies 0 ms!
        for st in plan.steps:
            if st.symbol in ("<p:!>", "<p:?>"):
                self.assertEqual(st.duration_override_frames, 0)
        internal_sils = [st for st in plan.steps[1:-1] if st.symbol == "<sil>"]
        self.assertGreaterEqual(len(internal_sils), 2, msg=f"Missing inter-sentence <sil> in {syms}")

    def test_regression_french_aspirated_h_hiatus_after_clitic(self) -> None:
        """M3 bug #2 fixed: `se hisser` inserts brief 25 ms hiatus before aspirated h."""
        comp = DagToScoreCompiler(vocab=PhonemeVocab(), g2p=FrenchG2P("rules"), audio_cfg=AudioConfig.audiovae_48k(), emit_punct_tokens=True)
        plan = comp.compile_nodes(
            [
                {
                    "node_id": 1,
                    "fr_text": "Il essaya de se hisser jusqu'au bord.",
                    "segment_kind": "narration",
                    "speaker_id": "narrator",
                }
            ],
            window_id="aspirated_h_hiatus",
        )
        syms = [st.symbol for st in plan.steps]
        hiatus_ok = any(
            syms[i : i + 5] == ["s", "ə", "<sil>", "i", "s"]
            for i in range(len(syms) - 4)
        )
        self.assertTrue(hiatus_ok, msg=f"No aspirated-h hiatus between 'se' and 'hisser' in {syms}")

    def test_v2_audiovae_100hz_fold_bresenham_inpainting_resume_and_g4(self) -> None:
        from liseor_cfm.dataset import compute_and_save_latent_stats
        from liseor_cfm.model import bresenham_round_durations
        from liseor_cfm.qa_gates import audit_conditioning_gradients_and_sensitivity

        vocab = PhonemeVocab()
        # 1. Verify full 110M preset parameter count + zero-loss prior
        full_v2 = ModelConfig.audiovae_v2(vocab_size=len(vocab))
        n_full = LiseorCFM(full_v2).parameter_count()
        self.assertGreater(n_full, 100_000_000)
        self.assertLess(n_full, 165_000_000)

        # 2. Verify cumulative Bresenham rounding has zero cumulative drift & preserves 0ms overrides
        pred_f = torch.tensor([[5.4, 5.4, 5.4, 0.0, 5.4, 5.4]], dtype=torch.float32)
        ovr = torch.tensor([[-1, -1, -1, 0, -1, -1]], dtype=torch.long)
        rd = bresenham_round_durations(pred_f, dur_overrides=ovr)
        self.assertEqual(int(rd[0, 3].item()), 0)
        self.assertEqual(int(rd[0].sum().item()), 27)  # 5 * 5.4 = 27.0 exact!

        # 3. Verify V2 tiny model G4 gradients + ALL Track B inference sensitivities + 5-check verify_suite
        tiny_v2 = ModelConfig.tiny_audiovae_test(vocab_size=len(vocab))
        m_v2 = LiseorCFM(tiny_v2)
        # H-3: pace must NOT be fed into DirectionBus idiolect_proj (in_features == 3)
        self.assertEqual(m_v2.direction_bus.idiolect_proj[0].in_features, 3)

        g4 = audit_conditioning_gradients_and_sensitivity(m_v2, device="cpu", nfe=4)
        self.assertTrue(g4.passed, msg=g4.summary_text())
        for ch in ("speaker_emb", "idiolect_f0_rel", "emotion_warm", "vocal_mode_whisper", "segment_kind_dialogue", "f0_override", "energy_override"):
            self.assertGreater(g4.metrics["sensitivity_l1_deltas"][ch], 1e-5, msg=f"Channel {ch} inactive")

        rep = run_verification_suite(m_v2, g2p_backend="rules", nfe=4)
        self.assertTrue(rep.all_passed, msg=f"V2 AudioVAE verify_suite failed: {rep}")

        # 4. Build AudioVAE v2 shards (100 Hz 4x fold, 0ms <p:!>) -> compute latent_stats -> train -> resume
        ac = AudioConfig.audiovae_48k()
        rng = np.random.default_rng(99)
        t16 = np.linspace(0, 1.2, 19_200, endpoint=False, dtype=np.float32)
        wav16 = (0.18 * np.sin(2.0 * np.pi * 120.0 * t16)).astype(np.float32)
        aligned = [
            {"symbol": "v", "start_s": 0.08, "end_s": 0.25},
            {"symbol": "a", "start_s": 0.25, "end_s": 0.55},
            {"symbol": "s", "start_s": 0.55, "end_s": 0.72},
            {"symbol": "t", "start_s": 0.72, "end_s": 0.90},
            {"symbol": "<p:!>", "start_s": 0.90, "end_s": 0.90},
            {"symbol": "<sil>", "start_s": 0.92, "end_s": 1.15},
        ]
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            entries = []
            for i in range(4):
                z_fake = (rng.standard_normal((30, 64)) * 1.4 + 0.2).astype(np.float32)
                emb = rng.standard_normal(192).astype(np.float32); emb /= np.linalg.norm(emb)
                meta = build_shard_from_alignment(
                    f"vae_{i}",
                    aligned,
                    td_p / f"vae_{i}.npz",
                    speaker_id=f"spk_{i % 2}",
                    archetype_id=1,
                    segment_kind_id=1,
                    lang_id=0,
                    speaker_emb=emb,
                    latent_array=z_fake,
                    audio_cfg=ac,
                    wav_array=wav16,
                    wav_sr=16_000,
                )
                with np.load(td_p / f"vae_{i}.npz") as z:
                    self.assertEqual(z["mel"].shape, (30, 64))
                    self.assertEqual(int(z["durations"].sum()), 120)  # 30 * 4 exact!
                    p_idx = [k for k, ti in enumerate(z["token_ids"]) if vocab.id_to_sym[int(ti)] == "<p:!>"]
                    self.assertTrue(p_idx and int(z["durations"][p_idx[0]]) == 0)
                entries.append(meta)

            man = td_p / "train.jsonl"
            man.write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8")
            stats = compute_and_save_latent_stats(man, td_p / "latent_stats.json")
            self.assertEqual(stats["latent_dim"], 64)
            self.assertEqual(stats["num_frames"], 120)

            run_dir = td_p / "run_v2"
            t_cfg = TrainConfig(batch_size=2, grad_accum_steps=1, max_steps=2, warmup_steps=1, log_every=1, val_every=2, save_every=2, num_workers=0, precision="fp32")
            ckpt1 = train(man, run_dir, tiny_v2, t_cfg, val_manifest=man, device_str="cpu")
            self.assertTrue(ckpt1.is_file())
            self.assertTrue((run_dir / "ckpt_best.pt").is_file())

            # H-7: resuming with mismatched target_type (`mel_24k` vs `audiovae_48k`) MUST raise ValueError!
            with self.assertRaises(ValueError):
                train(man, run_dir, ModelConfig.tiny_test(vocab_size=len(vocab)), t_cfg, resume_from=ckpt1, device_str="cpu")

            # Clean resume to step 4 must succeed and preserve latent_stats in model_config.json!
            t_cfg2 = TrainConfig(batch_size=2, grad_accum_steps=1, max_steps=4, warmup_steps=1, log_every=2, val_every=2, save_every=4, num_workers=0, precision="fp32")
            ckpt2 = train(man, run_dir, tiny_v2, t_cfg2, val_manifest=man, resume_from=ckpt1, device_str="cpu")
            loaded_cfg = ModelConfig.load_json(run_dir / "model_config.json")
            self.assertTrue(loaded_cfg.audio.is_audiovae)
            self.assertIsNotNone(loaded_cfg.audio.latent_mean)
            self.assertEqual(int(torch.load(ckpt2, map_location="cpu", weights_only=False)["step"]), 4)

    def test_v2_g2p_oe_numbers_liaisons_breath_glokta_and_debug_summary(self) -> None:
        from liseor_cfm.phonemes import verbalize_french_numbers

        # M-2: French number verbalization
        self.assertEqual(verbalize_french_numbers("Il a 42 ans."), "Il a quarante-deux ans.")
        self.assertIn("mille neuf cent quatre-vingt-quatre", verbalize_french_numbers("En 1984"))

        # M-2: Liaison rules (`six amis` -> /z/, `et` / `onze` / `oui` block liaison!)
        g2p = FrenchG2P("auto")
        w_six = g2p.phonemize_words("six amis")
        self.assertEqual(w_six[0].phonemes[-1], "z", msg=f"Expected /z/ liaison on 'six amis', got {w_six[0].phonemes}")
        w_et = g2p.phonemize_words("les et autres")
        self.assertNotEqual(w_et[0].phonemes[-1], "z", msg="'les et' must NOT liaise onto 'et'")
        w_onze = g2p.phonemize_words("les onze")
        self.assertNotEqual(w_onze[0].phonemes[-1], "z", msg="'les onze' must NOT liaise onto 'onze'")

        # C-3: UTF-8 stdin espeak-ng handles `œ` cleanly (`cœur`, `œil`, `sœur`)
        if g2p.backend == "espeak":
            for word in ("cœur", "œil", "sœur"):
                wp = g2p.phonemize_words(word)[0]
                self.assertIn("œ", wp.phonemes, msg=f"espeak-ng corrupted 'œ' in {word}: {wp.phonemes}")

        # H-1: breath_before_ms works even when pause_before_ms == 0, AND M-3 Glokta resets all 4 idiolect dims!
        comp = DagToScoreCompiler(vocab=PhonemeVocab(), g2p=FrenchG2P("rules"), audio_cfg=AudioConfig.audiovae_48k())
        cast = {
            "narrator": CharacterProfile("narrator", archetype="narrator_neutral"),
            "vet": CharacterProfile("vet", archetype="male_veteran_gravel", base_pace_ratio=0.82, f0_rel_median_st=-3.0, vowel_stretch_bias=0.5, rms_dyn_norm=0.7, physical_gravel=0.8),
        }
        plan = comp.compile_nodes(
            [
                {"node_id": 1, "fr_text": "Halte...", "segment_kind": "dialogue", "speaker_id": "vet", "directive": {"emotion": "anger"}},
                {"node_id": 2, "fr_text": "Je vais tenir.", "segment_kind": "internal_monologue", "speaker_id": "vet", "directive": {"emotion": "tense"}},
            ],
            cast=cast,
            patches=[DirectorPatch(node_id=2, breath_before_ms=170)],
            window_id="test_h1_m3",
        )
        self.assertTrue(any(st.symbol == "<breath>" for st in plan.steps), "H-1: breath_before_ms dropped when pause_before=0!")
        mono_steps = [st for st in plan.steps if st.segment_kind_id == 3 and not st.symbol.startswith("<")]
        self.assertTrue(mono_steps)
        np.testing.assert_allclose(mono_steps[0].idiolect, [1.0, 0.0, 0.0, 0.0], atol=1e-4)

        # Verify to_debug_summary() emits exact Track A + Track B trace for the UI!
        dbg = plan.to_debug_summary()
        self.assertEqual(dbg["window_id"], "test_h1_m3")
        self.assertGreaterEqual(len(dbg["blocks"]), 2)
        self.assertIn("track_a", dbg["blocks"][0])

    def test_v2_ears_labels_ui_builder_and_runpod_t4_t5_safety(self) -> None:
        import datetime as dt
        from liseor_cfm.build_listening_page import build_listening_page
        from liseor_cfm.ears_ingest import ears_clip_ground_truth_labels
        from liseor_cfm.runpod_orchestrate import build_safe_ckpt_prune_cmd, compute_stop_at_rfc3339
        from liseor_cfm.wer_judge import evaluate_wavs_wer

        # 1. EARS ground-truth label mapping
        neutral_ac = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        e_wh, m_wh = ears_clip_ground_truth_labels("sentences_01_whisper", neutral_ac)
        self.assertGreater(m_wh[_MODE_IDX["whisper"]], 0.85)
        e_warm, _ = ears_clip_ground_truth_labels("emo_adoration_sentences", neutral_ac)
        self.assertGreater(e_warm[_EMO_IDX["warm"]], 0.80)
        e_pain, m_pain = ears_clip_ground_truth_labels("emo_pain_sentences", neutral_ac)
        self.assertGreater(m_pain[_MODE_IDX["tremor"]], 0.50)

        # 2. T-4: RunPod orchestrator safety helpers
        now = dt.datetime(2026, 12, 28, 12, 0, 0, tzinfo=dt.timezone.utc)
        stop_at = compute_stop_at_rfc3339(eff_budget_usd=4.0, max_hourly_usd=2.0, now_utc=now)
        self.assertEqual(stop_at, "2026-12-28T14:00:00Z")
        prune_cmd = build_safe_ckpt_prune_cmd("/workspace/run_out")
        self.assertIn("ckpt_best.pt", prune_cmd)
        self.assertIn("ckpt_final.pt", prune_cmd)

        # 3. T-5: evaluate_wavs_wer MUST FAIL HARD when primary WAVs are missing!
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            dummy_whisper = object()
            wrep = evaluate_wavs_wer(td_p, loaded_model=dummy_whisper)
            self.assertFalse(wrep["wer_pass"])
            self.assertEqual(len(wrep["missing_primary"]), 4)
            self.assertEqual(wrep["primary_wer_pct"], 100.0)

            # 4. build_listening_page wipes stale WAVs and renders exact compiled_prompts trace
            run_d = td_p / "run"
            (run_d / "eval_wavs").mkdir(parents=True)
            sf.write(run_d / "eval_wavs" / "01_clock_600ms.wav", np.zeros(4800, dtype=np.float32), 48_000)
            (run_d / "eval_wavs" / "compiled_prompts.json").write_text(
                json.dumps({
                    "01_clock_600ms.wav": {
                        "file": "01_clock_600ms.wav",
                        "title": "01 — Horloge",
                        "source_text": "La pluie tomba.",
                        "target_type": "audiovae_48k",
                        "sample_rate": 48000,
                        "duration_s": 0.1,
                        "inference": {"solver": "rk2", "nfe": 24, "cfg_scale": 2.0, "temperature": 1.0, "seed": 7},
                        "compiled_prompt": {
                            "window_id": "test_clock",
                            "total_tokens": 3,
                            "subframe_ms": 10.0,
                            "blocks": [{"speaker_id": "narrator", "archetype": "narrator_deep_gravel", "segment_kind": "narration", "lang": "fr", "num_tokens": 3, "idiolect": {"pace": 1.0}, "emotions": {"neutral": 1.0}, "vocal_modes": {"normal": 1.0}, "track_a": "<sil>[600ms]"}],
                        },
                    }
                }),
                encoding="utf-8",
            )
            web_r = td_p / "web"
            wav_store = web_r / "latest_wavs"
            wav_store.mkdir(parents=True)
            (wav_store / "stale_old_run.wav").write_bytes(b"OLD")
            idx_html = build_listening_page(run_d, web_root=web_r, wavs_store_dir=wav_store)
            self.assertFalse((wav_store / "stale_old_run.wav").exists(), "Stale WAV must be wiped!")
            self.assertTrue((wav_store / "01_clock_600ms.wav").is_file())
            txt_html = idx_html.read_text(encoding="utf-8")
            self.assertIn("&lt;sil&gt;[600ms]", txt_html)
            self.assertIn("narrator_deep_gravel", txt_html)

        # 5. Residual dropout keeps 100% state_dict parity + French "Chut" pronunciation fix
        from dataclasses import replace as _dc_replace

        m0 = LiseorCFM(ModelConfig.tiny_audiovae_test(vocab_size=len(PhonemeVocab())))
        m1 = LiseorCFM(_dc_replace(ModelConfig.tiny_audiovae_test(vocab_size=len(PhonemeVocab())), dropout=0.15))
        m1.load_state_dict(m0.state_dict(), strict=True)
        g2p_fr = FrenchG2P("auto", language="fr")
        chut_wp = g2p_fr.phonemize_words("Chut, ne bouge pas.")
        self.assertEqual(chut_wp[0].phonemes, ("ʃ", "y", "t"))

        # 6. Post-ear-audit fixes: training-exact `mon ami` liaison (`m ɔ̃ n`), nasal hiatus `quelqu'un | écoute`,
        #    physiological vocal-mode balance (shout + tremor caps), snappy shouted comma, and 240 ms AudioVAE tail.
        mon_ami = g2p_fr.phonemize_words("mon ami")
        self.assertEqual(mon_ami[0].phonemes, ("m", "ɔ̃", "n"))
        comp_v2 = DagToScoreCompiler(g2p=g2p_fr, audio_cfg=AudioConfig.audiovae_48k(), emit_punct_tokens=True)
        cast_v2 = {
            "narrator": CharacterProfile("narrator", archetype="narrator_deep_gravel"),
            "captain": CharacterProfile("captain", archetype="male_giant_booming", physical_gravel=0.65),
        }
        plan_stack = comp_v2.compile_nodes(
            [{"node_id": 1, "fr_text": "Ne bouge pas, recrue !", "segment_kind": "dialogue", "speaker_id": "captain", "directive": {"emotion": "fear"}}],
            cast=cast_v2,
            patches=[DirectorPatch(node_id=1, stage_cues="cri de peur, voix chevrotante et haletante")],
        )
        speech_st = [s for s in plan_stack.steps if not s.symbol.startswith("<")][0]
        self.assertLessEqual(float(speech_st.vocal_mode[_MODE_IDX["shout"]]), 0.83)
        self.assertLessEqual(float(speech_st.vocal_mode[_MODE_IDX["breathy"]]), 0.26)
        self.assertEqual(plan_stack.steps[-1].symbol, "<sil>")
        self.assertEqual(plan_stack.steps[-1].duration_override_frames, 24)  # 240 ms AudioVAE tail
        # Snappy comma pause (~65 ms -> 6 or 7 subframes) inside shouted order
        comma_idx = [i for i, s in enumerate(plan_stack.steps) if s.symbol == "<p:,>"][0]
        self.assertLessEqual(plan_stack.steps[comma_idx + 1].duration_override_frames or 99, 8)
        # Nasal hiatus between `quelqu'un` and `écoute`
        plan_hiat = comp_v2.compile_nodes(
            [{"node_id": 2, "fr_text": "quelqu'un écoute", "segment_kind": "dialogue", "speaker_id": "narrator"}],
            cast=cast_v2,
        )
        inner_sils = [s for s in plan_hiat.steps[1:-1] if s.symbol == "<sil>"]
        self.assertTrue(inner_sils and inner_sils[0].duration_override_frames in (3, 4))

        # 7. Generic ChapterDag bridge: mono/multi CastBible mapping, anti-orphan chunking,
        #    incise shout cap + turn pauses, and AudioVAE latent denormalization guard (0% copyright)
        from liseor_cfm.liseor_dag_bridge import (
            build_cast_and_embeddings,
            chunk_dag_nodes_into_windows,
            synthesize_dag_scene_zero_stitch,
        )

        fake_bank = {
            "v01_male_deep": {"lang": "fr", "archetype": "narrator_deep_gravel", "embedding": [1.0] + [0.0] * 191},
            "v02_female_warm": {"lang": "fr", "archetype": "female_contralto_smoky", "embedding": [0.0, 1.0] + [0.0] * 190},
            "ears_p001": {"lang": "en", "archetype": "male_young_tense", "embedding": [0.0, 0.0, 1.0] + [0.0] * 189},
        }
        fake_cb = {"characters": [{"character_id": "heroine", "anatomy": {"gender": "female", "physical_speech_traits": []}}]}
        fake_ov = {
            "heroine": {"gender": "female", "voice_key": "v02_female_warm", "archetype": "female_contralto_smoky", "physical_gravel": 0.65},
            "stranger": {"gender": "female", "voice_key": "v02_female_warm", "archetype": "female_contralto_smoky", "physical_gravel": 0.70},
        }
        cast_multi, _, vmap_multi = build_cast_and_embeddings(fake_cb, fake_bank, mode="multi", role_overrides=fake_ov)
        cast_mono, _, vmap_mono = build_cast_and_embeddings(fake_cb, fake_bank, mode="mono", role_overrides=fake_ov)
        self.assertEqual(vmap_multi["heroine"], "v02_female_warm")
        self.assertEqual(cast_multi["heroine"].archetype, "female_contralto_smoky")
        self.assertEqual(vmap_mono["heroine"], "v01_male_deep")
        # Mono narrator mode MUST lock archetype_id to narrator (never switch vocal anatomy/gender!)
        self.assertEqual(cast_mono["heroine"].archetype, cast_mono["narrator"].archetype)
        self.assertEqual(cast_mono["stranger"].archetype, cast_mono["narrator"].archetype)
        self.assertLessEqual(cast_mono["heroine"].physical_gravel, 0.40)
        self.assertNotIn("ears_p001", vmap_multi.values())

        # Anti-orphan chunking: short 1-word opening turn stays with same-speaker continuation
        orphan_chunks = chunk_dag_nodes_into_windows(
            [
                {"node_id": 1, "speaker_id": "a", "fr_text": " ".join(["mot"] * 38)},
                {"node_id": 2, "speaker_id": "b", "fr_text": "Amis ?"},
                {"node_id": 3, "speaker_id": "b", "fr_text": " ".join(["mot"] * 20)},
            ],
            max_words_per_window=44,
        )
        self.assertEqual(len(orphan_chunks), 2)
        self.assertEqual([n["node_id"] for n in orphan_chunks[0]], [1])
        self.assertEqual([n["node_id"] for n in orphan_chunks[1]], [2, 3])

        # Attribution shout cap + pause floors (dialogue !/? -> attribution >= 230 ms; speaker change >= 360 ms)
        plan_turns = comp_v2.compile_nodes(
            [
                {"node_id": 1, "fr_text": "Nous sommes ici.", "segment_kind": "dialogue", "speaker_id": "captain", "pause_after_ms": 120},
                {"node_id": 2, "fr_text": "Vraiment ?", "segment_kind": "dialogue", "speaker_id": "narrator", "pause_after_ms": 90},
                {"node_id": 3, "fr_text": "aboya le garde.", "segment_kind": "attribution", "speaker_id": "narrator", "speech_verb": "aboya"},
            ],
            cast=cast_v2,
        )
        attr_steps = [s for s in plan_turns.steps if s.segment_kind_id == 2 and not s.symbol.startswith("<")]
        self.assertTrue(attr_steps)
        self.assertLessEqual(float(attr_steps[0].vocal_mode[_MODE_IDX["shout"]]), 0.21)
        sils_durs = [s.duration_override_frames for s in plan_turns.steps[1:-1] if s.symbol == "<sil>"]
        self.assertIn(36, sils_durs, msg=f"Expected 360ms speaker-change pause in {sils_durs}")
        self.assertIn(23, sils_durs, msg=f"Expected 230ms dialogue-to-attribution pause in {sils_durs}")

        # Latent denormalization regression guard: bridge MUST apply latent_std + latent_mean before AudioVAE!
        base_den_cfg = ModelConfig.tiny_audiovae_test(vocab_size=len(PhonemeVocab()))
        denorm_cfg = _dc_replace(
            base_den_cfg,
            audio=_dc_replace(base_den_cfg.audio, latent_mean=tuple([5.0] * 64), latent_std=tuple([2.0] * 64)),
        )
        denorm_model = LiseorCFM(denorm_cfg).eval()
        captured_z: List[np.ndarray] = []

        class _CaptureVAE:
            sample_rate_out = 48_000
            def streaming_decode_48k(self, z, chunk_frames: int = 25):
                captured_z.append(np.asarray(z, dtype=np.float32))
                return np.zeros(max(1, len(z)) * 1920, dtype=np.float32)
            def decode_48k(self, z):
                return self.streaming_decode_48k(z)

        emb_den = {"narrator": np.ones(192, dtype=np.float32) / np.sqrt(192.0)}
        synthesize_dag_scene_zero_stitch(
            denorm_model,
            _CaptureVAE(),  # type: ignore[arg-type]
            [{"node_id": 1, "fr_text": "Bonjour.", "segment_kind": "narration", "speaker_id": "narrator"}],
            cast={"narrator": CharacterProfile("narrator", archetype="narrator_deep_gravel")},
            emb_bank=emb_den,
            g2p=FrenchG2P("rules"),
            nfe=2,
            f0_guard=False,
        )
        self.assertTrue(captured_z)
        # If denormalization (z * 2.0 + 5.0) ran, mean must be near ~5.0 (NOT ~0.0!)
        self.assertGreater(float(captured_z[-1].mean()), 2.0, msg="Bridge skipped AudioVAE latent denormalization!")

        # APG + CFG-Zero* + unconditional prefix purification + base_pace_for_dur smoke test
        captured_z.clear()
        _, _, traces_apg = synthesize_dag_scene_zero_stitch(
            denorm_model,
            _CaptureVAE(),  # type: ignore[arg-type]
            [
                {"node_id": 1, "fr_text": "Premier bloc de test.", "segment_kind": "narration", "speaker_id": "narrator"},
                {"node_id": 2, "fr_text": "Deuxième bloc enchaîné.", "segment_kind": "narration", "speaker_id": "narrator"},
            ],
            cast={"narrator": CharacterProfile("narrator", archetype="narrator_deep_gravel", base_pace_ratio=0.74)},
            emb_bank=emb_den,
            g2p=FrenchG2P("rules"),
            nfe=4,
            cfg_scale=2.2,
            max_words_per_window=4,
            f0_guard=False,
            guidance_mode="apg_zero",
            apg_eta=0.0,
            apg_norm_threshold=2.5,
            purify_uncond_prefix=True,
            base_pace_for_dur=0.74,
            vocal_mode_caps={"gravel": 0.30, "shout": 0.15},
        )
        self.assertEqual(len(traces_apg), 2)
        self.assertTrue(captured_z and np.isfinite(captured_z[-1]).all())
        self.assertTrue(all(b.get("text") for tr in traces_apg for b in tr["blocks"]))


if __name__ == "__main__":
    unittest.main()
