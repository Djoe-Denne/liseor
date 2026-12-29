"""CPU-only unit & HTTP integration tests for Jalon 2 (EN->FR ML translator + confidence)
and Jalon 3 (Interactive Local Studio UI with live per-block render & chapter export).

100% synthetic copyright-free French/English prose. Zero GPU usage (`CUDA_VISIBLE_DEVICES=""`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

import numpy as np
import soundfile as sf

from liseor_cfm.config import AudioConfig, ModelConfig, TrainConfig
from liseor_cfm.dag_compiler import CharacterProfile, DagToScoreCompiler
from liseor_cfm.phonemes import FrenchG2P, PhonemeVocab
from liseor_cfm.prosody_translator import (
    ENToFRProsodyTranslator,
    ProsodyNodeInput,
    TARGET_NAMES,
)
from liseor_cfm.studio_server import (
    MockStudioBackend,
    build_studio_project_from_nodes,
    compile_studio_block_to_plan,
    create_studio_server,
)


def _make_synthetic_bilingual_dataset(n: int, seed: int = 123):
    rng = np.random.default_rng(seed)
    nodes = []
    targets = {k: [] for k in TARGET_NAMES}
    sample_fr = [
        ("narration", "La pluie glacée fouettait les pavés de la cour.", "Cold rain lashed the flagstones of the yard."),
        ("dialogue", "Reculez vite devant la brèche !", "Fall back quickly from the breach!"),
        ("dialogue", "Chut, murmura-t-il, quelqu'un écoute derrière le mur.", "Hush, he whispered, someone is listening behind the wall."),
        ("internal_monologue", "Cette porte ne tiendra jamais jusqu'à l'aube.", "This gate will never hold until dawn."),
        ("dialogue", "Non.", "No."),
    ]
    for i in range(n):
        kind, fr_t, en_t = sample_fr[i % len(sample_fr)]
        en_rms = float(rng.normal(0.0, 1.0))
        en_f0 = float(rng.normal(0.0, 0.9))
        en_rate = float(rng.normal(0.0, 0.8))
        en_a = float(np.clip(0.6 * en_rms + rng.normal(0.0, 0.5), -2.5, 2.5))
        en_d = float(rng.normal(0.0, 0.8))
        en_v = float(rng.normal(0.0, 0.8))
        en_pause = float(np.clip(260.0 + 180.0 * rng.exponential(1.0), 80.0, 1200.0))
        # High-noise outlier on short ambiguous turns to test uncertainty calibration
        noise_scale = 0.75 if kind == "dialogue" and len(fr_t.split()) <= 2 else 0.22
        nd = ProsodyNodeInput(
            node_id=i,
            fr_text=fr_t,
            segment_kind=kind,
            speaker_id="narrator" if kind != "dialogue" else "scout",
            has_en_audio=True,
            en_text=en_t,
            en_z_rms=en_rms,
            en_z_f0=en_f0,
            en_z_rate=en_rate,
            en_pause_after_ms=en_pause,
            en_z_a=en_a,
            en_z_d=en_d,
            en_z_v=en_v,
            en_match_ratio=0.70 if (i % 11 == 0) else 0.98,
        )
        nodes.append(nd)
        targets["fr_z_rms"].append(0.65 * en_rms + (0.45 if "!" in fr_t else 0.0) + float(rng.normal(0, noise_scale)))
        targets["fr_z_f0"].append(0.55 * en_f0 + float(rng.normal(0, noise_scale)))
        targets["fr_z_rate"].append(0.60 * en_rate + float(rng.normal(0, noise_scale)))
        targets["fr_log_pause_after_ms"].append(math.log1p(max(60.0, 0.75 * en_pause + 80.0 + float(rng.normal(0, 45.0)))))
        targets["fr_z_a"].append(0.60 * en_a + (0.40 if "!" in fr_t else 0.0) + float(rng.normal(0, noise_scale)))
        targets["fr_z_d"].append(0.50 * en_d + float(rng.normal(0, noise_scale)))
        targets["fr_z_v"].append(0.50 * en_v + float(rng.normal(0, noise_scale)))

    y = {k: np.asarray(v, dtype=np.float32) for k, v in targets.items()}
    return nodes, y


class TestProsodyTranslatorAndStudioCPU(unittest.TestCase):
    def test_en_to_fr_translator_bilingual_vs_fr_only_glokta_and_roundtrip(self) -> None:
        tr_nodes, tr_y = _make_synthetic_bilingual_dataset(220, seed=10)
        va_nodes, _ = _make_synthetic_bilingual_dataset(50, seed=20)
        te_nodes, te_y = _make_synthetic_bilingual_dataset(80, seed=30)

        model = ENToFRProsodyTranslator(narrator_name="synthetic_narrator", seed=42)
        model.fit(tr_nodes, tr_y, val_nodes=va_nodes)
        rep = model.evaluate(te_nodes, te_y)

        # Bilingual EN->FR must beat FR-only on acoustic intensity & pause prediction
        self.assertLess(
            rep["per_target"]["fr_z_rms"]["bilingual_en_fr"]["mae"],
            rep["per_target"]["fr_z_rms"]["fr_only"]["mae"],
        )
        self.assertGreater(
            rep["per_target"]["fr_z_rms"]["bilingual_en_fr"]["r"],
            rep["per_target"]["fr_z_rms"]["fr_only"]["r"],
        )

        # Glokta Rule: internal_monologue must NEVER emit shout, gravel, or pitch shift
        mono_node = ProsodyNodeInput(
            node_id=999,
            fr_text="Il hurla intérieurement dans le silence !",
            segment_kind="internal_monologue",
            has_en_audio=True,
            en_z_rms=2.4,
            en_z_a=2.3,
            en_z_d=1.8,
            en_z_f0=2.0,
        )
        pred_mono = model.predict_sequence([mono_node])[0]
        self.assertNotIn(pred_mono.vocal_mode, ("shout", "gravel"))
        self.assertEqual(pred_mono.f0_shift_st, 0.0)
        self.assertIn(pred_mono.confidence_band, ("green", "orange", "red"))
        self.assertTrue(0.10 <= pred_mono.confidence <= 0.99)

        # Disagreement check: huge EN intensity with flat FR narration & no cue lowers confidence
        div_node = ProsodyNodeInput(
            node_id=1000,
            fr_text="Il referma la porte.",
            segment_kind="narration",
            has_en_audio=True,
            en_z_rms=2.2,
            en_z_a=2.1,
            en_match_ratio=0.72,
        )
        calm_node = ProsodyNodeInput(
            node_id=1001,
            fr_text="La pluie tombait doucement sur le toit de pierre.",
            segment_kind="narration",
            has_en_audio=True,
            en_z_rms=0.0,
            en_z_a=0.0,
            en_match_ratio=1.0,
        )
        p_div, p_calm = model.predict_sequence([div_node, calm_node])
        self.assertLess(p_div.confidence, p_calm.confidence)
        self.assertTrue(any("Désaccord" in r or "Alignement" in r for r in p_div.confidence_reasons))

        # No cross-block cue bleed: shouted dialogue next to whispered dialogue must NOT become whisper,
        # and calm narration next to whispered dialogue must NOT become whisper!
        seq_no_bleed = [
            ProsodyNodeInput(
                node_id=2001, fr_text="Reculez vite devant la brèche !", segment_kind="dialogue",
                chapter_id=1, has_en_audio=True, en_z_rms=2.4, en_z_a=2.3, en_z_d=1.6,
            ),
            ProsodyNodeInput(
                node_id=2002, fr_text="Chut, murmura-t-il tout bas.", segment_kind="dialogue",
                chapter_id=1, has_en_audio=True, en_z_rms=-1.4, en_z_a=-0.6,
            ),
            ProsodyNodeInput(
                node_id=2003, fr_text="La pluie continuait de tomber dehors.", segment_kind="narration",
                chapter_id=2, has_en_audio=True, en_z_rms=0.0, en_z_a=0.0,
            ),
        ]
        preds_nb = model.predict_sequence(seq_no_bleed)
        self.assertNotEqual(preds_nb[0].vocal_mode, "whisper")
        self.assertNotEqual(preds_nb[2].vocal_mode, "whisper")

        # Save / load roundtrip produces identical outputs
        with tempfile.TemporaryDirectory() as td:
            p = model.save(Path(td) / "translator.pkl")
            loaded = ENToFRProsodyTranslator.load(p)
            p1 = model.predict_sequence(te_nodes[:5])
            p2 = loaded.predict_sequence(te_nodes[:5])
            for a, b in zip(p1, p2):
                self.assertAlmostEqual(a.fr_z_rms, b.fr_z_rms, places=5)
                self.assertEqual(a.confidence_pct, b.confidence_pct)
                self.assertEqual(a.emotion, b.emotion)

    def test_compile_studio_block_stretch_pronunciation_and_glokta(self) -> None:
        comp = DagToScoreCompiler(
            vocab=PhonemeVocab(),
            g2p=FrenchG2P("rules"),
            audio_cfg=AudioConfig.audiovae_48k(),
            emit_punct_tokens=True,
        )
        cast = {"narrator": CharacterProfile("narrator", archetype="narrator_deep_gravel")}
        blk = {
            "block_id": "b_0001",
            "index": 1,
            "segment_kind": "dialogue",
            "text": "C'est un monde vaste !",
            "tags": {
                "emotion": "fear",
                "emotion_intensity": 0.8,
                "vocal_mode": "shout",
                "vocal_mode_intensity": 0.75,
                "pace_scale": 0.92,
                "f0_shift_st": 1.5,
                "energy_z": 1.2,
                "pause_after_ms": 600,
                "breath_before_ms": 160,
                "stretch_word": "vaste",
                "stretch_factor": 2.3,
                "pronunciation_overrides": {"monde": ["m", "ɔ̃", "d"]},
            },
        }
        plan = compile_studio_block_to_plan(blk, compiler=comp, cast=cast)
        syms = [s.symbol for s in plan.steps]
        self.assertIn("<breath>", syms)
        # Single-block Play omits trailing pause_after_ms override so export_chapter never double-pauses!
        trailing_big_sil = [s for s in plan.steps if s.symbol == "<sil>" and (s.duration_override_frames or 0) >= 50]
        self.assertEqual(trailing_big_sil, [])
        stretched = [s for s in plan.steps if s.stretch_factor > 2.0]
        self.assertEqual(len(stretched), 1, f"Expected exactly 1 stretched vowel in 'vaste', got {stretched}")
        self.assertAlmostEqual(stretched[0].stretch_factor, 2.3, places=2)
        self.assertTrue(PhonemeVocab.is_vowel(stretched[0].symbol))

        # Stretch word + pronunciation override on the SAME word uses overridden phoneme indices!
        blk_same = json.loads(json.dumps(blk))
        blk_same["tags"]["stretch_word"] = "monde"
        blk_same["tags"]["pronunciation_overrides"] = {"monde": ["m", "ɔ̃", "d"]}
        plan_same = compile_studio_block_to_plan(blk_same, compiler=comp, cast=cast)
        st_same = [s for s in plan_same.steps if s.stretch_factor > 2.0]
        self.assertEqual(len(st_same), 1)
        self.assertEqual(st_same[0].symbol, "ɔ̃")

        # Glokta Rule on internal_monologue inside Studio block compilation
        blk_mono = dict(blk, segment_kind="internal_monologue")
        plan_mono = compile_studio_block_to_plan(blk_mono, compiler=comp, cast=cast)
        for st in plan_mono.steps:
            self.assertEqual(float(st.vocal_mode[2]), 0.0)  # shout == 0
            self.assertEqual(float(st.idiolect[1]), 0.0)    # f0_shift == 0

    def test_studio_http_server_crud_live_render_cache_export_and_security(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            proj_p = td_p / "studio_project.json"
            cache_p = td_p / "cache"
            build_studio_project_from_nodes(
                title="Chapitre Test Synthétique",
                nodes=[
                    {"node_id": 0, "fr_text": "La pluie tomba sur les pavés.", "segment_kind": "narration"},
                    {"node_id": 1, "fr_text": "Ne bouge pas, recrue !", "segment_kind": "dialogue", "directive": {"emotion": "anger"}},
                ],
                out_json_path=proj_p,
            )

            server, _ = create_studio_server(proj_p, cache_p, MockStudioBackend(), host="127.0.0.1", port=0)
            port = server.server_address[1]
            th = threading.Thread(target=server.serve_forever, daemon=True)
            th.start()
            base = f"http://127.0.0.1:{port}"
            try:
                # 1. GET / serves Studio HTML SPA
                with urllib.request.urlopen(f"{base}/") as r:
                    html_txt = r.read().decode("utf-8")
                    self.assertEqual(r.status, 200)
                    self.assertIn("Liseor Studio", html_txt)

                # 2. GET /api/project returns blocks + confidence summary
                with urllib.request.urlopen(f"{base}/api/project") as r:
                    snap = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(snap["summary"]["total"], 2)
                    self.assertEqual(len(snap["blocks"]), 2)

                # 3. POST /api/render_block/b_0001 renders live (miss -> hit)
                req1 = urllib.request.Request(f"{base}/api/render_block/b_0001", data=b"{}", method="POST")
                with urllib.request.urlopen(req1) as r:
                    res1 = json.loads(r.read().decode("utf-8"))
                    self.assertFalse(res1["cache_hit"])
                    self.assertGreater(res1["duration_s"], 0.3)
                    wav_url_1 = res1["wav_url"]

                # Fetch rendered WAV over HTTP and verify valid 48 kHz RIFF WAV
                with urllib.request.urlopen(f"{base}{wav_url_1}") as r:
                    wav_bytes = r.read()
                    self.assertEqual(wav_bytes[:4], b"RIFF")

                # Second render of unchanged block must hit cache instantaneously
                req2 = urllib.request.Request(f"{base}/api/render_block/b_0001", data=b"{}", method="POST")
                with urllib.request.urlopen(req2) as r:
                    res2 = json.loads(r.read().decode("utf-8"))
                    self.assertTrue(res2["cache_hit"])

                # 4. Update tags via POST /api/block/b_0001 -> invalidates cache & persists to disk
                patch_body = json.dumps({"reviewed": True, "tags": {"vocal_mode": "whisper", "energy_z": -1.5}}).encode("utf-8")
                req_upd = urllib.request.Request(
                    f"{base}/api/block/b_0001",
                    data=patch_body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_upd) as r:
                    upd = json.loads(r.read().decode("utf-8"))
                    self.assertTrue(upd["reviewed"])
                    self.assertEqual(upd["tags"]["vocal_mode"], "whisper")

                req3 = urllib.request.Request(f"{base}/api/render_block/b_0001", data=b"{}", method="POST")
                with urllib.request.urlopen(req3) as r:
                    res3 = json.loads(r.read().decode("utf-8"))
                    self.assertFalse(res3["cache_hit"])
                    self.assertNotEqual(res3["wav_url"].split("?")[0], wav_url_1.split("?")[0])

                # 5. Export stitched 48 kHz chapter
                req_exp = urllib.request.Request(f"{base}/api/export_chapter", data=b"{}", method="POST")
                with urllib.request.urlopen(req_exp) as r:
                    exp = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(exp["num_blocks"], 2)
                    self.assertEqual(exp["sample_rate"], 48_000)
                    self.assertGreater(exp["duration_s"], 1.0)
                with urllib.request.urlopen(f"{base}{exp['export_url']}") as r:
                    self.assertEqual(r.read()[:4], b"RIFF")

                # 6. Path traversal, XSS segment_kind, non-object JSON, and NaN rejected with HTTP 400
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(f"{base}/api/audio/..%2Fsecret.wav")
                self.assertEqual(ctx.exception.code, 400)

                for bad_body in [
                    b'{"segment_kind": "<img src=x onerror=alert(1)>"}',
                    b'["not", "an", "object"]',
                    b'{"tags": {"energy_z": NaN}}',
                ]:
                    bad_req = urllib.request.Request(
                        f"{base}/api/block/b_0001",
                        data=bad_body,
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with self.assertRaises(urllib.error.HTTPError) as ctx2:
                        urllib.request.urlopen(bad_req)
                    self.assertEqual(ctx2.exception.code, 400)

                # Non-numeric string in tags gets coerced cleanly instead of crashing or storing XSS
                coerc_req = urllib.request.Request(
                    f"{base}/api/block/b_0001",
                    data=b'{"tags": {"pause_after_ms": "\\"><script>alert(1)</script>"}}',
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(coerc_req) as r:
                    coerc_out = json.loads(r.read().decode("utf-8"))
                    self.assertIsInstance(coerc_out["tags"]["pause_after_ms"], int)
                    self.assertEqual(coerc_out["tags"]["pause_after_ms"], 260)
            finally:
                server.shutdown()
                server.server_close()

    def test_train_ema_best_checkpoint_and_early_stopping_cpu(self) -> None:
        import torch
        from liseor_cfm.train import train
        from unittest.mock import patch

        vocab = PhonemeVocab()
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            shards_dir = td_p / "shards"
            shards_dir.mkdir()
            entries = []
            for i in range(4):
                T = 16
                durs = np.array([16, 16, 16, 16], dtype=np.int32)
                sp = shards_dir / f"s{i}.npz"
                np.savez_compressed(
                    sp,
                    mel=np.random.default_rng(i).normal(0, 1, (T, 64)).astype(np.float16),
                    token_ids=np.array([vocab.sil_id, 8, 9, 10], dtype=np.int32),
                    durations=durs,
                    prosody=np.zeros((4, 3), dtype=np.float16),
                    emotions=np.broadcast_to(np.array([[1, 0, 0, 0, 0, 0, 0]], dtype=np.float16), (4, 7)).copy(),
                    vocal_modes=np.broadcast_to(np.array([[1, 0, 0, 0, 0, 0]], dtype=np.float16), (4, 6)).copy(),
                    idiolect=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                    speaker_emb=np.ones(192, dtype=np.float32) / np.sqrt(192.0),
                    archetype_id=np.int32(1),
                )
                entries.append({"shard": f"shards/s{i}.npz", "speaker_id": "s0", "num_frames": T})
            man = td_p / "train.jsonl"
            man.write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8")

            m_cfg = ModelConfig.tiny_audiovae_test(vocab_size=len(vocab))
            t_cfg = TrainConfig(
                batch_size=2, grad_accum_steps=1, max_steps=10, warmup_steps=1,
                val_every=2, save_every=10, log_every=2, precision="fp32", num_workers=0,
            )
            out_dir = td_p / "out"
            # Mock flat/worsening val after step 2 to PROVE early stopping halts strictly before max_steps=10!
            eval_seq = iter([
                {"loss": 2.0, "loss_cfm": 1.5, "loss_spec": 0.0, "loss_prior": 0.0, "loss_dur": 0.5, "loss_prosody": 0.1},
                {"loss": 2.1, "loss_cfm": 1.6, "loss_spec": 0.0, "loss_prior": 0.0, "loss_dur": 0.5, "loss_prosody": 0.1},
                {"loss": 2.2, "loss_cfm": 1.7, "loss_spec": 0.0, "loss_prior": 0.0, "loss_dur": 0.5, "loss_prosody": 0.1},
            ])
            with patch("liseor_cfm.train.evaluate", side_effect=lambda *a, **kw: next(eval_seq)):
                train(
                    man, out_dir, m_cfg, t_cfg, val_manifest=man, device_str="cpu",
                    early_stop_patience=2, early_stop_min_step=2,
                )
            self.assertTrue((out_dir / "ckpt_best.pt").is_file())
            self.assertTrue((out_dir / "ckpt_best_ema.pt").is_file())
            ck_fin = torch.load(out_dir / "ckpt_final.pt", map_location="cpu", weights_only=False)
            self.assertEqual(int(ck_fin["step"]), 6, "Expected early stopping at step 6 (< max_steps=10)")
            self.assertEqual(int(ck_fin["no_improve_evals"]), 2)
            ck_ema = torch.load(out_dir / "ckpt_best_ema.pt", map_location="cpu", weights_only=False)
            self.assertEqual(int(ck_ema["step"]), 2)
            self.assertIn("ema_model", ck_ema)
            self.assertIn("model_config", ck_ema)

    def test_dual_axis_attribution_confidence_and_llm_reconciliation_castbible_glokta(self) -> None:
        from liseor_cfm.llm_reconcile import (
            MockReconcileClient,
            build_escalation_windows,
            estimate_reconciliation_budget,
            reconcile_studio_blocks,
        )
        from liseor_cfm.prosody_translator import compute_attribution_confidence, extract_text_cues

        # 1. Dual-axis attribution confidence catches missing/narrator speaker on dialogue as RED
        nd_bad = ProsodyNodeInput(
            node_id=1, fr_text="Reculez vite !", segment_kind="dialogue", speaker_id="unknown",
            attribution_source="unresolved",
        )
        _, fl_bad = extract_text_cues(nd_bad)
        c_bad, b_bad, r_bad = compute_attribution_confidence(nd_bad, fl_bad)
        self.assertEqual(b_bad, "red")
        self.assertLess(c_bad, 0.40)
        self.assertTrue(any("[Personnage]" in x for x in r_bad))

        nd_ok = ProsodyNodeInput(
            node_id=2, fr_text="La pluie tombait sur la cour.", segment_kind="narration", speaker_id="narrator",
        )
        _, fl_ok = extract_text_cues(nd_ok)
        c_ok, b_ok, _ = compute_attribution_confidence(nd_ok, fl_ok)
        self.assertEqual(b_ok, "green")
        self.assertGreater(c_ok, 0.90)

        # 2. Targeted escalation batches deduplicate overlapping +-3 windows & skip reviewed blocks
        chars = [
            {"id": "captain", "canonical_name": "Le Capitaine", "aliases": ["le vieux capitaine", "vétéran"], "gender": "male"},
            {"id": "scout", "canonical_name": "Le Guetteur", "aliases": ["recrue"], "gender": "male"},
        ]
        blocks = [
            {"block_id": "b_0000", "index": 0, "segment_kind": "narration", "speaker_id": "narrator", "text": "La nuit tombait.", "confidence": 0.92, "confidence_band": "green", "attribution_band": "green", "tags": {"emotion": "neutral", "vocal_mode": "normal"}, "reviewed": False},
            {"block_id": "b_0001", "index": 1, "segment_kind": "dialogue", "speaker_id": "unknown", "text": "Ne bouge pas, recrue !", "confidence": 0.32, "confidence_band": "red", "attribution_band": "red", "tags": {"emotion": "neutral", "vocal_mode": "normal"}, "reviewed": False},
            {"block_id": "b_0002", "index": 2, "segment_kind": "dialogue", "speaker_id": "unknown", "text": "Cette porte ne tiendra pas.", "confidence": 0.38, "confidence_band": "red", "attribution_band": "red", "tags": {"emotion": "neutral", "vocal_mode": "normal"}, "reviewed": False},
            {"block_id": "b_0003", "index": 3, "segment_kind": "dialogue", "speaker_id": "scout", "text": "Oui, chef !", "confidence": 0.35, "confidence_band": "red", "attribution_band": "red", "tags": {"emotion": "fear", "vocal_mode": "normal"}, "reviewed": True},
        ]
        batches = build_escalation_windows(blocks, target_bands=("red",), context_radius=3)
        self.assertEqual(len(batches), 1)
        self.assertEqual(batches[0].target_block_ids, ["b_0001", "b_0002"])  # b_0003 skipped (reviewed=True)!
        budget = estimate_reconciliation_budget(blocks, target_bands=("red",))
        self.assertEqual(budget["target_blocks"], 2)

        client = MockReconcileClient(
            canned={
                "b_0001": {
                    "speaker_id": "le vieux capitaine",  # alias -> must resolve to canonical "captain"!
                    "segment_kind": "dialogue",
                    "emotion": "anger",
                    "vocal_mode": "shout",
                    "llm_confidence": 0.91,
                    "rationale_fr": "Le capitaine s'adresse à la recrue.",
                },
                "b_0002": {
                    "speaker_id": "recrue",  # alias -> "scout"
                    "segment_kind": "internal_monologue",
                    "emotion": "fear",
                    "vocal_mode": "shout",  # Glokta Rule must strip shout on internal_monologue!
                    "llm_confidence": 0.64,  # stays orange!
                    "rationale_fr": "Pensée intérieure anxieuse.",
                },
            }
        )
        rep = reconcile_studio_blocks(blocks, chars, client, target_bands=("red",))
        self.assertEqual(rep["reconciled_blocks"], 2)
        self.assertEqual(rep["speakers_changed"], 2)
        self.assertEqual(blocks[1]["speaker_id"], "captain")
        self.assertEqual(blocks[1]["confidence_band"], "green")
        self.assertEqual(blocks[1]["tags"]["emotion"], "anger")
        self.assertEqual(blocks[1]["tags"]["vocal_mode"], "shout")
        self.assertIn("llm_audit", blocks[1])
        # Glokta Rule & honest medium confidence on b_0002
        self.assertEqual(blocks[2]["speaker_id"], "scout")
        self.assertEqual(blocks[2]["segment_kind"], "internal_monologue")
        self.assertEqual(blocks[2]["tags"]["vocal_mode"], "normal")
        self.assertEqual(blocks[2]["confidence_band"], "orange")
        # Human-reviewed block b_0003 untouched!
        self.assertEqual(blocks[3]["speaker_id"], "scout")
        self.assertNotIn("llm_audit", blocks[3])

    def test_studio_http_reconcile_endpoint_speaker_edit_and_dag_import(self) -> None:
        from liseor_cfm.llm_reconcile import MockReconcileClient
        from liseor_cfm.studio_server import build_studio_project_from_chapter_dag

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            dag_p = td_p / "ch01_dag.json"
            cb_p = td_p / "cast_bible.json"
            cb_p.write_text(
                json.dumps(
                    {
                        "characters": [
                            {"character_id": "captain", "canonical_name": "Capitaine", "aliases": ["vétéran"], "anatomy": {"gender": "male"}, "social_role": "Officier"}
                        ]
                    }
                ),
                encoding="utf-8",
            )
            dag_p.write_text(
                json.dumps(
                    {
                        "characters": [],
                        "nodes": [
                            {"node_id": 0, "fr_text": "La pluie tomba.", "segment_kind": "narration", "speaker_id": "narrator", "directive": {"emotion": "neutral"}},
                            {
                                "node_id": 1, "fr_text": "Restez en ligne !", "segment_kind": "dialogue",
                                "speaker_id": "unknown", "attribution_source": "unresolved", "attribution_confidence": 0.25,
                                "needs_llm_escalation": True, "escalation_reasons": ["ambiguous_speaker"],
                                "directive": {"emotion": "anger"},
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            proj_p = td_p / "proj.json"
            build_studio_project_from_chapter_dag(dag_p, cast_bible_path=cb_p, out_json_path=proj_p)

            mock_llm = MockReconcileClient(
                canned={
                    "b_0001": {
                        "speaker_id": "vétéran",
                        "segment_kind": "dialogue",
                        "emotion": "anger",
                        "vocal_mode": "shout",
                        "llm_confidence": 0.90,
                        "rationale_fr": "Ordre militaire typique du capitaine.",
                    }
                }
            )
            server, _ = create_studio_server(
                proj_p, td_p / "cache", MockStudioBackend(), host="127.0.0.1", port=0, reconcile_client=mock_llm
            )
            port = server.server_address[1]
            th = threading.Thread(target=server.serve_forever, daemon=True)
            th.start()
            base = f"http://127.0.0.1:{port}"
            try:
                with urllib.request.urlopen(f"{base}/api/project") as r:
                    snap = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(len(snap["characters"]), 1)
                    self.assertEqual(snap["summary"]["attr_issues"], 1)
                    self.assertEqual(snap["blocks"][1]["confidence_band"], "red")

                # Trigger LLM reconciliation over HTTP
                req_rec = urllib.request.Request(
                    f"{base}/api/reconcile_low_confidence",
                    data=b'{"target_bands": ["red"]}',
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_rec) as r:
                    rec_out = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(rec_out["reconciled_blocks"], 1)
                    self.assertEqual(rec_out["speakers_changed"], 1)

                with urllib.request.urlopen(f"{base}/api/project") as r:
                    snap2 = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(snap2["blocks"][1]["speaker_id"], "captain")
                    self.assertEqual(snap2["summary"]["attr_issues"], 0)

                # Invalid XSS speaker_id rejected with HTTP 400
                bad_spk = urllib.request.Request(
                    f"{base}/api/block/b_0001",
                    data=b'{"speaker_id": "<script>alert(1)</script>"}',
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(bad_spk)
                self.assertEqual(ctx.exception.code, 400)
            finally:
                server.shutdown()
                server.server_close()

    def test_reviewer_regressions_c1_to_c10_security_concurrency_and_invariants(self) -> None:
        from unittest.mock import patch
        from liseor_cfm.llm_reconcile import (
            GeminiReconcileClient,
            ReconcileDecision,
            ReconcileResponse,
            build_alias_lookup,
            build_escalation_windows,
            build_reconciliation_prompt,
            normalize_cast_bible_characters,
            reconcile_studio_blocks,
            resolve_default_reconcile_client,
        )
        from liseor_cfm.prosody_translator import compute_attribution_confidence, extract_text_cues
        from liseor_cfm.studio_server import StudioProjectStore, build_studio_project_from_chapter_dag

        # C-1 + C-8: Gemini header auth (no ?key= in URL), secret scrubbing, thought-part skipping, safety error
        with self.assertRaises(ValueError):
            GeminiReconcileClient(api_key="SECRET_TEST_KEY_999", model="gemini-2.5-flash\nInjected")

        gclient = GeminiReconcileClient(api_key="SECRET_TEST_KEY_999", model="gemini-2.5-flash")
        captured_reqs = []

        class _FakeResp:
            def __init__(self, body_dict):
                self._raw = json.dumps(body_dict).encode("utf-8")
            def read(self):
                return self._raw
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False

        def _fake_urlopen_ok(req, timeout=90):
            captured_reqs.append(req)
            return _FakeResp({
                "candidates": [{
                    "content": {
                        "parts": [
                            {"thought": True, "text": "internal chain of thought"},
                            {"text": json.dumps({"decisions": [{"block_id": "b_0001", "speaker_id": "captain", "segment_kind": "dialogue", "emotion": "anger", "vocal_mode": "shout", "llm_confidence": 0.9, "rationale_fr": "OK"}]})},
                        ]
                    }
                }],
                "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 30},
            })

        with patch("urllib.request.urlopen", side_effect=_fake_urlopen_ok):
            resp = gclient.reconcile_batch("prompt", ["b_0001"])
        self.assertEqual(len(resp.decisions), 1)
        self.assertNotIn("key=", captured_reqs[0].full_url)
        self.assertEqual(captured_reqs[0].get_header("X-goog-api-key"), "SECRET_TEST_KEY_999")

        # Secret scrubbed from network errors & SAFETY block raises clear RuntimeError
        with patch("urllib.request.urlopen", side_effect=RuntimeError("boom ?key=SECRET_TEST_KEY_999 failed")):
            with self.assertRaises(RuntimeError) as err_ctx:
                gclient.reconcile_batch("prompt", ["b_0001"])
            self.assertNotIn("SECRET_TEST_KEY_999", str(err_ctx.exception))

        with patch("urllib.request.urlopen", return_value=_FakeResp({"candidates": [], "promptFeedback": {"blockReason": "SAFETY"}})):
            with self.assertRaises(RuntimeError) as safe_ctx:
                gclient.reconcile_batch("prompt", ["b_0001"])
            self.assertIn("SAFETY", str(safe_ctx.exception))

        # C-4 + C-10: Alias precedence, no empty slug, alias merge, active speaker prioritized in >40 roster
        merged_chars = normalize_cast_bible_characters({"characters": [
            {"character_id": "Hélène", "canonical_name": "Hélène", "aliases": ["...", "La Dame"]},
            {"character_id": "helene", "canonical_name": "Hélène", "aliases": ["Dame du Nord"]},
            {"character_id": "captain", "canonical_name": "Capitaine", "aliases": ["helene", "Chef"]},
        ]})
        self.assertEqual(len(merged_chars), 2)
        self.assertEqual(merged_chars[0]["id"], "helene")
        self.assertIn("Dame du Nord", merged_chars[0]["aliases"])
        lut = build_alias_lookup(merged_chars)
        self.assertNotIn("", lut)
        self.assertEqual(lut["helene"], "helene")  # canonical ID beats later alias collision!

        big_roster = [{"id": f"char_{i:02d}", "canonical_name": f"Perso {i}", "aliases": [], "gender": "male", "role_summary": ""} for i in range(50)]
        scene_blks = [{"block_id": "b_0000", "index": 0, "segment_kind": "dialogue", "speaker_id": "char_45", "text": "Bonjour.", "confidence_band": "red", "tags": {}}]
        b_win = build_escalation_windows(scene_blks, target_bands=("red",))
        pr_big = build_reconciliation_prompt(scene_blks, b_win[0], big_roster)
        self.assertIn("char_45", pr_big)

        # C-4: Phantom speaker, dialogue+narrator stays RED, duplicate block_id dedup, prosody_confidence=None
        class _DupPhantomClient:
            provider_name = "test"
            model_name = "test-m"
            def reconcile_batch(self, prompt, target_block_ids):
                return ReconcileResponse(
                    decisions=[
                        ReconcileDecision("b_0000", "phantom_unlisted", "dialogue", "anger", "shout", 0.92, "Hallucinated"),
                        ReconcileDecision("b_0000", "helene", "dialogue", "sad", "normal", 0.92, "Duplicate ignored"),
                        ReconcileDecision("b_0001", "narrator", "dialogue", "neutral", "normal", 0.90, "Narrator on dialogue"),
                    ],
                    provider="test", model="test-m",
                )

        blks_c4 = [
            {"block_id": "b_0000", "index": 0, "segment_kind": "dialogue", "speaker_id": "unknown", "text": "Halte !", "confidence_band": "red", "prosody_confidence": None, "tags": {}},
            {"block_id": "b_0001", "index": 1, "segment_kind": "dialogue", "speaker_id": "unknown", "text": "Qui va là ?", "confidence_band": "red", "prosody_confidence": 0.9, "tags": {}},
        ]
        rep_c4 = reconcile_studio_blocks(blks_c4, merged_chars, _DupPhantomClient(), target_bands=("red",))
        self.assertEqual(rep_c4["reconciled_blocks"], 2)  # duplicate NOT double-counted!
        self.assertEqual(blks_c4[0]["speaker_id"], "unknown")  # phantom rejected!
        self.assertEqual(blks_c4[0]["confidence_band"], "red")
        self.assertEqual(blks_c4[1]["confidence_band"], "red")  # narrator on dialogue NEVER promoted to green!

        # C-7: Non-green DAG score without escalation_reasons emits [Personnage] reason & llm_reconciled keeps 0.60
        nd_low = ProsodyNodeInput(node_id=1, fr_text="Oui.", segment_kind="dialogue", speaker_id="captain", attribution_source="pronoun_subject", attribution_confidence=0.40)
        _, fl_low = extract_text_cues(nd_low)
        c_l, b_l, r_l = compute_attribution_confidence(nd_low, fl_low)
        self.assertEqual(b_l, "red")
        self.assertTrue(any("[Personnage]" in x for x in r_l))
        nd_llm = ProsodyNodeInput(node_id=2, fr_text="Peut-être.", segment_kind="dialogue", speaker_id="captain", attribution_source="llm_reconciled", attribution_confidence=0.60)
        c_llm, b_llm, _ = compute_attribution_confidence(nd_llm, fl_low)
        self.assertEqual(b_llm, "orange")
        self.assertAlmostEqual(c_llm, 0.60, places=2)

        # C-9: resolve_default_reconcile_client reads OPENAI_API_KEY from .env.local
        with tempfile.TemporaryDirectory() as td:
            env_f = Path(td) / ".env.local"
            env_f.write_text("LISEOR_LLM_BASE_URL=http://127.0.0.1:11434/v1\nOPENAI_API_KEY=LOCAL_KEY_123\n", encoding="utf-8")
            with patch.dict("os.environ", {}, clear=True):
                c_loc = resolve_default_reconcile_client(env_file=env_f)
                self.assertEqual(c_loc.api_key, "LOCAL_KEY_123")

        # C-2 + C-3 + C-5: Unchanged speaker Play save stays RED, kind->dialogue downgrades, Glokta on kind switch,
        # free_indirect import, AND concurrent mid-call edit not clobbered by reconcile_low_confidence!
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            dag_p = td_p / "dag.json"
            dag_p.write_text(json.dumps({
                "characters": [{"id": "Hélène", "canonical_name": "Hélène", "aliases": []}],
                "nodes": [
                    {"node_id": 0, "fr_text": "Elle se demanda si tout était fini.", "segment_kind": "free_indirect", "speaker_id": "narrator"},
                    {"node_id": 1, "fr_text": "Ne bouge pas !", "segment_kind": "dialogue", "speaker_id": "narrator", "attribution_confidence": 0.30},
                    {"node_id": 2, "fr_text": "Le vent soufflait.", "segment_kind": "narration", "speaker_id": "narrator"},
                ],
            }), encoding="utf-8")
            proj_p = td_p / "proj.json"
            build_studio_project_from_chapter_dag(dag_p, out_json_path=proj_p)

            started = threading.Event()
            release = threading.Event()

            class _SlowClient:
                provider_name = "slow"
                model_name = "slow-v1"
                def reconcile_batch(self, prompt, target_block_ids):
                    started.set()
                    release.wait(timeout=5.0)
                    return ReconcileResponse(
                        decisions=[ReconcileDecision(bid, "helene", "dialogue", "anger", "shout", 0.90, "LLM fix") for bid in target_block_ids],
                        provider="slow", model="slow-v1",
                    )

            store = StudioProjectStore(proj_p, td_p / "cache", MockStudioBackend(), reconcile_client=_SlowClient())
            snap = store.get_snapshot()
            # C-5: free_indirect normalized to narration + suspected_free_indirect RED
            self.assertEqual(snap["blocks"][0]["segment_kind"], "narration")
            self.assertEqual(snap["blocks"][0]["attribution_band"], "red")

            # C-2: Unchanged speaker_id="narrator" on RED dialogue MUST stay RED!
            u1 = store.update_block("b_0001", {"speaker_id": "narrator", "tags": {"pause_after_ms": 400}})
            self.assertEqual(u1["attribution_band"], "red")
            self.assertEqual(u1["confidence_band"], "red")

            # C-2: Switching narration -> dialogue with narrator downgrades to RED; internal_monologue enforces Glokta Rule
            u2 = store.update_block("b_0002", {"segment_kind": "dialogue"})
            self.assertEqual(u2["attribution_band"], "red")
            u3 = store.update_block("b_0002", {"segment_kind": "internal_monologue", "speaker_id": "Hélène", "tags": {"vocal_mode": "shout", "f0_shift_st": 2.5}})
            self.assertEqual(u3["speaker_id"], "helene")
            self.assertEqual(u3["tags"]["vocal_mode"], "normal")
            self.assertEqual(u3["tags"]["f0_shift_st"], 0.0)

            # C-3: Mid-call concurrent edit on b_0001 must NOT be clobbered when slow LLM call finishes!
            res_box = {}
            def _run_rec():
                res_box["out"] = store.reconcile_low_confidence(target_bands=("red",))
            th_r = threading.Thread(target=_run_rec)
            th_r.start()
            self.assertTrue(started.wait(timeout=3.0))
            store.update_block("b_0001", {"text": "Texte édité pendant l'appel LLM !", "tags": {"pause_after_ms": 777}})
            release.set()
            th_r.join(timeout=5.0)
            after_snap = store.get_snapshot()
            b1_after = after_snap["blocks"][1]
            self.assertEqual(b1_after["text"], "Texte édité pendant l'appel LLM !")
            self.assertEqual(b1_after["tags"]["pause_after_ms"], 777)
            self.assertGreaterEqual(res_box["out"]["skipped_concurrent_edits"], 1)

    def test_dead_vocal_mode_support_guard_prevents_ood_whisper_and_shout(self) -> None:
        from liseor_cfm.config import VOCAL_MODE_AXES
        from liseor_cfm.studio_server import (
            MockStudioBackend,
            compile_studio_block_to_plan,
            load_vocal_mode_support,
        )

        m_idx = {name: i for i, name in enumerate(VOCAL_MODE_AXES)}
        backend = MockStudioBackend()
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ckpt_p = td_p / "ckpt_best_ema.pt"
            ckpt_p.write_bytes(b"fake")
            (td_p / "g2_diagnostic.json").write_text(
                json.dumps({
                    "metrics": {
                        "vocal_modes": {
                            "normal": {"max": 1.0, "gt_03_frac": 0.90},
                            "whisper": {"max": 0.32, "gt_03_frac": 0.0005},
                            "shout": {"max": 0.0, "gt_03_frac": 0.0},
                            "gravel": {"max": 1.0, "gt_03_frac": 0.47},
                            "tremor": {"max": 0.52, "gt_03_frac": 0.03},
                            "breathy": {"max": 0.38, "gt_03_frac": 0.002},
                        }
                    }
                }),
                encoding="utf-8",
            )
            sup = load_vocal_mode_support(ckpt_p)
            self.assertIsNotNone(sup)
            assert sup is not None

            # Dead whisper -> clamped <= 0.20 (never 0.85 OOD), energy steered smoothly into safe [-1.05, 0]
            wh_blk = {
                "block_id": "b_wh",
                "index": 0,
                "text": "Chut, personne ne doit entendre.",
                "segment_kind": "dialogue",
                "tags": {"vocal_mode": "whisper", "vocal_mode_intensity": 0.85, "energy_z": -1.6},
            }
            p_wh = compile_studio_block_to_plan(wh_blk, compiler=backend.compiler, cast=backend.cast, vocal_mode_support=sup)
            speech_wh = [st for st in p_wh.steps if not st.symbol.startswith("<")]
            self.assertLessEqual(float(speech_wh[0].vocal_mode[m_idx["whisper"]]), 0.20 + 1e-6)
            self.assertLessEqual(float(speech_wh[0].vocal_mode[m_idx["breathy"]]), 0.20 + 1e-6)
            self.assertGreaterEqual(float(speech_wh[0].energy_override_z or 0.0), -1.05 - 1e-6)
            self.assertLess(float(speech_wh[0].energy_override_z or 0.0), -0.5)

            # Dead shout -> clamped to 0.0 (observed_max=0), channeled into live energy/f0/gravel
            sh_blk = {
                "block_id": "b_sh",
                "index": 1,
                "text": "Reculez devant la porte !",
                "segment_kind": "dialogue",
                "tags": {"vocal_mode": "shout", "vocal_mode_intensity": 0.80, "energy_z": 0.0, "f0_shift_st": 0.0},
            }
            p_sh = compile_studio_block_to_plan(sh_blk, compiler=backend.compiler, cast=backend.cast, vocal_mode_support=sup)
            speech_sh = [st for st in p_sh.steps if not st.symbol.startswith("<")]
            self.assertAlmostEqual(float(speech_sh[0].vocal_mode[m_idx["shout"]]), 0.0, places=5)
            self.assertGreater(float(speech_sh[0].vocal_mode[m_idx["gravel"]]), 0.2)
            self.assertGreater(float(speech_sh[0].energy_override_z or 0.0), 0.7)
            self.assertGreater(float(speech_sh[0].idiolect[1]), 1.0)

            # Live multi-speaker+EARS support -> passes full whisper/shout through uncapped
            live_sup = {k: {"max": 1.0, "gt_03_frac": 0.15} for k in VOCAL_MODE_AXES}
            p_live = compile_studio_block_to_plan(wh_blk, compiler=backend.compiler, cast=backend.cast, vocal_mode_support=live_sup)
            self.assertAlmostEqual(float(p_live.steps[1].vocal_mode[m_idx["whisper"]]), 0.85, places=4)

    def test_natural_punct_pauses_and_speaker_base_pace_calibration(self) -> None:
        from liseor_cfm.config import AudioConfig
        from liseor_cfm.dag_compiler import CharacterProfile, DagToScoreCompiler
        from liseor_cfm.phonemes import FrenchG2P, PhonemeVocab
        from liseor_cfm.studio_server import compile_studio_block_to_plan, load_speaker_base_pace

        comp = DagToScoreCompiler(
            vocab=PhonemeVocab(),
            g2p=FrenchG2P(backend="rules"),
            audio_cfg=AudioConfig.audiovae_48k(),
            emit_punct_tokens=True,
            natural_punct_pauses=True,
        )
        cast = {"narrator": CharacterProfile("narrator", archetype="narrator_deep_gravel")}
        with tempfile.TemporaryDirectory() as td:
            ckpt_p = Path(td) / "ckpt_best_ema.pt"
            ckpt_p.write_bytes(b"fake")
            (Path(td) / "g2_diagnostic.json").write_text(
                json.dumps({"metrics": {"idiolect": {"pace": {"mean": 0.9382}}}}),
                encoding="utf-8",
            )
            bp = load_speaker_base_pace(ckpt_p)
            self.assertAlmostEqual(bp, 0.9382, places=4)

            blk = {
                "block_id": "b_nat",
                "index": 0,
                "text": "Première phrase. Deuxième phrase, calme !",
                "segment_kind": "narration",
                "tags": {"pace_scale": 1.0, "pause_before_ms": 600},
            }
            plan = compile_studio_block_to_plan(blk, compiler=comp, cast=cast, speaker_base_pace=bp)
            # Mid-sentence punctuation <sil> must be free (None -> DurationPredictor owns rhythm!)
            mid_sils = [st for st in plan.steps[2:-1] if st.symbol == "<sil>"]
            self.assertGreaterEqual(len(mid_sils), 2)
            self.assertTrue(all(st.duration_override_frames is None for st in mid_sils))
            # Explicit pause_before_ms=600 stays exact (60 subframes = 600 ms)
            self.assertEqual(plan.steps[0].symbol, "<sil>")
            self.assertEqual(plan.steps[0].duration_override_frames, 60)
            # Narrator base pace scaled cleanly onto idiolect[0]
            self.assertAlmostEqual(float(plan.steps[2].idiolect[0]), 0.9382, places=4)

    def test_espeak_inline_language_switch_tags_stripped_and_mapped_to_french(self) -> None:
        from liseor_cfm.phonemes import FrenchG2P, _normalize_espeak_ipa

        # Raw espeak-ng French output on foreign-spelling nouns wraps words in (\u200de\u200dn)...(\u200df\u200dr)
        self.assertEqual(_normalize_espeak_ipa("(\u200de\u200dn)bˈʁam(\u200df\u200dr)", language="fr"), ["b", "ʁ", "a", "m"])
        self.assertEqual(_normalize_espeak_ipa("(\u200de\u200dn)kˈɑːl(\u200df\u200dr)", language="fr"), ["k", "a", "l"])
        self.assertEqual(_normalize_espeak_ipa("(en)dˈʌni(fr)", language="fr"), ["d", "œ", "n", "i"])
        self.assertEqual(_normalize_espeak_ipa("(en)kˈɪmi(fr)", language="fr"), ["k", "i", "m", "i"])
        # French nasal ɑ̃ MUST remain intact (not turned into `a`)
        self.assertEqual(_normalize_espeak_ipa("ɑ̃fɑ̃", language="fr"), ["ɑ̃", "f", "ɑ̃"])
        # Live G2P sanity on generic foreign-spelling proper nouns (no `e n ... f ʁ` leak!)
        g = FrenchG2P(backend="auto")
        for w in ("Klara", "Bram", "Voss"):
            phs = g.phonemize_words(w)[0].phonemes
            self.assertFalse(phs[:2] == ("e", "n") and phs[-2:] == ("f", "ʁ"))

    def test_narrator_attribution_f0_locked_and_trace_never_duplicates_sentences(self) -> None:
        from liseor_cfm.config import AudioConfig
        from liseor_cfm.dag_compiler import CharacterProfile, DagToScoreCompiler
        from liseor_cfm.phonemes import FrenchG2P, PhonemeVocab
        from liseor_cfm.prosody_translator import ProsodyNodeInput, decode_prosody_to_tags, extract_text_cues

        # Attribution & narration must never get baritone F0 shifts from ML z_f0
        nd_att = ProsodyNodeInput(node_id=1, fr_text="a expliqué le capitaine.", segment_kind="attribution", speaker_id="narrator")
        dec_att = decode_prosody_to_tags(nd_att, {"fr_z_rms": 0.0, "fr_z_f0": -1.8, "fr_z_rate": 0.0, "fr_log_pause_after_ms": 5.5, "fr_z_a": 0.0, "fr_z_d": 0.0, "fr_z_v": 0.0}, extract_text_cues(nd_att)[1])
        self.assertEqual(dec_att["f0_shift_st"], 0.0)
        nd_nar = ProsodyNodeInput(node_id=2, fr_text="La pluie tombait.", segment_kind="narration", speaker_id="narrator")
        dec_nar = decode_prosody_to_tags(nd_nar, {"fr_z_rms": 0.0, "fr_z_f0": -1.5, "fr_z_rate": 0.0, "fr_log_pause_after_ms": 5.5, "fr_z_a": 0.0, "fr_z_d": 0.0, "fr_z_v": 0.0}, extract_text_cues(nd_nar)[1])
        self.assertEqual(dec_nar["f0_shift_st"], 0.0)

        # Every <sil> inside compile_nodes must carry its owning node_id -> 0 duplicate sentences in trace!
        comp = DagToScoreCompiler(
            vocab=PhonemeVocab(),
            g2p=FrenchG2P(backend="rules"),
            audio_cfg=AudioConfig.audiovae_48k(),
            emit_punct_tokens=True,
            natural_punct_pauses=True,
        )
        cast = {
            "narrator": CharacterProfile("narrator", archetype="narrator_deep_gravel"),
            "alice": CharacterProfile("alice", archetype="narrator_deep_gravel"),
        }
        plan = comp.compile_nodes(
            [
                {"node_id": 10, "fr_text": "Boum, boum, boum.", "segment_kind": "narration", "speaker_id": "narrator", "pause_after_ms": 400},
                {"node_id": 11, "fr_text": "Allez, recrue, ouvre.", "segment_kind": "dialogue", "speaker_id": "alice", "pause_after_ms": 400},
            ],
            cast=cast,
        )
        # All steps must have a non-None node_id
        self.assertTrue(all(st.node_id is not None for st in plan.steps))
        # Post-modify per node_id (simulating full-chapter renderer): trace must show each sentence ONCE!
        for st in plan.steps:
            st.idiolect = st.idiolect.copy()
            st.idiolect[0] = 0.90 if st.node_id == 10 else 1.02
        dbg = plan.to_debug_summary()
        texts = [b["text"] for b in dbg["blocks"] if b.get("text")]
        self.assertEqual(texts, ["Boum, boum, boum.", "Allez, recrue, ouvre."])
        self.assertEqual(dbg["blocks"][1]["speaker_id"], "alice")

    def test_clause_pause_scale_zero_regex_labse_embedder_phonemic_qc_and_multipersona(self) -> None:
        from liseor_cfm.config import AudioConfig, ConditioningConfig
        from liseor_cfm.dag_compiler import CharacterProfile, DagToScoreCompiler, DirectorPatch
        from liseor_cfm.dataset import LiseorCFMDataset
        from liseor_cfm.llm_reconcile import _parse_decisions_json, build_escalation_windows
        from liseor_cfm.phonemes import FrenchG2P, PhonemeVocab
        import liseor_cfm.prosody_translator as pt_mod
        from liseor_cfm.prosody_translator import (
            ENToFRProsodyTranslator,
            ProsodyNodeInput,
            decode_prosody_to_tags,
            extract_text_cues,
        )
        from liseor_cfm.studio_server import attach_whisper_qc_report_to_project
        from liseor_cfm.wer_judge import compute_phonemic_qc_diff

        # 1. Zero emotion keyword regexes in prosody_translator.py!
        self.assertFalse(hasattr(pt_mod, "_FR_SHOUT_RE"))
        self.assertFalse(hasattr(pt_mod, "_EN_FEAR_RE"))
        self.assertFalse(hasattr(pt_mod, "_FR_ANGER_RE"))

        # Preserve non-neutral Rust DAG emotion on dialogue, suppress spurious fear on calm narration
        nd_dlg = ProsodyNodeInput(
            node_id=1, fr_text="Tu vas nettoyer cet endroit ?", segment_kind="dialogue",
            speaker_id="alice", rust_emotion="tense",
        )
        dec_dlg = decode_prosody_to_tags(
            nd_dlg,
            {"fr_z_rms": 0.0, "fr_z_f0": 0.0, "fr_z_rate": 0.0, "fr_log_pause_after_ms": 5.5, "fr_z_a": 0.0, "fr_z_d": 0.0, "fr_z_v": 0.0},
            extract_text_cues(nd_dlg)[1],
        )
        self.assertEqual(dec_dlg["emotion"], "tense")

        nd_nar = ProsodyNodeInput(node_id=2, fr_text="Il gaspillait ses réserves.", segment_kind="narration", speaker_id="narrator")
        dec_nar = decode_prosody_to_tags(
            nd_nar,
            {"fr_z_rms": 0.0, "fr_z_f0": 0.0, "fr_z_rate": 0.0, "fr_log_pause_after_ms": 5.5, "fr_z_a": 0.50, "fr_z_d": -0.50, "fr_z_v": -0.20},
            extract_text_cues(nd_nar)[1],
        )
        self.assertNotEqual(dec_nar["emotion"], "fear")

        # 2. Generic `clause_pause_scale` (replaces hardcoded staccato_repeat heuristic!)
        #    Default (1.0): free DurationPredictor pause (None); 0.5x -> crisp 85ms; 2.0x -> heavy 340ms!
        comp = DagToScoreCompiler(
            vocab=PhonemeVocab(), g2p=FrenchG2P(backend="rules"),
            audio_cfg=AudioConfig.audiovae_48k(), emit_punct_tokens=True, natural_punct_pauses=True,
        )
        cast = {"narrator": CharacterProfile("narrator", archetype="narrator_deep_gravel")}
        nodes = [
            {"node_id": 1, "fr_text": "Boum, boum, boum.", "segment_kind": "narration", "speaker_id": "narrator"},
            {"node_id": 2, "fr_text": "Personne ne répondit.", "segment_kind": "narration", "speaker_id": "narrator"},
        ]
        plan_def = comp.compile_nodes(nodes, cast=cast)
        n1_def = [st.duration_override_frames for st in plan_def.steps[1:] if st.node_id == 1 and st.symbol == "<sil>"]
        self.assertEqual(n1_def, [None, None, None])

        plan_fast = comp.compile_nodes(nodes, cast=cast, patches=[DirectorPatch(node_id=1, clause_pause_scale=0.5)])
        n1_fast = [st.duration_override_frames for st in plan_fast.steps[1:] if st.node_id == 1 and st.symbol == "<sil>"]
        self.assertEqual(n1_fast, [8, 8, None])  # 170 * 0.5 = 85ms -> 8 or 9 subframes (round(8.5)=8)

        plan_slow = comp.compile_nodes(nodes, cast=cast, patches=[DirectorPatch(node_id=1, clause_pause_scale=2.0)])
        n1_slow = [st.duration_override_frames for st in plan_slow.steps[1:] if st.node_id == 1 and st.symbol == "<sil>"]
        self.assertEqual(n1_slow, [34, 34, None])  # 170 * 2.0 = 340ms -> 34 subframes

        # 3. Semantic embedder PCA + prototype path in ENToFRProsodyTranslator (offline deterministic mock)
        class _MockEmbedder:
            dim = 16

            def encode(self, texts):
                out = np.zeros((len(texts), self.dim), dtype=np.float32)
                for i, t in enumerate(texts):
                    tl = t.lower()
                    rng = np.random.default_rng(abs(hash(tl)) % (2**31))
                    v = rng.normal(0.0, 0.25, size=self.dim).astype(np.float32)
                    if "hurl" in tl or "shout" in tl or "brèche" in tl:
                        v[1] += 2.5
                    if "chut" in tl or "whisper" in tl or "murmur" in tl:
                        v[2] += 2.5
                    if "calme" in tl or "pluie" in tl or "table" in tl:
                        v[0] += 2.5
                    out[i] = v / max(float(np.linalg.norm(v)), 1e-8)
                return out

        mock_emb = _MockEmbedder()
        tr_nodes, tr_y = _make_synthetic_bilingual_dataset(120, seed=7)
        sem_tr = ENToFRProsodyTranslator(narrator_name="sem_test", seed=42, embedder=mock_emb, sem_pca_dim=8)
        sem_tr.fit(tr_nodes, tr_y)
        self.assertTrue(sem_tr.uses_embeddings)
        self.assertEqual(sem_tr.train_stats["sem_pca_dim"], 8)
        with tempfile.TemporaryDirectory() as td:
            pkl_p = sem_tr.save(Path(td) / "sem_tr.pkl")
            reloaded = ENToFRProsodyTranslator.load(pkl_p)
            self.assertIsNone(reloaded._embedder)  # Live weights never pickled!
            preds_sem = reloaded.predict_sequence(tr_nodes[:4], embedder=mock_emb)
            self.assertEqual(len(preds_sem), 4)

        # 4. Phonemic-Filtered Whisper QC diff: filters French homophones, flags genuine mispronunciations
        g2p_rules = FrenchG2P(backend="rules")
        d_hom = compute_phonemic_qc_diff("Chapitre deux.", "Chapitre 2", g2p=g2p_rules)
        self.assertEqual(d_hom["status"], "homophone_only")
        self.assertEqual(d_hom["phonemic_issue_count"], 0)
        self.assertGreaterEqual(d_hom["homophones_filtered"], 1)

        d_hom2 = compute_phonemic_qc_diff("de s'en mettre plein les poches", "de cent mètres plein les poches", g2p=g2p_rules)
        self.assertEqual(d_hom2["phonemic_issue_count"], 0)

        d_real = compute_phonemic_qc_diff("Le capitaine Kestrel observa la porte.", "Le capitaine l'installait observa la porte.", g2p=g2p_rules)
        self.assertEqual(d_real["status"], "mismatch")
        self.assertEqual(d_real["phonemic_issue_count"], 1)
        self.assertIn("kestrel", d_real["issues"][0]["ref_phrase"])

        proj = {
            "blocks": [
                {"block_id": "b_0000", "text": "Chapitre deux."},
                {"block_id": "b_0001", "text": "Le capitaine Kestrel observa la porte."},
            ]
        }
        qc_sum = attach_whisper_qc_report_to_project(
            proj,
            {
                "windows": [
                    {"block_ids": ["b_0000"], "text": "Chapitre deux.", "hypothesis": "Chapitre 2"},
                    {"block_ids": ["b_0001"], "text": "Le capitaine Kestrel observa la porte.", "hypothesis": "Le capitaine l'installait observa la porte."},
                ]
            },
            g2p=g2p_rules,
        )
        self.assertEqual(qc_sum["blocks_flagged"], 1)
        self.assertEqual(proj["blocks"][0]["whisper_qc"]["status"], "homophone_only")
        self.assertEqual(proj["blocks"][1]["whisper_qc"]["status"], "mismatch")

        # 5. Per-token archetype_ids & same-persona speaker_emb sampling in LiseorCFMDataset
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            shards_dir = td_p / "shards"
            shards_dir.mkdir()
            emb_p0 = np.zeros(192, dtype=np.float32); emb_p0[0] = 1.0
            emb_p1 = np.zeros(192, dtype=np.float32); emb_p1[1] = 1.0
            (td_p / "persona_bank.json").write_text(
                json.dumps({
                    "p0": {"archetype_id": 0, "embedding": emb_p0.tolist()},
                    "p1": {"archetype_id": 3, "embedding": emb_p1.tolist()},
                }),
                encoding="utf-8",
            )
            L_tok = 20
            T_fr = 20
            arch_seq = np.array([0] * 10 + [3] * 10, dtype=np.int16)
            man_lines = []
            for si, (dom_a, emb) in enumerate([(0, emb_p0), (0, emb_p0), (3, emb_p1), (3, emb_p1)]):
                sp = shards_dir / f"s{si}.npz"
                np.savez_compressed(
                    sp,
                    mel=np.ones((T_fr, 64), dtype=np.float16),
                    token_ids=np.arange(1, L_tok + 1, dtype=np.int32),
                    durations=np.full(L_tok, 4, dtype=np.int32),
                    prosody=np.zeros((L_tok, 3), dtype=np.float16),
                    emotions=np.zeros((L_tok, 7), dtype=np.float16),
                    vocal_modes=np.zeros((L_tok, 6), dtype=np.float16),
                    idiolect=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                    speaker_emb=emb,
                    archetype_id=np.int32(dom_a),
                    archetype_ids=arch_seq if si == 0 else np.full(L_tok, dom_a, dtype=np.int16),
                    segment_kinds=np.zeros(L_tok, dtype=np.int16),
                    lang_id=np.int32(0),
                )
                man_lines.append(json.dumps({
                    "shard": f"shards/s{si}.npz",
                    "speaker_id": "cn_reader",
                    "archetype_id": dom_a,
                    "num_frames": T_fr,
                }))
            man_p = td_p / "train.jsonl"
            man_p.write_text("\n".join(man_lines) + "\n", encoding="utf-8")
            ds = LiseorCFMDataset(
                man_p, cond_cfg=ConditioningConfig(), audio_cfg=AudioConfig.audiovae_48k(),
                is_train=True, preload_ram=True, short_crop_prob=0.0,
            )
            item0 = ds[0]
            self.assertEqual(item0["archetype_ids"][:10].tolist(), [0] * 10)
            self.assertEqual(item0["archetype_ids"][10:].tolist(), [3] * 10)
            # First 10 tokens must carry persona 0 embedding; last 10 tokens must carry persona 3 embedding!
            self.assertAlmostEqual(float(item0["speaker_embs"][0, 0]), 1.0, places=4)
            self.assertAlmostEqual(float(item0["speaker_embs"][15, 1]), 1.0, places=4)

        # 6. Acting energy_delta / pace_delta parsing + include_all_dialogues batching
        decs = _parse_decisions_json(json.dumps({"decisions": [{
            "block_id": "b_1", "speaker_id": "alice", "segment_kind": "dialogue",
            "emotion": "anger", "vocal_mode": "normal", "energy_delta": 0.55,
            "pace_delta": 1.07, "llm_confidence": 0.91, "rationale_fr": "Ordre sec."
        }]}))
        self.assertAlmostEqual(decs[0].energy_delta, 0.55, places=3)
        self.assertAlmostEqual(decs[0].pace_delta, 1.07, places=3)
        blks = [
            {"block_id": "b_0", "segment_kind": "narration", "confidence_band": "green", "text": "Calme."},
            {"block_id": "b_1", "segment_kind": "dialogue", "confidence_band": "green", "text": "Ouvre."},
        ]
        wins = build_escalation_windows(blks, target_bands=("red",), include_all_dialogues=True)
        self.assertEqual(len(wins), 1)
        self.assertEqual(wins[0].target_block_ids, ["b_1"])

    def test_studio_multi_persona_lock_glokta_and_cast_endpoint_cpu(self) -> None:
        from liseor_cfm.config import ARCHETYPE_NAMES
        from liseor_cfm.studio_server import _load_persona_bank_catalog, compile_studio_block_to_plan

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # 1. Verify _load_persona_bank_catalog loads speaker_bank + sibling persona_bank with narrator_neutral default
            emb0 = np.zeros(192, dtype=np.float32); emb0[0] = 1.0
            emb3 = np.zeros(192, dtype=np.float32); emb3[3] = 1.0
            emb8 = np.zeros(192, dtype=np.float32); emb8[8] = 1.0
            sb_p = td_p / "speaker_bank.json"
            sb_p.write_text(
                json.dumps({"reader_legacy": {"archetype": "narrator_deep_gravel", "archetype_id": 1, "lang": "fr", "embedding": emb0.tolist()}}),
                encoding="utf-8",
            )
            (td_p / "persona_bank.json").write_text(
                json.dumps({
                    "reader_narr": {"archetype": "narrator_neutral", "archetype_id": 0, "lang": "fr", "train_spans": 500, "embedding": emb0.tolist()},
                    "reader_vet": {"archetype": "male_veteran_gravel", "archetype_id": 3, "lang": "fr", "train_spans": 120, "embedding": emb3.tolist()},
                    "reader_fem": {"archetype": "female_contralto_smoky", "archetype_id": 8, "lang": "fr", "train_spans": 80, "embedding": emb8.tolist()},
                }),
                encoding="utf-8",
            )
            meta, emb_bank, cast = _load_persona_bank_catalog(sb_p)
            self.assertEqual(meta[0]["archetype"], "narrator_neutral")
            self.assertIn("male_veteran_gravel", emb_bank)
            self.assertIn("female_contralto_smoky", emb_bank)
            self.assertEqual(cast["narrator"].archetype, "narrator_neutral")

            # 2. Verify compile_studio_block_to_plan enforces Narrator Lock + Glokta Rule + dialogue persona routing
            backend = MockStudioBackend()
            dlg_blk = {
                "block_id": "b_0001", "index": 1, "segment_kind": "dialogue", "speaker_id": "captain",
                "text": "Tenez vos positions.", "tags": {"persona": "male_veteran_gravel", "emotion": "anger"},
            }
            nar_blk = {
                "block_id": "b_0000", "index": 0, "segment_kind": "narration", "speaker_id": "narrator",
                "text": "La pluie tombait.", "tags": {"persona": "male_veteran_gravel", "emotion": "neutral"},
            }
            mono_blk = {
                "block_id": "b_0002", "index": 2, "segment_kind": "internal_monologue", "speaker_id": "captain",
                "text": "Ils ne tiendront pas.", "tags": {"persona": "male_veteran_gravel", "vocal_mode": "shout"},
            }
            p_dlg = compile_studio_block_to_plan(dlg_blk, compiler=backend.compiler, cast=cast)
            p_nar = compile_studio_block_to_plan(nar_blk, compiler=backend.compiler, cast=cast)
            p_mono = compile_studio_block_to_plan(mono_blk, compiler=backend.compiler, cast=cast)
            arr_dlg = p_dlg.to_model_inputs(speaker_bank=emb_bank)
            arr_nar = p_nar.to_model_inputs(speaker_bank=emb_bank)
            arr_mono = p_mono.to_model_inputs(speaker_bank=emb_bank)
            self.assertTrue(np.all(arr_dlg["archetype_ids"] == ARCHETYPE_NAMES.index("male_veteran_gravel")))
            self.assertAlmostEqual(float(arr_dlg["speaker_embs"][0, 3]), 1.0, places=4)
            # Narration & internal_monologue MUST stay locked to narrator_neutral (arch=0, emb0)!
            self.assertTrue(np.all(arr_nar["archetype_ids"] == 0))
            self.assertAlmostEqual(float(arr_nar["speaker_embs"][0, 0]), 1.0, places=4)
            self.assertTrue(np.all(arr_mono["archetype_ids"] == 0))

            # 3. Verify POST /api/cast_persona updates ONLY dialogue blocks of that speaker & cache-busts
            proj_p = td_p / "proj.json"
            proj_p.write_text(
                json.dumps({
                    "title": "Persona Studio Test",
                    "characters": [{"id": "captain", "canonical_name": "Le Capitaine", "aliases": []}],
                    "blocks": [nar_blk, dlg_blk, mono_blk],
                }),
                encoding="utf-8",
            )
            server, _ = create_studio_server(proj_p, td_p / "cache", backend, host="127.0.0.1", port=0)
            port = server.server_address[1]
            th = threading.Thread(target=server.serve_forever, daemon=True)
            th.start()
            base = f"http://127.0.0.1:{port}"
            try:
                with urllib.request.urlopen(f"{base}/api/project") as r:
                    snap = json.loads(r.read().decode("utf-8"))
                    self.assertGreaterEqual(len(snap["available_personas"]), 6)

                req = urllib.request.Request(
                    f"{base}/api/cast_persona",
                    data=json.dumps({"speaker_id": "captain", "persona": "female_contralto_smoky"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req) as r:
                    res = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(res["updated_blocks"], 1)  # dialogue only, NOT internal_monologue or narration!

                with urllib.request.urlopen(f"{base}/api/project") as r:
                    snap2 = json.loads(r.read().decode("utf-8"))
                    by_id = {b["block_id"]: b for b in snap2["blocks"]}
                    self.assertEqual(by_id["b_0001"]["tags"]["persona"], "female_contralto_smoky")
                    self.assertEqual(by_id["b_0002"]["tags"]["persona"], "male_veteran_gravel")
                    self.assertEqual(snap2["characters"][0]["persona"], "female_contralto_smoky")

                # Reject assigning character persona to narrator
                bad_req = urllib.request.Request(
                    f"{base}/api/cast_persona",
                    data=json.dumps({"speaker_id": "narrator", "persona": "male_veteran_gravel"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(bad_req)
                self.assertEqual(ctx.exception.code, 400)
            finally:
                server.shutdown()
                server.server_close()

    def test_synthesize_energy_override_preserves_predicted_f0_and_roughness_cpu(self) -> None:
        import torch
        from liseor_cfm.config import ModelConfig
        from liseor_cfm.model import LiseorCFM

        torch.manual_seed(0)
        cfg = ModelConfig.tiny_audiovae_test(vocab_size=len(PhonemeVocab()))
        model = LiseorCFM(cfg).eval()
        # Bias prosody_predictor output away from 0.0 so zero-clamping is unambiguously caught
        with torch.no_grad():
            model.prosody_predictor.out_proj.bias.copy_(torch.tensor([-0.45, 0.10, 0.35]))

        L = 6
        base_inp = {
            "token_ids": torch.tensor([8, 9, 10, 11, 12, 13], dtype=torch.long),
            "archetype_ids": torch.full((L,), 3, dtype=torch.long),
            "segment_kind_ids": torch.ones(L, dtype=torch.long),
            "lang_ids": torch.zeros(L, dtype=torch.long),
        }
        out_none = model.synthesize(base_inp, nfe=2, seed=7)
        self.assertTrue(torch.allclose(out_none["prosody"], torch.zeros_like(out_none["prosody"])))

        # Passing ONLY energy_overrides must NOT zero-clamp F0 or roughness to 0.0!
        en_inp = dict(base_inp)
        en_inp["energy_overrides"] = torch.full((L,), 0.65, dtype=torch.float32)
        out_en = model.synthesize(en_inp, nfe=2, seed=7)
        self.assertTrue(torch.allclose(out_en["prosody"][..., 1], torch.full((1, L), 0.65), atol=1e-4))
        self.assertGreater(float(out_en["prosody"][..., 0].abs().mean()), 0.15)
        self.assertGreater(float(out_en["prosody"][..., 2].abs().mean()), 0.10)


if __name__ == "__main__":
    unittest.main()
