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


if __name__ == "__main__":
    unittest.main()
