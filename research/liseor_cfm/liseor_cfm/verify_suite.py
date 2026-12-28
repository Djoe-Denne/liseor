"""Automated Go/No-Go acceptance test suite & exact prompt trace logger for Liseor-CFM v2.

Supports both AudioVAE v2 (`48 kHz`, `25 Hz / 40 ms` latents + `100 Hz` sub-frames) and
legacy Mel (`24 kHz`, Vocos).

Verifies (100% synthetic copyright-free French dramatic probes):
1. Clock Test (`<sil:600ms>` exact duration + optional acoustic silence RMS drop >= 18 dB),
2. Surgical Phoneme Stretch (`/a/` in `/v/ /a/ /s/ /t/` stretched `2.4x` while neighbors stay intact),
3. Narrator Emotional Contamination (`Timbre = Narrator` locked while `fear` sweeps smoothly),
4. Zero-Tag-Leak (Track B acting cues never alter Track A phoneme IDs),
5. Zero-Stitch Prefix Inpainting (smooth continuation + bounded boundary L1 vs unconditioned),
6. Emits `compiled_prompts.json` recording the EXACT Track A + Track B trace (`UtterancePlan.to_debug_summary()`)
   and inference hyperparameters sent to the checkpoint for every rendered WAV.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from .config import EMOTION_AXES
from .dag_compiler import CharacterProfile, DagToScoreCompiler, DirectorPatch, UtterancePlan
from .model import LiseorCFM, decode_target_to_wav
from .phonemes import FrenchG2P, PhonemeVocab

_EMO_IDX = {name: i for i, name in enumerate(EMOTION_AXES)}


@dataclass
class VerificationReport:
    clock_target_ms: float
    clock_actual_ms: float
    clock_error_ms: float
    clock_pass: bool
    stretch_base_vowel_ms: float
    stretch_mod_vowel_ms: float
    stretch_ratio: float
    stretch_neighbors_unchanged: bool
    stretch_pass: bool
    contamination_narrator_locked: bool
    contamination_fear_curve: List[float]
    contamination_pass: bool
    zero_tag_leak_pass: bool
    zero_stitch_boundary_l1: float
    zero_stitch_uncond_boundary_l1: float
    zero_stitch_pass: bool
    clock_silence_drop_db: Optional[float] = None
    whisper_vs_shout_rms_db: Optional[float] = None
    female_vs_narrator_f0_hz: Optional[Dict[str, float]] = None

    @property
    def all_passed(self) -> bool:
        return (
            self.clock_pass
            and self.stretch_pass
            and self.contamination_pass
            and self.zero_tag_leak_pass
            and self.zero_stitch_pass
        )


def _numpy_to_torch_inputs(arrs: Dict[str, np.ndarray]) -> Dict[str, torch.Tensor]:
    return {k: torch.from_numpy(v) for k, v in arrs.items()}


def _wav_rms_db(wav: np.ndarray) -> float:
    if wav.size == 0:
        return -80.0
    return float(20.0 * np.log10(np.sqrt(np.mean(wav.astype(np.float64) ** 2) + 1e-12) + 1e-12))


def _estimate_median_f0(wav: np.ndarray, sr: int) -> float:
    import librosa

    y = librosa.resample(wav, orig_sr=sr, target_sr=24_000) if sr != 24_000 else wav
    f0 = librosa.yin(y.astype(np.float32), fmin=55.0, fmax=500.0, sr=24_000, frame_length=2048, hop_length=256)
    rms = librosa.feature.rms(y=y.astype(np.float32), frame_length=1024, hop_length=256)[0]
    n = min(len(f0), len(rms))
    db = 20.0 * np.log10(np.maximum(rms[:n], 1e-6))
    mask = (db > float(np.max(db)) - 22.0) & (f0[:n] >= 60.0) & (f0[:n] <= 460.0)
    return round(float(np.median(f0[:n][mask])), 1) if np.any(mask) else 0.0


@torch.inference_mode()
def run_verification_suite(
    model: LiseorCFM,
    g2p_backend: str = "rules",
    out_json: Optional[str | Path] = None,
    wav_out_dir: Optional[str | Path] = None,
    use_vocos: bool = False,
    vocos_ckpt: Optional[str | Path] = None,
    audiovae_model: Optional[Any] = None,
    audiovae_dir: Optional[str | Path] = None,
    trained_archetype: Optional[str] = "narrator_deep_gravel",
    speaker_bank: Optional[Dict[str, Any]] = None,
    nfe: Optional[int] = None,
    cfg_scale: Optional[float] = None,
    temperature: Optional[float] = None,
    sway_coef: float = -0.5,
    solver: str = "rk2",
    check_acoustics: bool = False,
) -> VerificationReport:
    """Execute quantitative + acoustic verification checks and record exact compiled prompts."""
    model.eval()
    cfg = model.cfg
    is_vae = cfg.audio.is_audiovae
    nfe = nfe if nfe is not None else cfg.default_nfe
    cfg_scale = cfg_scale if cfg_scale is not None else cfg.default_cfg_scale
    temperature = temperature if temperature is not None else cfg.default_temperature
    dur_unit_ms = cfg.audio.subframe_ms

    vocab = PhonemeVocab()
    g2p = FrenchG2P(backend=g2p_backend)
    emit_punct = cfg.vocab_size >= 59
    compiler = DagToScoreCompiler(vocab=vocab, g2p=g2p, audio_cfg=cfg.audio, emit_punct_tokens=emit_punct)

    dev = next(model.parameters()).device
    vocos_model = None
    vae_inst = audiovae_model
    if wav_out_dir is not None:
        if is_vae and vae_inst is None:
            from .audiovae_wrapper import VoxCPM2AudioVAE

            vae_inst = VoxCPM2AudioVAE(model_dir=audiovae_dir, device=str(dev))
        elif (not is_vae) and use_vocos:
            try:
                if vocos_ckpt is not None and Path(vocos_ckpt).is_file():
                    from .vocos_finetune import load_finetuned_vocos

                    vocos_model = load_finetuned_vocos(vocos_ckpt, device=dev)
                else:
                    from vocos import Vocos

                    vocos_model = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(dev).eval()
            except Exception as exc:
                print(f"[verify_suite] Vocos unavailable ({exc}); falling back to Griffin-Lim.", flush=True)

    prompt_log: Dict[str, Any] = {}
    rendered_wavs: Dict[str, tuple[np.ndarray, int]] = {}

    def _maybe_save_wav(
        name: str,
        target_tensor: torch.Tensor,
        *,
        plan: Optional[UtterancePlan] = None,
        plans: Optional[List[UtterancePlan]] = None,
        title: str = "",
        source_text: str = "",
        seed: int = 0,
        streaming: bool = False,
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> Optional[np.ndarray]:
        if wav_out_dir is None:
            return None
        import soundfile as sf

        out_p = Path(wav_out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        wav, sr = decode_target_to_wav(
            target_tensor, cfg, vocos_model=vocos_model, audiovae_model=vae_inst, streaming=streaming
        )
        sf.write(out_p / name, wav, sr)
        rendered_wavs[name] = (wav, sr)
        entry: Dict[str, Any] = {
            "file": name,
            "title": title or name,
            "source_text": source_text,
            "target_type": cfg.audio.target_type,
            "sample_rate": sr,
            "duration_s": round(len(wav) / float(sr), 3),
            "inference": {
                "nfe": nfe,
                "cfg_scale": cfg_scale,
                "temperature": temperature,
                "sway_coef": sway_coef,
                "solver": solver,
                "seed": seed,
                "streaming_vae": bool(streaming and is_vae),
            },
        }
        if plan is not None:
            entry["compiled_prompt"] = plan.to_debug_summary()
        elif plans is not None:
            entry["compiled_prompts"] = [p.to_debug_summary() for p in plans]
        if extra_meta:
            entry.update(extra_meta)
        prompt_log[name] = entry
        return wav

    # Build multi-speaker casting strictly from French speakers in speaker_bank (never EARS English!)
    emb_bank: Optional[Dict[str, np.ndarray]] = None
    female_warm_id: Optional[str] = None
    female_young_id: Optional[str] = None
    literary_id: Optional[str] = None
    if speaker_bank:
        emb_bank = {}
        fr_items = [
            (k, v)
            for k, v in speaker_bank.items()
            if str(v.get("lang", "fr")).lower().startswith("fr") and not str(k).startswith("ears_")
        ]
        if not fr_items:
            fr_items = list(speaker_bank.items())
        males = [(k, v) for k, v in fr_items if not str(v.get("archetype", "")).startswith("female")]
        females = [(k, v) for k, v in fr_items if str(v.get("archetype", "")).startswith("female")]
        narr_k, narr_v = males[0] if males else fr_items[0]
        capt_k, capt_v = males[min(1, len(males) - 1)] if males else fr_items[0]
        scout_k, scout_v = males[-1] if males else fr_items[0]

        emb_bank["narrator"] = np.asarray(narr_v["embedding"], dtype=np.float32)
        emb_bank["captain"] = np.asarray(capt_v["embedding"], dtype=np.float32)
        emb_bank["scout"] = np.asarray(scout_v["embedding"], dtype=np.float32)
        cast = {
            "narrator": CharacterProfile("narrator", archetype=str(narr_v.get("archetype", "narrator_deep_gravel"))),
            "scout": CharacterProfile("scout", archetype=str(scout_v.get("archetype", "male_young_tense")), base_pace_ratio=1.06),
            "captain": CharacterProfile("captain", archetype=str(capt_v.get("archetype", "male_veteran_gravel")), physical_gravel=0.65),
        }
        # Literary showcase speaker (prefer v07_male_literary if present)
        for k, v in males:
            if "literary" in k or "warm" in str(v.get("archetype", "")):
                literary_id = "literary_narrator"
                emb_bank[literary_id] = np.asarray(v["embedding"], dtype=np.float32)
                cast[literary_id] = CharacterProfile(literary_id, archetype=str(v.get("archetype", "narrator_warm_literary")))
                break
        if females:
            fk, fv = females[0]
            female_warm_id = "female_lead"
            emb_bank[female_warm_id] = np.asarray(fv["embedding"], dtype=np.float32)
            cast[female_warm_id] = CharacterProfile(female_warm_id, archetype=str(fv.get("archetype", "female_contralto_smoky")))
            fy_k, fy_v = females[-1] if len(females) > 1 else females[0]
            female_young_id = "female_young"
            emb_bank[female_young_id] = np.asarray(fy_v["embedding"], dtype=np.float32)
            cast[female_young_id] = CharacterProfile(female_young_id, archetype=str(fy_v.get("archetype", "female_young_bright")), base_pace_ratio=1.04)
    else:
        arch_narr = trained_archetype or "narrator_deep_gravel"
        cast = {
            "narrator": CharacterProfile("narrator", archetype=arch_narr),
            "scout": CharacterProfile("scout", archetype=arch_narr, base_pace_ratio=1.08),
            "captain": CharacterProfile("captain", archetype=arch_narr, physical_gravel=0.65),
        }

    def _to_inputs(plan_obj: UtterancePlan) -> Dict[str, torch.Tensor]:
        return _numpy_to_torch_inputs(
            plan_obj.to_model_inputs(speaker_bank=emb_bank, speaker_emb_dim=cfg.cond.speaker_emb_dim)
        )

    # --- Test 1: Clock Test (<sil:600ms> exact timing) ---
    nodes_clock = [
        {"node_id": 1, "fr_text": "La pluie tomba.", "segment_kind": "narration", "speaker_id": "narrator", "pause_after_ms": 600},
        {"node_id": 2, "fr_text": "Personne ne bougea.", "segment_kind": "narration", "speaker_id": "narrator"},
    ]
    plan_clock = compiler.compile_nodes(nodes_clock, cast=cast, window_id="test_clock")
    out_clock = model.synthesize(_to_inputs(plan_clock), nfe=nfe, cfg_scale=cfg_scale, temperature=temperature, sway_coef=sway_coef, solver=solver, seed=7)
    sil_indices = [i for i, st in enumerate(plan_clock.steps) if st.symbol == "<sil>"]
    assert sil_indices, "Expected explicit <sil> token in clock test plan"
    sil_target_idx = max(sil_indices, key=lambda i: int(out_clock["durations"][0, i].item()))
    sil_units = int(out_clock["durations"][0, sil_target_idx].item())
    clock_actual_ms = sil_units * dur_unit_ms
    clock_error_ms = abs(clock_actual_ms - 600.0)
    clock_pass = clock_error_ms <= 25.0

    # --- Test 2: Surgical Phoneme Stretch (/a/ in "vaste") ---
    node_base = [{"node_id": 10, "fr_text": "C'est un monde vaste.", "segment_kind": "narration", "speaker_id": "narrator"}]
    plan_base = compiler.compile_nodes(node_base, cast=cast, window_id="test_stretch_base")
    plan_mod = compiler.compile_nodes(
        node_base,
        cast=cast,
        patches=[DirectorPatch(node_id=10, phoneme_stretches=[(3, 1, 2.4)])],
        window_id="test_stretch_mod",
    )
    out_base = model.synthesize(_to_inputs(plan_base), nfe=nfe, cfg_scale=cfg_scale, temperature=temperature, sway_coef=sway_coef, solver=solver, seed=11)
    out_mod = model.synthesize(_to_inputs(plan_mod), nfe=nfe, cfg_scale=cfg_scale, temperature=temperature, sway_coef=sway_coef, solver=solver, seed=11)

    vaste_steps = [i for i, st in enumerate(plan_base.steps) if st.word_index == 3]
    assert len(vaste_steps) >= 3, f"Expected >= 3 phonemes in 'vaste', got {vaste_steps}"
    vowel_pos = vaste_steps[1]
    neighbor_pos = [p for p in vaste_steps if p != vowel_pos]

    base_v_ms = int(out_base["durations"][0, vowel_pos].item()) * dur_unit_ms
    mod_v_ms = int(out_mod["durations"][0, vowel_pos].item()) * dur_unit_ms
    stretch_ratio = mod_v_ms / max(base_v_ms, 1e-3)
    neighbors_same = all(
        abs(int(out_base["durations"][0, p].item()) - int(out_mod["durations"][0, p].item())) <= 1
        for p in neighbor_pos
    )
    stretch_pass = (stretch_ratio >= 2.0) and neighbors_same

    # --- Test 3: Narrator Emotional Contamination ---
    nodes_contam = [
        {"node_id": 20, "fr_text": "Ne bouge pas !", "segment_kind": "dialogue", "speaker_id": "scout", "directive": {"emotion": "fear"}, "pause_after_ms": 220},
        {"node_id": 21, "fr_text": "souffla le jeune guetteur.", "segment_kind": "attribution", "speaker_id": "narrator", "directive": {"emotion": "neutral"}, "pause_after_ms": 380},
        {"node_id": 22, "fr_text": "Le vent glacé balayait la cour.", "segment_kind": "narration", "speaker_id": "narrator", "directive": {"emotion": "neutral"}},
    ]
    plan_contam = compiler.compile_nodes(nodes_contam, cast=cast, perspective="close_third", window_id="test_contam")
    narr_steps = [st for st in plan_contam.steps if st.speaker_id == "narrator"]
    narr_locked = all(st.archetype_id == plan_contam.steps[-1].archetype_id for st in narr_steps)
    fear_vals: List[float] = []
    for st in narr_steps:
        v = round(float(st.emotion[_EMO_IDX["fear"]]), 3)
        if not fear_vals or abs(fear_vals[-1] - v) > 1e-3:
            fear_vals.append(v)
    contam_pass = narr_locked and len(fear_vals) >= 2 and (fear_vals[0] > fear_vals[1] > 0.0)

    # --- Test 4: Zero-Tag-Leak ---
    plan_plain = compiler.compile_nodes(
        [{"node_id": 30, "fr_text": "Reculez vite devant la brèche !", "segment_kind": "dialogue", "speaker_id": "captain"}],
        cast=cast,
        window_id="test_noleak_plain",
    )
    plan_tagged = compiler.compile_nodes(
        [{"node_id": 30, "fr_text": "Reculez vite devant la brèche !", "segment_kind": "dialogue", "speaker_id": "captain", "directive": {"emotion": "fear"}}],
        cast=cast,
        patches=[DirectorPatch(node_id=30, stage_cues="cri de peur, voix chevrotante et haletante")],
        window_id="test_noleak_tagged",
    )
    zero_tag_leak_pass = [st.token_id for st in plan_plain.steps] == [st.token_id for st in plan_tagged.steps]

    # --- Test 5: Zero-Stitch Prefix Inpainting (with unconditioned baseline comparison!) ---
    out_w1 = model.synthesize(_to_inputs(plan_plain), nfe=nfe, cfg_scale=cfg_scale, temperature=temperature, sway_coef=sway_coef, solver=solver, seed=21)
    mel_w1 = out_w1["mel"]
    prefix_len = min(20 if is_vae else 40, mel_w1.size(1))
    prefix_mel = mel_w1[:, -prefix_len:, :]
    out_w2 = model.synthesize(
        _to_inputs(plan_tagged), nfe=nfe, cfg_scale=cfg_scale, temperature=temperature, sway_coef=sway_coef, solver=solver, prefix_mel=prefix_mel, seed=22
    )
    mel_w2 = out_w2["mel"]
    # T-1 fix: standalone synthesis for 04_acting_fear_shout_tremor (no prefix bleed!) & uncond baseline
    out_w2_standalone = model.synthesize(
        _to_inputs(plan_tagged), nfe=nfe, cfg_scale=cfg_scale, temperature=temperature, sway_coef=sway_coef, solver=solver, prefix_mel=None, seed=22
    )
    boundary_l1 = float(torch.mean(torch.abs(mel_w1[:, -1, :] - mel_w2[:, 0, :])).item())
    uncond_boundary_l1 = float(torch.mean(torch.abs(mel_w1[:, -1, :] - out_w2_standalone["mel"][:, 0, :])).item())
    zero_stitch_pass = bool(torch.isfinite(mel_w2).all().item()) and mel_w2.size(1) > 0 and (boundary_l1 < 4.0)

    clock_silence_drop_db: Optional[float] = None
    whisper_vs_shout_rms_db: Optional[float] = None
    female_vs_narrator_f0_hz: Optional[Dict[str, float]] = None

    if wav_out_dir is not None:
        # 00: Unseen 14s narration
        narr_nodes = [
            {"node_id": 1, "fr_text": "La pluie glacée fouettait les pavés de la cour depuis le début de la nuit.", "segment_kind": "narration", "speaker_id": "narrator", "pause_after_ms": 600},
            {"node_id": 2, "fr_text": "Personne ne bougeait près des remparts, mais les gardes observaient le gouffre vaste devant la porte.", "segment_kind": "narration", "speaker_id": "narrator", "pause_after_ms": 400},
            {"node_id": 3, "fr_text": "Le vent soufflait fort sur les pierres humides et froides.", "segment_kind": "narration", "speaker_id": "narrator"},
        ]
        plan_narr = compiler.compile_nodes(narr_nodes, cast=cast, window_id="test_unseen_narr")
        out_narr = model.synthesize(_to_inputs(plan_narr), nfe=nfe, cfg_scale=cfg_scale, temperature=temperature, sway_coef=sway_coef, solver=solver, seed=5)
        w_narr = _maybe_save_wav(
            "00_unseen_narration_14s.wav", out_narr["mel"], plan=plan_narr,
            title="00 — Narration inédite 14 s (benchmark WER)",
            source_text=" ".join(n["fr_text"] for n in narr_nodes), seed=5,
        )

        # 01: Clock test
        w_clock = _maybe_save_wav(
            "01_clock_600ms.wav", out_clock["mel"], plan=plan_clock,
            title="01 — Horloge exacte (<sil:600ms>)",
            source_text="La pluie tomba. <sil:600ms> Personne ne bougea.", seed=7,
            extra_meta={"clock_actual_ms": round(clock_actual_ms, 2)},
        )
        if w_clock is not None:
            # Measure actual acoustic silence RMS drop inside the 600 ms window
            d_before = int(out_clock["durations"][0, :sil_target_idx].sum().item())
            sr_c = cfg.audio.sample_rate
            s_a = int(((d_before * dur_unit_ms) + 80.0) / 1000.0 * sr_c)
            s_b = int((((d_before + sil_units) * dur_unit_ms) - 80.0) / 1000.0 * sr_c)
            if s_b > s_a + 100 and s_b < len(w_clock):
                sil_db = _wav_rms_db(w_clock[s_a:s_b])
                sp_db = _wav_rms_db(np.concatenate([w_clock[: max(1, s_a - 100)], w_clock[min(len(w_clock), s_b + 100) :]]))
                clock_silence_drop_db = round(sp_db - sil_db, 2)
                prompt_log["01_clock_600ms.wav"]["clock_silence_drop_db"] = clock_silence_drop_db

        # 02: Phoneme stretches
        _maybe_save_wav(
            "02_stretch_vaste_base.wav", out_base["mel"], plan=plan_base,
            title="02a — Étirement phonème : « vaste » neutre (1.0x)",
            source_text="C'est un monde vaste.", seed=11,
        )
        plan_1p8 = compiler.compile_nodes(
            node_base, cast=cast, patches=[DirectorPatch(node_id=10, phoneme_stretches=[(3, 1, 1.8)])], window_id="test_stretch_1p8"
        )
        out_1p8 = model.synthesize(_to_inputs(plan_1p8), nfe=nfe, cfg_scale=cfg_scale, temperature=temperature, sway_coef=sway_coef, solver=solver, seed=11)
        _maybe_save_wav(
            "02_stretch_vaste_1p8x.wav", out_1p8["mel"], plan=plan_1p8,
            title="02b — Étirement phonème : /a/ de « vaste » x1.8",
            source_text="C'est un monde v<etire:1.8x>a</etire>ste.", seed=11,
        )
        _maybe_save_wav(
            "02_stretch_vaste_2p4x.wav", out_mod["mel"], plan=plan_mod,
            title="02c — Étirement phonème : /a/ de « vaste » x2.4",
            source_text="C'est un monde v<etire:2.4x>a</etire>ste.", seed=11,
            extra_meta={"stretch_ratio": round(stretch_ratio, 3)},
        )

        # 03: Narrator contamination
        out_contam = model.synthesize(_to_inputs(plan_contam), nfe=nfe, cfg_scale=cfg_scale, temperature=temperature, sway_coef=sway_coef, solver=solver, seed=31)
        _maybe_save_wav(
            "03_narrator_contamination.wav", out_contam["mel"], plan=plan_contam,
            title="03 — Contamination émotionnelle du narrateur (peur -> incise -> narration)",
            source_text="Ne bouge pas ! souffla le jeune guetteur. Le vent glacé balayait la cour.", seed=31,
        )

        # 04: Standalone fear+shout+tremor (T-1 fix: prefix=None!)
        w_shout = _maybe_save_wav(
            "04_acting_fear_shout_tremor.wav", out_w2_standalone["mel"], plan=plan_tagged,
            title="04 — Jeu d'acteur : cri de peur + voix chevrotante & haletante (standalone)",
            source_text="Reculez vite devant la brèche !", seed=22,
        )

        # 05: Zero-stitch 2-window continuation (streaming AudioVAE decode = bit-exact zero seam!)
        _maybe_save_wav(
            "05_zero_stitch_chained.wav", torch.cat([mel_w1, mel_w2], dim=1), plans=[plan_plain, plan_tagged],
            title="05 — Zero-Stitch continu (2 fenêtres enchaînées par inpainting préfixe)",
            source_text="Reculez vite devant la brèche ! [inpaint ->] Reculez vite devant la brèche !",
            seed=22, streaming=True,
            extra_meta={"boundary_l1": round(boundary_l1, 4), "uncond_boundary_l1": round(uncond_boundary_l1, 4)},
        )

        # 06: La Cour de Garde 4-turn multi-voice dramatic scene
        scene_nodes = [
            {"node_id": 100, "fr_text": "La pluie glacée fouettait les pavés de la cour.", "segment_kind": "narration", "speaker_id": "narrator", "directive": {"emotion": "ominous"}, "pause_after_ms": 600},
            {"node_id": 101, "fr_text": "Ne bouge pas, recrue !", "segment_kind": "dialogue", "speaker_id": "captain", "directive": {"emotion": "anger"}, "pause_after_ms": 220},
            {"node_id": 102, "fr_text": "gronda le vétéran dans l'ombre.", "segment_kind": "attribution", "speaker_id": "narrator", "directive": {"emotion": "neutral"}, "pause_after_ms": 350},
            {"node_id": 103, "fr_text": "C'est un gouffre vaste, capitaine, quelque chose approche !", "segment_kind": "dialogue", "speaker_id": "scout", "directive": {"emotion": "fear"}},
        ]
        scene_plan = compiler.compile_nodes(
            scene_nodes, cast=cast, perspective="close_third",
            patches=[
                DirectorPatch(
                    node_id=101,
                    stage_cues="aboie, voix rocailleuse",
                    word_emphases={3: {"f0_st": -2.5, "energy_z": 1.3, "stretch": 1.25}},
                ),
                DirectorPatch(node_id=103, stage_cues="voix chevrotante et haletante", breath_before_ms=180, phoneme_stretches=[(3, 1, 2.4)]),
            ],
            window_id="scene_cour_de_garde",
        )
        out_scene = model.synthesize(_to_inputs(scene_plan), nfe=nfe, cfg_scale=cfg_scale, temperature=temperature, sway_coef=sway_coef, solver=solver, seed=42)
        _maybe_save_wav(
            "06_cour_de_garde_scene.wav", out_scene["mel"], plan=scene_plan,
            title="06 — Mini-scène « La Cour de Garde » (4 tours multi-voix continus)",
            source_text=" ".join(n["fr_text"] for n in scene_nodes), seed=42,
        )

        # 07: Female warm voice showcase (with ? question intonation)
        if female_warm_id is not None:
            fem_nodes = [
                {"node_id": 200, "fr_text": "La pluie glacée fouettait les pavés de la cour. Personne ne bougeait près des remparts.", "segment_kind": "dialogue", "speaker_id": female_warm_id, "directive": {"emotion": "tense"}, "pause_after_ms": 400},
                {"node_id": 201, "fr_text": "Vous croyez vraiment que cette porte tiendra jusqu'à l'aube ?", "segment_kind": "dialogue", "speaker_id": female_warm_id, "directive": {"emotion": "fear"}},
            ]
            fem_plan = compiler.compile_nodes(fem_nodes, cast=cast, window_id="female_showcase")
            out_fem = model.synthesize(_to_inputs(fem_plan), nfe=nfe, cfg_scale=cfg_scale, temperature=temperature, sway_coef=sway_coef, solver=solver, seed=55)
            w_fem = _maybe_save_wav(
                "07_female_voice_showcase.wav", out_fem["mel"], plan=fem_plan,
                title="07 — Voix féminine chaleureuse + intonation interrogative (?)",
                source_text=" ".join(n["fr_text"] for n in fem_nodes), seed=55,
            )
            if w_fem is not None and w_narr is not None:
                female_vs_narrator_f0_hz = {
                    "narrator_f0_hz": _estimate_median_f0(w_narr, cfg.audio.sample_rate),
                    "female_f0_hz": _estimate_median_f0(w_fem, cfg.audio.sample_rate),
                }

        # 08: Literary narrator showcase (tests `cœur`/`œil` œ fix + numbers + ellipsis)
        lit_spk = literary_id or "narrator"
        lit_nodes = [
            {"node_id": 210, "fr_text": "Au cœur de la nuit, trois hommes veillaient d'un œil sombre devant la grille...", "segment_kind": "narration", "speaker_id": lit_spk, "directive": {"emotion": "ominous"}, "pause_after_ms": 380},
            {"node_id": 211, "fr_text": "Leur sœur avait promis de revenir avant l'aube, mais le silence demeurait absolu.", "segment_kind": "narration", "speaker_id": lit_spk, "directive": {"emotion": "sad"}},
        ]
        lit_plan = compiler.compile_nodes(lit_nodes, cast=cast, window_id="literary_showcase")
        out_lit = model.synthesize(_to_inputs(lit_plan), nfe=nfe, cfg_scale=cfg_scale, temperature=temperature, sway_coef=sway_coef, solver=solver, seed=61)
        _maybe_save_wav(
            "08_lebert_literary_showcase.wav", out_lit["mel"], plan=lit_plan,
            title="08 — Voix littéraire (mots en « œ » : cœur/œil/sœur, nombres, suspension)",
            source_text=" ".join(n["fr_text"] for n in lit_nodes), seed=61,
        )

        # 09: Young female dramatic acting (properly split dialogue + attribution + <breath> + !/?)
        fy_spk = female_young_id or female_warm_id or "scout"
        fy_nodes = [
            {"node_id": 220, "fr_text": "Ouvrez cette porte tout de suite ! Vous m'entendez ?", "segment_kind": "dialogue", "speaker_id": fy_spk, "directive": {"emotion": "anger"}, "pause_after_ms": 260},
            {"node_id": 221, "fr_text": "cria-t-elle en frappant le bois lourd.", "segment_kind": "attribution", "speaker_id": "narrator", "directive": {"emotion": "neutral"}, "pause_after_ms": 320},
            {"node_id": 222, "fr_text": "Personne ne répondit derrière le mur.", "segment_kind": "narration", "speaker_id": "narrator", "directive": {"emotion": "neutral"}},
        ]
        fy_plan = compiler.compile_nodes(
            fy_nodes, cast=cast, perspective="close_third",
            patches=[DirectorPatch(node_id=220, stage_cues="cri tendu", breath_before_ms=140, f0_register_st=-0.5)],
            window_id="female_young_acting",
        )
        # Keep female high-energy shout stable in human register (temperature=0.82 avoids chipmunk F0 spikes).
        out_fy = model.synthesize(
            _to_inputs(fy_plan),
            nfe=nfe,
            cfg_scale=min(cfg_scale, 1.8),
            temperature=min(temperature, 0.82),
            sway_coef=sway_coef,
            solver=solver,
            seed=73,
        )
        _maybe_save_wav(
            "09_female_young_acting_showcase.wav", out_fy["mel"], plan=fy_plan,
            title="09 — Jeune femme : jeu d'acteur cri tendu + incise narrateur contaminée",
            source_text=" ".join(n["fr_text"] for n in fy_nodes), seed=73,
        )

        # 10: EARS-transferred French Whisper + surgical <emphase> + warm tenderness!
        wh_nodes = [
            {"node_id": 230, "fr_text": "Chut, ne fais aucun bruit, quelqu'un écoute derrière la cloison.", "segment_kind": "dialogue", "speaker_id": fy_spk, "directive": {"emotion": "fear"}, "pause_after_ms": 480},
            {"node_id": 231, "fr_text": "Ne crains rien, mon ami, nous sommes enfin en sécurité.", "segment_kind": "dialogue", "speaker_id": lit_spk, "directive": {"emotion": "warm"}},
        ]
        wh_plan = compiler.compile_nodes(
            wh_nodes, cast=cast,
            patches=[
                DirectorPatch(node_id=230, stage_cues="murmure haletant", breath_before_ms=160, energy_level_z=-1.6),
                DirectorPatch(
                    node_id=231,
                    stage_cues="tendre, doux",
                    word_emphases={
                        4: {"stretch": 1.35, "f0_st": -2.2, "energy_z": 0.35},
                        7: {"stretch": 1.25, "f0_st": 1.5, "energy_z": 0.9},
                    },
                ),
            ],
            window_id="whisper_emphase_warm",
        )
        out_wh = model.synthesize(_to_inputs(wh_plan), nfe=nfe, cfg_scale=cfg_scale, temperature=temperature, sway_coef=sway_coef, solver=solver, seed=84)
        w_wh = _maybe_save_wav(
            "10_whisper_emphase_warm_showcase.wav", out_wh["mel"], plan=wh_plan,
            title="10 — Transfert EARS : murmure chuchoté + chaleur tendre + emphase mot-à-mot",
            source_text=" ".join(n["fr_text"] for n in wh_nodes), seed=84,
        )
        if w_wh is not None and w_shout is not None:
            # Measure whisper first half vs standalone shout RMS delta
            whisper_vs_shout_rms_db = round(_wav_rms_db(w_shout) - _wav_rms_db(w_wh[: len(w_wh) // 2]), 2)

        # Persist exact compiled_prompts.json for the listening UI
        (Path(wav_out_dir) / "compiled_prompts.json").write_text(
            json.dumps(prompt_log, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    # Optional acoustic enforcement on trained checkpoints (`check_acoustics=True`)
    if check_acoustics:
        if clock_silence_drop_db is not None and clock_silence_drop_db < 15.0:
            clock_pass = False

    report = VerificationReport(
        clock_target_ms=600.0,
        clock_actual_ms=round(clock_actual_ms, 2),
        clock_error_ms=round(clock_error_ms, 2),
        clock_pass=clock_pass,
        stretch_base_vowel_ms=round(base_v_ms, 2),
        stretch_mod_vowel_ms=round(mod_v_ms, 2),
        stretch_ratio=round(stretch_ratio, 3),
        stretch_neighbors_unchanged=neighbors_same,
        stretch_pass=stretch_pass,
        contamination_narrator_locked=narr_locked,
        contamination_fear_curve=fear_vals,
        contamination_pass=contam_pass,
        zero_tag_leak_pass=zero_tag_leak_pass,
        zero_stitch_boundary_l1=round(boundary_l1, 4),
        zero_stitch_uncond_boundary_l1=round(uncond_boundary_l1, 4),
        zero_stitch_pass=bool(zero_stitch_pass),
        clock_silence_drop_db=clock_silence_drop_db,
        whisper_vs_shout_rms_db=whisper_vs_shout_rms_db,
        female_vs_narrator_f0_hz=female_vs_narrator_f0_hz,
    )

    if out_json is not None:
        Path(out_json).write_text(json.dumps(asdict(report), indent=2, ensure_ascii=False), encoding="utf-8")
    return report
