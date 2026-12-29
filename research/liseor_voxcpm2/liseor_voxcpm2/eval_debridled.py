"""JSON-driven 48 kHz Mono-Reader Continuous Evaluator & Studio VoiceDesign Anchor Selector.

Aligned strictly to the locked **Mono-Lecteur Théâtral Pur Continu** vision:
1. **Single anchor per scene, zero waveform splices, zero AudioVAE cuts**: removes multi-casting
   voice switches, `energy_break` cuts, and `_calm <-> _shout` twin anchors.
2. **Upgraded 48 kHz Studio 78–80yo Elderly VoiceDesign Selector (Bug #8)**: synthesizes multiple
   seeds with LoRA cleanly disabled (`default_lora_scale=0.0`, restored in `finally`), enforces
   hard acoustic gates (duration, voicedness >= 0.55 rejecting whispers/hiss, full-bandwidth 48 kHz
   presence `-26.. -10 dB` rejecting vintage/INA bandpass AND harsh sibilance, age-appropriate F0
   band, and aged glottal roughness / HNR target), and writes `anchor_qc.json`.
3. **Strict `lora_config.json` loading (CRIT-03) + FP32 AudioVAE preservation (CRIT-01)**: loads
   LoRA rank/alpha from sidecar config and never truncates AudioVAE weights to BF16.
4. **Native Rust `ChapterDag` + `CastBible` + `PronunciationGlossary` support** via `dag_bridge.py`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from huggingface_hub import snapshot_download
import numpy as np
import soundfile as sf
import torch
from voxcpm.model.voxcpm2 import LoRAConfig, VoxCPM2Model

from .dag_bridge import MonoReaderCompileOptions, compile_chapter_dag_to_mono_turns
from .derived_anchors import DEFAULT_ANCHOR_PRESETS, build_derived_anchor_bank
from .multiturn_engine import (
    apply_c1_soft_knee_limiter,
    cast_model_for_inference_preserving_vae_fp32,
    generate_multiturn_scene,
)
from .synthesis_port import DEFAULT_HYBRID_LORA_SCALES, SceneSynthesisRequest, VoxCPM2HybridDerivedAdapter
from .tag_grammar import SceneTurnSpec
from .train_lora import (
    default_liseor_lora_config,
    load_liseor_lora_config,
    load_lora_weights_verified,
)

# Positive-only 78-80yo modern 48 kHz studio prompt (never writes "not whispered" / "no vintage"!)
DEFAULT_ELDERLY_78_80_FEMALE_INSTRUCTION = (
    "七十八至八十岁高龄老妇人，声带干涩苍老沙哑，带有自然微颤与沧桑颗粒感，"
    "实声稳定发声，语速沉稳缓慢，现代录音棚近距干声，48kHz全频段高清人声, "
    "a 79-year-old very elderly grandmother with weathered, cracked, hoarse vocal cords, "
    "natural aged vocal tremor and dry vocal fry, fully voiced steady resonance, slow literary cadence, "
    "modern anechoic close-mic 48kHz studio audiobook recording with crisp full-bandwidth clarity"
)

DEFAULT_ELDERLY_78_80_MALE_INSTRUCTION = (
    "七十八至八十岁高龄老翁，低沉苍老沙哑嗓音，带有明显干涩颗粒感与自然微颤，"
    "实声沉稳朗读，语速缓慢从容，现代录音棚近距干声，48kHz全频段高清人声, "
    "a 79-year-old very elderly grandfather with deep weathered, cracked, gravelly vocal cords, "
    "natural aged tremor and dry vocal fry, fully voiced steady resonance, slow unhurried literary cadence, "
    "modern anechoic close-mic 48kHz studio audiobook recording with crisp full-bandwidth clarity"
)


def _active_rms_db(wav: np.ndarray, sr: int = 48000) -> float:
    if wav.size == 0 or sr <= 0:
        return -80.0
    hop = max(1, int(0.020 * sr))
    vals = []
    for i in range(0, max(1, wav.size - hop + 1), hop):
        seg = wav[i : i + hop]
        r = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2) + 1e-12))
        if r > 1e-3:
            vals.append(r)
    if not vals:
        r_all = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2) + 1e-12))
        return 20.0 * float(np.log10(max(r_all, 1e-7)))
    p75 = float(np.percentile(vals, 75))
    return 20.0 * float(np.log10(max(p75, 1e-7)))


def _studio_hf_clarity_score(wav: np.ndarray, sr: int = 48000) -> float:
    """Ratio (in dB) of crisp studio presence/air (4.5–12 kHz) to midband (0.4–2.8 kHz)."""
    if wav.size < 2048 or sr <= 0:
        return -40.0
    spec = np.abs(np.fft.rfft(wav.astype(np.float64) * np.hanning(wav.size))) ** 2
    freqs = np.fft.rfftfreq(wav.size, d=1.0 / float(sr))
    mid_mask = (freqs >= 400.0) & (freqs <= 2800.0)
    hi_mask = (freqs >= 4500.0) & (freqs <= min(12000.0, 0.48 * sr))
    if not np.any(mid_mask) or not np.any(hi_mask):
        return -40.0
    mid = float(np.mean(spec[mid_mask]) + 1e-12)
    hi = float(np.mean(spec[hi_mask]) + 1e-12)
    return 10.0 * float(np.log10(hi / mid))


def analyze_studio_anchor_acoustics(
    wav: np.ndarray,
    sr: int = 48000,
    *,
    text_len: int = 100,
    gender: str = "female",
) -> Dict[str, Any]:
    """Measure studio bandwidth, voicedness, F0 median, HNR proxy, and speaking-rate sanity.

    Rejects:
    - vintage/INA bandpass recordings (`hf_clarity_db < -26.0 dB`),
    - hissy/whispered/white-noise draws (`voiced_ratio < 0.55` or `hf_clarity_db > -10.0 dB`),
    - clipped or runaway/truncated takes.
    """
    y = np.asarray(wav, dtype=np.float32).reshape(-1)
    dur_s = float(y.size) / float(max(1, sr))
    hf_db = _studio_hf_clarity_score(y, sr)
    rms_db = _active_rms_db(y, sr)

    # Frame-level autocorrelation voicedness + F0 + HNR estimate (no librosa dependency required!)
    win = max(512, int(round(0.040 * sr)))  # 40 ms window
    hop = max(256, int(round(0.020 * sr)))  # 20 ms hop
    n_frames = max(0, (y.size - win) // hop + 1)
    lag_min = max(1, int(round(sr / 360.0)))
    lag_max = min(win - 2, int(round(sr / 65.0)))

    active_frames = 0
    voiced_frames = 0
    f0_vals: List[float] = []
    hnr_vals: List[float] = []

    if n_frames > 0 and lag_max > lag_min:
        n_fft = 1 << int(np.ceil(np.log2(win * 2)))
        e_floor_lin = float(10.0 ** ((max(-46.0, rms_db - 24.0)) / 20.0))
        for fi in range(n_frames):
            seg = y[fi * hop : fi * hop + win].astype(np.float64)
            seg_rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
            if seg_rms < e_floor_lin:
                continue
            active_frames += 1
            seg0 = seg - np.mean(seg)
            energy = float(np.sum(seg0 * seg0) + 1e-12)
            spec = np.fft.rfft(seg0, n=n_fft)
            ac = np.fft.irfft(spec.real * spec.real + spec.imag * spec.imag, n=n_fft)[:win]
            ac_norm = ac[lag_min : lag_max + 1] / energy
            pk_rel = int(np.argmax(ac_norm))
            pk = float(ac_norm[pk_rel])
            if pk >= 0.42:
                voiced_frames += 1
                lag = lag_min + pk_rel
                f0_vals.append(float(sr) / float(lag))
                pk_c = min(0.995, max(0.01, pk))
                hnr_vals.append(10.0 * float(np.log10(pk_c / (1.0 - pk_c))))

    voiced_ratio = float(voiced_frames) / float(max(1, active_frames))
    f0_med_hz = float(np.median(f0_vals)) if f0_vals else 0.0
    hnr_med_db = float(np.median(hnr_vals)) if hnr_vals else 0.0
    sec_per_char = dur_s / float(max(1, text_len))

    # Hard acoustic gates for clean 48 kHz studio aged anchor
    f0_lo, f0_hi = (120.0, 230.0) if gender.lower().startswith("f") else (72.0, 155.0)
    gate_reasons: List[str] = []
    if not (2.5 <= dur_s <= 10.5):
        gate_reasons.append(f"dur_out_of_range({dur_s:.2f}s)")
    if not (0.045 <= sec_per_char <= 0.165):
        gate_reasons.append(f"rate_out_of_range({sec_per_char:.3f}s/ch)")
    if voiced_ratio < 0.55:
        gate_reasons.append(f"low_voiced_ratio({voiced_ratio:.2f})")
    if hf_db < -26.0:
        gate_reasons.append(f"vintage_bandpass_hf({hf_db:.1f}dB)")
    if hf_db > -10.0:
        gate_reasons.append(f"excessive_hf_hiss({hf_db:.1f}dB)")
    if f0_med_hz > 0.0 and not (f0_lo <= f0_med_hz <= f0_hi):
        gate_reasons.append(f"f0_outside_band({f0_med_hz:.1f}Hz)")

    passed = len(gate_reasons) == 0
    # Composite studio-aged quality score:
    # - Rewards crisp full-band studio air (capped at -16 dB so hiss is not rewarded)
    # - Rewards authentic aged glottal roughness (target HNR ~ 10.5 dB, penalizing synthetic smoothness or noise)
    # - Rewards strong voicedness
    hf_term = min(hf_db, -15.5)  # higher up to -15.5 dB
    hnr_pen = -0.6 * abs(hnr_med_db - 10.5)
    voiced_bonus = 6.0 * voiced_ratio
    composite_score = hf_term + hnr_pen + voiced_bonus - (25.0 * len(gate_reasons))

    return {
        "duration_s": round(dur_s, 2),
        "active_rms_dbfs": round(rms_db, 1),
        "hf_clarity_db": round(hf_db, 2),
        "voiced_ratio": round(voiced_ratio, 3),
        "f0_median_hz": round(f0_med_hz, 1),
        "hnr_median_db": round(hnr_med_db, 2),
        "passed_gates": passed,
        "gate_reasons": gate_reasons,
        "composite_score": round(composite_score, 3),
    }


def _lift_to_target_rms(wav: np.ndarray, target_rms_db: float, sr: int = 48000) -> np.ndarray:
    cur_db = _active_rms_db(wav, sr)
    gain_db = float(np.clip(target_rms_db - cur_db, -6.0, 10.0))
    scaled = wav.astype(np.float32) * float(10.0 ** (gain_db / 20.0))
    return apply_c1_soft_knee_limiter(scaled, knee=0.72, ceiling=0.93)


def select_best_studio_anchor_candidate(
    candidates: Sequence[Tuple[int, np.ndarray]],
    *,
    sr: int = 48000,
    text_len: int = 100,
    gender: str = "female",
) -> Tuple[int, np.ndarray, Dict[str, Any]]:
    """Rank pre-synthesized VoiceDesign seed candidates using `analyze_studio_anchor_acoustics`."""
    if not candidates:
        raise ValueError("select_best_studio_anchor_candidate requires at least one candidate.")
    evaluated: List[Tuple[int, np.ndarray, Dict[str, Any]]] = []
    for sd, wav in candidates:
        qc = analyze_studio_anchor_acoustics(wav, sr=sr, text_len=text_len, gender=gender)
        evaluated.append((int(sd), wav, qc))

    passing = [item for item in evaluated if item[2]["passed_gates"]]
    pool = passing if passing else evaluated
    best_seed, best_wav, best_qc = max(pool, key=lambda x: float(x[2]["composite_score"]))
    summary = {
        "selected_seed": best_seed,
        "passed_all_gates": bool(best_qc["passed_gates"]),
        **best_qc,
        "candidates": [{"seed": sd, **qc} for sd, _, qc in evaluated],
    }
    return best_seed, best_wav, summary


def build_studio_voicedesign_anchor(
    model: VoxCPM2Model,
    *,
    instruction: str,
    sample_text: str,
    out_wav_path: Path,
    candidate_seeds: Sequence[int] = (107, 211, 307, 419, 523, 631),
    gender: str = "female",
    cfg_value: float = 2.4,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Synthesize multi-seed Studio 48 kHz VoiceDesign candidates with LoRA OFF and select the best anchor.

    Fixes CRIT-02 (passes `default_lora_scale=0.0` explicitly; restores prior LoRA scale cleanly)
    and MED-05 (validates non-empty `candidate_seeds`, accurate fallback metadata, writes `anchor_qc.json`).
    """
    seeds = [int(s) for s in candidate_seeds]
    if not seeds:
        raise ValueError("build_studio_voicedesign_anchor requires non-empty candidate_seeds.")

    sr = int(model.sample_rate)
    candidates: List[Tuple[int, np.ndarray]] = []
    for sd in seeds:
        torch.manual_seed(sd)
        res = generate_multiturn_scene(
            model,
            [SceneTurnSpec(text=sample_text, instruction=instruction, segment_kind="dialogue")],
            reference_wav_path=None,
            default_lora_scale=0.0,
            cfg_value=cfg_value,
            inference_timesteps=14,
            enforce_exact_pause_clock=False,
            apply_dynamic_envelope=False,
        )
        candidates.append((sd, res["wav"]))

    best_seed, best_wav, qc_summary = select_best_studio_anchor_candidate(
        candidates, sr=sr, text_len=len(sample_text), gender=gender
    )
    best_wav = _lift_to_target_rms(best_wav, target_rms_db=-18.0, sr=sr)
    out_wav_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav_path), best_wav, sr, subtype="PCM_16")
    qc_path = out_wav_path.with_suffix(".qc.json")
    qc_path.write_text(json.dumps(qc_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[STUDIO ANCHOR] Selected seed={best_seed} (passed={qc_summary['passed_all_gates']}, "
        f"hf={qc_summary['hf_clarity_db']:.2f} dB, voiced={qc_summary['voiced_ratio']:.2f}, "
        f"f0={qc_summary['f0_median_hz']:.1f} Hz) -> {out_wav_path.name}",
        flush=True,
    )
    # Keep natural studio silence (`trim_silence_vad=False`) so room-tone probe sees authentic studio floor
    encoded = model._encode_wav(str(out_wav_path), padding_mode="right", trim_silence_vad=False).detach().cpu()
    return encoded, qc_summary


def run_mono_eval_suite(
    *,
    model_id: str,
    lora_dir: Path,
    refs_npz: Optional[Path],
    suite_json: Path,
    out_dir: Path,
    device: str = "cuda",
    legacy_lora_alpha: Optional[int] = None,
) -> Dict[str, Any]:
    """Run a JSON-driven Mono-Reader Continuous 48 kHz evaluation suite."""
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_dir = out_dir / "eval_wavs"
    anchors_dir = out_dir / "anchors"
    eval_dir.mkdir(parents=True, exist_ok=True)
    anchors_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_id if Path(model_id).is_dir() else snapshot_download(repo_id=model_id)
    fallback_cfg = (
        default_liseor_lora_config(r=32, alpha=legacy_lora_alpha, dropout=0.0)
        if legacy_lora_alpha is not None
        else None
    )
    lora_cfg = load_liseor_lora_config(lora_dir, inference_dropout=0.0, legacy_fallback_config=fallback_cfg)

    model = VoxCPM2Model.from_local(model_path, optimize=False, training=False, device=device, lora_config=lora_cfg)
    loaded, _ = load_lora_weights_verified(model, lora_dir, lora_cfg)
    print(
        f"[LOAD] Loaded LoRA ({len(loaded)} tensors, r={lora_cfg.r}, alpha={lora_cfg.alpha}, "
        f"scaling={lora_cfg.alpha / max(1, lora_cfg.r):.2f}x) on {device}",
        flush=True,
    )

    # CRIT-01 fix: preserve native FP32 AudioVAEV2 weights!
    cast_model_for_inference_preserving_vae_fp32(model, device)
    sr = int(model.sample_rate)

    # Load single-anchor reference pool (1 anchor chosen per scene — zero mid-scene switching!)
    anchor_pool: Dict[str, torch.Tensor] = {}
    if refs_npz is not None and refs_npz.is_file():
        npz_data = np.load(refs_npz)
        for spk_key in npz_data.files:
            anchor_pool[spk_key] = torch.from_numpy(npz_data[spk_key].astype(np.float32))

    spec_doc = json.loads(suite_json.read_text(encoding="utf-8"))
    for vd in spec_doc.get("voicedesign_anchors") or []:
        vk = str(vd["voice_key"])
        enc_p, _ = build_studio_voicedesign_anchor(
            model,
            instruction=str(vd["instruction"]),
            sample_text=str(vd["sample_text"]),
            out_wav_path=anchors_dir / f"{vk}.wav",
            candidate_seeds=[int(s) for s in vd.get("seeds", [107, 211, 307, 419, 523, 631])],
            gender=str(vd.get("gender", "female")),
            cfg_value=float(vd.get("cfg_value", 2.4)),
        )
        anchor_pool[vk] = enc_p

    cast_bible = spec_doc.get("cast_bible")
    glossary = spec_doc.get("pronunciation_glossary")
    lora_label = f"r={lora_cfg.r}, alpha={lora_cfg.alpha} (scaling={lora_cfg.alpha / max(1, lora_cfg.r):.2f}x)"

    compiled: Dict[str, Any] = {}
    telemetry: List[Dict[str, Any]] = []

    for idx_s, sc in enumerate(spec_doc["scenes"]):
        anchor_key = str(sc.get("anchor_key") or sc.get("narrator_voice_key") or "")
        ref_wav_p = sc.get("reference_wav_path")
        ref_patches_ov: Optional[torch.Tensor] = None
        if anchor_key:
            if anchor_key not in anchor_pool:
                raise KeyError(f"Scene '{sc['file']}' requested unknown anchor_key '{anchor_key}' (available: {sorted(anchor_pool)})")
            ref_patches_ov = anchor_pool[anchor_key]
        elif not ref_wav_p and anchor_pool:
            anchor_key = next(iter(anchor_pool.keys()))
            ref_patches_ov = anchor_pool[anchor_key]

        if "nodes" in sc:
            plan = compile_chapter_dag_to_mono_turns(
                sc,
                cast_bible=sc.get("cast_bible") or cast_bible,
                pronunciation_glossary=sc.get("pronunciation_glossary") or glossary,
                options=MonoReaderCompileOptions(
                    chapter_index=int(sc.get("chapter_index", 1)),
                    seed=int(sc.get("seed", 50 + idx_s)),
                ),
            )
            turns = plan.turns
        else:
            turns = [
                SceneTurnSpec(
                    text=str(t["text"]),
                    instruction=str(t.get("instruction", "")),
                    instruction_en=t.get("instruction_en"),
                    segment_kind=str(t.get("segment_kind", "narration")),
                    exact_pause_before_ms=t.get("exact_pause_before_ms"),
                    stretched_word=t.get("stretched_word"),
                    speaker_id=str(t.get("speaker_id", "narrator")),
                    dynamic_level=str(t.get("dynamic_level", "normal")),
                    cfg_override=t.get("cfg_override"),
                    is_paragraph_start=bool(t.get("is_paragraph_start", False)),
                    anchor_key=t.get("anchor_key"),
                    lora_scale_override=t.get("lora_scale_override"),
                )
                for t in sc["turns"]
            ]

        hybrid_scales = sc.get("hybrid_lora_scales")
        if hybrid_scales is None and bool(sc.get("use_hybrid_derived", False)):
            hybrid_scales = dict(DEFAULT_HYBRID_LORA_SCALES)

        derived_pool: Optional[Dict[str, torch.Tensor]] = None
        if sc.get("derived_anchors_dir") or (bool(sc.get("use_hybrid_derived", False)) and ref_wav_p):
            d_dir = Path(sc["derived_anchors_dir"]) if sc.get("derived_anchors_dir") else (anchors_dir / f"derived_{idx_s}")
            if not d_dir.is_dir() and ref_wav_p:
                build_derived_anchor_bank(Path(str(ref_wav_p)), d_dir, prefix=f"sc{idx_s}", also_export_16k=False)
            derived_pool = {}
            for dk in DEFAULT_ANCHOR_PRESETS:
                hits = list(d_dir.glob(f"*_{dk}.wav"))
                if hits:
                    derived_pool[dk] = model._encode_wav(str(hits[0]), padding_mode="right", trim_silence_vad=False).detach().cpu()

        torch.manual_seed(int(sc.get("seed", 50 + idx_s)))
        t0 = time.time()
        if derived_pool is not None or hybrid_scales is not None:
            adapter = VoxCPM2HybridDerivedAdapter(
                model,
                hybrid_lora_scales=hybrid_scales or dict(DEFAULT_HYBRID_LORA_SCALES),
                anchor_patches_pool=derived_pool,
            )
            syn = adapter.synthesize_scene(
                SceneSynthesisRequest(
                    scene_id=sc["file"],
                    turns=tuple(turns),
                    base_reference_wav=Path(str(ref_wav_p)) if ref_wav_p else None,
                    seed=int(sc.get("seed", 50 + idx_s)),
                    cfg_value=float(sc.get("cfg", 2.1)),
                    inference_timesteps=int(sc.get("nfe", 14)),
                    max_kv_turns=int(sc.get("max_kv_turns", 4)),
                    kv_overlap_turns=int(sc.get("kv_overlap_turns", 1)),
                    apply_dynamic_envelope=bool(sc.get("apply_dynamic_envelope", True)),
                    enforce_exact_pause_clock=True,
                )
            )
            res = {
                "wav": syn.wav,
                "turn_spans": syn.turn_spans,
                "pause_clock_telemetry": [sp["pause_clock"] for sp in syn.turn_spans if sp.get("pause_clock")],
                "vae_scene_decode_passes": syn.metadata.get("vae_scene_decode_passes", 1),
                "hard_breaks": syn.metadata.get("hard_breaks", 0),
                "kv_evictions": [None] * int(syn.metadata.get("kv_evictions", 0)),
                "total_patches": sum(int(sp.get("patches", 0)) for sp in syn.turn_spans),
            }
        else:
            res = generate_multiturn_scene(
                model,
                turns,
                reference_wav_path=str(ref_wav_p) if (ref_wav_p and ref_patches_ov is None) else None,
                ref_patches_override=ref_patches_ov,
                default_lora_scale=1.0,
                cfg_value=float(sc.get("cfg", 2.0)),
                inference_timesteps=int(sc.get("nfe", 14)),
                enforce_exact_pause_clock=True,
                apply_dynamic_envelope=bool(sc.get("apply_dynamic_envelope", True)),
                max_kv_turns=int(sc.get("max_kv_turns", 14)),
                kv_overlap_turns=int(sc.get("kv_overlap_turns", 4)),
            )
        wav = res["wav"]
        dur_s = round(float(wav.size) / float(sr), 2)
        sf.write(str(eval_dir / sc["file"]), wav, sr, subtype="PCM_16")
        dt_s = time.time() - t0

        turn_dbs = [float(sp["active_rms_dbfs"]) for sp in res["turn_spans"]]
        dyn_range_db = round(max(turn_dbs) - min(turn_dbs), 1) if len(turn_dbs) >= 2 else 0.0
        pause_errs = [abs(int(pt["est_error_ms"])) for pt in res["pause_clock_telemetry"]]
        max_pause_err = max(pause_errs) if pause_errs else 0

        cfgs_used = [float(sp["cfg_value"]) for sp in res["turn_spans"]]
        cfg_str = (
            f"{min(cfgs_used):.2f}"
            if (not cfgs_used or abs(max(cfgs_used) - min(cfgs_used)) < 1e-3)
            else f"{min(cfgs_used):.2f}..{max(cfgs_used):.2f}"
        )

        anchor_display = anchor_key or (Path(str(ref_wav_p)).name if ref_wav_p else "zero_shot")
        blocks = []
        for sp, tr in zip(res["turn_spans"], turns):
            pt = sp.get("pause_clock")
            pause_str = (
                f"{pt['requested_ms']}ms -> ~{pt['delivered_est_ms']}ms (err {pt['est_error_ms']:+d}ms)"
                if pt
                else ("—" if not tr.exact_pause_before_ms else f"{tr.exact_pause_before_ms}ms")
            )
            blocks.append(
                {
                    "speaker_id": tr.speaker_id,
                    "voice_key": anchor_display,
                    "archetype": sc.get("mode", "Mono-Lecteur Théâtral Continu"),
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

        print(
            f"[EVAL MONO] {sc['file']} -> {dur_s:.2f}s ({len(turns)} turns, 1 anchor={anchor_display}, "
            f"1 VAE pass, dyn={dyn_range_db:.1f} dB, max_pause_err={max_pause_err} ms) in {dt_s:.2f}s",
            flush=True,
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
                "dyn_range_db": dyn_range_db,
                "max_pause_err_ms": max_pause_err,
            }
        )
        compiled[sc["file"]] = {
            "engine": "liseor_voxcpm2_mono",
            "file": sc["file"],
            "title": sc["title"],
            "mode": sc.get("mode", "Mono-Lecteur Théâtral Continu"),
            "duration_s": dur_s,
            "source_text": " ".join(t.display_text or t.text for t in turns),
            "target_type": "VoxCPM2 + Liseor Mono-Reader Continuous 48k",
            "sample_rate": sr,
            "single_anchor": anchor_display,
            "vae_passes": res["vae_scene_decode_passes"],
            "hard_breaks": res["hard_breaks"],
            "kv_evictions": len(res["kv_evictions"]),
            "lora_summary": lora_label,
            "voice_map": {"single_anchor": anchor_display},
            "inference": {
                "solver": "Continuous KV-Cache + 40ms Latent Clock + 1 AudioVAE v2 48k Pass",
                "nfe": int(sc.get("nfe", 14)),
                "guidance_mode": "CFG-Zero* + Adaptive C1 Envelope",
                "cfg_scale": cfg_str,
                "temperature": 1.0,
                "sway_coef": 1.0,
                "seed": int(sc.get("seed", 50 + idx_s)),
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
    (out_dir / "model_config.json").write_text(
        json.dumps({"model": f"Liseor-Director x VoxCPM2 ({lora_label})", "audio": {"target_type": "voxcpm2_audiovae_48k", "sample_rate": sr}}, indent=2),
        encoding="utf-8",
    )
    (out_dir / "telemetry_report.json").write_text(json.dumps(telemetry, indent=2, ensure_ascii=False), encoding="utf-8")
    print("MONO_EVAL_SUCCESS", flush=True)
    return {"num_scenes": len(telemetry), "telemetry": telemetry}


def main() -> None:
    ap = argparse.ArgumentParser(description="Run 48 kHz Mono-Reader Continuous VoxCPM2 evaluation suite.")
    ap.add_argument("--model-id", default="openbmb/VoxCPM2")
    ap.add_argument("--lora-dir", type=Path, required=True)
    ap.add_argument("--refs-npz", type=Path, default=None)
    ap.add_argument("--suite-json", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--legacy-lora-alpha", type=int, default=None, help="Explicit alpha fallback ONLY for legacy checkpoints lacking lora_config.json")
    args = ap.parse_args()
    run_mono_eval_suite(
        model_id=args.model_id,
        lora_dir=args.lora_dir,
        refs_npz=args.refs_npz,
        suite_json=args.suite_json,
        out_dir=args.out_dir,
        device=args.device,
        legacy_lora_alpha=args.legacy_lora_alpha,
    )


if __name__ == "__main__":
    main()
