"""Bridge from Pure-Rust `liseor` `ChapterDag` + `cast_vocal_sheets.json` to `Liseor-CFM v2`.

100% generic (zero hardcoded book text or character names):
- Compiles arbitrary `ChapterDag` node slices into bounded `~12-16 s` zero-stitch windows
  (`max_tokens_per_window` stays comfortably inside the model's `~18 s` training envelope).
- Supports BOTH `mono` (single narrator voice modulated via Track B idiolect/emotion/vocal_mode)
  and `multi` (distinct French voices from `speaker_bank.json` mapped from `CastBible` anatomy).
- Chains consecutive windows via prefix-inpainting (`prefix_frames = 20` = 800 ms AudioVAE)
  and decodes the entire scene seamlessly via bit-exact `streaming_decode_48k`.
- Applies an automatic per-window F0 register outlier guard (prevents high-F0 chipmunk draws).
- Records verbatim Track A + Track B + ODE traces for the listening UI (`compiled_prompts.json`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import librosa
import numpy as np
import soundfile as sf
import torch

from .audiovae_wrapper import VoxCPM2AudioVAE
from .config import ModelConfig
from .dag_compiler import CharacterProfile, DagToScoreCompiler, DirectorPatch, UtterancePlan
from .model import LiseorCFM, decode_target_to_wav
from .phonemes import FrenchG2P, PhonemeVocab


def _cast_bible_gender(char_entry: Dict[str, Any]) -> str:
    anat = char_entry.get("anatomy") or {}
    g = str(anat.get("gender") or char_entry.get("gender") or "male").lower()
    return "female" if g.startswith("f") else "male"


def _estimate_window_f0_median(wav: np.ndarray, sr: int) -> float:
    if wav.size < sr // 4:
        return 0.0
    y = librosa.resample(wav.astype(np.float32), orig_sr=sr, target_sr=24_000) if sr != 24_000 else wav.astype(np.float32)
    f0 = librosa.yin(y, fmin=55.0, fmax=500.0, sr=24_000, frame_length=2048, hop_length=256)
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
    n = min(len(f0), len(rms))
    if n == 0:
        return 0.0
    db = 20.0 * np.log10(np.maximum(rms[:n], 1e-6))
    mask = (db > float(np.max(db)) - 22.0) & (f0[:n] >= 60.0) & (f0[:n] <= 480.0)
    return float(np.median(f0[:n][mask])) if np.any(mask) else 0.0


def build_cast_and_embeddings(
    cast_bible: Optional[Dict[str, Any]],
    speaker_bank: Dict[str, Any],
    *,
    mode: str = "multi",
    narrator_voice_key: str = "v01_male_deep",
    role_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    speaker_base_idiolects: Optional[Dict[str, Sequence[float]]] = None,
) -> Tuple[Dict[str, CharacterProfile], Dict[str, np.ndarray], Dict[str, str]]:
    """Build `CharacterProfile` + `emb_bank` mappings from a `CastBible` & French `speaker_bank`.

    Strictly filters `speaker_bank` to native French speakers (never assigns English `ears_*` voices).
    Returns `(cast_profiles, emb_bank, voice_assignment_map)`.
    """
    fr_bank = {
        k: v
        for k, v in speaker_bank.items()
        if str(v.get("lang", "fr")).lower().startswith("fr") and not str(k).startswith("ears_")
    }
    if not fr_bank:
        fr_bank = dict(speaker_bank)

    narr_key = narrator_voice_key if narrator_voice_key in fr_bank else next(iter(fr_bank.keys()))
    narr_entry = fr_bank[narr_key]
    narr_emb = np.asarray(narr_entry["embedding"], dtype=np.float32)
    narr_arch = str(narr_entry.get("archetype", "narrator_deep_gravel"))

    males = [k for k, v in fr_bank.items() if not str(v.get("archetype", "")).startswith("female")]
    females = [k for k, v in fr_bank.items() if str(v.get("archetype", "")).startswith("female")]
    alt_males = [k for k in males if k != narr_key] or males

    base_idios = speaker_base_idiolects or {}

    def _base_idio(vkey: str) -> Tuple[float, float, float, float]:
        raw = base_idios.get(vkey)
        if raw is not None and len(raw) == 4:
            return float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3])
        return 1.0, 0.0, 0.0, 0.0

    n_pace, n_f0, n_str, n_rms = _base_idio(narr_key)
    cast: Dict[str, CharacterProfile] = {
        "narrator": CharacterProfile(
            "narrator",
            archetype=narr_arch,
            base_pace_ratio=n_pace,
            f0_rel_median_st=n_f0,
            vowel_stretch_bias=n_str,
            rms_dyn_norm=n_rms,
        ),
    }
    emb_bank: Dict[str, np.ndarray] = {"narrator": narr_emb}
    voice_map: Dict[str, str] = {"narrator": narr_key}

    m_cursor = 0
    f_cursor = 0
    overrides = role_overrides or {}

    # Seed from CastBible entries
    chars = (cast_bible or {}).get("characters") or []
    seen_ids = set()
    for ch in chars:
        cid = str(ch.get("character_id", "")).strip().lower()
        if not cid or cid == "narrator" or cid in seen_ids:
            continue
        seen_ids.add(cid)
        ov = overrides.get(cid) or {}
        gender = str(ov.get("gender") or _cast_bible_gender(ch)).lower()
        anat = ch.get("anatomy") or {}
        traits = anat.get("physical_speech_traits") or []
        gravel = float(ov.get("physical_gravel", 0.45 if "gravelly_raspy" in traits else 0.0))
        pace = float(ov.get("base_pace_ratio", 1.0))
        f0_st = float(ov.get("f0_rel_median_st", 0.0))

        if mode == "mono":
            chosen_key = narr_key
            arch = narr_arch
            gravel = min(gravel, 0.40)
            f0_st = max(-2.0, min(2.0, f0_st))
        else:
            req_key = ov.get("voice_key")
            if req_key and req_key in fr_bank:
                chosen_key = str(req_key)
            elif gender.startswith("f") and females:
                chosen_key = females[f_cursor % len(females)]
                f_cursor += 1
            else:
                chosen_key = alt_males[m_cursor % len(alt_males)]
                m_cursor += 1
            arch = str(ov.get("archetype") or fr_bank[chosen_key].get("archetype", narr_arch))

        b_pace, b_f0, b_str, b_rms = _base_idio(chosen_key)
        cast[cid] = CharacterProfile(
            speaker_id=cid,
            archetype=arch,
            base_pace_ratio=float(np.clip(b_pace * pace, 0.65, 1.35)),
            f0_rel_median_st=float(np.clip(b_f0 + f0_st, -3.5, 3.5)),
            vowel_stretch_bias=b_str,
            rms_dyn_norm=b_rms,
            physical_gravel=gravel,
        )
        emb_bank[cid] = np.asarray(fr_bank[chosen_key]["embedding"], dtype=np.float32)
        voice_map[cid] = chosen_key

    # Also apply any explicit role_overrides for speaker IDs not in CastBible
    for cid_raw, ov in overrides.items():
        cid = cid_raw.strip().lower()
        if cid in cast:
            continue
        gender = str(ov.get("gender", "male")).lower()
        ov_pace = float(ov.get("base_pace_ratio", 1.0))
        ov_f0 = float(ov.get("f0_rel_median_st", 0.0))
        ov_gravel = float(ov.get("physical_gravel", 0.0))
        if mode == "mono":
            chosen_key = narr_key
            arch = narr_arch
            ov_gravel = min(ov_gravel, 0.40)
            ov_f0 = max(-2.0, min(2.0, ov_f0))
        else:
            req_key = ov.get("voice_key")
            if req_key and req_key in fr_bank:
                chosen_key = str(req_key)
            elif gender.startswith("f") and females:
                chosen_key = females[f_cursor % len(females)]
                f_cursor += 1
            else:
                chosen_key = alt_males[m_cursor % len(alt_males)]
                m_cursor += 1
            arch = str(ov.get("archetype") or fr_bank[chosen_key].get("archetype", narr_arch))
        b_pace, b_f0, b_str, b_rms = _base_idio(chosen_key)
        cast[cid] = CharacterProfile(
            speaker_id=cid,
            archetype=arch,
            base_pace_ratio=float(np.clip(b_pace * ov_pace, 0.65, 1.35)),
            f0_rel_median_st=float(np.clip(b_f0 + ov_f0, -3.5, 3.5)),
            vowel_stretch_bias=b_str,
            rms_dyn_norm=b_rms,
            physical_gravel=ov_gravel,
        )
        emb_bank[cid] = np.asarray(fr_bank[chosen_key]["embedding"], dtype=np.float32)
        voice_map[cid] = chosen_key

    return cast, emb_bank, voice_map


def chunk_dag_nodes_into_windows(
    nodes: Sequence[Dict[str, Any]],
    *,
    max_words_per_window: int = 44,
) -> List[List[Dict[str, Any]]]:
    """Partition a sequence of DAG nodes into clean `~10-15 s` zero-stitch windows without splitting a node.

    Never leaves a short (`<= 4 words`) opening turn of a new speaker stranded alone at the end
    of a window when the immediately following node continues the same speaker (e.g. `"Amis ?"`
    followed by `"Pour moi, un ami..."`).
    """
    windows: List[List[Dict[str, Any]]] = []
    cur: List[Dict[str, Any]] = []
    cur_words = 0
    for idx, node in enumerate(nodes):
        wc = len(str(node.get("fr_text", "")).split())
        if cur and (cur_words + wc > max_words_per_window):
            # If the last node in `cur` is a tiny (<= 4 words) opening turn of the SAME speaker
            # as `node`, pull it into the new window so the turn stays intact!
            last = cur[-1]
            last_wc = len(str(last.get("fr_text", "")).split())
            last_spk = str(last.get("speaker_id", "narrator"))
            cur_spk = str(node.get("speaker_id", "narrator"))
            prev_spk = str(cur[-2].get("speaker_id", "narrator")) if len(cur) >= 2 else None
            if (
                len(cur) >= 2
                and last_wc <= 4
                and last_spk == cur_spk
                and prev_spk != last_spk
            ):
                carried = cur.pop()
                windows.append(cur)
                cur = [carried, node]
                cur_words = last_wc + wc
            else:
                windows.append(cur)
                cur = [node]
                cur_words = wc
        else:
            cur.append(node)
            cur_words += wc
    if cur:
        windows.append(cur)
    return windows


def _strip_leading_trailing_sil_on_inner_windows(
    plan: UtterancePlan,
    *,
    is_first: bool,
    is_last: bool,
) -> UtterancePlan:
    """Trim redundant inner boundary `<sil>` pads so zero-stitch windows chain smoothly."""
    steps = list(plan.steps)
    if (not is_first) and len(steps) > 1 and steps[0].symbol == "<sil>":
        steps = steps[1:]
    if (not is_last) and len(steps) > 1 and steps[-1].symbol == "<sil>":
        # Keep natural inter-window turn gap (~140 ms) instead of 240 ms utterance-final tail
        if steps[-1].duration_override_frames is not None and steps[-1].duration_override_frames > 16:
            steps[-1].duration_override_frames = 14
    return UtterancePlan(
        window_id=plan.window_id,
        steps=steps,
        source_node_ids=plan.source_node_ids,
        subframe_ms=plan.subframe_ms,
    )


@torch.inference_mode()
def synthesize_dag_scene_zero_stitch(
    model: LiseorCFM,
    audiovae: VoxCPM2AudioVAE,
    nodes: Sequence[Dict[str, Any]],
    cast: Dict[str, CharacterProfile],
    emb_bank: Dict[str, np.ndarray],
    *,
    patches: Optional[Sequence[DirectorPatch]] = None,
    perspective: str = "close_third",
    window_prefix: str = "scene",
    g2p: Optional[FrenchG2P] = None,
    nfe: int = 24,
    cfg_scale: float = 2.0,
    temperature: float = 0.92,
    sway_coef: float = -0.5,
    solver: str = "rk2",
    seed: int = 42,
    max_words_per_window: int = 44,
    prefix_frames: int = 20,
    f0_guard: bool = True,
    guidance_mode: str = "cfg",
    apg_eta: float = 0.0,
    apg_norm_threshold: float = 2.5,
    purify_uncond_prefix: bool = False,
    base_pace_for_dur: Optional[float] = None,
    vocal_mode_caps: Optional[Dict[str, float]] = None,
) -> Tuple[np.ndarray, int, List[Dict[str, Any]]]:
    """Synthesize a multi-turn `ChapterDag` scene continuously via zero-stitch prefix inpainting."""
    cfg = model.cfg
    dev = next(model.parameters()).device
    compiler = DagToScoreCompiler(
        vocab=PhonemeVocab(),
        g2p=g2p or FrenchG2P("auto"),
        audio_cfg=cfg.audio,
        emit_punct_tokens=cfg.vocab_size >= 59,
    )
    node_chunks = chunk_dag_nodes_into_windows(nodes, max_words_per_window=max_words_per_window)
    latent_chunks: List[torch.Tensor] = []
    compiled_traces: List[Dict[str, Any]] = []
    prev_prefix: Optional[torch.Tensor] = None

    for w_idx, chunk in enumerate(node_chunks):
        raw_plan = compiler.compile_nodes(
            chunk,
            cast=cast,
            perspective=perspective,
            patches=patches,
            window_id=f"{window_prefix}_w{w_idx:02d}",
        )
        plan = _strip_leading_trailing_sil_on_inner_windows(
            raw_plan,
            is_first=(w_idx == 0),
            is_last=(w_idx == len(node_chunks) - 1),
        )
        if vocal_mode_caps:
            from .config import VOCAL_MODE_AXES

            m_idx = {name: i for i, name in enumerate(VOCAL_MODE_AXES)}
            for st in plan.steps:
                vm = st.vocal_mode.copy()
                for m_name, cap_v in vocal_mode_caps.items():
                    if m_name in m_idx and m_name != "normal":
                        vm[m_idx[m_name]] = min(float(vm[m_idx[m_name]]), float(cap_v))
                non_norm = float(np.max(vm[1:])) if len(vm) > 1 else 0.0
                vm[0] = float(np.clip(1.0 - non_norm, 0.05, 1.0))
                st.vocal_mode = vm
        arrs = plan.to_model_inputs(speaker_bank=emb_bank, speaker_emb_dim=cfg.cond.speaker_emb_dim)
        inputs = {k: torch.from_numpy(v).to(dev) for k, v in arrs.items()}

        # Detect whether this window is primarily female vs male for the F0 outlier guard
        female_steps = sum(
            1
            for st in plan.steps
            if not st.symbol.startswith("<")
            and str((cast.get(st.speaker_id) or cast["narrator"]).archetype).startswith("female")
        )
        speech_steps = max(1, sum(1 for st in plan.steps if not st.symbol.startswith("<")))
        is_fem_dom = (female_steps / float(speech_steps)) > 0.5
        f0_ceiling = 265.0 if is_fem_dom else 190.0

        chosen_z: Optional[torch.Tensor] = None
        chosen_seed = seed + w_idx * 17
        max_tries = 3 if f0_guard else 1
        best_med = 9999.0
        for attempt in range(max_tries):
            sd_try = seed + w_idx * 17 + attempt * 7
            out = model.synthesize(
                inputs,
                nfe=nfe,
                cfg_scale=cfg_scale,
                temperature=temperature,
                sway_coef=sway_coef,
                solver=solver,
                prefix_mel=prev_prefix,
                seed=sd_try,
                guidance_mode=guidance_mode,
                apg_eta=apg_eta,
                apg_norm_threshold=apg_norm_threshold,
                purify_uncond_prefix=purify_uncond_prefix,
                base_pace_for_dur=base_pace_for_dur,
            )
            z_try = out["mel"]  # [1, T, 64] (normalized AudioVAE latents)
            if not f0_guard or attempt == max_tries - 1:
                if chosen_z is None:
                    chosen_z = z_try
                    chosen_seed = sd_try
                elif f0_guard:
                    w_chk, sr_chk = decode_target_to_wav(z_try[0], cfg, audiovae_model=audiovae, streaming=True)
                    med_try = _estimate_window_f0_median(w_chk, sr_chk)
                    if med_try < best_med:
                        chosen_z = z_try
                        chosen_seed = sd_try
                break
            w_chk, sr_chk = decode_target_to_wav(z_try[0], cfg, audiovae_model=audiovae, streaming=True)
            med_try = _estimate_window_f0_median(w_chk, sr_chk)
            if med_try < best_med:
                best_med = med_try
                chosen_z = z_try
                chosen_seed = sd_try
            if 0.0 < med_try <= f0_ceiling:
                break

        assert chosen_z is not None
        latent_chunks.append(chosen_z[0].detach().cpu())
        p_len = min(prefix_frames, int(chosen_z.size(1)))
        prev_prefix = chosen_z[:, -p_len:, :].detach()
        dbg = plan.to_debug_summary()
        dbg["seed_used"] = chosen_seed
        compiled_traces.append(dbg)

    full_z = torch.cat(latent_chunks, dim=0)  # [T_total, 64] normalized
    # CRITICAL: denormalize (`z * latent_std + latent_mean`) via `decode_target_to_wav`!
    wav, sr_out = decode_target_to_wav(full_z, cfg, audiovae_model=audiovae, streaming=True)
    return wav, sr_out, compiled_traces


def run_batch_from_spec(
    spec_path: Path,
    checkpoint_path: Path,
    model_config_path: Path,
    speaker_bank_path: Path,
    out_dir: Path,
    *,
    device: str = "auto",
    audiovae_dir: Optional[Path] = None,
) -> Path:
    """Execute a JSON batch spec of `ChapterDag` scenes and write WAVs + `compiled_prompts.json`."""
    t0 = time.time()
    dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
    cfg = ModelConfig.load_json(model_config_path)
    ck = torch.load(checkpoint_path, map_location=dev, weights_only=False)
    state = ck["ema_model"] if isinstance(ck, dict) and "ema_model" in ck else ck
    model = LiseorCFM(cfg).to(dev)
    model.load_state_dict(state)
    model.eval()
    vae = VoxCPM2AudioVAE(model_dir=audiovae_dir, device=str(dev))
    speaker_bank = json.loads(speaker_bank_path.read_text(encoding="utf-8"))
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    cast_bible = spec.get("cast_bible")
    g2p = FrenchG2P("auto")

    eval_dir = out_dir / "eval_wavs"
    eval_dir.mkdir(parents=True, exist_ok=True)
    prompt_log: Dict[str, Any] = {}
    inf_defaults = spec.get("inference") or {}
    nfe = int(inf_defaults.get("nfe", 24))
    cfg_scale = float(inf_defaults.get("cfg_scale", 2.0))
    temperature = float(inf_defaults.get("temperature", 0.92))
    sway_coef = float(inf_defaults.get("sway_coef", -0.5))
    solver = str(inf_defaults.get("solver", "rk2"))

    for item in spec.get("scenes") or []:
        fname = str(item["file"])
        title = str(item.get("title", fname))
        mode = str(item.get("mode", "multi"))
        narr_key = str(item.get("narrator_voice_key", "v01_male_deep"))
        role_overrides = item.get("role_overrides") or {}
        spk_base_idios = item.get("speaker_base_idiolects") or spec.get("speaker_base_idiolects")
        cast, emb_bank, voice_map = build_cast_and_embeddings(
            cast_bible,
            speaker_bank,
            mode=mode,
            narrator_voice_key=narr_key,
            role_overrides=role_overrides,
            speaker_base_idiolects=spk_base_idios,
        )
        nodes = item["nodes"]
        patches = [DirectorPatch(**p) for p in (item.get("patches") or [])]
        seed = int(item.get("seed", 42))
        item_cfg = float(item.get("cfg_scale", cfg_scale))
        item_temp = float(item.get("temperature", temperature))
        item_gmode = str(item.get("guidance_mode", inf_defaults.get("guidance_mode", "cfg")))
        item_apg_eta = float(item.get("apg_eta", inf_defaults.get("apg_eta", 0.0)))
        item_apg_tau = float(item.get("apg_norm_threshold", inf_defaults.get("apg_norm_threshold", 2.5)))
        item_purify = bool(item.get("purify_uncond_prefix", inf_defaults.get("purify_uncond_prefix", False)))
        item_base_pace = item.get("base_pace_for_dur")
        if item_base_pace is None and spk_base_idios and narr_key in spk_base_idios:
            item_base_pace = float(spk_base_idios[narr_key][0])
        item_vm_caps = item.get("vocal_mode_caps")

        t1 = time.time()
        wav, sr, traces = synthesize_dag_scene_zero_stitch(
            model,
            vae,
            nodes,
            cast,
            emb_bank,
            patches=patches,
            perspective=str(item.get("perspective", "close_third")),
            window_prefix=Path(fname).stem,
            g2p=g2p,
            nfe=nfe,
            cfg_scale=item_cfg,
            temperature=item_temp,
            sway_coef=sway_coef,
            solver=solver,
            seed=seed,
            max_words_per_window=int(item.get("max_words_per_window", 44)),
            guidance_mode=item_gmode,
            apg_eta=item_apg_eta,
            apg_norm_threshold=item_apg_tau,
            purify_uncond_prefix=item_purify,
            base_pace_for_dur=float(item_base_pace) if item_base_pace is not None else None,
            vocal_mode_caps=item_vm_caps,
        )
        sf.write(eval_dir / fname, wav, sr)
        dur_s = round(len(wav) / float(sr), 2)
        print(f"[BRIDGE] Rendered {fname} ({dur_s:.1f}s audio in {time.time() - t1:.1f}s | mode={mode} | gmode={item_gmode} | voices={voice_map})", flush=True)

        prompt_log[fname] = {
            "file": fname,
            "title": title,
            "source_text": " ".join(str(n.get("fr_text", "")).strip() for n in nodes if str(n.get("fr_text", "")).strip()),
            "target_type": cfg.audio.target_type,
            "sample_rate": sr,
            "duration_s": dur_s,
            "mode": mode,
            "voice_map": voice_map,
            "inference": {
                "nfe": nfe,
                "cfg_scale": item_cfg,
                "temperature": item_temp,
                "sway_coef": sway_coef,
                "solver": solver,
                "seed": seed,
                "guidance_mode": item_gmode,
                "apg_eta": item_apg_eta,
                "purify_uncond_prefix": item_purify,
                "base_pace_for_dur": item_base_pace,
                "streaming_vae": True,
            },
            "compiled_prompts": traces,
        }

    (eval_dir / "compiled_prompts.json").write_text(
        json.dumps(prompt_log, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[BRIDGE] Batch complete ({len(prompt_log)} scenes in {time.time() - t0:.1f}s)", flush=True)
    return eval_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="Synthesize Liseor ChapterDag scenes with Liseor-CFM v2.")
    ap.add_argument("--spec", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--model-config", type=Path, required=True)
    ap.add_argument("--speaker-bank", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--audiovae-dir", type=Path, default=None)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    run_batch_from_spec(
        args.spec,
        args.checkpoint,
        args.model_config,
        args.speaker_bank,
        args.out_dir,
        device=args.device,
        audiovae_dir=args.audiovae_dir,
    )


if __name__ == "__main__":
    main()
