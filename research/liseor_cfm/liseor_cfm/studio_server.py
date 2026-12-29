"""Interactive Local Studio UI & REST Server for Liseor-CFM v2 (48 kHz AudioVAE v2).

Provides a zero-dependency local web studio (`127.0.0.1:8776`) allowing the user to:
1. Inspect an entire chapter block-by-block with calibrated confidence badges
   (Green / Orange / Red + human-readable reason) from `ENToFRProsodyTranslator`.
2. Filter to doubtful blocks (`Orange + Red`, `Red only`, `Unreviewed`).
3. Edit any block's text or Track A/B tags live (emotion, vocal mode, pace, F0 register,
   energy, pause ms, breath ms, stretched word + factor, IPA pronunciation overrides).
4. Click `Play / Generate` on a single block to synthesize it on demand with local
   `Liseor-CFM v2` (~0.3 s/block on local GPU, with SHA-256 disk caching).
5. Stitch & export the complete 48 kHz chapter WAV with exact pauses.

Supports a `MockStudioBackend` for 100% offline CPU unit/API tests (zero GPU touched).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import re
import threading
import time
import unicodedata
from urllib.parse import unquote, urlparse
import uuid
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np
import soundfile as sf

from .config import ARCHETYPE_NAMES, AudioConfig, EMOTION_AXES, ModelConfig, SEGMENT_KINDS, VOCAL_MODE_AXES
from .dag_compiler import CharacterProfile, DagToScoreCompiler, DirectorPatch, UtterancePlan
from .phonemes import FrenchG2P, PhonemeVocab

_SAFE_WAV_RE = re.compile(r"^[A-Za-z0-9._-]+\.wav$")
_EMO_IDX = {name: i for i, name in enumerate(EMOTION_AXES)}
_MODE_IDX = {name: i for i, name in enumerate(VOCAL_MODE_AXES)}
_VALID_SEG_KINDS = frozenset(s.lower() for s in SEGMENT_KINDS)
_VALID_PERSONAS = frozenset(ARCHETYPE_NAMES)
_MAX_BODY_BYTES = 2 * 1024 * 1024  # 2 MiB


def _coerce_finite_float(val: Any, default: float, lo: float, hi: float) -> float:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(f):
        return default
    return float(np.clip(f, lo, hi))


def _coerce_int(val: Any, default: int, lo: int, hi: int) -> int:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(f):
        return default
    return int(np.clip(int(round(f)), lo, hi))


def sanitize_studio_tags(raw_tags: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Validate, coerce, and clamp every editable Studio block tag field (rejects NaN/Inf/XSS)."""
    t = raw_tags if isinstance(raw_tags, dict) else {}
    emo = str(t.get("emotion", "neutral")).strip().lower()
    if emo not in _EMO_IDX:
        emo = "neutral"
    vmode = str(t.get("vocal_mode", "normal")).strip().lower()
    if vmode not in _MODE_IDX:
        vmode = "normal"
    persona = str(t.get("persona", "") or "").strip().lower()
    if persona not in _VALID_PERSONAS:
        persona = ""
    sw = str(t.get("stretch_word", "") or "").strip()[:64]
    return {
        "persona": persona,
        "emotion": emo,
        "emotion_intensity": round(_coerce_finite_float(t.get("emotion_intensity", 0.35), 0.35, 0.0, 1.0), 3),
        "vocal_mode": vmode,
        "vocal_mode_intensity": round(_coerce_finite_float(t.get("vocal_mode_intensity", 0.0), 0.0, 0.0, 1.0), 3),
        "pace_scale": round(_coerce_finite_float(t.get("pace_scale", 1.0), 1.0, 0.70, 1.35), 3),
        "f0_shift_st": round(_coerce_finite_float(t.get("f0_shift_st", 0.0), 0.0, -4.0, 4.0), 3),
        "energy_z": round(_coerce_finite_float(t.get("energy_z", 0.0), 0.0, -2.5, 2.5), 3),
        "pause_before_ms": _coerce_int(t.get("pause_before_ms", 0), 0, 0, 2000),
        "pause_after_ms": _coerce_int(t.get("pause_after_ms", 260), 260, 0, 2000),
        "breath_before_ms": _coerce_int(t.get("breath_before_ms", 0), 0, 0, 400),
        "clause_pause_scale": round(_coerce_finite_float(t.get("clause_pause_scale", 1.0), 1.0, 0.25, 2.50), 2),
        "stretch_word": sw,
        "stretch_factor": round(_coerce_finite_float(t.get("stretch_factor", 1.8), 1.8, 1.0, 3.2), 3),
        "pronunciation_overrides": parse_pronunciation_overrides(t.get("pronunciation_overrides")),
    }


def _norm_word(w: str) -> str:
    w = w.lower().replace("œ", "oe").replace("æ", "ae").replace("’", "'")
    nfd = unicodedata.normalize("NFD", w)
    return re.sub(r"[^a-z']", "", "".join(c for c in nfd if unicodedata.category(c) != "Mn"))


def find_stretch_target_in_text(
    text: str,
    stretch_word: str,
    g2p: FrenchG2P,
    *,
    word_overrides: Optional[Dict[str, List[str]]] = None,
) -> Optional[Tuple[int, int]]:
    """Locate `(word_index, primary_vowel_phoneme_index)` for a surface word in `text`."""
    target = _norm_word(stretch_word.strip())
    if not target:
        return None
    words = g2p.phonemize_words(text, word_overrides=word_overrides)
    for w in words:
        if _norm_word(w.surface) == target and w.phonemes:
            # Prefer last stressed vowel in the French word (natural French oxytonic stress!)
            vowel_idxs = [i for i, ph in enumerate(w.phonemes) if PhonemeVocab.is_vowel(ph)]
            if vowel_idxs:
                return (w.word_index, vowel_idxs[-1])
            return (w.word_index, max(0, len(w.phonemes) // 2))
    return None


def parse_pronunciation_overrides(raw: Any) -> Dict[str, List[str]]:
    """Accept either a dict `{word: [ph, ...]}` or compact string `'Mot=m o; Autre=o t ʁ'`."""
    if isinstance(raw, dict):
        out: Dict[str, List[str]] = {}
        for k, v in raw.items():
            ks = str(k).strip()
            if not ks:
                continue
            if isinstance(v, str):
                phs = [p for p in v.strip().split() if p]
            elif isinstance(v, (list, tuple)):
                phs = [str(p).strip() for p in v if str(p).strip()]
            else:
                phs = []
            if phs:
                out[ks] = phs
        return out
    if isinstance(raw, str):
        out = {}
        for part in raw.split(";"):
            part = part.strip()
            if "=" not in part:
                continue
            k, v = part.split("=", 1)
            ks = k.strip()
            phs = [p for p in v.strip().split() if p]
            if ks and phs:
                out[ks] = phs
        return out
    return {}


def compute_block_cache_key(block: Dict[str, Any], backend_tag: str) -> str:
    """Deterministic SHA-256 content+tags+seed cache key for one studio block."""
    tags = sanitize_studio_tags(block.get("tags"))
    # Exclude pause_after_ms from single-block acoustic cache key since chapter export owns inter-block pauses
    render_tags = {k: v for k, v in tags.items() if k != "pause_after_ms"}
    eff_seed = int(block.get("seed", 42 + int(block.get("index", 0))))
    payload = {
        "backend": backend_tag,
        "text": str(block.get("text", "")).strip(),
        "segment_kind": str(block.get("segment_kind", "narration")).lower(),
        "seed": eff_seed,
        "tags": render_tags,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:20]


def load_vocal_mode_support(checkpoint_path: Optional[Path]) -> Optional[Dict[str, Dict[str, float]]]:
    """Read observed per-axis `vocal_mode` training support from `g2_diagnostic.json` beside a checkpoint.

    Prevents single-speaker audiobook checkpoints (where ACX dynamic compression leaves
    `whisper`/`shout`/`breathy` near zero during training) from receiving out-of-distribution
    conditioning vectors (e.g. `whisper=0.85`) that destabilize the CFM velocity field.
    """
    if checkpoint_path is None:
        return None
    diag_p = Path(checkpoint_path).parent / "g2_diagnostic.json"
    if not diag_p.is_file():
        return None
    try:
        raw = json.loads(diag_p.read_text(encoding="utf-8"))
        vm = (raw.get("metrics") or {}).get("vocal_modes")
        if not isinstance(vm, dict) or not vm:
            return None
        out: Dict[str, Dict[str, float]] = {}
        for axis in VOCAL_MODE_AXES:
            entry = vm.get(axis)
            if isinstance(entry, dict):
                out[axis] = {
                    "max": max(0.0, float(entry.get("max", 0.0))),
                    "gt_03_frac": max(0.0, float(entry.get("gt_03_frac", 0.0))),
                }
        return out or None
    except Exception:
        return None


def load_speaker_base_pace(checkpoint_path: Optional[Path]) -> float:
    """Read the narrator's observed training baseline pace (`idiolect.pace.mean`) from `g2_diagnostic.json`."""
    if checkpoint_path is None:
        return 1.0
    diag_p = Path(checkpoint_path).parent / "g2_diagnostic.json"
    if not diag_p.is_file():
        return 1.0
    try:
        raw = json.loads(diag_p.read_text(encoding="utf-8"))
        mean_pace = float(((raw.get("metrics") or {}).get("idiolect") or {}).get("pace", {}).get("mean", 1.0))
        if np.isfinite(mean_pace) and 0.70 <= mean_pace <= 1.25:
            return round(mean_pace, 4)
    except Exception:
        pass
    return 1.0


def compile_studio_block_to_plan(
    block: Dict[str, Any],
    *,
    compiler: DagToScoreCompiler,
    cast: Dict[str, CharacterProfile],
    include_pause_after: bool = False,
    vocal_mode_support: Optional[Dict[str, Dict[str, float]]] = None,
    speaker_base_pace: float = 1.0,
) -> UtterancePlan:
    """Compile one Studio UI block dict into a surgical two-track `UtterancePlan`.

    By default `include_pause_after=False` so single-block Play stays crisp and
    `export_chapter()` is the single authoritative owner of inter-block `pause_after_ms`
    (eliminating double-pause silence).
    """
    text = str(block.get("text", "")).strip() or "."
    kind = str(block.get("segment_kind", "narration")).strip().lower()
    if kind not in _VALID_SEG_KINDS:
        kind = "narration"
    tags = sanitize_studio_tags(block.get("tags"))

    emotion = tags["emotion"]
    emo_int = tags["emotion_intensity"]
    vmode = tags["vocal_mode"]
    vmode_int = tags["vocal_mode_intensity"]
    # Glokta Rule: internal_monologue suppresses physical shout/gravel
    if kind == "internal_monologue" and vmode in ("shout", "gravel"):
        vmode = "normal"
        vmode_int = 0.0

    pace_scale = tags["pace_scale"]
    f0_shift_st = 0.0 if kind == "internal_monologue" else tags["f0_shift_st"]
    energy_z = tags["energy_z"]
    pause_before_ms = tags["pause_before_ms"]
    pause_after_ms = tags["pause_after_ms"]
    breath_before_ms = tags["breath_before_ms"]
    clause_pause_scale = tags["clause_pause_scale"]

    # Guard against out-of-distribution dead vocal_mode axes (e.g. mono-speaker ACX books)
    mode_vec = np.zeros(len(VOCAL_MODE_AXES), dtype=np.float32)
    if vmode == "normal" or vmode_int <= 0.05:
        mode_vec[_MODE_IDX["normal"]] = 1.0
    else:
        axis_sup = (vocal_mode_support or {}).get(vmode)
        is_dead_axis = bool(axis_sup is not None and axis_sup.get("gt_03_frac", 1.0) < 0.01)
        if is_dead_axis:
            obs_max = max(0.0, float(axis_sup.get("max", 0.0)))
            eff_v = min(vmode_int, min(0.20, obs_max * 0.6))
            mode_vec[_MODE_IDX[vmode]] = eff_v
            if vmode == "whisper":
                energy_z = float(np.clip(min(energy_z, -0.75 * vmode_int), -1.05, 1.10))
                pace_scale = float(np.clip(min(pace_scale, 0.94), 0.72, 1.35))
                br_sup = (vocal_mode_support or {}).get("breathy")
                if br_sup is not None and br_sup.get("gt_03_frac", 1.0) < 0.01:
                    mode_vec[_MODE_IDX["breathy"]] = min(0.20, max(0.0, float(br_sup.get("max", 0.0))) * 0.6)
                else:
                    mode_vec[_MODE_IDX["breathy"]] = min(0.45, vmode_int * 0.45)
            elif vmode == "shout":
                energy_z = float(np.clip(max(energy_z, 0.95 * vmode_int), -1.05, 1.10))
                if kind != "internal_monologue":
                    f0_shift_st = float(np.clip(max(f0_shift_st, 1.5 * vmode_int), -3.5, 3.5))
                    gr_sup = (vocal_mode_support or {}).get("gravel")
                    if gr_sup is not None and gr_sup.get("gt_03_frac", 0.0) >= 0.05:
                        mode_vec[_MODE_IDX["gravel"]] = min(0.45, 0.45 * vmode_int)
            elif vmode == "breathy":
                energy_z = float(np.clip(min(energy_z, -0.55 * vmode_int), -1.05, 1.10))
            mode_vec[_MODE_IDX["normal"]] = max(0.0, 1.0 - float(mode_vec[1:].max()))
        else:
            eff_v = min(vmode_int, 0.85 if vmode == "shout" else 0.92)
            mode_vec[_MODE_IDX[vmode]] = eff_v
            if vmode == "whisper":
                mode_vec[_MODE_IDX["breathy"]] = min(0.65, eff_v * 0.65)
            mode_vec[_MODE_IDX["normal"]] = max(0.0, 1.0 - float(mode_vec[1:].max()))

    pron_overrides = tags["pronunciation_overrides"]
    stretches: List[Tuple[int, int, float]] = []
    sw = tags["stretch_word"]
    if sw:
        hit = find_stretch_target_in_text(text, sw, compiler.g2p, word_overrides=pron_overrides)
        if hit is not None:
            stretches.append((hit[0], hit[1], tags["stretch_factor"]))

    # Narrator Lock & Glokta Rule: only spoken dialogue may switch to a character persona;
    # narration, attribution, and internal monologue stay strictly locked to the narrator voice.
    persona = tags["persona"]
    active_spk = "narrator"
    eff_cast = cast
    persona_roughness: Optional[float] = None
    if kind == "dialogue" and persona:
        active_spk = persona
        if persona not in cast:
            eff_cast = dict(cast)
            eff_cast[persona] = CharacterProfile(persona, archetype=persona)
        p_prof = eff_cast[persona]
        # Blend measured persona centroid F0 register with any manual user F0 slider adjustment
        f0_shift_st = float(np.clip(float(p_prof.f0_rel_median_st) + f0_shift_st, -4.0, 4.0))
        if p_prof.physical_gravel > 0.0:
            persona_roughness = float(p_prof.physical_gravel)

    node_dict: Dict[str, Any] = {
        "node_id": int(block.get("index", 0)),
        "fr_text": text,
        "segment_kind": kind,
        "speaker_id": active_spk,
        "directive": {"emotion": emotion},
    }
    if pause_before_ms > 0:
        node_dict["pause_before_ms"] = pause_before_ms
    if include_pause_after and pause_after_ms > 0:
        node_dict["pause_after_ms"] = pause_after_ms

    patch = DirectorPatch(
        node_id=int(block.get("index", 0)),
        phoneme_overrides=pron_overrides,
        phoneme_stretches=stretches,
        energy_level_z=energy_z if abs(energy_z) >= 0.15 else None,
        f0_register_st=f0_shift_st if abs(f0_shift_st) >= 0.25 else None,
        breath_before_ms=breath_before_ms if breath_before_ms >= 60 else None,
        clause_pause_scale=clause_pause_scale if abs(clause_pause_scale - 1.0) >= 0.05 else None,
    )
    plan = compiler.compile_nodes(
        [node_dict],
        cast=eff_cast,
        perspective="close_third",
        patches=[patch],
        window_id=str(block.get("block_id", "blk")),
    )

    # Apply explicit user emotion/vocal_mode/pace scalars cleanly onto every compiled step
    emo_vec = np.zeros(len(EMOTION_AXES), dtype=np.float32)
    if emotion == "neutral" or emo_int <= 0.05:
        emo_vec[_EMO_IDX["neutral"]] = 1.0
    else:
        emo_vec[_EMO_IDX[emotion]] = emo_int
        emo_vec[_EMO_IDX["neutral"]] = max(0.0, 1.0 - emo_int)
        emo_vec /= max(float(emo_vec.sum()), 1e-6)

    eff_pace = float(np.clip(pace_scale * float(speaker_base_pace), 0.65, 1.45))
    for st in plan.steps:
        st.emotion = emo_vec.copy()
        st.vocal_mode = mode_vec.copy()
        idio = st.idiolect.copy()
        idio[0] = eff_pace
        idio[1] = f0_shift_st
        st.idiolect = idio
        if persona_roughness is not None and not st.symbol.startswith("<"):
            st.roughness_override = persona_roughness

    return plan


@dataclass
class RenderResult:
    wav: np.ndarray
    sample_rate: int
    track_a_preview: str
    num_tokens: int


class SynthesizerBackend(Protocol):
    """Pluggable single-block synthesizer interface (real Liseor-CFM v2 or offline Mock)."""

    backend_name: str
    device_name: str
    sample_rate: int

    def render_block(self, block: Dict[str, Any]) -> RenderResult: ...


def _load_persona_bank_catalog(
    speaker_bank_path: Optional[Path],
    *,
    speaker_key: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, np.ndarray]], Dict[str, CharacterProfile]]:
    """Load narrator + optional multi-persona embeddings & archetypes from speaker/persona banks."""
    default_arch = "narrator_deep_gravel"
    merged_raw: Dict[str, Dict[str, Any]] = {}
    if speaker_bank_path and speaker_bank_path.is_file():
        sb = json.loads(speaker_bank_path.read_text(encoding="utf-8"))
        if isinstance(sb, dict):
            for k, v in sb.items():
                if isinstance(v, dict):
                    merged_raw[str(k)] = v
        # Sibling persona_bank.json carries dedicated semi-supervised character personas when present
        pb_path = speaker_bank_path.parent / "persona_bank.json"
        if pb_path.is_file():
            pb = json.loads(pb_path.read_text(encoding="utf-8"))
            if isinstance(pb, dict):
                for k, v in pb.items():
                    if isinstance(v, dict):
                        merged_raw[str(k)] = v

    if not merged_raw:
        return [], None, {"narrator": CharacterProfile("narrator", archetype=default_arch)}

    fr_pool = {
        k: v
        for k, v in merged_raw.items()
        if str(v.get("lang", "fr")).lower().startswith("fr") and not k.startswith("ears_")
    }
    pool = fr_pool if fr_pool else merged_raw

    # Pick narrator default: explicit speaker_key > narrator_neutral persona > first French voice
    narr_key: Optional[str] = None
    if speaker_key and speaker_key in pool:
        narr_key = speaker_key
    else:
        for k, v in pool.items():
            if str(v.get("archetype", "")).strip().lower() == "narrator_neutral":
                narr_key = k
                break
        if narr_key is None:
            narr_key = next(iter(pool.keys()))

    narr_entry = pool[narr_key]
    narr_arch = str(narr_entry.get("archetype", default_arch)).strip().lower()
    if narr_arch not in _VALID_PERSONAS:
        narr_arch = default_arch

    emb_bank: Dict[str, np.ndarray] = {}
    cast: Dict[str, CharacterProfile] = {"narrator": CharacterProfile("narrator", archetype=narr_arch)}
    if "embedding" in narr_entry:
        emb_bank["narrator"] = np.asarray(narr_entry["embedding"], dtype=np.float32)

    narr_f0_st = float(narr_entry.get("f0_rel_median_st", 0.0) or 0.0)
    personas_by_arch: Dict[str, Dict[str, Any]] = {}
    for k, v in pool.items():
        arch = str(v.get("archetype", "")).strip().lower()
        if arch not in _VALID_PERSONAS:
            continue
        if "embedding" in v:
            emb_bank[arch] = np.asarray(v["embedding"], dtype=np.float32)
        if arch == "narrator_neutral":
            rel_f0 = 0.0
            rg_prior = 0.0
        else:
            raw_f0 = v.get("f0_rel_median_st")
            rel_f0 = round(float(np.clip(0.65 * (float(raw_f0) - narr_f0_st), -3.2, 3.2)), 2) if raw_f0 is not None else 0.0
            raw_rg = v.get("roughness_mean")
            rg_prior = round(float(np.clip(float(raw_rg), 0.0, 0.50)), 3) if raw_rg is not None else 0.0
        cast[arch] = CharacterProfile(arch, archetype=arch, f0_rel_median_st=rel_f0, physical_gravel=rg_prior)
        # Prefer explicit persona_bank entries (have train_spans) over legacy single-voice alias
        prev = personas_by_arch.get(arch)
        if prev is None or ("train_spans" in v and "train_spans" not in prev):
            personas_by_arch[arch] = {
                "archetype": arch,
                "archetype_id": int(v.get("archetype_id", 0)),
                "key": k,
                "f0_rel_median_st": v.get("f0_rel_median_st"),
                "roughness_mean": v.get("roughness_mean"),
                "train_hours": v.get("train_hours"),
            }

    personas_meta = sorted(
        personas_by_arch.values(),
        key=lambda x: (0 if x["archetype"] == "narrator_neutral" else 1, int(x["archetype_id"]), str(x["archetype"])),
    )
    return personas_meta, (emb_bank or None), cast


class MockStudioBackend:
    """Fast deterministic 48 kHz synthetic backend for offline CPU unit & API tests."""

    def __init__(self, sample_rate: int = 48_000, g2p_backend: str = "rules") -> None:
        self.backend_name = "mock_studio_48k"
        self.device_name = "cpu_mock"
        self.sample_rate = sample_rate
        self.audio_cfg = AudioConfig.audiovae_48k()
        self.compiler = DagToScoreCompiler(
            vocab=PhonemeVocab(),
            g2p=FrenchG2P(backend=g2p_backend),
            audio_cfg=self.audio_cfg,
            emit_punct_tokens=True,
        )
        default_personas = (
            "narrator_neutral",
            "male_veteran_gravel",
            "male_elderly_raspy",
            "female_contralto_smoky",
            "male_young_tense",
            "female_young_bright",
        )
        self.available_personas: List[Dict[str, Any]] = [
            {"archetype": a, "archetype_id": ARCHETYPE_NAMES.index(a), "key": f"mock_{a}"}
            for a in default_personas
        ]
        self.cast = {"narrator": CharacterProfile("narrator", archetype="narrator_neutral")}
        for a in default_personas:
            self.cast[a] = CharacterProfile(a, archetype=a)

    def render_block(self, block: Dict[str, Any]) -> RenderResult:
        plan = compile_studio_block_to_plan(block, compiler=self.compiler, cast=self.cast)
        tags = block.get("tags") or {}
        pace = float(np.clip(float(tags.get("pace_scale", 1.0)), 0.7, 1.35))
        words = max(1, len(str(block.get("text", "")).split()))
        dur_s = float(np.clip((words * 0.36) / pace, 0.45, 6.0))
        n = int(round(dur_s * self.sample_rate))
        t = np.arange(n, dtype=np.float32) / float(self.sample_rate)
        f0 = 130.0 * (2.0 ** (float(tags.get("f0_shift_st", 0.0)) / 12.0))
        amp = float(np.clip(0.18 * (1.0 + 0.25 * float(tags.get("energy_z", 0.0))), 0.04, 0.55))
        env = np.minimum(1.0, np.minimum(t * 20.0, (dur_s - t) * 20.0)).clip(0.0, 1.0)
        wav = (amp * env * np.sin(2.0 * np.pi * f0 * t)).astype(np.float32)
        dbg = plan.to_debug_summary()
        track_a = " | ".join(b.get("track_a", "") for b in dbg.get("blocks") or [])
        return RenderResult(wav=wav, sample_rate=self.sample_rate, track_a_preview=track_a, num_tokens=len(plan.steps))


class LiseorCFMStudioBackend:
    """Real local Liseor-CFM v2 + VoxCPM2 AudioVAE v2 (48 kHz) single-block synthesizer.

    Lazy-loads weights on first render and serializes GPU calls cleanly under one lock.
    """

    def __init__(
        self,
        checkpoint_path: Path,
        model_config_path: Optional[Path] = None,
        speaker_bank_path: Optional[Path] = None,
        *,
        speaker_key: Optional[str] = None,
        device: str = "auto",
        audiovae_dir: Optional[Path] = None,
        nfe: int = 24,
        cfg_scale: float = 2.0,
        temperature: float = 0.96,
        sway_coef: float = -0.5,
        solver: str = "rk2",
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.model_config_path = Path(model_config_path) if model_config_path is not None else None
        self.speaker_bank_path = Path(speaker_bank_path) if speaker_bank_path else None
        self.speaker_key = speaker_key
        self.requested_device = device
        self.audiovae_dir = Path(audiovae_dir) if audiovae_dir else None
        self.nfe = nfe
        self.cfg_scale = cfg_scale
        self.temperature = temperature
        self.sway_coef = sway_coef
        self.solver = solver
        self.sample_rate = 48_000
        # Include checkpoint fingerprint + speaker + sampler args so distinct models/settings never collide in cache
        try:
            st = self.checkpoint_path.stat()
            ck_fp = f"{self.checkpoint_path.resolve()}:{st.st_size}:{st.st_mtime_ns}"
        except OSError:
            ck_fp = str(self.checkpoint_path)
        self._vocal_mode_support = load_vocal_mode_support(self.checkpoint_path)
        self._speaker_base_pace = load_speaker_base_pace(self.checkpoint_path)
        sup_fp = json.dumps(self._vocal_mode_support or {}, sort_keys=True)
        tag_raw = (
            f"{ck_fp}|spk={speaker_key}|nfe={nfe}|cfg={cfg_scale}|t={temperature}|sw={sway_coef}|"
            f"sol={solver}|bp={self._speaker_base_pace:.4f}|natp=1|sup={sup_fp}"
        )
        self.backend_name = f"liseor_cfm_v2_{self.checkpoint_path.stem}_{hashlib.sha256(tag_raw.encode('utf-8')).hexdigest()[:8]}"
        self.device_name = device
        self._lock = threading.Lock()
        self._loaded = False
        self._model: Any = None
        self._vae: Any = None
        self._cfg: Optional[ModelConfig] = None
        self._compiler: Optional[DagToScoreCompiler] = None
        self._emb_bank: Optional[Dict[str, np.ndarray]] = None
        self._cast: Dict[str, CharacterProfile] = {}
        self.available_personas, _, _ = _load_persona_bank_catalog(
            self.speaker_bank_path, speaker_key=self.speaker_key
        )

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        import torch
        from .audiovae_wrapper import VoxCPM2AudioVAE
        from .model import LiseorCFM

        if self.requested_device == "auto":
            dev_str = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            dev_str = self.requested_device
        dev = torch.device(dev_str)
        self.device_name = dev_str

        ck = torch.load(self.checkpoint_path, map_location=dev, weights_only=False)
        if self.model_config_path is not None and self.model_config_path.is_file():
            cfg = ModelConfig.load_json(self.model_config_path)
        elif isinstance(ck, dict) and isinstance(ck.get("model_config"), dict):
            cfg = ModelConfig.from_dict(ck["model_config"])
        else:
            raise FileNotFoundError(
                f"Neither model_config_path ({self.model_config_path}) nor embedded ck['model_config'] found."
            )
        sd = ck["ema_model"] if isinstance(ck, dict) and "ema_model" in ck else ck
        model = LiseorCFM(cfg).to(dev)
        model.load_state_dict(sd)
        model.eval()

        vae = VoxCPM2AudioVAE(model_dir=self.audiovae_dir, device=dev_str)
        personas_meta, emb_bank, cast = _load_persona_bank_catalog(
            self.speaker_bank_path, speaker_key=self.speaker_key
        )
        self.available_personas = personas_meta
        self._cfg = cfg
        self._model = model
        self._vae = vae
        self._emb_bank = emb_bank
        self._cast = cast
        self._compiler = DagToScoreCompiler(
            vocab=PhonemeVocab(),
            g2p=FrenchG2P(backend="auto"),
            audio_cfg=cfg.audio,
            emit_punct_tokens=(cfg.vocab_size >= 59),
            natural_punct_pauses=True,
        )
        self.sample_rate = cfg.audio.sample_rate
        self._loaded = True

    def render_block(self, block: Dict[str, Any]) -> RenderResult:
        import torch
        from .model import decode_target_to_wav

        with self._lock:
            self._ensure_loaded()
            assert self._cfg is not None and self._compiler is not None
            plan = compile_studio_block_to_plan(
                block,
                compiler=self._compiler,
                cast=self._cast,
                vocal_mode_support=self._vocal_mode_support,
                speaker_base_pace=self._speaker_base_pace,
            )
            arrs = plan.to_model_inputs(speaker_bank=self._emb_bank, speaker_emb_dim=self._cfg.cond.speaker_emb_dim)
            inputs = {k: torch.from_numpy(v) for k, v in arrs.items()}
            seed = int(block.get("seed", 42 + int(block.get("index", 0))))
            out = self._model.synthesize(
                inputs,
                nfe=self.nfe,
                cfg_scale=self.cfg_scale,
                temperature=self.temperature,
                sway_coef=self.sway_coef,
                solver=self.solver,
                seed=seed,
            )
            wav, sr = decode_target_to_wav(out["mel"], self._cfg, audiovae_model=self._vae, streaming=True)
            dbg = plan.to_debug_summary()
            track_a = " | ".join(b.get("track_a", "") for b in dbg.get("blocks") or [])
            return RenderResult(wav=wav, sample_rate=sr, track_a_preview=track_a, num_tokens=len(plan.steps))


def attach_whisper_qc_report_to_project(
    project: Dict[str, Any],
    qc_report: Dict[str, Any],
    *,
    g2p: Optional[FrenchG2P] = None,
    per_threshold: float = 0.22,
) -> Dict[str, Any]:
    """Attach phonemically-filtered Whisper QC diffs onto owning Studio blocks in-place.

    Eliminates French homophone noise (`"deux"`/`"2"`, `"s'en mettre"`/`"cent mètres"`) via
    `FrenchG2P` and maps each genuine mispronunciation onto the exact block containing those words.
    """
    from .wer_judge import _tokenize_fr_with_surface, compute_phonemic_qc_diff

    g2p_inst = g2p if g2p is not None else FrenchG2P(backend="auto")
    blocks = project.get("blocks") or []
    by_id = {str(b.get("block_id")): b for b in blocks}

    # Clear stale QC state before re-attaching
    for b in blocks:
        b.pop("whisper_qc", None)

    total_raw_edits = 0
    total_homophones = 0
    total_phonemic_issues = 0
    flagged_blocks = 0

    for win in qc_report.get("windows") or []:
        win_text = str(win.get("text") or "")
        win_hyp = str(win.get("hypothesis") or "")
        bids = [str(x) for x in (win.get("block_ids") or []) if str(x) in by_id]
        if not bids or not win_text:
            continue

        diff = compute_phonemic_qc_diff(win_text, win_hyp, g2p=g2p_inst, per_threshold=per_threshold)
        total_raw_edits += int(diff["raw_edits"])
        total_homophones += int(diff["homophones_filtered"])
        total_phonemic_issues += int(diff["phonemic_issue_count"])

        # Compute each block's aligned word-offset span inside the window (same tokenizer as diff!)
        spans: List[Tuple[str, int, int]] = []
        cursor = 0
        for bid in bids:
            n_w = len(_tokenize_fr_with_surface(str(by_id[bid].get("text") or ""))[0])
            spans.append((bid, cursor, cursor + n_w))
            cursor += n_w

        per_block_issues: Dict[str, List[Dict[str, Any]]] = {bid: [] for bid in bids}
        for iss in diff["issues"]:
            s0 = int(iss["ref_word_start"])
            s1 = max(s0 + 1, int(iss["ref_word_end"]))
            assigned = False
            for bid, b0, b1 in spans:
                if b1 > s0 and b0 < s1:
                    per_block_issues[bid].append(iss)
                    assigned = True
            if not assigned and bids:
                # Insertion at window boundary -> attach to nearest block
                nearest = min(spans, key=lambda sp: min(abs(sp[1] - s0), abs(sp[2] - s0)))[0]
                per_block_issues[nearest].append(iss)

        for bid in bids:
            b_iss = per_block_issues[bid]
            if b_iss:
                status = "mismatch"
                flagged_blocks += 1
            elif diff["homophones_filtered"] > 0:
                status = "homophone_only"
            else:
                status = "clean"
            by_id[bid]["whisper_qc"] = {
                "status": status,
                "raw_edits": int(diff["raw_edits"]),
                "homophones_filtered": int(diff["homophones_filtered"]),
                "issues": b_iss,
                "window_hypothesis": win_hyp,
            }

    summary = {
        "total_raw_edits": total_raw_edits,
        "homophones_filtered": total_homophones,
        "genuine_phonemic_issues": total_phonemic_issues,
        "blocks_flagged": flagged_blocks,
    }
    project["whisper_qc_summary"] = summary
    return summary


class StudioProjectStore:
    """Thread-safe JSON project persistence + SHA-256 WAV cache + chapter stitcher."""

    def __init__(
        self,
        project_path: Path,
        cache_dir: Path,
        backend: SynthesizerBackend,
        reconcile_client: Optional[Any] = None,
    ) -> None:
        self.project_path = Path(project_path)
        self.cache_dir = Path(cache_dir)
        self.export_dir = self.cache_dir / "exports"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.export_dir.mkdir(parents=True, exist_ok=True)
        self.backend = backend
        self.reconcile_client = reconcile_client
        self._lock = threading.Lock()
        self._reconcile_lock = threading.Lock()
        self._block_revs: Dict[str, int] = {}
        self.project: Dict[str, Any] = json.loads(self.project_path.read_text(encoding="utf-8"))

    def _save_locked(self) -> None:
        tmp = self.project_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.project, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.project_path)

    def _find_block_locked(self, block_id: str) -> Optional[Dict[str, Any]]:
        for blk in self.project.get("blocks") or []:
            if str(blk.get("block_id")) == block_id:
                return blk
        return None

    def get_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            blocks = self.project.get("blocks") or []
            counts = {
                "green": 0,
                "orange": 0,
                "red": 0,
                "reviewed": 0,
                "attr_issues": 0,
                "qc_mismatches": 0,
                "qc_homophones_filtered": int((self.project.get("whisper_qc_summary") or {}).get("homophones_filtered", 0)),
            }
            out_blocks = []
            for blk in blocks:
                band = str(blk.get("confidence_band", "green"))
                if band in counts:
                    counts[band] += 1
                if blk.get("reviewed"):
                    counts["reviewed"] += 1
                if str(blk.get("attribution_band", "green")) != "green":
                    counts["attr_issues"] += 1
                if isinstance(blk.get("whisper_qc"), dict) and blk["whisper_qc"].get("status") == "mismatch":
                    counts["qc_mismatches"] += 1
                b_copy = dict(blk)
                key = compute_block_cache_key(blk, self.backend.backend_name)
                wav_p = self.cache_dir / f"{key}.wav"
                b_copy["cached_wav_url"] = f"/api/audio/{key}.wav" if wav_p.is_file() else None
                out_blocks.append(b_copy)
            return {
                "title": self.project.get("title", "Liseor Studio"),
                "narrator": self.project.get("narrator", "dedicated_narrator"),
                "backend": self.backend.backend_name,
                "device": self.backend.device_name,
                "sample_rate": self.backend.sample_rate,
                "characters": list(self.project.get("characters") or []),
                "available_personas": list(getattr(self.backend, "available_personas", [])),
                "whisper_qc_summary": self.project.get("whisper_qc_summary"),
                "summary": {"total": len(blocks), **counts},
                "blocks": out_blocks,
            }

    def import_qc_report(self, qc_report: Dict[str, Any], *, g2p: Optional[FrenchG2P] = None) -> Dict[str, Any]:
        with self._lock:
            summary = attach_whisper_qc_report_to_project(self.project, qc_report, g2p=g2p)
            self._save_locked()
            return summary

    def assign_character_persona(self, speaker_id: str, persona: str) -> Dict[str, Any]:
        """Assign one vocal persona to every spoken dialogue block of `speaker_id` (Narrator Lock preserved)."""
        spk = str(speaker_id or "").strip().lower()
        if not spk or spk in ("narrator", "unknown", "none"):
            raise ValueError(f"Cannot assign character persona to non-character speaker_id: {speaker_id!r}")
        p_norm = str(persona or "").strip().lower()
        if p_norm and p_norm not in _VALID_PERSONAS:
            raise ValueError(f"Invalid persona archetype: {persona!r}")
        with self._lock:
            updated_blocks = 0
            for blk in self.project.get("blocks") or []:
                if (
                    str(blk.get("speaker_id") or "").strip().lower() == spk
                    and str(blk.get("segment_kind") or "narration").strip().lower() == "dialogue"
                ):
                    t_clean = sanitize_studio_tags(blk.get("tags"))
                    t_clean["persona"] = p_norm
                    blk["tags"] = t_clean
                    bid = str(blk.get("block_id"))
                    self._block_revs[bid] = self._block_revs.get(bid, 0) + 1
                    updated_blocks += 1
            for ch in self.project.get("characters") or []:
                if str(ch.get("id") or "").strip().lower() == spk:
                    ch["persona"] = p_norm
            self._save_locked()
            return {"speaker_id": spk, "persona": p_norm, "updated_blocks": updated_blocks}

    def update_block(self, block_id: str, patch: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            blk = self._find_block_locked(block_id)
            if blk is None:
                raise KeyError(f"Block not found: {block_id}")

            prev_kind = str(blk.get("segment_kind") or "narration").strip().lower()
            prev_spk = str(blk.get("speaker_id") or "narrator").strip().lower()

            if "text" in patch and isinstance(patch["text"], str):
                blk["text"] = patch["text"].strip()

            kind_changed = False
            if "segment_kind" in patch:
                sk = str(patch["segment_kind"]).strip().lower()
                if sk == "free_indirect":
                    sk = "narration"
                if sk not in _VALID_SEG_KINDS:
                    raise ValueError(f"Invalid segment_kind: {sk!r}")
                kind_changed = (sk != prev_kind)
                blk["segment_kind"] = sk

            cur_kind = str(blk.get("segment_kind") or "narration").strip().lower()
            spk_changed = False
            confirm_spk = bool(patch.get("confirm_speaker", False))
            if "speaker_id" in patch:
                from .llm_reconcile import _slugify

                raw_in = str(patch["speaker_id"] or "").strip()
                if not raw_in or any(c in raw_in for c in "<>\"'&/\\"):
                    raise ValueError(f"Invalid speaker_id: {raw_in!r}")
                raw_spk = raw_in.lower() if re.fullmatch(r"[a-z0-9_.-]{1,64}", raw_in.lower()) else _slugify(raw_in)
                if not raw_spk:
                    raise ValueError(f"Invalid speaker_id: {raw_in!r}")
                spk_changed = (raw_spk != prev_spk)
                blk["speaker_id"] = raw_spk

            cur_spk = str(blk.get("speaker_id") or "narrator").strip().lower()
            # Re-evaluate attribution confidence ONLY when speaker/kind actually changed or confirmed;
            # never false-promote RED dialogue blocks on an unrelated Play/slider save!
            if spk_changed or kind_changed or confirm_spk:
                invalid_dlg = (cur_kind == "dialogue" and cur_spk in ("", "unknown", "narrator", "none"))
                invalid_mono = (cur_kind == "internal_monologue" and cur_spk in ("", "unknown", "none"))
                if invalid_dlg:
                    blk["attribution_confidence"] = 0.34
                    blk["attribution_band"] = "red"
                    reasons = [r for r in (blk.get("confidence_reasons") or []) if not str(r).startswith("[Personnage]")]
                    reasons.insert(0, "[Personnage] Dialogue sans personnage attribué (speaker_id manquant ou 'narrator')")
                    blk["confidence_reasons"] = reasons
                elif invalid_mono:
                    blk["attribution_confidence"] = 0.45
                    blk["attribution_band"] = "red"
                    reasons = [r for r in (blk.get("confidence_reasons") or []) if not str(r).startswith("[Personnage]")]
                    reasons.insert(0, "[Personnage] Monologue interne sans personnage attribué")
                    blk["confidence_reasons"] = reasons
                else:
                    blk["attribution_confidence"] = 0.98
                    blk["attribution_band"] = "green"
                    reasons = [r for r in (blk.get("confidence_reasons") or []) if not str(r).startswith("[Personnage]")]
                    blk["confidence_reasons"] = reasons or ["Attribution validée manuellement"]
                    blk["provenance"] = "human_reviewed"

                raw_p = blk.get("prosody_confidence")
                p_conf = float(raw_p) if (raw_p is not None and math.isfinite(float(raw_p))) else float(blk.get("confidence", 0.9))
                a_conf = float(blk["attribution_confidence"])
                blk["confidence"] = round(min(a_conf, p_conf), 4)
                blk["confidence_pct"] = int(round(blk["confidence"] * 100.0))
                blk["confidence_band"] = "green" if blk["confidence"] >= 0.75 else ("orange" if blk["confidence"] >= 0.55 else "red")

            if "reviewed" in patch:
                blk["reviewed"] = bool(patch["reviewed"])
            if "seed" in patch:
                blk["seed"] = _coerce_int(patch["seed"], int(blk.get("seed", 42)), 0, 2**31 - 1)
            if "tags" in patch:
                if not isinstance(patch["tags"], dict):
                    raise ValueError("'tags' must be a JSON object")
                merged = dict(blk.get("tags") or {})
                merged.update(patch["tags"])
                blk["tags"] = sanitize_studio_tags(merged)

            # Enforce Glokta Rule whenever block is internal_monologue (including kind switch!)
            if cur_kind == "internal_monologue":
                t_clean = sanitize_studio_tags(blk.get("tags"))
                if t_clean["vocal_mode"] in ("shout", "gravel"):
                    t_clean["vocal_mode"] = "normal"
                    t_clean["vocal_mode_intensity"] = 0.0
                t_clean["f0_shift_st"] = 0.0
                blk["tags"] = t_clean

            self._block_revs[block_id] = self._block_revs.get(block_id, 0) + 1
            self._save_locked()
            key = compute_block_cache_key(blk, self.backend.backend_name)
            wav_p = self.cache_dir / f"{key}.wav"
            out = dict(blk)
            out["cached_wav_url"] = f"/api/audio/{key}.wav" if wav_p.is_file() else None
            return out

    def reconcile_low_confidence(
        self,
        *,
        target_bands: Sequence[str] = ("red",),
        only_attribution_issues: bool = False,
    ) -> Dict[str, Any]:
        """Escalate ONLY low-confidence non-reviewed blocks to configured LLM reconciler without clobbering concurrent edits."""
        from .llm_reconcile import reconcile_studio_blocks, resolve_default_reconcile_client

        valid_bands = [str(b).strip().lower() for b in target_bands if str(b).strip().lower() in ("red", "orange")]
        if not valid_bands:
            raise ValueError("target_bands must include 'red' and/or 'orange'")
        with self._reconcile_lock:
            client = self.reconcile_client if self.reconcile_client is not None else resolve_default_reconcile_client()
            with self._lock:
                blocks_copy = json.loads(json.dumps(self.project.get("blocks") or []))
                chars_copy = json.loads(json.dumps(self.project.get("characters") or []))
                rev_snap = {str(b["block_id"]): self._block_revs.get(str(b["block_id"]), 0) for b in blocks_copy}
            report = reconcile_studio_blocks(
                blocks_copy,
                chars_copy,
                client,
                target_bands=valid_bands,
                only_attribution_issues=bool(only_attribution_issues),
            )
            this_run_ids = set(report.get("reconciled_block_ids") or [])
            rec_by_id = {str(b["block_id"]): b for b in blocks_copy if str(b["block_id"]) in this_run_ids}

            applied_count = 0
            skipped_concurrent = 0
            merged_spk_changed = 0
            merged_emo_changed = 0
            merged_mode_changed = 0
            with self._lock:
                for blk in self.project.get("blocks") or []:
                    bid = str(blk.get("block_id"))
                    if bid not in rec_by_id:
                        continue
                    # Never overwrite blocks edited or reviewed while LLM call was in flight!
                    if (
                        blk.get("reviewed")
                        or self._block_revs.get(bid, 0) != rev_snap.get(bid, 0)
                        or blk.get("provenance") == "human_reviewed"
                    ):
                        skipped_concurrent += 1
                        continue
                    src = rec_by_id[bid]
                    live_tags = sanitize_studio_tags(blk.get("tags"))
                    src_tags = sanitize_studio_tags(src.get("tags"))
                    if src.get("speaker_id") != blk.get("speaker_id"):
                        merged_spk_changed += 1
                    if src_tags["emotion"] != live_tags["emotion"]:
                        merged_emo_changed += 1
                    if src_tags["vocal_mode"] != live_tags["vocal_mode"]:
                        merged_mode_changed += 1

                    # Patch ONLY LLM-owned fields; preserve text, seed, pause, pace, stretch, pronunciation, render cache
                    blk["speaker_id"] = src["speaker_id"]
                    blk["segment_kind"] = src["segment_kind"]
                    live_tags["emotion"] = src_tags["emotion"]
                    live_tags["emotion_intensity"] = src_tags["emotion_intensity"]
                    live_tags["vocal_mode"] = src_tags["vocal_mode"]
                    live_tags["vocal_mode_intensity"] = src_tags["vocal_mode_intensity"]
                    if blk["segment_kind"] == "internal_monologue":
                        live_tags["f0_shift_st"] = 0.0
                    blk["tags"] = live_tags
                    for cf in (
                        "attribution_confidence",
                        "attribution_band",
                        "prosody_confidence",
                        "prosody_band",
                        "confidence",
                        "confidence_pct",
                        "confidence_band",
                        "confidence_reasons",
                        "provenance",
                        "llm_audit",
                    ):
                        if cf in src:
                            blk[cf] = src[cf]
                    self._block_revs[bid] = self._block_revs.get(bid, 0) + 1
                    applied_count += 1
                self._save_locked()

            report["reconciled_blocks"] = applied_count
            report["speakers_changed"] = merged_spk_changed
            report["emotions_changed"] = merged_emo_changed
            report["modes_changed"] = merged_mode_changed
            report["skipped_concurrent_edits"] = skipped_concurrent
            return report

    def render_block(self, block_id: str, force: bool = False) -> Dict[str, Any]:
        with self._lock:
            blk = self._find_block_locked(block_id)
            if blk is None:
                raise KeyError(f"Block not found: {block_id}")
            blk_snap = json.loads(json.dumps(blk))
            blk_snap["tags"] = sanitize_studio_tags(blk_snap.get("tags"))
            key = compute_block_cache_key(blk_snap, self.backend.backend_name)
            wav_p = self.cache_dir / f"{key}.wav"
            pause_after_snap = int(blk_snap["tags"]["pause_after_ms"])

        t0 = time.time()
        cache_hit = wav_p.is_file() and (not force)
        if cache_hit:
            info = sf.info(str(wav_p))
            dur_s = round(float(info.duration), 3)
            render_ms = 0
            track_a = str(blk_snap.get("track_a_preview") or "")
        else:
            res = self.backend.render_block(blk_snap)
            # Unique per-write temp file avoids concurrent PermissionError/truncation under ThreadingHTTPServer
            tmp_wav = self.cache_dir / f"{key}.{uuid.uuid4().hex[:8]}.tmp.wav"
            try:
                sf.write(str(tmp_wav), np.clip(res.wav, -1.0, 1.0), res.sample_rate)
                tmp_wav.replace(wav_p)
            finally:
                tmp_wav.unlink(missing_ok=True)
            dur_s = round(len(res.wav) / float(res.sample_rate), 3)
            render_ms = int(round((time.time() - t0) * 1000.0))
            track_a = res.track_a_preview

        with self._lock:
            blk_live = self._find_block_locked(block_id)
            if blk_live is not None and compute_block_cache_key(blk_live, self.backend.backend_name) == key:
                blk_live["last_duration_s"] = dur_s
                blk_live["last_render_ms"] = render_ms
                if track_a:
                    blk_live["track_a_preview"] = track_a
                self._save_locked()

        return {
            "block_id": block_id,
            "cache_key": key,
            "pause_after_ms": pause_after_snap,
            "wav_url": f"/api/audio/{key}.wav?t={int(time.time() * 1000)}",
            "cache_hit": cache_hit,
            "duration_s": dur_s,
            "render_ms": render_ms,
            "track_a_preview": track_a,
        }

    def export_chapter(self) -> Dict[str, Any]:
        with self._lock:
            block_ids = [str(b["block_id"]) for b in (self.project.get("blocks") or [])]

        parts: List[np.ndarray] = []
        sr = self.backend.sample_rate
        rendered_new = 0
        for bid in block_ids:
            r_meta = self.render_block(bid, force=False)
            if not r_meta["cache_hit"]:
                rendered_new += 1
            # Use exact rendered `cache_key` & snapshot `pause_after_ms` (zero TOCTOU race!)
            wav, file_sr = sf.read(str(self.cache_dir / f"{r_meta['cache_key']}.wav"), dtype="float32")
            sr = int(file_sr)
            parts.append(wav)
            p_after_ms = int(r_meta["pause_after_ms"])
            if p_after_ms > 0:
                parts.append(np.zeros(int(round(p_after_ms / 1000.0 * sr)), dtype=np.float32))

        full_wav = np.concatenate(parts) if parts else np.zeros(sr // 4, dtype=np.float32)
        slug = re.sub(r"[^A-Za-z0-9_-]+", "_", str(self.project.get("title", "chapter"))).strip("_")[:48] or "chapter"
        out_name = f"{slug}_{int(time.time())}_{uuid.uuid4().hex[:6]}.wav"
        out_p = self.export_dir / out_name
        tmp_out = self.export_dir / f"{out_name}.tmp.wav"
        try:
            sf.write(str(tmp_out), np.clip(full_wav, -1.0, 1.0), sr)
            tmp_out.replace(out_p)
        finally:
            tmp_out.unlink(missing_ok=True)
        return {
            "export_url": f"/api/export/{out_name}",
            "file_name": out_name,
            "num_blocks": len(block_ids),
            "rendered_new": rendered_new,
            "duration_s": round(len(full_wav) / float(sr), 2),
            "sample_rate": sr,
        }


STUDIO_HTML = r"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Liseor Studio — Éditeur de Tags & Écoute Live 48 kHz</title>
<style>
  :root {
    --bg: #0f1117; --panel: #171a23; --panel-2: #1f2431; --border: #2c3345;
    --text: #e6ebf5; --muted: #9aa5be; --accent: #6ea8fe;
    --green: #2ecc71; --orange: #f39c12; --red: #e74c3c;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); }
  header { position: sticky; top: 0; z-index: 20; background: rgba(15,17,23,0.95); backdrop-filter: blur(8px); border-bottom: 1px solid var(--border); padding: 14px 22px; }
  .top-row { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between; }
  h1 { margin: 0; font-size: 18px; letter-spacing: 0.2px; }
  .pills { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; font-size: 12px; }
  .pill { padding: 4px 10px; border-radius: 999px; background: var(--panel-2); border: 1px solid var(--border); color: var(--muted); }
  .pill.green { border-color: var(--green); color: #9cf5bf; }
  .pill.orange { border-color: var(--orange); color: #ffd48a; }
  .pill.red { border-color: var(--red); color: #ffa69e; }
  .toolbar { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; align-items: center; }
  button { cursor: pointer; border: 1px solid var(--border); background: var(--panel-2); color: var(--text); padding: 6px 12px; border-radius: 7px; font-size: 13px; }
  button:hover { border-color: var(--accent); }
  button.active { background: #263859; border-color: var(--accent); color: #fff; }
  button.primary { background: #2563eb; border-color: #3b82f6; color: #fff; font-weight: 600; }
  button.primary:hover { background: #1d4ed8; }
  button.play-btn { background: #16a34a; border-color: #22c55e; color: #fff; font-weight: 600; min-width: 118px; }
  button.play-btn:hover { background: #15803d; }
  button.play-btn.busy { background: #475569; border-color: #64748b; }
  input[type=search], input[type=text], input[type=number], select, textarea {
    background: #10131b; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 5px 8px; font-size: 13px;
  }
  main { max-width: 1160px; margin: 18px auto 60px; padding: 0 18px; display: flex; flex-direction: column; gap: 14px; }
  .card { background: var(--panel); border: 1px solid var(--border); border-left: 5px solid var(--green); border-radius: 10px; padding: 14px 16px; }
  .card.band-orange { border-left-color: var(--orange); }
  .card.band-red { border-left-color: var(--red); }
  .card.reviewed { opacity: 0.78; }
  .card-head { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; justify-content: space-between; margin-bottom: 8px; }
  .card-left { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .blk-id { font-family: ui-monospace, monospace; font-size: 12px; color: var(--muted); }
  .kind-tag { font-size: 11px; text-transform: uppercase; letter-spacing: 0.5px; padding: 2px 7px; border-radius: 4px; background: #222838; color: #b9c6e4; }
  .conf-badge { font-size: 12px; font-weight: 600; padding: 2px 9px; border-radius: 999px; }
  .conf-green { background: rgba(46,204,113,0.16); color: #8af5b5; }
  .conf-orange { background: rgba(243,156,18,0.18); color: #ffd48a; }
  .conf-red { background: rgba(231,76,60,0.20); color: #ffaba3; }
  .reasons { font-size: 12px; color: var(--muted); margin: 2px 0 8px; }
  .qc-box { background: rgba(231,76,60,0.12); border: 1px solid rgba(231,76,60,0.45); border-radius: 7px; padding: 7px 10px; margin: 4px 0 8px; font-size: 12px; color: #ffd0cb; display: flex; flex-direction: column; gap: 5px; }
  .qc-row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; justify-content: space-between; }
  .qc-ipa { font-family: ui-monospace, monospace; font-size: 11px; color: #fca5a5; }
  .qc-ok-pill { font-size: 11px; padding: 2px 7px; border-radius: 999px; background: rgba(46,204,113,0.14); color: #8af5b5; }
  .en-ref { font-size: 12px; color: #8da0c4; font-style: italic; margin-bottom: 6px; }
  .blk-text { width: 100%; min-height: 48px; resize: vertical; font-size: 15px; line-height: 1.45; margin-bottom: 10px; }
  .controls-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(155px, 1fr)); gap: 8px 10px; margin-bottom: 10px; }
  .ctrl { display: flex; flex-direction: column; gap: 3px; font-size: 11px; color: var(--muted); }
  .ctrl-row { display: flex; align-items: center; gap: 6px; }
  .actions { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
  audio { height: 34px; max-width: 340px; }
  .status-txt { font-size: 12px; color: var(--muted); }
  details.trace { margin-top: 8px; font-size: 12px; color: var(--muted); }
  details.trace pre { background: #0c0e14; padding: 8px; border-radius: 6px; overflow-x: auto; color: #a7b8d8; white-space: pre-wrap; }
  #export-bar { margin-top: 10px; display: none; align-items: center; gap: 12px; padding: 8px 12px; background: #142238; border: 1px solid #2b4b7c; border-radius: 8px; font-size: 13px; }
</style>
</head>
<body>
<header>
  <div class="top-row">
    <h1 id="proj-title">Liseor Studio — Chargement...</h1>
    <div class="pills" id="kpi-pills"></div>
  </div>
  <div class="toolbar">
    <button class="filter-btn active" data-filter="all">Tous</button>
    <button class="filter-btn" data-filter="check">À vérifier (Orange + Rouge)</button>
    <button class="filter-btn" data-filter="red">Rouge uniquement</button>
    <button class="filter-btn" data-filter="attr">Personnage à vérifier</button>
    <button class="filter-btn" data-filter="qc">🎧 QC Phonèmes</button>
    <button class="filter-btn" data-filter="unreviewed">Non validés</button>
    <input id="search-box" type="search" placeholder="Filtrer par texte ou personnage..." />
    <button id="reconcile-btn" title="Escalader uniquement les blocs Rouges au LLM avec la CastBible">🤖 Réconcilier Rouges (LLM)</button>
    <button id="export-btn" class="primary" style="margin-left:auto">Assembler &amp; Exporter le chapitre (48 kHz)</button>
  </div>
  <div id="reconcile-bar" style="display:none;margin-top:8px;padding:7px 12px;background:#1e1b33;border:1px solid #5b4b99;border-radius:8px;font-size:12px;color:#d6ccff"></div>
  <div id="export-bar">
    <span id="export-info"></span>
    <audio id="export-audio" controls></audio>
    <a id="export-link" download style="color:#93c5fd">Télécharger WAV</a>
  </div>
</header>
<main id="blocks-container"></main>
<script>
const EMOTIONS = ["neutral","anger","fear","sad","tense","ironic","warm"];
const MODES = ["normal","shout","whisper","gravel","tremor","breathy"];
const KINDS = ["narration","dialogue","attribution","internal_monologue"];
const PERSONA_LABELS = {
  "": "Auto (Narrateur)",
  "narrator_neutral": "Narrateur neutre",
  "narrator_deep_gravel": "Narrateur grave",
  "narrator_warm_literary": "Narrateur littéraire",
  "male_veteran_gravel": "Vétéran grave / rocailleux",
  "male_elderly_raspy": "Âgé râpeux / sec",
  "female_contralto_smoky": "Femme contralto / posée",
  "male_young_tense": "Homme jeune / tendu",
  "female_young_bright": "Voix vive / aiguë",
  "male_noble_arrogant": "Noble hautain",
  "male_whisper_menacing": "Chuchoté menaçant",
  "female_elderly_cracked": "Femme âgée / cassée",
  "female_aristocrat_cold": "Aristocrate froide",
};
let state = { blocks: [], characters: [], personas: [], filter: "all", query: "" };

async function loadProject() {
  const res = await fetch("/api/project");
  const data = await res.json();
  state.blocks = data.blocks || [];
  state.characters = data.characters || [];
  state.personas = data.available_personas || [];
  document.getElementById("proj-title").textContent = `${data.title} (${data.backend} · ${data.device})`;
  const s = data.summary || {};
  document.getElementById("kpi-pills").innerHTML = `
    <span class="pill">Total: ${s.total || 0} blocs</span>
    <span class="pill green">Vert: ${s.green || 0}</span>
    <span class="pill orange">Orange: ${s.orange || 0}</span>
    <span class="pill red">Rouge: ${s.red || 0}</span>
    <span class="pill">Perso à vérifier: ${s.attr_issues || 0}</span>
    <span class="pill ${(s.qc_mismatches || 0) > 0 ? "red" : "green"}">QC Phonèmes: ${s.qc_mismatches || 0} blocs (${s.qc_homophones_filtered || 0} homophones filtrés)</span>
    <span class="pill">Validés: ${s.reviewed || 0}/${s.total || 0}</span>
  `;
  renderBlocks();
}

function passesFilter(b) {
  if (state.filter === "check" && b.confidence_band === "green") return false;
  if (state.filter === "red" && b.confidence_band !== "red") return false;
  if (state.filter === "attr" && (b.attribution_band || "green") === "green") return false;
  if (state.filter === "qc" && !(b.whisper_qc && b.whisper_qc.status === "mismatch")) return false;
  if (state.filter === "unreviewed" && b.reviewed) return false;
  if (state.query) {
    const q = state.query.toLowerCase();
    const hay = `${b.text || ""} ${b.en_text || ""} ${b.speaker_id || ""} ${(b.confidence_reasons || []).join(" ")}`.toLowerCase();
    if (!hay.includes(q)) return false;
  }
  return true;
}

function pronToStr(obj) {
  if (!obj || typeof obj !== "object") return "";
  return Object.entries(obj).map(([k, v]) => `${k}=${Array.isArray(v) ? v.join(" ") : v}`).join("; ");
}

function strToPron(s) {
  const out = {};
  for (const part of (s || "").split(";")) {
    const p = part.trim();
    const eq = p.indexOf("=");
    if (eq > 0) {
      const k = p.slice(0, eq).trim();
      const phs = p.slice(eq + 1).trim().split(/\s+/).filter(Boolean);
      if (k && phs.length) out[k] = phs;
    }
  }
  return out;
}

function collectCardPayload(card) {
  const pEl = card.querySelector(".f-persona");
  return {
    text: card.querySelector(".blk-text").value,
    segment_kind: card.querySelector(".f-kind").value,
    speaker_id: card.querySelector(".f-spk").value,
    tags: {
      persona: pEl && !pEl.disabled ? pEl.value : "",
      emotion: card.querySelector(".f-emo").value,
      emotion_intensity: parseFloat(card.querySelector(".f-emo-int").value),
      vocal_mode: card.querySelector(".f-mode").value,
      vocal_mode_intensity: parseFloat(card.querySelector(".f-mode-int").value),
      pace_scale: parseFloat(card.querySelector(".f-pace").value),
      energy_z: parseFloat(card.querySelector(".f-energy").value),
      f0_shift_st: parseFloat(card.querySelector(".f-f0").value),
      pause_after_ms: parseInt(card.querySelector(".f-pause").value, 10) || 0,
      breath_before_ms: parseInt(card.querySelector(".f-breath").value, 10) || 0,
      clause_pause_scale: parseFloat(card.querySelector(".f-cps").value) || 1.0,
      stretch_word: card.querySelector(".f-sw").value.trim(),
      stretch_factor: parseFloat(card.querySelector(".f-sf").value) || 1.8,
      pronunciation_overrides: strToPron(card.querySelector(".f-pron").value),
    },
  };
}

function escHtml(v) {
  return String(v ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}

function numVal(v, dflt) {
  const n = Number(v);
  return Number.isFinite(n) ? n : dflt;
}

async function saveBlock(blockId, payload) {
  const res = await fetch(`/api/block/${encodeURIComponent(blockId)}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const updated = await res.json();
  if (!res.ok) {
    if (res.status === 404) {
      await loadProject();
      throw new Error("Projet rechargé depuis le serveur — recliquez sur Play.");
    }
    throw new Error(updated.error || `HTTP ${res.status}`);
  }
  const idx = state.blocks.findIndex(x => x.block_id === blockId);
  if (idx >= 0) state.blocks[idx] = updated;
  return updated;
}

function renderBlocks() {
  const root = document.getElementById("blocks-container");
  root.innerHTML = "";
  const shown = state.blocks.filter(passesFilter);
  if (!shown.length) {
    root.innerHTML = `<div class="card"><p style="margin:0;color:var(--muted)">Aucun bloc ne correspond à ce filtre.</p></div>`;
    return;
  }
  for (const b of shown) {
    const t = b.tags || {};
    const band = ["green","orange","red"].includes(b.confidence_band) ? b.confidence_band : "green";
    const card = document.createElement("div");
    card.className = `card band-${band}${b.reviewed ? " reviewed" : ""}`;
    card.dataset.blockId = String(b.block_id || "");
    const emoOpts = EMOTIONS.map(e => `<option value="${e}" ${t.emotion === e ? "selected" : ""}>${e}</option>`).join("");
    const modeOpts = MODES.map(m => `<option value="${m}" ${t.vocal_mode === m ? "selected" : ""}>${m}</option>`).join("");
    const kindOpts = KINDS.map(k => `<option value="${k}" ${(b.segment_kind || "narration") === k ? "selected" : ""}>${k}</option>`).join("");
    const curSpk = String(b.speaker_id || "narrator").toLowerCase();
    const curKind = String(b.segment_kind || "narration").toLowerCase();
    const curPersona = String(t.persona || "").toLowerCase();
    const personaPool = [""];
    const pSeen = new Set([""]);
    const rawPList = (state.personas && state.personas.length)
      ? state.personas.map(p => String(p.archetype || "").toLowerCase())
      : ["narrator_neutral","male_veteran_gravel","male_elderly_raspy","female_contralto_smoky","male_young_tense","female_young_bright"];
    for (const a of [...rawPList, curPersona]) {
      if (a && !pSeen.has(a)) { pSeen.add(a); personaPool.push(a); }
    }
    const isDialogue = curKind === "dialogue";
    const personaOpts = isDialogue
      ? personaPool.map(a => `<option value="${escHtml(a)}" ${a === curPersona ? "selected" : ""}>${escHtml(PERSONA_LABELS[a] || a)}</option>`).join("")
      : `<option value="" selected>Narrateur verrouillé</option>`;
    const applyCastBtn = (isDialogue && curSpk && curSpk !== "narrator" && curSpk !== "unknown")
      ? `<button type="button" class="cast-persona-btn" title="Appliquer ce persona à toutes les répliques de ${escHtml(curSpk)}">Appliquer à ${escHtml(curSpk)}</button>`
      : "";
    const spkSeen = new Set();
    const spkPool = [];
    for (const c of [{ id: "narrator", canonical_name: "Narrateur" }, { id: "unknown", canonical_name: "Inconnu (?)" }, ...(state.characters || []), { id: curSpk, canonical_name: curSpk }]) {
      const cid = String(c.id || "").toLowerCase();
      if (cid && !spkSeen.has(cid)) { spkSeen.add(cid); spkPool.push({ id: cid, canonical_name: c.canonical_name || cid }); }
    }
    const spkOpts = spkPool.map(c => `<option value="${escHtml(c.id)}" ${c.id === curSpk ? "selected" : ""}>${escHtml(c.canonical_name)} (${escHtml(c.id)})</option>`).join("");
    const attrBand = ["green","orange","red"].includes(b.attribution_band) ? b.attribution_band : "green";
    const prosBand = ["green","orange","red"].includes(b.prosody_band) ? b.prosody_band : band;
    const attrPct = Math.round(numVal(b.attribution_confidence, 0.95) * 100);
    const prosPct = Math.round(numVal(b.prosody_confidence, numVal(b.confidence, 0.9)) * 100);
    const reasons = (b.confidence_reasons || []).join(" · ");
    const enHtml = b.en_text ? `<div class="en-ref">EN : « ${escHtml(b.en_text)} »</div>` : "";
    const emoInt = numVal(t.emotion_intensity, 0.35);
    const modeInt = numVal(t.vocal_mode_intensity, 0.0);
    const paceVal = numVal(t.pace_scale, 1.0);
    const enVal = numVal(t.energy_z, 0.0);
    const f0Val = numVal(t.f0_shift_st, 0.0);
    const pauseVal = Math.round(numVal(t.pause_after_ms, 260));
    const breathVal = Math.round(numVal(t.breath_before_ms, 0));
    const cpsVal = numVal(t.clause_pause_scale, 1.0);
    const sfVal = numVal(t.stretch_factor, 1.8);
    const qc = b.whisper_qc || null;
    let qcHtml = "";
    if (qc && qc.status === "mismatch" && Array.isArray(qc.issues) && qc.issues.length) {
      const rows = qc.issues.map((iss, ii) => `
        <div class="qc-row">
          <div>
            <strong>Attendu :</strong> « ${escHtml(iss.ref_phrase || "∅")} » <span class="qc-ipa">/${escHtml(iss.ref_ipa || "")}/</span>
            &nbsp;≠&nbsp;
            <strong>Entendu :</strong> « ${escHtml(iss.hyp_phrase || "∅")} » <span class="qc-ipa">/${escHtml(iss.hyp_ipa || "")}/</span>
            (PER ${escHtml(iss.per_pct)}%)
          </div>
          ${iss.ref_phrase ? `<button type="button" class="qc-fill-btn" data-word="${escHtml(iss.ref_phrase.split(" ")[0])}" data-ipa="${escHtml(iss.ref_ipa || "")}">Pré-remplir IPA</button>` : ""}
        </div>`).join("");
      qcHtml = `<div class="qc-box"><div>🎧 <strong>QC Whisper Phonèmes</strong> (${qc.issues.length} écart${qc.issues.length > 1 ? "s" : ""} réel${qc.issues.length > 1 ? "s" : ""})</div>${rows}</div>`;
    } else if (qc && qc.status === "homophone_only") {
      qcHtml = `<div style="margin:2px 0 6px"><span class="qc-ok-pill">✓ Whisper : ${qc.homophones_filtered} homophone(s) filtré(s) — 0 erreur phonémique</span></div>`;
    }
    const audioHtml = b.cached_wav_url
      ? `<audio class="blk-audio" controls preload="none" src="${escHtml(b.cached_wav_url)}"></audio>`
      : `<audio class="blk-audio" controls style="display:none"></audio>`;
    card.innerHTML = `
      <div class="card-head">
        <div class="card-left">
          <span class="blk-id">#${escHtml(b.index)} (${escHtml(b.block_id)})</span>
          <select class="f-kind" title="Type de segment">${kindOpts}</select>
          <select class="f-spk" title="Personnage attribué (CastBible)">${spkOpts}</select>
          <span class="conf-badge conf-${band}">Global ${escHtml(b.confidence_pct ?? 90)}%</span>
          <span class="conf-badge conf-${attrBand}" title="Confiance attribution personnage">Perso ${attrPct}%</span>
          <span class="conf-badge conf-${prosBand}" title="Confiance tags/émotions">Tags ${prosPct}%</span>
        </div>
        <button class="rev-btn">${b.reviewed ? "✓ Validé" : "Valider"}</button>
      </div>
      <div class="reasons">${escHtml(reasons)}</div>
      ${qcHtml}
      ${enHtml}
      <textarea class="blk-text"></textarea>
      <div class="controls-grid">
        <label class="ctrl">Persona vocale<select class="f-persona" ${isDialogue ? "" : "disabled"}>${personaOpts}</select></label>
        <label class="ctrl">Émotion<select class="f-emo">${emoOpts}</select></label>
        <label class="ctrl">Intensité émotion (<span class="v-emo">${emoInt.toFixed(2)}</span>)<input class="f-emo-int" type="range" min="0" max="1" step="0.05" value="${emoInt}" /></label>
        <label class="ctrl">Mode vocal<select class="f-mode">${modeOpts}</select></label>
        <label class="ctrl">Intensité mode (<span class="v-mode">${modeInt.toFixed(2)}</span>)<input class="f-mode-int" type="range" min="0" max="1" step="0.05" value="${modeInt}" /></label>
        <label class="ctrl">Débit (<span class="v-pace">${paceVal.toFixed(2)}×</span>)<input class="f-pace" type="range" min="0.75" max="1.30" step="0.02" value="${paceVal}" /></label>
        <label class="ctrl">Énergie (<span class="v-en">${enVal.toFixed(1)}</span>)<input class="f-energy" type="range" min="-2.0" max="2.0" step="0.1" value="${enVal}" /></label>
        <label class="ctrl">Hauteur F0 (<span class="v-f0">${f0Val.toFixed(1)} st</span>)<input class="f-f0" type="range" min="-3.5" max="3.5" step="0.2" value="${f0Val}" /></label>
        <label class="ctrl">Pause après (ms)<input class="f-pause" type="number" min="0" max="2000" step="20" value="${pauseVal}" /></label>
        <label class="ctrl">Pause virgules (<span class="v-cps">${cpsVal.toFixed(2)}×</span>)<input class="f-cps" type="range" min="0.30" max="2.40" step="0.10" value="${cpsVal}" /></label>
        <label class="ctrl">Respiration avant (ms)<input class="f-breath" type="number" min="0" max="400" step="20" value="${breathVal}" /></label>
        <label class="ctrl">Mot étiré<input class="f-sw" type="text" placeholder="ex: vaste" value="${escHtml(t.stretch_word || "")}" /></label>
        <label class="ctrl">Facteur étirement<input class="f-sf" type="number" min="1.0" max="3.0" step="0.1" value="${sfVal}" /></label>
        <label class="ctrl">Prononciation IPA<input class="f-pron" type="text" placeholder="mot=f o n ɛ m" value="${escHtml(pronToStr(t.pronunciation_overrides))}" /></label>
      </div>
      <div class="actions">
        <button class="play-btn">▶ Play / Générer</button>
        ${applyCastBtn}
        ${audioHtml}
        <span class="status-txt">${b.last_duration_s ? `${escHtml(b.last_duration_s)} s` : ""}</span>
      </div>
      <details class="trace"><summary>Trace Track A / phonèmes</summary><pre class="trace-pre">${escHtml(b.track_a_preview || "Cliquez sur Play pour compiler et générer.")}</pre></details>
    `;
    card.querySelector(".blk-text").value = b.text || "";

    // Live slider label sync
    const syncLbl = (sel, lbl, fmt) => {
      const el = card.querySelector(sel);
      el.addEventListener("input", () => { card.querySelector(lbl).textContent = fmt(parseFloat(el.value)); });
    };
    syncLbl(".f-emo-int", ".v-emo", v => v.toFixed(2));
    syncLbl(".f-mode-int", ".v-mode", v => v.toFixed(2));
    syncLbl(".f-pace", ".v-pace", v => `${v.toFixed(2)}×`);
    syncLbl(".f-energy", ".v-en", v => v.toFixed(1));
    syncLbl(".f-f0", ".v-f0", v => `${v.toFixed(1)} st`);
    syncLbl(".f-cps", ".v-cps", v => `${v.toFixed(2)}×`);

    for (const qbtn of card.querySelectorAll(".qc-fill-btn")) {
      qbtn.addEventListener("click", () => {
        const w = qbtn.dataset.word || "";
        const ipa = qbtn.dataset.ipa || "";
        const pronEl = card.querySelector(".f-pron");
        if (w && pronEl) {
          const cur = pronEl.value.trim();
          const entry = `${w}=${ipa}`;
          pronEl.value = cur ? `${cur}; ${entry}` : entry;
          pronEl.dispatchEvent(new Event("change"));
          pronEl.focus();
        }
      });
    }

    // Auto-save on edit (refresh UI when confidence band, segment kind, or speaker changed)
    for (const inp of card.querySelectorAll("input, select, textarea")) {
      inp.addEventListener("change", async () => {
        try {
          const prevBand = b.confidence_band;
          const prevAttr = b.attribution_band;
          const prevKind = b.segment_kind;
          const prevSpk = b.speaker_id;
          const upd = await saveBlock(b.block_id, collectCardPayload(card));
          if (
            upd.confidence_band !== prevBand ||
            upd.attribution_band !== prevAttr ||
            upd.segment_kind !== prevKind ||
            upd.speaker_id !== prevSpk
          ) {
            await loadProject();
          }
        } catch (err) {
          card.querySelector(".status-txt").textContent = `Erreur sauvegarde : ${err.message}`;
        }
      });
    }

    // Apply persona across all dialogue blocks of this speaker
    const castBtn = card.querySelector(".cast-persona-btn");
    if (castBtn) {
      castBtn.addEventListener("click", async () => {
        const pVal = card.querySelector(".f-persona").value;
        const spkVal = card.querySelector(".f-spk").value;
        try {
          const r = await fetch("/api/cast_persona", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ speaker_id: spkVal, persona: pVal }),
          });
          const d = await r.json();
          if (!r.ok) throw new Error(d.error || "Erreur cast persona");
          await loadProject();
        } catch (err) {
          card.querySelector(".status-txt").textContent = `Erreur persona : ${err.message}`;
        }
      });
    }

    // Review toggle
    card.querySelector(".rev-btn").addEventListener("click", async () => {
      const nxt = !b.reviewed;
      await saveBlock(b.block_id, { reviewed: nxt });
      loadProject();
    });

    // Live Play / Generate
    const playBtn = card.querySelector(".play-btn");
    playBtn.addEventListener("click", async () => {
      if (playBtn.disabled) return;
      playBtn.disabled = true;
      playBtn.classList.add("busy");
      playBtn.textContent = "⏳ Génération...";
      const stEl = card.querySelector(".status-txt");
      try {
        await saveBlock(b.block_id, collectCardPayload(card));
        const r = await fetch(`/api/render_block/${encodeURIComponent(b.block_id)}`, { method: "POST" });
        const meta = await r.json();
        if (!r.ok) throw new Error(meta.error || "Erreur rendu");
        const aud = card.querySelector(".blk-audio");
        aud.src = meta.wav_url;
        aud.style.display = "inline-block";
        aud.play().catch(() => {});
        stEl.textContent = `${meta.duration_s} s · ${meta.cache_hit ? "cache instantané" : `${meta.render_ms} ms`}`;
        if (meta.track_a_preview) card.querySelector(".trace-pre").textContent = meta.track_a_preview;
        // Sync rendered audio state into memory so switching filters keeps player intact
        const idx = state.blocks.findIndex(x => x.block_id === b.block_id);
        if (idx >= 0) {
          state.blocks[idx].cached_wav_url = meta.wav_url;
          state.blocks[idx].last_duration_s = meta.duration_s;
          if (meta.track_a_preview) state.blocks[idx].track_a_preview = meta.track_a_preview;
        }
      } catch (err) {
        stEl.textContent = `Erreur : ${err.message}`;
      } finally {
        playBtn.disabled = false;
        playBtn.classList.remove("busy");
        playBtn.textContent = "▶ Play / Générer";
      }
    });

    root.appendChild(card);
  }
}

for (const btn of document.querySelectorAll(".filter-btn")) {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".filter-btn").forEach(x => x.classList.remove("active"));
    btn.classList.add("active");
    state.filter = btn.dataset.filter;
    renderBlocks();
  });
}
document.getElementById("search-box").addEventListener("input", e => {
  state.query = e.target.value;
  renderBlocks();
});
document.getElementById("reconcile-btn").addEventListener("click", async () => {
  const btn = document.getElementById("reconcile-btn");
  const bar = document.getElementById("reconcile-bar");
  btn.disabled = true;
  btn.textContent = "⏳ Réconciliation LLM...";
  try {
    const r = await fetch("/api/reconcile_low_confidence", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ target_bands: ["red"] }),
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || "Erreur réconciliation");
    bar.style.display = "block";
    bar.textContent = `LLM (${d.model}) : ${d.reconciled_blocks} blocs réconciliés · ${d.speakers_changed} personnages corrigés · ${d.emotions_changed} émotions · ${d.modes_changed} modes vocaux (${d.input_tokens + d.output_tokens} tokens).`;
    await loadProject();
  } catch (err) {
    bar.style.display = "block";
    bar.textContent = `Erreur réconciliation LLM : ${err.message}`;
  } finally {
    btn.disabled = false;
    btn.textContent = "🤖 Réconcilier Rouges (LLM)";
  }
});
document.getElementById("export-btn").addEventListener("click", async () => {
  const btn = document.getElementById("export-btn");
  btn.disabled = true;
  btn.textContent = "⏳ Assemblage du chapitre...";
  try {
    const r = await fetch("/api/export_chapter", { method: "POST" });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || "Erreur export");
    const bar = document.getElementById("export-bar");
    bar.style.display = "flex";
    document.getElementById("export-info").textContent = `Chapitre prêt : ${d.num_blocks} blocs · ${d.duration_s} s (${d.sample_rate} Hz)`;
    document.getElementById("export-audio").src = d.export_url;
    document.getElementById("export-link").href = d.export_url;
  } catch (err) {
    alert(`Erreur export : ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "Assembler & Exporter le chapitre (48 kHz)";
  }
});

loadProject();
</script>
</body>
</html>
"""


def make_studio_handler(store: StudioProjectStore):
    """Build a request handler class bound to `store`."""

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return  # Keep terminal output quiet

        def _send_json(self, code: int, payload: Any) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_wav(self, base_dir: Path, fname: str) -> None:
            wav_path = (base_dir / fname).resolve()
            if not wav_path.is_relative_to(base_dir.resolve()) or not wav_path.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Audio file not found"})
                return
            data = wav_path.read_bytes()
            total = len(data)
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                spec = rng[6:].split(",")[0].strip()
                if "-" in spec:
                    s0_str, s1_str = spec.split("-", 1)
                    try:
                        start = int(s0_str) if s0_str else max(0, total - int(s1_str))
                        end = int(s1_str) if (s0_str and s1_str) else (total - 1)
                    except ValueError:
                        start, end = 0, total - 1
                    start = max(0, min(start, total - 1))
                    end = max(start, min(end, total - 1))
                    chunk = data[start : end + 1]
                    self.send_response(HTTPStatus.PARTIAL_CONTENT)
                    self.send_header("Content-Type", "audio/wav")
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(chunk)
                    return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(total))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _read_json_body(self) -> Dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0") or "0")
            if n <= 0:
                return {}
            if n > _MAX_BODY_BYTES:
                raise ValueError("Payload too large")
            raw = self.rfile.read(n).decode("utf-8")

            def _reject_const(c: str) -> Any:
                raise ValueError(f"Non-finite JSON constant not allowed: {c}")

            obj = json.loads(raw, parse_constant=_reject_const)
            if not isinstance(obj, dict):
                raise ValueError("JSON request body must be an object")
            return obj

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            if path in ("/", "/index.html"):
                body = STUDIO_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/api/project":
                self._send_json(HTTPStatus.OK, store.get_snapshot())
                return
            if path.startswith("/api/audio/"):
                fname = path[len("/api/audio/") :]
                if not _SAFE_WAV_RE.fullmatch(fname):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid audio filename"})
                    return
                self._send_wav(store.cache_dir, fname)
                return
            if path.startswith("/api/export/"):
                fname = path[len("/api/export/") :]
                if not _SAFE_WAV_RE.fullmatch(fname):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid export filename"})
                    return
                self._send_wav(store.export_dir, fname)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                if path.startswith("/api/block/"):
                    bid = unquote(path[len("/api/block/") :])
                    patch = self._read_json_body()
                    updated = store.update_block(bid, patch)
                    self._send_json(HTTPStatus.OK, updated)
                    return
                if path.startswith("/api/render_block/"):
                    bid = unquote(path[len("/api/render_block/") :])
                    body = self._read_json_body()
                    res = store.render_block(bid, force=bool(body.get("force", False)))
                    self._send_json(HTTPStatus.OK, res)
                    return
                if path == "/api/export_chapter":
                    res = store.export_chapter()
                    self._send_json(HTTPStatus.OK, res)
                    return
                if path == "/api/import_qc_report":
                    body = self._read_json_body()
                    res = store.import_qc_report(body)
                    self._send_json(HTTPStatus.OK, res)
                    return
                if path == "/api/cast_persona":
                    body = self._read_json_body()
                    res = store.assign_character_persona(
                        str(body.get("speaker_id") or ""),
                        str(body.get("persona") or ""),
                    )
                    self._send_json(HTTPStatus.OK, res)
                    return
                if path == "/api/reconcile_low_confidence":
                    body = self._read_json_body()
                    bands = body.get("target_bands") or ["red"]
                    if not isinstance(bands, list):
                        raise ValueError("target_bands must be a list")
                    res = store.reconcile_low_confidence(
                        target_bands=bands,
                        only_attribution_issues=bool(body.get("only_attribution_issues", False)),
                    )
                    self._send_json(HTTPStatus.OK, res)
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            except KeyError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    return _Handler


def create_studio_server(
    project_path: Path,
    cache_dir: Path,
    backend: SynthesizerBackend,
    *,
    host: str = "127.0.0.1",
    port: int = 8776,
    reconcile_client: Optional[Any] = None,
) -> Tuple[ThreadingHTTPServer, StudioProjectStore]:
    """Create a bound `ThreadingHTTPServer` for the Interactive Local Studio UI."""
    store = StudioProjectStore(
        project_path=project_path,
        cache_dir=cache_dir,
        backend=backend,
        reconcile_client=reconcile_client,
    )
    server = ThreadingHTTPServer((host, port), make_studio_handler(store))
    return server, store


def build_studio_project_from_nodes(
    title: str,
    nodes: Sequence[Any],
    *,
    translator: Optional[Any] = None,
    characters: Optional[Sequence[Dict[str, Any]]] = None,
    narrator: str = "dedicated_narrator",
    out_json_path: Optional[Path] = None,
    force_fr_only: bool = False,
) -> Dict[str, Any]:
    """Build a ready-to-edit Studio project JSON from `ProsodyNodeInput`s (or chapter dicts)."""
    from .llm_reconcile import normalize_cast_bible_characters
    from .prosody_translator import (
        ProsodyNodeInput,
        compute_attribution_confidence,
        decode_prosody_to_tags,
        extract_text_cues,
    )

    norm_nodes: List[ProsodyNodeInput] = []
    for idx, item in enumerate(nodes):
        if isinstance(item, ProsodyNodeInput):
            norm_nodes.append(item)
        else:
            esc = tuple(str(x) for x in (item.get("escalation_reasons") or ()))
            norm_nodes.append(
                ProsodyNodeInput(
                    node_id=int(item.get("node_id", idx)),
                    fr_text=str(item.get("fr_text") or item.get("text") or ""),
                    segment_kind=str(item.get("segment_kind", "narration")),
                    speaker_id=str(item.get("speaker_id", "narrator")),
                    chapter_id=item.get("chapter_id"),
                    rust_emotion=str((item.get("directive") or {}).get("emotion") or item.get("rust_emotion") or "neutral"),
                    speech_verb=str(item.get("speech_verb") or ""),
                    attribution_source=str(item.get("attribution_source") or ""),
                    attribution_confidence=(
                        float(item["attribution_confidence"])
                        if item.get("attribution_confidence") is not None
                        else None
                    ),
                    needs_llm_escalation=bool(item.get("needs_llm_escalation", False)),
                    escalation_reasons=esc,
                    has_en_audio=bool(item.get("has_en_audio", False)),
                    en_text=str(item.get("en_text", "")),
                    en_z_rms=float(item.get("en_z_rms", 0.0)),
                    en_z_f0=float(item.get("en_z_f0", 0.0)),
                    en_z_rate=float(item.get("en_z_rate", 0.0)),
                    en_pause_ratio=float(item.get("en_pause_ratio", 0.0)),
                    en_pause_before_ms=float(item.get("en_pause_before_ms", 260.0)),
                    en_pause_after_ms=float(item.get("en_pause_after_ms", 260.0)),
                    en_z_a=float(item.get("en_z_a", 0.0)),
                    en_z_d=float(item.get("en_z_d", 0.0)),
                    en_z_v=float(item.get("en_z_v", 0.0)),
                    en_match_ratio=float(item.get("en_match_ratio", 1.0)),
                )
            )

    preds = translator.predict_sequence(norm_nodes, force_fr_only=force_fr_only) if translator is not None else None
    blocks: List[Dict[str, Any]] = []
    for idx, nd in enumerate(norm_nodes):
        if preds is not None:
            pr = preds[idx]
            tags = pr.to_studio_tags()
            conf = pr.confidence
            conf_pct = pr.confidence_pct
            band = pr.confidence_band
            pros_conf = pr.prosody_confidence
            pros_band = pr.prosody_band
            attr_conf = pr.attribution_confidence
            attr_band = pr.attribution_band
            reasons = pr.confidence_reasons
        else:
            _, fl = extract_text_cues(nd)
            zero_p = {
                "fr_z_rms": 0.0,
                "fr_z_f0": 0.0,
                "fr_z_rate": 0.0,
                "fr_log_pause_after_ms": float(np.log1p(260.0)),
                "fr_z_a": 0.0,
                "fr_z_d": 0.0,
                "fr_z_v": 0.0,
            }
            dec = decode_prosody_to_tags(nd, zero_p, fl)
            fallback_emo = (nd.rust_emotion or "neutral").strip().lower()
            eff_emo = dec["emotion"]
            eff_emo_int = dec["emotion_intensity"]
            if fallback_emo in _EMO_IDX and fallback_emo != "neutral" and eff_emo in ("neutral", "tense"):
                eff_emo = fallback_emo
                eff_emo_int = max(eff_emo_int, 0.55)
            tags = {
                "emotion": eff_emo,
                "emotion_intensity": round(eff_emo_int, 2),
                "vocal_mode": dec["vocal_mode"],
                "vocal_mode_intensity": round(dec["vocal_mode_intensity"], 2),
                "pace_scale": round(dec["pace_scale"], 2),
                "f0_shift_st": round(dec["f0_shift_st"], 2),
                "energy_z": round(dec["energy_z"], 2),
                "pause_before_ms": 0,
                "pause_after_ms": int(dec["fr_pause_after_ms"]),
                "breath_before_ms": int(dec["breath_before_ms"]),
                "stretch_word": "",
                "stretch_factor": 1.8,
                "pronunciation_overrides": {},
            }
            is_dlg = nd.segment_kind.lower() == "dialogue"
            pros_conf = 0.62 if (is_dlg and fl["any_explicit_cue"] < 0.5) else 0.85
            pros_band = "green" if pros_conf >= 0.75 else "orange"
            attr_conf, attr_band, attr_reasons = compute_attribution_confidence(nd, fl)
            conf = round(min(pros_conf, attr_conf), 4)
            conf_pct = int(round(conf * 100.0))
            band = "green" if conf >= 0.75 else ("orange" if conf >= 0.55 else "red")
            reasons = list(attr_reasons) + (["Heuristique FR (sans traducteur ML EN→FR)"] if not attr_reasons else [])

        blocks.append(
            {
                "block_id": f"b_{idx:04d}",
                "index": idx,
                "node_id": nd.node_id,
                "segment_kind": nd.segment_kind,
                "speaker_id": nd.speaker_id,
                "text": nd.fr_text,
                "en_text": nd.en_text,
                "confidence": conf,
                "confidence_pct": conf_pct,
                "confidence_band": band,
                "prosody_confidence": pros_conf,
                "prosody_band": pros_band,
                "attribution_confidence": attr_conf,
                "attribution_band": attr_band,
                "confidence_reasons": reasons,
                "tags": tags,
                "reviewed": False,
            }
        )

    norm_chars = normalize_cast_bible_characters({"characters": list(characters or [])})
    project = {"title": title, "narrator": narrator, "characters": norm_chars, "blocks": blocks}
    if out_json_path is not None:
        out_json_path.parent.mkdir(parents=True, exist_ok=True)
        out_json_path.write_text(json.dumps(project, indent=2, ensure_ascii=False), encoding="utf-8")
    return project


def build_studio_project_from_chapter_dag(
    dag_json_path: Path,
    *,
    cast_bible_path: Optional[Path] = None,
    translator: Optional[Any] = None,
    title: Optional[str] = None,
    narrator: str = "dedicated_narrator",
    out_json_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Import a Pure-Rust `ChapterDag` JSON + optional `BookCastBible` directly into a Studio project."""
    from .llm_reconcile import normalize_cast_bible_characters

    dag = json.loads(Path(dag_json_path).read_text(encoding="utf-8"))
    raw_chars: List[Dict[str, Any]] = []
    if cast_bible_path is not None and Path(cast_bible_path).is_file():
        raw_chars.extend(normalize_cast_bible_characters(json.loads(Path(cast_bible_path).read_text(encoding="utf-8"))))
    raw_chars.extend(normalize_cast_bible_characters({"characters": dag.get("characters") or []}))
    chars = normalize_cast_bible_characters({"characters": raw_chars})

    dag_nodes = dag.get("nodes") or []
    adapted: List[Dict[str, Any]] = []
    for nd in dag_nodes:
        pros = nd.get("prosody") or {}
        vad_ml = nd.get("vad_ml") or {}
        has_en = bool(pros) and ("z_rms" in pros or "z_f0" in pros)
        raw_kind = str(nd.get("segment_kind") or "narration").strip().lower()
        esc_list = [str(x) for x in (nd.get("escalation_reasons") or [])]
        if raw_kind == "free_indirect":
            raw_kind = "narration"
            if "suspected_free_indirect" not in esc_list:
                esc_list.append("suspected_free_indirect")
        elif raw_kind not in _VALID_SEG_KINDS:
            raw_kind = "narration"
        raw_spk = str(nd.get("speaker_id") or "narrator").strip().lower()
        adapted.append(
            {
                "node_id": int(nd.get("node_id", len(adapted))),
                "fr_text": str(nd.get("fr_text") or ""),
                "en_text": str(nd.get("en_text") or ""),
                "segment_kind": raw_kind,
                "speaker_id": raw_spk,
                "directive": nd.get("directive") or {},
                "speech_verb": str(nd.get("speech_verb") or ""),
                "attribution_source": str(nd.get("attribution_source") or ""),
                "attribution_confidence": nd.get("attribution_confidence"),
                "needs_llm_escalation": bool(nd.get("needs_llm_escalation", False)),
                "escalation_reasons": esc_list,
                "has_en_audio": has_en,
                "en_z_rms": float(pros.get("z_rms", 0.0)),
                "en_z_f0": float(pros.get("z_f0", 0.0)),
                "en_z_rate": float(pros.get("z_rate", 0.0)),
                "en_pause_ratio": float(pros.get("pause_ratio", 0.0)),
                "en_pause_before_ms": float(nd.get("pause_before_ms", 260)),
                "en_pause_after_ms": float(nd.get("pause_after_ms", 260)),
                "en_z_a": float(vad_ml.get("z_arousal", 0.0)),
                "en_z_d": float(vad_ml.get("z_dominance", 0.0)),
                "en_z_v": float(vad_ml.get("z_valence", 0.0)),
            }
        )
    return build_studio_project_from_nodes(
        title=title or f"Liseor Studio — {Path(dag_json_path).stem}",
        nodes=adapted,
        translator=translator,
        characters=chars,
        narrator=narrator,
        out_json_path=out_json_path,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Liseor Interactive Local Studio UI server.")
    ap.add_argument("--project", type=Path, required=True, help="Path to studio_project.json")
    ap.add_argument("--cache-dir", type=Path, required=True, help="WAV cache & chapter export directory")
    ap.add_argument("--checkpoint", type=Path, default=None, help="Path to ckpt_best_ema.pt or ckpt_best.pt")
    ap.add_argument("--model-config", type=Path, default=None, help="Path to model_config.json")
    ap.add_argument("--speaker-bank", type=Path, default=None, help="Path to speaker_bank.json")
    ap.add_argument("--speaker-key", default=None, help="Optional French speaker key in speaker_bank.json")
    ap.add_argument("--audiovae-dir", type=Path, default=None)
    ap.add_argument("--qc-report", type=Path, default=None, help="Optional Whisper QC JSON report to attach phonemically")
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    ap.add_argument("--mock", action="store_true", help="Use instant offline mock backend (no GPU/weights)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8776)
    args = ap.parse_args()

    if args.mock or args.checkpoint is None:
        backend: SynthesizerBackend = MockStudioBackend()
    else:
        cfg_p = args.model_config or (args.checkpoint.parent / "model_config.json")
        sb_p = args.speaker_bank or (args.checkpoint.parent / "speaker_bank.json")
        backend = LiseorCFMStudioBackend(
            checkpoint_path=args.checkpoint,
            model_config_path=cfg_p,
            speaker_bank_path=sb_p if sb_p.is_file() else None,
            speaker_key=args.speaker_key,
            device=args.device,
            audiovae_dir=args.audiovae_dir,
        )

    server, store = create_studio_server(args.project, args.cache_dir, backend, host=args.host, port=args.port)
    if args.qc_report is not None and args.qc_report.is_file():
        qc_raw = json.loads(args.qc_report.read_text(encoding="utf-8"))
        qc_sum = store.import_qc_report(qc_raw)
        print(
            f"[LISEOR STUDIO] Attached Whisper Phonemic QC: {qc_sum['blocks_flagged']} blocks flagged "
            f"({qc_sum['genuine_phonemic_issues']} real issues, {qc_sum['homophones_filtered']} homophones filtered)",
            flush=True,
        )
    print(f"[LISEOR STUDIO] Serving http://{args.host}:{args.port}/ (backend={backend.backend_name}, device={backend.device_name})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
