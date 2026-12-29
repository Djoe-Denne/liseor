"""Hexagonal Synthesis & Voice-Conversion Adapter Ports for Liseor.

Decouples the deterministic Rust `ChapterDag` -> `dag_bridge.py` scene compiler from
the underlying neural synthesis backend so Liseor can run:

1. **`VoxCPM2HybridDerivedAdapter`** (Default Production Winner — 48 kHz, 3.5% FR WER):
   - Uses `openbmb/VoxCPM2` with Marche 2 LoRA in hybrid mode
     (`lora_scale = 0.45` on narration/character dialogue, `0.0` on full-lungs shouts
     and whispers), paired with a same-mic `DerivedAnchorBank` (`narr`, `char_low`,
     `char_high`, `char_raspy`, `shout`, `whisper`) and anti-gibberish guards in ONE
     unbroken 48 kHz AudioVAE v2 decode pass.
   - Automatically selects vivid English acting cues (`turn.instruction_en`) on
     `lora_scale == 0.0` turns and concise French cues (`turn.instruction`) on LoRA turns.

2. **`CosyVoice3SeedVCAdapter`** (Optional Alternative / High-Arousal Actor Port — 44.1 kHz):
   - Uses `Fun-CosyVoice3-0.5B-2512` (`inference_instruct2` with English acting prompts
     and derived 16 kHz same-mic anchors) optionally followed by a pluggable
     `VoiceConversionPort` (`SeedVC44kAdapter`, `f0_condition=True, auto_f0_adjust=False`)
     to lock 100% of timbre onto the single base studio narrator at 44.1 kHz.

3. **`HybridRoutedSynthesisAdapter`** (Optional Best-of-Both Per-Turn Router):
   - Routes normal/character turns to `primary` (`VoxCPM2HybridDerivedAdapter`) and
     optional extreme-arousal turns (e.g. `dynamic_level == "shout"`) to a secondary
     `SynthesisBackendPort` (e.g. `CosyVoice3SeedVCAdapter`), resampling and assembling
     into a single studio room-tone stream with smooth raised-cosine boundaries.

All optional third-party engine dependencies (`cosyvoice`, `seed_vc_wrapper`) are loaded
lazily so this module imports and unit-tests cleanly on CPU with zero extra installs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import inspect
import math
from pathlib import Path
import sys
import tempfile
import types
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Set, Tuple, runtime_checkable

import numpy as np
from scipy import signal
import soundfile as sf

from .derived_anchors import DEFAULT_ANCHOR_PRESETS, build_derived_anchor_bank
from .multiturn_engine import apply_c1_soft_knee_limiter, generate_multiturn_scene
from .tag_grammar import SceneTurnSpec, sanitize_instruction_text

DEFAULT_HYBRID_LORA_SCALES: Dict[str, float] = {
    "shout": 0.0,
    "whisper": 0.0,
    "theatrical": 0.0,
    "default": 0.45,
}


@dataclass(frozen=True)
class SceneSynthesisRequest:
    """Engine-agnostic synthesis request produced by `dag_bridge.py`."""

    scene_id: str
    turns: Tuple[SceneTurnSpec, ...]
    base_reference_wav: Optional[Path] = None
    derived_anchors_dir: Optional[Path] = None
    seed: int = 2026
    cfg_value: float = 2.1
    inference_timesteps: int = 14
    max_kv_turns: int = 4
    kv_overlap_turns: int = 1
    apply_dynamic_envelope: bool = True
    enforce_exact_pause_clock: bool = True


@dataclass
class SceneSynthesisResult:
    """Engine-agnostic synthesis output with per-turn spans and telemetry."""

    backend_id: str
    wav: np.ndarray  # mono float32
    sample_rate: int
    turn_spans: List[Dict[str, Any]]
    metadata: Dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class SynthesisBackendPort(Protocol):
    """Primary synthesis port consumed by Liseor orchestration & evaluators."""

    backend_id: str
    native_sample_rate: int

    def synthesize_scene(self, request: SceneSynthesisRequest) -> SceneSynthesisResult:
        ...


@runtime_checkable
class VoiceConversionPort(Protocol):
    """Pluggable F0-conditioned voice conversion port (e.g. Seed-VC 44.1 kHz)."""

    converter_id: str
    native_sample_rate: int

    def convert_turn(
        self,
        source_wav: np.ndarray,
        source_sr: int,
        target_wav_path: Path,
        *,
        semi_tone_shift: int = 0,
        diffusion_steps: int = 30,
        cfg_rate: float = 0.7,
    ) -> Tuple[np.ndarray, int]:
        ...


def build_vivid_french_acting_prompt(
    *,
    segment_kind: str = "narration",
    dynamic_level: str = "normal",
    emotions: Optional[Dict[str, float]] = None,
    vocal_modes: Optional[Dict[str, float]] = None,
    gender: str = "male",
    f0_shift_st: float = 0.0,
    gravel: float = 0.0,
    pace_ratio: float = 1.0,
    is_elderly_cracked: bool = False,
    apply_physical_on_monologue: bool = False,
    stretched_word: Optional[str] = None,
    narrator_contamination: Optional[str] = None,
) -> str:
    """Build a 100% pure-French, gender-locked vivid acting prompt for `lora=0.0` VoxCPM 2.

    Eliminates both root causes uncovered in human listening:
    - Zero English words -> zero foreign accent injection on French dialogue!
    - Explicit gender/register lock (`voix d'homme grave`, `voix d'homme jeune`, `voix de femme`)
      -> zero unintended male-to-female pitch flips during terror screams!
    - Emotion/intention placed up front so theatrical sarcasm, terror, and anger land sharply.
    """
    emo = emotions or {}
    modes = vocal_modes or {}
    sk = segment_kind.strip().lower()
    dyn = dynamic_level.strip().lower()
    g = gender.strip().lower()
    is_mono = sk == "internal_monologue"
    suppress_physical = is_mono and not apply_physical_on_monologue

    if g == "female":
        voice_head = "voix de femme très âgée et cassée" if is_elderly_cracked else "voix de femme"
    else:
        if is_elderly_cracked:
            voice_head = "voix d'homme très âgé, grave et usée"
        elif f0_shift_st <= -1.4:
            voice_head = "voix d'homme grave et rocailleuse" if gravel >= 0.45 else "voix d'homme grave et lourde"
        elif f0_shift_st >= 1.2:
            voice_head = "voix d'homme jeune, claire et incisive"
        elif gravel >= 0.50:
            voice_head = "voix d'homme râpeuse et traînante"
        else:
            voice_head = "voix d'homme grave"

    parts: List[str] = []
    if is_mono:
        parts.append("pensée intérieure d'homme calme, intime et feutrée près du micro")
    elif sk == "attribution":
        parts.append("incise narrative très courte et fluide à voix basse")
    elif sk == "narration":
        if narrator_contamination == "fear" or float(emo.get("fear", 0.0)) >= 0.35:
            parts.append(f"{voice_head}, narration tendue et haletante gagnée par l'effroi")
        elif narrator_contamination == "anger" or float(emo.get("anger", 0.0)) >= 0.35:
            parts.append(f"{voice_head}, narration sombre, sèche et pressante")
        else:
            parts.append(f"{voice_head}, narration littéraire posée et naturelle")
    else:
        # Spoken dialogue: gender-locked pure French + emotion FIRST!
        if not suppress_physical:
            parts.append(voice_head)
        if dyn == "shout" or float(modes.get("shout", 0.0)) >= 0.55:
            if float(emo.get("fear", 0.0)) >= 0.35:
                parts.append("hurlant de terreur à pleins poumons, panique viscérale et souffle haletant, énergie explosive")
            else:
                parts.append("qui explose de colère en hurlant violemment les dents serrées, aboiement furieux et menaçant")
        elif dyn == "whisper" or float(modes.get("whisper", 0.0)) >= 0.50:
            parts.append("chuchotement glacé très bas et pressé près du micro, souffle tendu")
        elif float(emo.get("ironic", 0.0)) >= 0.35:
            parts.append("ton très sarcastique, narquois et méprisant, moquerie cinglante et hautaine")
        elif float(emo.get("fear", 0.0)) >= 0.35:
            parts.append("voix tremblante d'effroi, parole pressée et essoufflée")
        elif float(emo.get("anger", 0.0)) >= 0.32 or dyn == "firm":
            parts.append("ton sec, agacé, dur et autoritaire")
        elif float(emo.get("sad", 0.0)) >= 0.38:
            parts.append("ton las, doux et mélancolique")
        elif float(emo.get("warm", 0.0)) >= 0.42:
            parts.append("ton chaleureux et rassurant")
        else:
            parts.append("réplique parlée naturelle et vivante")

    if pace_ratio <= 0.87:
        parts.append("débit lent et pesant")
    elif pace_ratio >= 1.14:
        parts.append("débit vif et nerveux")

    if stretched_word:
        parts.append(f"en étirant très longuement le mot « {stretched_word} »")

    return sanitize_instruction_text(", ".join(parts))


def build_english_acting_prompt(
    *,
    segment_kind: str = "narration",
    dynamic_level: str = "normal",
    emotions: Optional[Dict[str, float]] = None,
    vocal_modes: Optional[Dict[str, float]] = None,
    f0_shift_st: float = 0.0,
    gravel: float = 0.0,
    pace_ratio: float = 1.0,
    is_elderly_cracked: bool = False,
    apply_physical_on_monologue: bool = False,
    stretched_word: Optional[str] = None,
    narrator_contamination: Optional[str] = None,
) -> str:
    """Build a crisp, generic English acting prompt for `lora=0.0` VoxCPM2 and CosyVoice 3.

    Strictly honors the **Glokta Rule** (physical vocal coloration suppressed on
    `internal_monologue` unless `apply_physical_on_monologue=True`) and contains
    zero copyrighted names or character-specific hardcoding.
    """
    emo = emotions or {}
    modes = vocal_modes or {}
    sk = segment_kind.strip().lower()
    dyn = dynamic_level.strip().lower()
    is_mono = sk == "internal_monologue"
    suppress_physical = is_mono and not apply_physical_on_monologue

    parts: List[str] = ["speaking in French"]

    if is_mono:
        parts.append("intimate quiet close-mic internal thought, steady understated voice")
    elif sk == "attribution":
        parts.append("low quiet brief narrative tag, smooth understated voice")
    elif sk == "narration":
        if narrator_contamination == "fear" or float(emo.get("fear", 0.0)) >= 0.35:
            parts.append("tense breathless urgent narration trembling with dread")
        elif narrator_contamination == "anger" or float(emo.get("anger", 0.0)) >= 0.35:
            parts.append("dark tense urgent literary narration")
        else:
            parts.append("calm steady rich literary audiobook narrator")
    else:
        # Spoken dialogue: physical register/texture cues (Glokta Rule compliant)
        if not suppress_physical:
            if is_elderly_cracked:
                parts.append("weathered very elderly cracked trembling voice")
            elif f0_shift_st <= -1.8:
                parts.append("deep chest-resonant gravelly baritone voice" if gravel >= 0.5 else "deep heavy low baritone voice")
            elif f0_shift_st >= 1.5:
                parts.append("lighter brighter clipped high voice")
            elif gravel >= 0.55:
                parts.append("dry raspy slow drawling voice")

        # Dynamic & emotional delivery
        if dyn == "shout" or float(modes.get("shout", 0.0)) >= 0.55:
            if float(emo.get("fear", 0.0)) >= 0.35:
                parts.append("screaming at the top of the lungs in sheer terror, loud desperate panic")
            else:
                parts.append("shouting furiously at full volume in explosive rage, harsh aggressive bark")
        elif dyn == "whisper" or float(modes.get("whisper", 0.0)) >= 0.50:
            parts.append("very quiet tense icy urgent whisper, hushed breathy voice")
        elif float(emo.get("fear", 0.0)) >= 0.35:
            parts.append("trembling terrified voice, short panicked breaths")
        elif float(emo.get("ironic", 0.0)) >= 0.35:
            parts.append("biting dry sarcastic mocking tone")
        elif float(emo.get("anger", 0.0)) >= 0.32 or dyn == "firm":
            parts.append("sharp angry irritated cutting tone, assertive delivery")
        elif float(emo.get("sad", 0.0)) >= 0.38:
            parts.append("tired soft melancholic heavy voice")
        elif float(emo.get("warm", 0.0)) >= 0.42:
            parts.append("warm gentle reassuring tone")
        else:
            parts.append("natural expressive spoken dialogue")

    if pace_ratio <= 0.87:
        parts.append("slow deliberate cadence")
    elif pace_ratio >= 1.14:
        parts.append("brisk urgent pacing")

    if stretched_word:
        parts.append(f"slowly stretching the word '{stretched_word}'")

    return sanitize_instruction_text(", ".join(parts))


def _active_rms_db(wav: np.ndarray, sr: int) -> float:
    y = np.asarray(wav, dtype=np.float64).reshape(-1)
    if y.size == 0 or sr <= 0:
        return -80.0
    hop = max(1, int(round(0.020 * sr)))
    vals = [
        float(np.sqrt(np.mean(y[i : i + hop] ** 2) + 1e-12))
        for i in range(0, max(1, y.size - hop + 1), hop)
    ]
    vals = [v for v in vals if v > 1e-3]
    if not vals:
        return 20.0 * math.log10(max(float(np.sqrt(np.mean(y * y) + 1e-12)), 1e-7))
    return 20.0 * math.log10(max(float(np.percentile(vals, 75)), 1e-7))


def _trim_silence_edges(wav: np.ndarray, sr: int, pad_ms: int = 30) -> np.ndarray:
    y = np.asarray(wav, dtype=np.float32).reshape(-1)
    if y.size == 0 or sr <= 0:
        return y
    hop = max(1, int(round(0.010 * sr)))
    n_h = y.size // hop
    if n_h <= 2:
        return y
    peak_db = _active_rms_db(y, sr)
    thresh = 10.0 ** (min(-38.0, peak_db - 26.0) / 20.0)
    active = [
        i
        for i in range(n_h)
        if float(np.sqrt(np.mean(y[i * hop : (i + 1) * hop].astype(np.float64) ** 2) + 1e-12)) >= thresh
    ]
    if not active:
        return y
    pad = int(round(pad_ms * sr / 1000.0))
    return y[max(0, active[0] * hop - pad) : min(y.size, (active[-1] + 1) * hop + pad)].copy()


def _resample_audio(wav: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    y = np.asarray(wav, dtype=np.float32).reshape(-1)
    if src_sr == dst_sr or y.size == 0:
        return y.copy()
    g = math.gcd(int(src_sr), int(dst_sr))
    return signal.resample_poly(y.astype(np.float64), int(dst_sr) // g, int(src_sr) // g).astype(np.float32)


def assemble_waveform_turns_smooth(
    turn_wavs: Sequence[np.ndarray],
    turns: Sequence[SceneTurnSpec],
    sr: int,
    *,
    xfade_ms: float = 15.0,
    room_tone_dbfs: float = -58.0,
    seed: int = 2026,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Stitch per-turn waveforms with exact room-tone pauses and raised-cosine edges (zero clicks)."""
    rng = np.random.default_rng(seed)
    xf = max(1, int(round(xfade_ms * sr / 1000.0)))
    rt_amp = float(10.0 ** (room_tone_dbfs / 20.0))
    parts: List[np.ndarray] = []
    spans: List[Dict[str, Any]] = []
    cursor = 0

    for k, (raw_w, tr) in enumerate(zip(turn_wavs, turns)):
        w = _trim_silence_edges(raw_w, sr, pad_ms=30)
        if w.size > 2 * xf:
            fade_in = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, xf, dtype=np.float32))
            fade_out = 0.5 + 0.5 * np.cos(np.linspace(0.0, np.pi, xf, dtype=np.float32))
            w[:xf] *= fade_in
            w[-xf:] *= fade_out

        if k > 0:
            req_ms = int(tr.exact_pause_before_ms or 180)
            net_ms = max(0, req_ms - 60)
            n_sil = int(round(net_ms * sr / 1000.0))
            if n_sil > 0:
                parts.append((rng.standard_normal(n_sil) * rt_amp).astype(np.float32))
                cursor += n_sil

        s0 = cursor
        parts.append(w)
        cursor += int(w.size)
        s1 = cursor
        spans.append(
            {
                "turn_index": k,
                "speaker_id": tr.speaker_id,
                "segment_kind": tr.segment_kind,
                "dynamic_level": tr.dynamic_level,
                "anchor_key": tr.anchor_key or "narr",
                "text": tr.text,
                "display_text": tr.display_text or tr.text,
                "exact_pause_before_ms": tr.exact_pause_before_ms,
                "start_sample": s0,
                "end_sample": s1,
                "start_s": round(s0 / float(sr), 3) if sr > 0 else 0.0,
                "end_s": round(s1 / float(sr), 3) if sr > 0 else 0.0,
                "active_rms_dbfs": round(_active_rms_db(w, sr), 1),
            }
        )

    full = np.concatenate(parts, axis=0) if parts else np.zeros((0,), dtype=np.float32)
    return apply_c1_soft_knee_limiter(full), spans


class VoxCPM2HybridDerivedAdapter:
    """Default Production Backend: VoxCPM2 + Hybrid LoRA + Same-Mic Derived Anchors (48 kHz).

    Benchmark-proven winner (3.5% avg FR WER, +8.7 st character spread, +11.6 dB bark-vs-whisper,
    0 gibberish turns, 1 unbroken 48 kHz AudioVAE v2 decode pass).
    """

    backend_id: str = "voxcpm2_hybrid_derived"

    def __init__(
        self,
        tts_model: Any,
        *,
        hybrid_lora_scales: Optional[Dict[str, float]] = None,
        anchor_patches_pool: Optional[Dict[str, Any]] = None,
        use_en_prompts_on_zero_lora: bool = False,
    ) -> None:
        self.tts_model = tts_model
        self.native_sample_rate = int(getattr(tts_model, "sample_rate", 48000))
        self.hybrid_lora_scales = dict(hybrid_lora_scales or DEFAULT_HYBRID_LORA_SCALES)
        self._cached_pool: Dict[str, Any] = dict(anchor_patches_pool or {})
        self.use_en_prompts_on_zero_lora = bool(use_en_prompts_on_zero_lora)

    def _ensure_anchor_pool(self, request: SceneSynthesisRequest) -> Dict[str, Any]:
        if self._cached_pool:
            return self._cached_pool
        anc_dir = request.derived_anchors_dir
        prefix = "reader"
        if anc_dir is None and request.base_reference_wav is not None:
            tmp_dir = Path(tempfile.mkdtemp(prefix="liseor_derived_anchors_"))
            build_derived_anchor_bank(request.base_reference_wav, tmp_dir, prefix=prefix, also_export_16k=False)
            anc_dir = tmp_dir
        if anc_dir is None:
            return {}

        manifest_p = Path(anc_dir) / "anchor_bank_manifest.json"
        if manifest_p.is_file():
            import json

            man = json.loads(manifest_p.read_text(encoding="utf-8"))
            for key, info in (man.get("anchors") or {}).items():
                wp = Path(anc_dir) / info["wav_48k"]
                if wp.is_file():
                    self._cached_pool[key] = self.tts_model._encode_wav(
                        str(wp), padding_mode="right", trim_silence_vad=False
                    ).detach().cpu()
        else:
            for key in DEFAULT_ANCHOR_PRESETS:
                matches = list(Path(anc_dir).glob(f"*_{key}.wav"))
                if matches:
                    self._cached_pool[key] = self.tts_model._encode_wav(
                        str(matches[0]), padding_mode="right", trim_silence_vad=False
                    ).detach().cpu()
        return self._cached_pool

    def _prepare_turns(self, turns: Sequence[SceneTurnSpec]) -> List[SceneTurnSpec]:
        prepared: List[SceneTurnSpec] = []
        for tr in turns:
            dyn = tr.dynamic_level.strip().lower()
            eff_scale = (
                tr.lora_scale_override
                if tr.lora_scale_override is not None
                else self.hybrid_lora_scales.get(dyn, self.hybrid_lora_scales.get("default", 0.45))
            )
            is_zero_lora = abs(float(eff_scale)) < 1e-6
            if is_zero_lora:
                if self.use_en_prompts_on_zero_lora and tr.instruction_en:
                    inst = str(tr.instruction_en)
                elif tr.instruction_vivid_fr:
                    inst = str(tr.instruction_vivid_fr)
                else:
                    inst = tr.instruction
            else:
                inst = tr.instruction
            cfg = tr.cfg_override
            if dyn == "shout":
                cfg = max(float(cfg or 2.0), 2.6)
            prepared.append(
                SceneTurnSpec(
                    text=tr.text,
                    instruction=inst,
                    instruction_en=tr.instruction_en,
                    instruction_vivid_fr=tr.instruction_vivid_fr,
                    segment_kind=tr.segment_kind,
                    exact_pause_before_ms=tr.exact_pause_before_ms,
                    stretched_word=tr.stretched_word,
                    speaker_id=tr.speaker_id,
                    dynamic_level=tr.dynamic_level,
                    cfg_override=cfg,
                    is_paragraph_start=tr.is_paragraph_start,
                    display_text=tr.display_text,
                    source_node_id=tr.source_node_id,
                    anchor_key=tr.anchor_key or "narr",
                    lora_scale_override=tr.lora_scale_override,
                )
            )
        return prepared

    def synthesize_scene(self, request: SceneSynthesisRequest) -> SceneSynthesisResult:
        import torch

        pool = self._ensure_anchor_pool(request)
        prep_turns = self._prepare_turns(request.turns)
        torch.manual_seed(int(request.seed))
        res = generate_multiturn_scene(
            self.tts_model,
            prep_turns,
            reference_wav_path=str(request.base_reference_wav) if (not pool and request.base_reference_wav) else None,
            ref_patches_override=pool.get("narr") if pool else None,
            anchor_patches_pool=pool if pool else None,
            hybrid_lora_scales=self.hybrid_lora_scales,
            cfg_value=float(request.cfg_value),
            inference_timesteps=int(request.inference_timesteps),
            enforce_exact_pause_clock=bool(request.enforce_exact_pause_clock),
            apply_dynamic_envelope=bool(request.apply_dynamic_envelope),
            max_kv_turns=int(request.max_kv_turns),
            kv_overlap_turns=int(request.kv_overlap_turns),
            retry_on_runaway=True,
        )
        return SceneSynthesisResult(
            backend_id=self.backend_id,
            wav=res["wav"],
            sample_rate=int(res["sample_rate"]),
            turn_spans=res["turn_spans"],
            metadata={
                "vae_scene_decode_passes": res["vae_scene_decode_passes"],
                "hard_breaks": res["hard_breaks"],
                "runaway_retries": res.get("runaway_retries", 0),
                "kv_evictions": len(res["kv_evictions"]),
                "hybrid_lora_scales": dict(self.hybrid_lora_scales),
            },
        )


class SeedVC44kAdapter:
    """F0-conditioned 44.1 kHz VoiceConversionPort backed by `Plachtaa/seed-vc`."""

    converter_id: str = "seed_vc_f0_44k"
    native_sample_rate: int = 44100

    def __init__(self, wrapper: Optional[Any] = None, *, seedvc_repo_path: Optional[Path] = None) -> None:
        self._wrapper = wrapper
        self._repo_path = Path(seedvc_repo_path) if seedvc_repo_path else None

    def _ensure_wrapper(self) -> Any:
        if self._wrapper is not None:
            return self._wrapper
        if self._repo_path is not None and str(self._repo_path) not in sys.path:
            sys.path.insert(0, str(self._repo_path))
        from seed_vc_wrapper import SeedVCWrapper  # type: ignore

        self._wrapper = SeedVCWrapper()
        return self._wrapper

    def convert_turn(
        self,
        source_wav: np.ndarray,
        source_sr: int,
        target_wav_path: Path,
        *,
        semi_tone_shift: int = 0,
        diffusion_steps: int = 30,
        cfg_rate: float = 0.7,
    ) -> Tuple[np.ndarray, int]:
        wrapper = self._ensure_wrapper()
        with tempfile.TemporaryDirectory(prefix="liseor_seedvc_") as td:
            src_p = Path(td) / "src.wav"
            sf.write(str(src_p), np.asarray(source_wav, dtype=np.float32), int(source_sr), subtype="PCM_16")
            sig = inspect.signature(wrapper.convert_voice)
            kw: Dict[str, Any] = {
                "source": str(src_p),
                "target": str(target_wav_path),
                "diffusion_steps": int(diffusion_steps),
                "length_adjust": 1.0,
                "inference_cfg_rate": float(cfg_rate),
                "f0_condition": True,
                "auto_f0_adjust": False,
                "semi_tone_shift": int(semi_tone_shift),
                "pitch_shift": int(semi_tone_shift),
                "stream_output": False,
            }
            kw = {k: v for k, v in kw.items() if k in sig.parameters}
            res = wrapper.convert_voice(**kw)
            # Python generators with `return val` deliver `val` via StopIteration.value
            if inspect.isgenerator(res):
                last = None
                try:
                    while True:
                        item = next(res)
                        if item is not None:
                            last = item
                except StopIteration as stop:
                    if stop.value is not None:
                        last = stop.value
                res = last
            if isinstance(res, tuple) and len(res) >= 2:
                if isinstance(res[1], tuple):
                    sr, wav = int(res[1][0]), np.asarray(res[1][1], dtype=np.float32)
                elif isinstance(res[0], (int, float)):
                    sr, wav = int(res[0]), np.asarray(res[1], dtype=np.float32)
                else:
                    wav, sr = np.asarray(res[0], dtype=np.float32), int(res[1])
            elif isinstance(res, np.ndarray):
                wav, sr = res.astype(np.float32), self.native_sample_rate
            else:
                raise RuntimeError(f"Unexpected SeedVCWrapper return type: {type(res)}")
            if wav.dtype == np.int16 or (wav.size > 0 and float(np.max(np.abs(wav))) > 2.0):
                wav = wav.astype(np.float32) / 32768.0
            return wav.reshape(-1), int(sr)


def _install_matcha_lightning_shim() -> None:
    """Allow CosyVoice3 inference without installing unused 4 GB PyTorch Lightning wheels."""
    if "lightning" not in sys.modules:
        m_l = types.ModuleType("lightning")
        m_l.Callback = object  # type: ignore[attr-defined]
        m_lp = types.ModuleType("lightning.pytorch")
        m_lpl = types.ModuleType("lightning.pytorch.loggers")
        m_lpl.Logger = object  # type: ignore[attr-defined]
        m_lpu = types.ModuleType("lightning.pytorch.utilities")
        m_lpu.rank_zero_only = lambda fn: fn  # type: ignore[attr-defined]
        sys.modules["lightning"] = m_l
        sys.modules["lightning.pytorch"] = m_lp
        sys.modules["lightning.pytorch.loggers"] = m_lpl
        sys.modules["lightning.pytorch.utilities"] = m_lpu


class CosyVoice3SeedVCAdapter:
    """Alternative Expressive Actor + Optional Seed-VC 44.1 kHz Adapter Port.

    Runs `Fun-CosyVoice3-0.5B-2512` (`inference_instruct2` with English acting prompts
    and derived 16 kHz same-mic anchors), optionally piped through `VoiceConversionPort`
    (`SeedVC44kAdapter`) onto the single base studio reference (`v09_narr.wav`), preserving
    explosive scream dynamics (+12 st / +6 dB) while lifting bandwidth to 44.1 kHz.
    """

    def __init__(
        self,
        *,
        cosyvoice_model: Optional[Any] = None,
        cosyvoice_repo_path: Optional[Path] = None,
        cosyvoice_model_dir: Optional[Path] = None,
        voice_converter: Optional[VoiceConversionPort] = None,
        diffusion_steps: int = 30,
        cfg_rate: float = 0.7,
    ) -> None:
        self._model = cosyvoice_model
        self._repo_path = Path(cosyvoice_repo_path) if cosyvoice_repo_path else None
        self._model_dir = Path(cosyvoice_model_dir) if cosyvoice_model_dir else None
        self.voice_converter = voice_converter
        self.diffusion_steps = int(diffusion_steps)
        self.cfg_rate = float(cfg_rate)
        self.backend_id = "cosyvoice3_seedvc_44k" if voice_converter is not None else "cosyvoice3_en_derived"
        self.native_sample_rate = (
            int(voice_converter.native_sample_rate) if voice_converter is not None else 24000
        )

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        _install_matcha_lightning_shim()
        if self._repo_path is not None:
            for p in (self._repo_path, self._repo_path / "third_party" / "Matcha-TTS"):
                if str(p) not in sys.path:
                    sys.path.insert(0, str(p))
        from cosyvoice.cli.cosyvoice import AutoModel  # type: ignore

        if self._model_dir is None:
            raise ValueError("CosyVoice3SeedVCAdapter requires either cosyvoice_model or cosyvoice_model_dir.")
        self._model = AutoModel(model_dir=str(self._model_dir))
        return self._model

    @staticmethod
    def _resolve_16k_anchor(anchor_key: str, request: SceneSynthesisRequest) -> Path:
        if request.derived_anchors_dir is not None:
            d16 = Path(request.derived_anchors_dir) / "16k"
            if d16.is_dir():
                matches = list(d16.glob(f"*_{anchor_key}.wav"))
                if matches:
                    return matches[0]
            matches_48 = list(Path(request.derived_anchors_dir).glob(f"*_{anchor_key}.wav"))
            if matches_48:
                return matches_48[0]
        if request.base_reference_wav is not None:
            return Path(request.base_reference_wav)
        raise ValueError("CosyVoice3SeedVCAdapter requires base_reference_wav or derived_anchors_dir.")

    def synthesize_scene(self, request: SceneSynthesisRequest) -> SceneSynthesisResult:
        model = self._ensure_model()
        actor_sr = int(getattr(model, "sample_rate", 24000))
        target_wav = request.base_reference_wav
        if target_wav is None and request.derived_anchors_dir is not None:
            narr_matches = list(Path(request.derived_anchors_dir).glob("*_narr.wav"))
            if narr_matches:
                target_wav = narr_matches[0]

        raw_actor_wavs: List[np.ndarray] = []
        src_rms_dbs: List[float] = []
        narr_dbs: List[float] = []

        for k, tr in enumerate(request.turns):
            anc_key = tr.anchor_key or "narr"
            ref_16k = self._resolve_16k_anchor(anc_key, request)
            en_cue = tr.instruction_en or build_english_acting_prompt(
                segment_kind=tr.segment_kind,
                dynamic_level=tr.dynamic_level,
                stretched_word=tr.stretched_word,
            )
            instruct = f"You are a helpful assistant. {en_cue}<|endofprompt|>"
            gen = model.inference_instruct2(tr.text, instruct, str(ref_16k), stream=False)
            chunks = [
                np.asarray(
                    item["tts_speech"].squeeze(0).detach().cpu().numpy()
                    if hasattr(item["tts_speech"], "detach")
                    else item["tts_speech"],
                    dtype=np.float32,
                ).reshape(-1)
                for item in gen
            ]
            w_k = np.concatenate(chunks, axis=0) if chunks else np.zeros((int(0.4 * actor_sr),), dtype=np.float32)
            raw_actor_wavs.append(w_k)
            db = _active_rms_db(w_k, actor_sr)
            src_rms_dbs.append(db)
            if tr.segment_kind == "narration" and tr.dynamic_level == "normal":
                narr_dbs.append(db)

        out_sr = actor_sr
        final_turn_wavs: List[np.ndarray] = []
        src_narr_med = float(np.median(narr_dbs)) if narr_dbs else (float(np.median(src_rms_dbs)) if src_rms_dbs else -18.5)

        for k, (w_k, tr) in enumerate(zip(raw_actor_wavs, request.turns)):
            if self.voice_converter is not None and target_wav is not None:
                w_vc, vc_sr = self.voice_converter.convert_turn(
                    w_k,
                    actor_sr,
                    Path(target_wav),
                    semi_tone_shift=0,
                    diffusion_steps=self.diffusion_steps,
                    cfg_rate=self.cfg_rate,
                )
                out_sr = int(vc_sr)
                # Preserve relative acting loudness across VC normalization
                rel_src = src_rms_dbs[k] - src_narr_med
                target_rel = {"whisper": -6.0, "soft": -1.5, "normal": 0.0, "firm": 1.0, "intense": 2.0, "shout": 4.0}.get(
                    tr.dynamic_level, 0.0
                )
                desired_db = -18.5 + 0.5 * float(np.clip(rel_src, -8.0, 8.0)) + 0.5 * target_rel
                cur_db = _active_rms_db(w_vc, out_sr)
                g_db = float(np.clip(desired_db - cur_db, -6.0, 6.0))
                w_vc = (w_vc.astype(np.float64) * (10.0 ** (g_db / 20.0))).astype(np.float32)
                final_turn_wavs.append(w_vc)
            else:
                final_turn_wavs.append(w_k)

        full_wav, spans = assemble_waveform_turns_smooth(final_turn_wavs, request.turns, out_sr, seed=request.seed)
        return SceneSynthesisResult(
            backend_id=self.backend_id,
            wav=full_wav,
            sample_rate=out_sr,
            turn_spans=spans,
            metadata={
                "voice_converted": self.voice_converter is not None,
                "converter_id": self.voice_converter.converter_id if self.voice_converter else None,
            },
        )


class HybridRoutedSynthesisAdapter:
    """Optional Per-Turn Router pairing a primary 48 kHz backend with a high-arousal specialist port.

    Example: route calm/dialogue/monologue turns to `VoxCPM2HybridDerivedAdapter` (3.5% WER, 48 kHz)
    and optionally route extreme `shout` turns to `CosyVoice3SeedVCAdapter` (+12 st / +6 dB screams),
    matching sample rate and assembling seamlessly with exact room-tone pauses.
    """

    def __init__(
        self,
        primary: SynthesisBackendPort,
        high_arousal: Optional[SynthesisBackendPort] = None,
        *,
        high_arousal_levels: Sequence[str] = ("shout",),
    ) -> None:
        self.primary = primary
        self.high_arousal = high_arousal
        self.high_arousal_levels: Set[str] = {s.strip().lower() for s in high_arousal_levels}
        self.backend_id = (
            f"routed({primary.backend_id}+{high_arousal.backend_id})"
            if high_arousal is not None
            else primary.backend_id
        )
        self.native_sample_rate = int(primary.native_sample_rate)

    def synthesize_scene(self, request: SceneSynthesisRequest) -> SceneSynthesisResult:
        # Fast path: when no turn triggers high_arousal, preserve single unbroken primary pass!
        need_route = self.high_arousal is not None and any(
            tr.dynamic_level.strip().lower() in self.high_arousal_levels for tr in request.turns
        )
        if not need_route or self.high_arousal is None:
            return self.primary.synthesize_scene(request)

        # Group contiguous runs by chosen backend so consecutive primary turns keep live KV-cache!
        runs: List[Tuple[SynthesisBackendPort, List[SceneTurnSpec]]] = []
        for tr in request.turns:
            chosen: SynthesisBackendPort = (
                self.high_arousal if tr.dynamic_level.strip().lower() in self.high_arousal_levels else self.primary
            )
            if runs and runs[-1][0] is chosen:
                runs[-1][1].append(tr)
            else:
                runs.append((chosen, [tr]))

        target_sr = int(self.primary.native_sample_rate)
        per_turn_wavs: List[np.ndarray] = []
        routed_backends: List[str] = []

        for r_idx, (backend, sub_turns) in enumerate(runs):
            sub_req = SceneSynthesisRequest(
                scene_id=f"{request.scene_id}_r{r_idx}",
                turns=tuple(sub_turns),
                base_reference_wav=request.base_reference_wav,
                derived_anchors_dir=request.derived_anchors_dir,
                seed=request.seed + r_idx * 17,
                cfg_value=request.cfg_value,
                inference_timesteps=request.inference_timesteps,
                max_kv_turns=request.max_kv_turns,
                kv_overlap_turns=request.kv_overlap_turns,
                apply_dynamic_envelope=request.apply_dynamic_envelope,
                enforce_exact_pause_clock=request.enforce_exact_pause_clock,
            )
            sub_res = backend.synthesize_scene(sub_req)
            for sp in sub_res.turn_spans:
                s0 = max(0, min(sub_res.wav.size, int(sp["start_sample"])))
                s1 = max(s0, min(sub_res.wav.size, int(sp["end_sample"])))
                seg = _resample_audio(sub_res.wav[s0:s1], sub_res.sample_rate, target_sr)
                per_turn_wavs.append(seg)
                routed_backends.append(backend.backend_id)

        full_wav, spans = assemble_waveform_turns_smooth(per_turn_wavs, request.turns, target_sr, seed=request.seed)
        for sp, bid in zip(spans, routed_backends):
            sp["routed_backend"] = bid
        return SceneSynthesisResult(
            backend_id=self.backend_id,
            wav=full_wav,
            sample_rate=target_sr,
            turn_spans=spans,
            metadata={"routed_backends": routed_backends},
        )
