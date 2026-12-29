"""Deterministic compiler from Liseor `ChapterDag` JSON (+ optional LLM director patches)
into exact two-track `UtterancePlan` objects consumed by `Liseor-CFM v1`.

Key narrative rules enforced deterministically here:
1. **Narrator Emotional Contamination**: In `close_third` / `first_person_present` /
   `first_person_retrospective` scenes, narrator incises and nearby narration inherit a
   decayed continuous blend of the adjacent character's emotion while keeping
   `Timbre = Narrator` 100% locked.
2. **Glokta Rule**: `internal_monologue` nodes suppress physical speech impairments and
   vocal placement shifts while preserving inner emotional tension.
3. **Surgical Timing Overrides**: `<sil:600ms>`, `<breath:180ms>`, and per-phoneme
   `stretch_factor` overrides are attached directly to Track A tokens.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import (
    ARCHETYPE_NAMES,
    AudioConfig,
    EMOTION_AXES,
    IDIOLECT_DIM,
    LANGUAGES,
    SEGMENT_KINDS,
    VOCAL_MODE_AXES,
)
from .phonemes import (
    FrenchG2P,
    LexicalDirector,
    PhonemeVocab,
    _NASAL_HIATUS_WORDS,
    _starts_with_liaison_vowel,
    is_aspirated_h,
    punct_to_token,
)

_ARCHETYPE_IDX = {name: i for i, name in enumerate(ARCHETYPE_NAMES)}
_EMO_IDX = {name: i for i, name in enumerate(EMOTION_AXES)}
_MODE_IDX = {name: i for i, name in enumerate(VOCAL_MODE_AXES)}
_SEG_IDX = {name: i for i, name in enumerate(SEGMENT_KINDS)}
_LANG_IDX = {name: i for i, name in enumerate(LANGUAGES)}
_HIATUS_CLITICS = frozenset({"se", "de", "le", "la", "je", "me", "te", "ne", "ce", "que"})


@dataclass
class PhonemeStep:
    """One Track A token together with its Track B continuous direction state and optional overrides."""

    symbol: str
    token_id: int
    speaker_id: str
    archetype_id: int
    idiolect: np.ndarray           # (4,)
    emotion: np.ndarray            # (7,) continuous simplex
    vocal_mode: np.ndarray         # (6,) continuous multi-label
    segment_kind_id: int = 0       # 0=narration, 1=dialogue, 2=attribution, 3=internal_monologue
    lang_id: int = 0               # 0=fr, 1=en
    duration_override_frames: Optional[int] = None   # subframes (10 ms) in v2 AudioVAE, frames in legacy Mel
    stretch_factor: float = 1.0                      # multiplier on predicted duration (e.g. 2.4x)
    f0_override_st: Optional[float] = None
    energy_override_z: Optional[float] = None
    roughness_override: Optional[float] = None
    word_index: Optional[int] = None
    phoneme_in_word: Optional[int] = None
    node_id: Optional[int] = None
    source_text: Optional[str] = None


@dataclass
class UtterancePlan:
    """Compiled two-track window ready for `LiseorCFM.synthesize`."""

    window_id: str
    steps: List[PhonemeStep]
    source_node_ids: List[int] = field(default_factory=list)
    subframe_ms: float = 10.6667

    def to_model_inputs(
        self,
        speaker_bank: Optional[Dict[str, np.ndarray]] = None,
        speaker_emb_dim: int = 192,
    ) -> Dict[str, np.ndarray]:
        """Pack steps into aligned `[L, ...]` numpy arrays for inference."""
        L = len(self.steps)
        token_ids = np.zeros(L, dtype=np.int64)
        archetype_ids = np.zeros(L, dtype=np.int64)
        segment_kind_ids = np.zeros(L, dtype=np.int64)
        lang_ids = np.zeros(L, dtype=np.int64)
        speaker_embs = np.zeros((L, speaker_emb_dim), dtype=np.float32)
        has_speaker_emb = np.zeros(L, dtype=np.float32)
        idiolects = np.zeros((L, IDIOLECT_DIM), dtype=np.float32)
        emotions = np.zeros((L, len(EMOTION_AXES)), dtype=np.float32)
        vocal_modes = np.zeros((L, len(VOCAL_MODE_AXES)), dtype=np.float32)
        dur_overrides = np.full(L, -1, dtype=np.int64)
        stretch_factors = np.ones(L, dtype=np.float32)
        f0_overrides = np.full(L, np.nan, dtype=np.float32)
        energy_overrides = np.full(L, np.nan, dtype=np.float32)
        roughness_overrides = np.full(L, np.nan, dtype=np.float32)

        for i, st in enumerate(self.steps):
            token_ids[i] = st.token_id
            archetype_ids[i] = st.archetype_id
            segment_kind_ids[i] = st.segment_kind_id
            lang_ids[i] = st.lang_id
            idiolects[i] = st.idiolect
            emotions[i] = st.emotion
            vocal_modes[i] = st.vocal_mode
            if st.duration_override_frames is not None:
                dur_overrides[i] = int(st.duration_override_frames)
            stretch_factors[i] = float(st.stretch_factor)
            if st.f0_override_st is not None:
                f0_overrides[i] = float(st.f0_override_st)
            if st.energy_override_z is not None:
                energy_overrides[i] = float(st.energy_override_z)
            if st.roughness_override is not None:
                roughness_overrides[i] = float(st.roughness_override)
            if speaker_bank and st.speaker_id in speaker_bank:
                emb = np.asarray(speaker_bank[st.speaker_id], dtype=np.float32)
                # M-5 fix: guard has_speaker_emb with norm > 1e-3 so zero fallback vectors stay unmasked
                if float(np.linalg.norm(emb)) > 1e-3:
                    speaker_embs[i] = emb
                    has_speaker_emb[i] = 1.0

        return {
            "token_ids": token_ids,
            "archetype_ids": archetype_ids,
            "segment_kind_ids": segment_kind_ids,
            "lang_ids": lang_ids,
            "speaker_embs": speaker_embs,
            "has_speaker_emb": has_speaker_emb,
            "idiolects": idiolects,
            "emotions": emotions,
            "vocal_modes": vocal_modes,
            "dur_overrides": dur_overrides,
            "stretch_factors": stretch_factors,
            "f0_overrides": f0_overrides,
            "energy_overrides": energy_overrides,
            "roughness_overrides": roughness_overrides,
        }

    def to_debug_summary(self) -> Dict[str, Any]:
        """Return exact human-readable Track A + Track B trace actually sent to the checkpoint."""
        blocks: List[Dict[str, Any]] = []
        emitted_texts: set = set()
        cur_key = None
        buf: List[PhonemeStep] = []

        def _flush(key: Any, toks: List[PhonemeStep]) -> None:
            if key is None or not toks:
                return
            spk, arch, seg_k, lang_i, idio, emo, mode = key
            tok_parts = []
            for t in toks:
                s = t.symbol
                tags = []
                if t.duration_override_frames is not None:
                    tags.append(f"{int(round(t.duration_override_frames * self.subframe_ms))}ms")
                if abs(t.stretch_factor - 1.0) > 1e-3:
                    tags.append(f"x{t.stretch_factor:.2f}")
                if t.f0_override_st is not None:
                    tags.append(f"f0={t.f0_override_st:+.1f}st")
                if t.energy_override_z is not None:
                    tags.append(f"e={t.energy_override_z:+.1f}z")
                tok_parts.append(f"{s}[{','.join(tags)}]" if tags else s)
            seen_nodes: set = set()
            node_ids_blk: List[int] = []
            texts_blk: List[str] = []
            for t in toks:
                if t.source_text:
                    nk = (t.node_id, t.source_text)
                    if nk not in seen_nodes:
                        seen_nodes.add(nk)
                        if t.node_id is not None:
                            node_ids_blk.append(int(t.node_id))
                        if nk not in emitted_texts:
                            emitted_texts.add(nk)
                            texts_blk.append(t.source_text)
            blocks.append({
                "speaker_id": spk,
                "archetype": ARCHETYPE_NAMES[arch] if 0 <= arch < len(ARCHETYPE_NAMES) else str(arch),
                "segment_kind": SEGMENT_KINDS[seg_k] if 0 <= seg_k < len(SEGMENT_KINDS) else str(seg_k),
                "lang": LANGUAGES[lang_i] if 0 <= lang_i < len(LANGUAGES) else str(lang_i),
                "node_ids": node_ids_blk,
                "text": " ".join(texts_blk),
                "idiolect": {
                    "pace": idio[0], "f0_rel_st": idio[1], "stretch_bias": idio[2], "rms_dyn": idio[3]
                },
                "emotions": {k: v for k, v in zip(EMOTION_AXES, emo) if v > 0.01},
                "vocal_modes": {k: v for k, v in zip(VOCAL_MODE_AXES, mode) if v > 0.01},
                "num_tokens": len(toks),
                "track_a": " ".join(tok_parts),
            })

        for st in self.steps:
            k = (
                st.speaker_id,
                int(st.archetype_id),
                int(st.segment_kind_id),
                int(st.lang_id),
                tuple(round(float(x), 3) for x in st.idiolect),
                tuple(round(float(x), 3) for x in st.emotion),
                tuple(round(float(x), 3) for x in st.vocal_mode),
            )
            if k != cur_key:
                _flush(cur_key, buf)
                cur_key = k
                buf = [st]
            else:
                buf.append(st)
        _flush(cur_key, buf)
        return {
            "window_id": self.window_id,
            "total_tokens": len(self.steps),
            "subframe_ms": round(self.subframe_ms, 3),
            "blocks": blocks,
        }


@dataclass
class CharacterProfile:
    """Casting & idiolect parameters for one speaker (supports EN->FR zero-retrain transfer)."""

    speaker_id: str
    archetype: str = "narrator_neutral"
    base_pace_ratio: float = 1.0
    f0_rel_median_st: float = 0.0
    vowel_stretch_bias: float = 0.0
    rms_dyn_norm: float = 0.0
    physical_gravel: float = 0.0  # Suppressed automatically on InternalMonologue (Glokta Rule)

    def idiolect_vec(self, suppress_physical: bool = False) -> np.ndarray:
        # M-3 fix: Glokta Rule resets ALL physical speech quirks on internal_monologue
        if suppress_physical:
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        return np.array(
            [self.base_pace_ratio, self.f0_rel_median_st, self.vowel_stretch_bias, self.rms_dyn_norm],
            dtype=np.float32,
        )


@dataclass
class DirectorPatch:
    """Optional upstream LLM agent enrichment applied cleanly to one DAG node before synthesis."""

    node_id: int
    stage_cues: str = ""
    phoneme_overrides: Dict[str, List[str]] = field(default_factory=dict)
    # List of (word_index, phoneme_index_in_word, stretch_factor) — e.g. [(2, 1, 2.4)]
    phoneme_stretches: List[Tuple[int, int, float]] = field(default_factory=list)
    # Surgical word-level emphasis (word_index -> {"energy_z": +1.2, "f0_st": +2.0, "stretch": 1.25})
    word_emphases: Dict[int, Dict[str, float]] = field(default_factory=dict)
    energy_level_z: Optional[float] = None
    f0_register_st: Optional[float] = None
    pause_before_ms: Optional[int] = None
    pause_after_ms: Optional[int] = None
    breath_before_ms: Optional[int] = None
    # Generic clause-punctuation pause multiplier (e.g. 0.5x crisp staccato, 1.8x slow dramatic)
    clause_pause_scale: Optional[float] = None


def _contamination_strength(perspective: str, distance_nodes: int, is_incise: bool) -> float:
    """Compute narrator emotional contamination weight from narrative perspective & proximity."""
    p = perspective.lower()
    if p == "omniscient_third":
        return 0.25 if is_incise else 0.0
    if p == "first_person_present":
        return 0.85 if is_incise else max(0.0, 0.70 * (0.65 ** distance_nodes))
    if p == "first_person_retrospective":
        return 0.45 if is_incise else max(0.0, 0.35 * (0.55 ** distance_nodes))
    # Default: close_third (literary dramatic narration)
    return 0.55 if is_incise else max(0.0, 0.45 * (0.50 ** distance_nodes))


def _balance_vocal_modes(mode_in: np.ndarray) -> np.ndarray:
    """Enforce physiological compatibility on Track B `vocal_modes` before synthesis.

    Preserves synergistic `whisper + breathy` intact while preventing contradictory
    out-of-distribution stacking (e.g. `shout=0.9 + breathy=0.95 + tremor=0.95 + gravel=0.65`)
    that causes metallic/AI distortion on short utterances.
    """
    m = np.clip(mode_in.astype(np.float32, copy=True), 0.0, 1.0)
    sh = _MODE_IDX["shout"]
    wh = _MODE_IDX["whisper"]
    gr = _MODE_IDX["gravel"]
    tr = _MODE_IDX["tremor"]
    br = _MODE_IDX["breathy"]
    nm = _MODE_IDX["normal"]

    if m[wh] >= 0.50:
        m[sh] = min(m[sh], 0.15)
        m[tr] = min(m[tr], 0.55)
    elif m[sh] >= 0.60:
        # Cap shout slightly below 0.90 to avoid sharp consonant-cluster onset overshoots,
        # and damp physiologically antagonistic breathy/tremor/gravel stacking.
        m[sh] = min(m[sh], 0.82)
        m[br] = min(m[br], 0.25)
        m[tr] = min(m[tr], 0.45)
        m[gr] = min(m[gr], 0.55)
        active_non_normal = int(np.sum(m[1:] > 0.20))
        norm = float(np.linalg.norm(m[1:]))
        if active_non_normal >= 3 and norm > 1.00:
            m[1:] *= 1.00 / norm
    else:
        # Without whisper or shout, extreme simultaneous tremor=0.95 + breathy=0.95
        # causes mid-vowel amplitude skips on stretched vowels (keep inside training manifold).
        if m[tr] > 0.55:
            m[tr] = 0.55
        if m[tr] >= 0.40 and m[br] > 0.55:
            m[br] = 0.55

    m[nm] = max(0.0, 1.0 - float(m[1:].max()))
    return m


class DagToScoreCompiler:
    """Compiles a Liseor `ChapterDag` dict (+ optional `DirectorPatch` list) into `UtterancePlan`s."""

    def __init__(
        self,
        vocab: Optional[PhonemeVocab] = None,
        g2p: Optional[FrenchG2P] = None,
        director: Optional[LexicalDirector] = None,
        audio_cfg: Optional[AudioConfig] = None,
        emit_punct_tokens: bool = True,
        natural_punct_pauses: bool = False,
    ) -> None:
        self.vocab = vocab or PhonemeVocab()
        self.g2p = g2p or FrenchG2P()
        self.director = director or LexicalDirector()
        self.audio_cfg = audio_cfg or AudioConfig()
        self.emit_punct_tokens = emit_punct_tokens
        self.natural_punct_pauses = natural_punct_pauses

    def compile_nodes(
        self,
        nodes: Sequence[Dict[str, Any]],
        cast: Optional[Dict[str, CharacterProfile]] = None,
        perspective: str = "close_third",
        patches: Optional[Sequence[DirectorPatch]] = None,
        window_id: str = "win_000",
    ) -> UtterancePlan:
        """Compile a contiguous sequence of `DeliveryNode` dicts into one zero-stitch `UtterancePlan`."""
        cast_map = dict(cast or {})
        cast_map.setdefault("narrator", CharacterProfile("narrator", archetype="narrator_neutral"))
        patch_map = {p.node_id: p for p in (patches or [])}

        # Pass 1: compute raw per-node emotion & vocal_mode vectors before narrator contamination.
        raw_emotions: List[np.ndarray] = []
        raw_modes: List[np.ndarray] = []
        raw_paces: List[float] = []
        kinds: List[str] = []

        for node in nodes:
            node_id = int(node.get("node_id", 0))
            kind = str(node.get("segment_kind", "narration")).lower()
            kinds.append(kind)
            directive = node.get("directive") or {}
            bucket = str(directive.get("emotion", "neutral"))
            stance = str(node.get("rhetorical_stance") or "")
            speech_verb = str(node.get("speech_verb") or "")
            patch = patch_map.get(node_id)
            cue_text = " ".join(
                x for x in [stance, speech_verb, patch.stage_cues if patch else ""] if x
            )
            proj = self.director.project(cue_text, base_emotion=bucket)
            raw_emotions.append(proj.emotion.copy())
            raw_modes.append(proj.vocal_mode.copy())
            raw_paces.append(proj.pace_scale)

        # Pass 2: apply smooth narrator emotional contamination from adjacent dialogue turns.
        final_emotions = [e.copy() for e in raw_emotions]
        final_modes = [m.copy() for m in raw_modes]

        for idx, kind in enumerate(kinds):
            if kind not in ("narration", "attribution"):
                continue
            is_incise = kind == "attribution"
            # Find nearest dialogue node within +-2 hops (preferring immediate neighbor).
            best_dist = 99
            best_emo: Optional[np.ndarray] = None
            best_mode: Optional[np.ndarray] = None
            for d in (1, 2):
                for nb in (idx - d, idx + d):
                    if 0 <= nb < len(kinds) and kinds[nb] == "dialogue":
                        # Only contaminate with non-neutral dialogue emotions.
                        if raw_emotions[nb][_EMO_IDX["neutral"]] < 0.85:
                            best_dist = d
                            best_emo = raw_emotions[nb]
                            best_mode = raw_modes[nb]
                            break
                if best_emo is not None:
                    break

            if best_emo is not None:
                alpha = _contamination_strength(perspective, best_dist, is_incise)
                if alpha > 0.0:
                    blended = (1.0 - alpha) * final_emotions[idx] + alpha * best_emo
                    blended /= max(float(blended.sum()), 1e-6)
                    final_emotions[idx] = blended
                    # Subtle vocal tension carryover without copying full character shouting/gravel.
                    if best_mode is not None:
                        carry = np.zeros_like(best_mode)
                        carry[_MODE_IDX["breathy"]] = 0.4 * alpha * best_mode[_MODE_IDX["breathy"]]
                        carry[_MODE_IDX["tremor"]] = 0.35 * alpha * best_mode[_MODE_IDX["tremor"]]
                        final_modes[idx] = np.clip(np.maximum(final_modes[idx], carry), 0.0, 1.0)
                        final_modes[idx][_MODE_IDX["normal"]] = max(
                            0.0, 1.0 - float(final_modes[idx][1:].max())
                        )

        # Pass 3: emit exact Track A phoneme tokens + Track B direction vectors + timing overrides.
        steps: List[PhonemeStep] = []
        node_ids: List[int] = []
        dur_unit_ms = self.audio_cfg.subframe_ms  # 10.0 ms for AudioVAE v2, 10.67 ms for legacy Mel

        def _ms_to_units(ms: float, min_u: int = 1) -> int:
            return max(min_u, int(round(ms / dur_unit_ms)))

        def _append_sil(
            dur_ms: Optional[float],
            *,
            speaker_id: str,
            archetype_id: int,
            segment_kind_id: int,
            lang_id: int,
            idiolect: np.ndarray,
            emotion: np.ndarray,
            vocal_mode: np.ndarray,
            node_id: Optional[int] = None,
        ) -> None:
            """Append `<sil>` while coalescing adjacent `<sil>` tokens (M-3 fix).

            When `dur_ms is None`, leaves `duration_override_frames=None` so the trained
            `DurationPredictor` predicts the narrator's natural learned pause rhythm.
            """
            u = _ms_to_units(dur_ms, min_u=1) if dur_ms is not None else None
            if steps and steps[-1].symbol == "<sil>":
                if u is None:
                    return
                prev_u = steps[-1].duration_override_frames
                steps[-1].duration_override_frames = u if prev_u is None else max(prev_u, u)
                return
            steps.append(
                PhonemeStep(
                    symbol="<sil>",
                    token_id=self.vocab.sil_id,
                    speaker_id=speaker_id,
                    archetype_id=archetype_id,
                    segment_kind_id=segment_kind_id,
                    lang_id=lang_id,
                    idiolect=idiolect,
                    emotion=emotion,
                    vocal_mode=vocal_mode,
                    duration_override_frames=u,
                    node_id=node_id,
                )
            )

        for idx, node in enumerate(nodes):
            node_id = int(node.get("node_id", idx))
            node_ids.append(node_id)
            kind = kinds[idx]
            seg_kind_id = _SEG_IDX.get(kind, 0)
            lang_id = _LANG_IDX.get(str(node.get("lang", "fr")).lower(), 0)
            speaker_id = str(node.get("speaker_id", "narrator"))
            # Narrator owns narration & attribution incises; dialogue/monologue belong to speaker.
            effective_speaker = "narrator" if kind in ("narration", "attribution") else speaker_id
            profile = cast_map.get(effective_speaker) or cast_map["narrator"]
            archetype_id = _ARCHETYPE_IDX.get(profile.archetype, _ARCHETYPE_IDX["custom_unassigned"])

            # Glokta Rule: physical vocal quirks apply to spoken Dialogue only, never InternalMonologue.
            is_monologue = kind == "internal_monologue"
            idiolect = profile.idiolect_vec(suppress_physical=is_monologue).copy()
            idiolect[0] = float(np.clip(idiolect[0] * raw_paces[idx], 0.65, 1.45))

            emo = final_emotions[idx]
            mode = final_modes[idx].copy()
            if kind == "attribution":
                # Narrator incise verbs (e.g. `aboya`, `hurla`) carry emotional contamination,
                # NOT full character shouting/gravel on the narrator's own attribution line.
                mode[_MODE_IDX["shout"]] = min(mode[_MODE_IDX["shout"]], 0.20)
                mode[_MODE_IDX["gravel"]] = min(mode[_MODE_IDX["gravel"]], 0.25)
            elif not is_monologue and kind == "dialogue" and profile.physical_gravel > 0.0:
                mode[_MODE_IDX["gravel"]] = max(mode[_MODE_IDX["gravel"]], profile.physical_gravel)
            mode = _balance_vocal_modes(mode)

            # Leading 85 ms `<sil>` pad matching `align_book.py` (`pad_s = 0.08`) using node 0's
            # exact final Track B conditioning so initial consonants never clip and UI never splits a blank block.
            if idx == 0:
                _append_sil(
                    85.0,
                    speaker_id=effective_speaker,
                    archetype_id=archetype_id,
                    segment_kind_id=seg_kind_id,
                    lang_id=lang_id,
                    idiolect=idiolect,
                    emotion=emo,
                    vocal_mode=mode,
                    node_id=node_id,
                )

            patch = patch_map.get(node_id)
            pause_before = (
                patch.pause_before_ms
                if (patch and patch.pause_before_ms is not None)
                else int(node.get("pause_before_ms", 0))
            )
            has_patch_pause_after = bool(patch and patch.pause_after_ms is not None)
            pause_after = (
                int(patch.pause_after_ms)
                if (patch and patch.pause_after_ms is not None)
                else int(node.get("pause_after_ms", 0))
            )
            if not has_patch_pause_after and idx + 1 < len(nodes):
                nxt = nodes[idx + 1]
                nxt_kind = kinds[idx + 1]
                nxt_spk = str(nxt.get("speaker_id", "narrator"))
                txt_r = str(node.get("fr_text", "")).rstrip()
                if kind == "dialogue" and nxt_kind == "attribution" and txt_r.endswith(("!", "?", "…")):
                    # Prevent rushed 90 ms transitions right after shouted/questioned dialogue into an incise.
                    pause_after = max(pause_after, 230)
                elif kind == "dialogue" and nxt_kind == "dialogue" and nxt_spk != speaker_id:
                    # Ensure an unmistakable turn-change beat between two different speakers.
                    pause_after = max(pause_after, 360)
            breath_ms = int(patch.breath_before_ms) if (patch and patch.breath_before_ms) else 0

            # H-1 fix: emit `<breath>` even when pause_before == 0 (trimming prior `<sil>` if present
            # so total silence+breath duration stays exact!).
            if pause_before > 0:
                sil_ms = max(0, pause_before - breath_ms)
                if sil_ms > 0:
                    _append_sil(
                        sil_ms,
                        speaker_id=effective_speaker,
                        archetype_id=archetype_id,
                        segment_kind_id=seg_kind_id,
                        lang_id=lang_id,
                        idiolect=idiolect,
                        emotion=emo,
                        vocal_mode=mode,
                        node_id=node_id,
                    )
            if breath_ms > 0:
                b_units = _ms_to_units(breath_ms, min_u=2)
                if pause_before == 0 and steps and steps[-1].symbol == "<sil>" and steps[-1].duration_override_frames is not None:
                    rem = steps[-1].duration_override_frames - b_units
                    if rem >= 2:
                        steps[-1].duration_override_frames = rem
                    elif len(steps) > 1:
                        steps.pop()
                steps.append(
                    PhonemeStep(
                        symbol="<breath>",
                        token_id=self.vocab.breath_id,
                        speaker_id=effective_speaker,
                        archetype_id=archetype_id,
                        segment_kind_id=seg_kind_id,
                        lang_id=lang_id,
                        idiolect=idiolect,
                        emotion=emo,
                        vocal_mode=mode,
                        duration_override_frames=b_units,
                        node_id=node_id,
                    )
                )

            # Collect surgical per-phoneme stretches & word-level emphases from DAG and DirectorPatch.
            stretch_map: Dict[Tuple[int, int], float] = {}
            word_emphases_list = node.get("word_emphases") or []
            word_stretch_targets: Dict[int, float] = {}
            word_f0_targets: Dict[int, float] = {}
            word_energy_targets: Dict[int, float] = {}
            for we in word_emphases_list:
                w_idx = int(we.get("fr_word_index", -1))
                ratio = float(we.get("source_elongation_ratio", 1.0))
                if w_idx >= 0 and ratio > 1.25:
                    word_stretch_targets[w_idx] = min(ratio, 3.0)

            if patch:
                for w_idx, p_idx, factor in patch.phoneme_stretches:
                    stretch_map[(int(w_idx), int(p_idx))] = float(np.clip(factor, 0.5, 4.0))
                for w_idx, emp in patch.word_emphases.items():
                    wi = int(w_idx)
                    if "stretch" in emp:
                        word_stretch_targets[wi] = float(np.clip(emp["stretch"], 0.6, 3.5))
                    if "f0_st" in emp:
                        word_f0_targets[wi] = float(np.clip(emp["f0_st"], -8.0, 8.0))
                    if "energy_z" in emp:
                        word_energy_targets[wi] = float(np.clip(emp["energy_z"], -3.0, 3.0))

            base_node_f0 = patch.f0_register_st if (patch and patch.f0_register_st is not None) else None
            base_node_energy = patch.energy_level_z if (patch and patch.energy_level_z is not None) else None

            text = str(node.get("fr_text", ""))
            words = self.g2p.phonemize_words(
                text,
                word_overrides=patch.phoneme_overrides if patch else None,
            )

            for w_idx, wp in enumerate(words):
                # Bug #2 fix: brief 25 ms aspirated-h hiatus after clitics (`se hisser`, `de hurler`),
                # plus 35 ms nasal hiatus after forbidden-liaison pronouns (`quelqu'un | écoute`).
                if w_idx > 0 and not words[w_idx - 1].trailing_punct:
                    prev_low = words[w_idx - 1].surface.lower().replace("’", "'")
                    if is_aspirated_h(wp.surface) and prev_low in _HIATUS_CLITICS:
                        _append_sil(
                            25.0,
                            speaker_id=effective_speaker,
                            archetype_id=archetype_id,
                            segment_kind_id=seg_kind_id,
                            lang_id=lang_id,
                            idiolect=idiolect,
                            emotion=emo,
                            vocal_mode=mode,
                            node_id=node_id,
                        )
                    elif prev_low in _NASAL_HIATUS_WORDS and _starts_with_liaison_vowel(wp.surface):
                        _append_sil(
                            35.0,
                            speaker_id=effective_speaker,
                            archetype_id=archetype_id,
                            segment_kind_id=seg_kind_id,
                            lang_id=lang_id,
                            idiolect=idiolect,
                            emotion=emo,
                            vocal_mode=mode,
                            node_id=node_id,
                        )

                # If DAG projected a word-level emphasis without explicit phoneme index,
                # stretch the word's primary vowel nucleus (last vowel in French tonic position).
                if w_idx in word_stretch_targets and not any(k[0] == w_idx for k in stretch_map):
                    vowel_positions = [
                        p_i for p_i, sym in enumerate(wp.phonemes) if PhonemeVocab.is_vowel(sym)
                    ]
                    if vowel_positions:
                        stretch_map[(w_idx, vowel_positions[-1])] = word_stretch_targets[w_idx]

                w_f0 = word_f0_targets.get(w_idx, base_node_f0)
                w_en = word_energy_targets.get(w_idx, base_node_energy)
                for p_i, sym in enumerate(wp.phonemes):
                    stretch = stretch_map.get((w_idx, p_i), 1.0)
                    steps.append(
                        PhonemeStep(
                            symbol=sym,
                            token_id=self.vocab.sym_to_id.get(sym, self.vocab.unk_id),
                            speaker_id=effective_speaker,
                            archetype_id=archetype_id,
                            segment_kind_id=seg_kind_id,
                            lang_id=lang_id,
                            idiolect=idiolect,
                            emotion=emo,
                            vocal_mode=mode,
                            stretch_factor=stretch,
                            f0_override_st=w_f0 if (w_f0 is not None and PhonemeVocab.is_vowel(sym)) else None,
                            energy_override_z=w_en,
                            word_index=w_idx,
                            phoneme_in_word=p_i,
                            node_id=node_id,
                            source_text=text,
                        )
                    )

                # Emit prosodic punctuation boundary token (`<p:.>`, `<p:,>`, `<p:!>`, `<p:?>`, `<p:…>`).
                # In AudioVAE v2 (`is_audiovae`), `<p:*>` occupies 0 ms on the acoustic timeline while
                # conditioning the bidirectional encoder; in legacy Mel v1, keeps 1 frame.
                p_tok = punct_to_token(wp.trailing_punct) if self.emit_punct_tokens else None
                punct_dur = 0 if self.audio_cfg.is_audiovae else 1
                if p_tok is not None and p_tok in self.vocab.sym_to_id:
                    steps.append(
                        PhonemeStep(
                            symbol=p_tok,
                            token_id=self.vocab.sym_to_id[p_tok],
                            speaker_id=effective_speaker,
                            archetype_id=archetype_id,
                            segment_kind_id=seg_kind_id,
                            lang_id=lang_id,
                            idiolect=idiolect,
                            emotion=emo,
                            vocal_mode=mode,
                            duration_override_frames=punct_dur,
                            node_id=node_id,
                            source_text=text,
                        )
                    )

                # Emit natural clause / inter-sentence `<sil>` pauses (fixing M-3 ASCII "..." +
                # mid-node `. ! ?` pauses, and skipping node-final punct `<sil>` when pause_after > 0!).
                is_last_word = w_idx == len(words) - 1
                if wp.trailing_punct and not (is_last_word and pause_after > 0):
                    is_ellipsis = ("…" in wp.trailing_punct) or ("..." in wp.trailing_punct)
                    is_sentence_end = any(c in wp.trailing_punct for c in ".!?") and not is_ellipsis
                    is_clause = any(c in wp.trailing_punct for c in ",;:")
                    clause_scale = (
                        float(np.clip(patch.clause_pause_scale, 0.25, 2.50))
                        if (patch and patch.clause_pause_scale is not None)
                        else 1.0
                    )
                    has_explicit_clause_scale = is_clause and abs(clause_scale - 1.0) >= 0.05
                    pause_ms = 0.0
                    if is_ellipsis:
                        pause_ms = 280.0
                    elif is_sentence_end and (not is_last_word or (self.natural_punct_pauses and idx + 1 < len(nodes))):
                        pause_ms = 300.0
                    elif is_clause:
                        # Snappy comma pause inside urgent/barked dialogue vs calm literary pause,
                        # modulated generically by operator/LLM `clause_pause_scale` when requested.
                        urgent_clause = (kind == "dialogue") and (
                            float(mode[_MODE_IDX["shout"]]) >= 0.50 or float(idiolect[0]) >= 1.10
                        )
                        base_clause_ms = 65.0 if urgent_clause else 170.0
                        pause_ms = base_clause_ms * clause_scale
                    if pause_ms > 0.0:
                        use_free_dur = (
                            self.natural_punct_pauses
                            and (not has_explicit_clause_scale)
                            and not (
                                is_clause
                                and kind == "dialogue"
                                and (float(mode[_MODE_IDX["shout"]]) >= 0.50 or float(idiolect[0]) >= 1.10)
                            )
                        )
                        _append_sil(
                            None if use_free_dur else max(dur_unit_ms, pause_ms - (punct_dur * dur_unit_ms if p_tok else 0.0)),
                            speaker_id=effective_speaker,
                            archetype_id=archetype_id,
                            segment_kind_id=seg_kind_id,
                            lang_id=lang_id,
                            idiolect=idiolect,
                            emotion=emo,
                            vocal_mode=mode,
                            node_id=node_id,
                        )

            if pause_after > 0:
                _append_sil(
                    pause_after,
                    speaker_id=effective_speaker,
                    archetype_id=archetype_id,
                    segment_kind_id=seg_kind_id,
                    lang_id=lang_id,
                    idiolect=idiolect,
                    emotion=emo,
                    vocal_mode=mode,
                    node_id=node_id,
                )

        # Trailing `<sil>` pad (240 ms = 6 AudioVAE frames in v2, 100 ms legacy Mel) so
        # loud final fricatives/plosives (`/ʃ/`, `/t/`, `/k/`) decay cleanly without clipping.
        if steps and steps[-1].symbol != "<sil>":
            last = steps[-1]
            tail_sil_ms = 240.0 if self.audio_cfg.is_audiovae else 100.0
            _append_sil(
                tail_sil_ms,
                speaker_id=last.speaker_id,
                archetype_id=last.archetype_id,
                segment_kind_id=last.segment_kind_id,
                lang_id=last.lang_id,
                idiolect=last.idiolect,
                emotion=last.emotion,
                vocal_mode=last.vocal_mode,
                node_id=last.node_id,
            )

        return UtterancePlan(
            window_id=window_id,
            steps=steps,
            source_node_ids=node_ids,
            subframe_ms=dur_unit_ms,
        )
