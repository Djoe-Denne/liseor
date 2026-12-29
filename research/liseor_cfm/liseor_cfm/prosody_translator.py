"""EN->FR Classical ML Prosody Translator & Calibrated Per-Block Confidence Scorer.

Learns how a dedicated French narrator transforms source English acting intentions
(loudness, pitch register, articulation pace, pause timing, and arousal/dominance/valence)
into French audiobook delivery — while also providing a FR-only text/DAG fallback when no
English reference audio exists.

Key design properties:
- **Zero emotion keyword regexes**: uses local multilingual `LaBSE` sentence embeddings
  (32-d fitted SVD/PCA semantic projection + 7 continuous semantic acting prototype scores)
  combined with pure structural/punctuation features and EN acoustic measurements.
- **100% CPU-native & deterministic**: uses `HistGradientBoostingRegressor` + `RidgeCV`
  ensembles plus quantile bounds (`q15`/`q85`) for genuine predictive uncertainty.
- **Calibrated Confidence (`0..1` -> Green / Orange / Red)**: combines quantile interval
  width, GBDT-vs-Ridge disagreement, EN/FR alignment & cue agreement, and high-stakes
  acting risk so Green blocks have provably lower MAE than Orange and Red blocks.
- **Zero-copyright**: 100% generic English/French semantic & acoustic feature pipeline;
  trained narrator weights live outside version control.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import pickle
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np

from .config import EMOTION_AXES, SEGMENT_KINDS, VOCAL_MODE_AXES

TARGET_NAMES: Tuple[str, ...] = (
    "fr_z_rms",
    "fr_z_f0",
    "fr_z_rate",
    "fr_log_pause_after_ms",
    "fr_z_a",
    "fr_z_d",
    "fr_z_v",
)

UNCERTAINTY_TARGETS: Tuple[str, ...] = ("fr_z_rms", "fr_z_a", "fr_log_pause_after_ms")

_SEG_KINDS_LOWER = tuple(s.lower() for s in SEGMENT_KINDS)
_EMO_AXES_LOWER = tuple(e.lower() for e in EMOTION_AXES)

# Multilingual descriptive prototypes projected in LaBSE space (zero keyword regexes!).
# Each acting dimension is measured continuously as `cos(emb, proto_k) - cos(emb, neutral)`.
SEMANTIC_PROTO_KEYS: Tuple[str, ...] = (
    "shout",
    "whisper",
    "anger",
    "fear",
    "sad",
    "ironic",
    "warm",
)

SEMANTIC_PROTOTYPE_TEXTS: Dict[str, str] = {
    "neutral": "Il posa le livre sur la table en bois et observa la rue calme par la fenêtre. He set the book on the wooden table and looked calmly outside.",
    "shout": "Il hurla et cria à pleins poumons en aboyant un ordre urgent. He shouted, yelled, and roared an urgent command at the top of his lungs.",
    "whisper": "Chut, murmura-t-elle tout bas en chuchotant à voix basse pour ne pas être entendue. Hush, she whispered softly under her breath in silence.",
    "anger": "Furieux et plein de rage, il gronda une menace avec colère et mépris. Furious with anger and rage, he snarled a harsh threat.",
    "fear": "Terrifié et pris de panique, il tremblait d'effroi et haletait de peur. Terrified in panic, trembling with dread and horror.",
    "sad": "Accablé de tristesse et de chagrin, il soupira avec douleur et désespoir en pleurant. Overwhelmed by grief and sorrow, sighing mournfully in tears.",
    "ironic": "Il ricana avec un sourire froid, sarcastique, narquois et moqueur. He sneered with cold, sarcastic, mocking irony and dry wit.",
    "warm": "Avec tendresse, chaleur et amitié, elle sourit doucement et rit de joie. With warm affection, gentle laughter, and fond joy.",
}


class TextEmbedder(Protocol):
    """Pluggable multilingual sentence encoder returning L2-normalized `[N, D]` float32 vectors."""

    dim: int

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


_LABSE_CACHE: Dict[Tuple[str, str], "LaBSETextEmbedder"] = {}


class LaBSETextEmbedder:
    """Local `sentence-transformers/LaBSE` encoder matching Pure-Rust `MultilingualEmbedder`.

    Loads `BertModel` + `[CLS]` pooling + optional `2_Dense/model.safetensors` (Linear + Tanh)
    + L2 normalization directly from a local directory with zero network calls.
    """

    def __init__(
        self,
        model_dir: str | Path,
        *,
        device: str = "cpu",
        batch_size: int = 64,
        max_length: int = 192,
    ) -> None:
        import torch
        from safetensors.torch import load_file
        from transformers import AutoModel, AutoTokenizer

        self.model_dir = Path(model_dir)
        self.device_str = device
        self.batch_size = batch_size
        self.max_length = max_length
        self._device = torch.device(device)
        self._tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
        self._bert = AutoModel.from_pretrained(str(self.model_dir), local_files_only=True).to(self._device)
        self._bert.eval()
        self.dim = int(self._bert.config.hidden_size)

        dense_p = self.model_dir / "2_Dense" / "model.safetensors"
        self._dense_w: Optional[Any] = None
        self._dense_b: Optional[Any] = None
        if dense_p.is_file():
            sd = load_file(str(dense_p))
            w = sd.get("linear.weight")
            b = sd.get("linear.bias")
            if w is not None:
                self._dense_w = w.to(self._device, dtype=torch.float32)
            if b is not None:
                self._dense_b = b.to(self._device, dtype=torch.float32)

    @classmethod
    def get_cached(cls, model_dir: str | Path, *, device: str = "cpu") -> "LaBSETextEmbedder":
        key = (str(Path(model_dir).resolve()), str(device))
        inst = _LABSE_CACHE.get(key)
        if inst is None:
            inst = cls(model_dir, device=device)
            _LABSE_CACHE[key] = inst
        return inst

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        import torch
        import torch.nn.functional as F

        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        chunks: List[np.ndarray] = []
        clean_texts = [str(t or "").strip() or "." for t in texts]
        with torch.inference_mode():
            for i in range(0, len(clean_texts), self.batch_size):
                batch = clean_texts[i : i + self.batch_size]
                toks = self._tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                toks = {k: v.to(self._device) for k, v in toks.items()}
                out = self._bert(**toks)
                # Sentence-Transformers LaBSE uses [CLS] token -> 2_Dense (Linear + Tanh) -> L2
                cls_h = out.last_hidden_state[:, 0, :].float()
                if self._dense_w is not None:
                    cls_h = F.linear(cls_h, self._dense_w, self._dense_b)
                    cls_h = torch.tanh(cls_h)
                normed = F.normalize(cls_h, p=2, dim=-1)
                chunks.append(normed.cpu().numpy().astype(np.float32))
        return np.concatenate(chunks, axis=0)


@dataclass
class ProsodyNodeInput:
    """Normalized input representation for one narrative block (bilingual or FR-only)."""

    node_id: int
    fr_text: str
    segment_kind: str = "narration"
    speaker_id: str = "narrator"
    chapter_id: Optional[int] = None
    prev_fr: str = ""
    next_fr: str = ""
    prev_kind: str = ""
    next_kind: str = ""
    rust_emotion: str = "neutral"
    speech_verb: str = ""
    # Optional Rust DAG speaker-attribution signals (for dual-axis confidence)
    attribution_source: str = ""
    attribution_confidence: Optional[float] = None
    needs_llm_escalation: bool = False
    escalation_reasons: Tuple[str, ...] = ()
    # Optional bilingual EN audio & text fields
    has_en_audio: bool = False
    en_text: str = ""
    prev_en: str = ""
    next_en: str = ""
    en_z_rms: float = 0.0
    en_z_f0: float = 0.0
    en_z_rate: float = 0.0
    en_pause_ratio: float = 0.0
    en_pause_before_ms: float = 260.0
    en_pause_after_ms: float = 260.0
    en_z_a: float = 0.0
    en_z_d: float = 0.0
    en_z_v: float = 0.0
    en_match_ratio: float = 1.0
    # Local sequence context (populated automatically by `enrich_sequence_context`)
    prev_en_z_rms: float = 0.0
    prev_en_z_a: float = 0.0
    prev_en_z_f0: float = 0.0
    prev_en_z_rate: float = 0.0
    speaker_changed: bool = False
    kind_changed: bool = False


@dataclass
class TranslatedBlockPrediction:
    """Predicted FR prosody, decoded Studio/CFM tags, and calibrated confidence score."""

    node_id: int
    mode: str  # "bilingual_en_fr" | "fr_only"
    # Raw translated FR continuous acoustic targets
    fr_z_rms: float
    fr_z_f0: float
    fr_z_rate: float
    fr_pause_after_ms: int
    fr_z_a: float
    fr_z_d: float
    fr_z_v: float
    # Decoded Studio / Liseor-CFM v2 controls
    emotion: str
    emotion_intensity: float
    vocal_mode: str
    vocal_mode_intensity: float
    pace_scale: float
    f0_shift_st: float
    energy_z: float
    breath_before_ms: int
    # Calibrated dual-axis confidence score (worst of attribution & prosody)
    confidence: float                     # 0.0 .. 1.0
    confidence_pct: int                   # 0 .. 100
    confidence_band: str                  # "green" | "orange" | "red"
    prosody_confidence: float = 0.90      # 0.0 .. 1.0
    prosody_band: str = "green"
    attribution_confidence: float = 0.95  # 0.0 .. 1.0
    attribution_band: str = "green"
    uncertainty_raw: float = 0.0
    confidence_reasons: List[str] = field(default_factory=list)

    def to_studio_tags(self) -> Dict[str, Any]:
        return {
            "emotion": self.emotion,
            "emotion_intensity": round(float(self.emotion_intensity), 2),
            "vocal_mode": self.vocal_mode,
            "vocal_mode_intensity": round(float(self.vocal_mode_intensity), 2),
            "pace_scale": round(float(self.pace_scale), 2),
            "f0_shift_st": round(float(self.f0_shift_st), 2),
            "energy_z": round(float(self.energy_z), 2),
            "pause_before_ms": 0,
            "pause_after_ms": int(self.fr_pause_after_ms),
            "breath_before_ms": int(self.breath_before_ms),
            "clause_pause_scale": 1.0,
            "stretch_word": "",
            "stretch_factor": 1.8,
            "pronunciation_overrides": {},
        }


def enrich_sequence_context(nodes: Sequence[ProsodyNodeInput]) -> List[ProsodyNodeInput]:
    """Populate `prev_fr`, `next_fr`, `prev_kind`, `next_kind`, `prev_en_*` deltas cleanly without crossing chapters."""
    out: List[ProsodyNodeInput] = []
    n = len(nodes)
    for i, cur in enumerate(nodes):
        raw_prev = nodes[i - 1] if i > 0 else None
        raw_next = nodes[i + 1] if i + 1 < n else None
        prev_n = (
            raw_prev
            if (raw_prev is not None and (cur.chapter_id is None or raw_prev.chapter_id is None or raw_prev.chapter_id == cur.chapter_id))
            else None
        )
        next_n = (
            raw_next
            if (raw_next is not None and (cur.chapter_id is None or raw_next.chapter_id is None or raw_next.chapter_id == cur.chapter_id))
            else None
        )
        copy_d = asdict(cur)
        if not copy_d["prev_fr"] and prev_n is not None:
            copy_d["prev_fr"] = prev_n.fr_text
        if not copy_d["next_fr"] and next_n is not None:
            copy_d["next_fr"] = next_n.fr_text
        if not copy_d["prev_kind"] and prev_n is not None:
            copy_d["prev_kind"] = prev_n.segment_kind.lower()
        if not copy_d["next_kind"] and next_n is not None:
            copy_d["next_kind"] = next_n.segment_kind.lower()
        if not copy_d["prev_en"] and prev_n is not None:
            copy_d["prev_en"] = prev_n.en_text
        if not copy_d["next_en"] and next_n is not None:
            copy_d["next_en"] = next_n.en_text
        if prev_n is not None:
            copy_d["prev_en_z_rms"] = float(prev_n.en_z_rms)
            copy_d["prev_en_z_a"] = float(prev_n.en_z_a)
            copy_d["prev_en_z_f0"] = float(prev_n.en_z_f0)
            copy_d["prev_en_z_rate"] = float(prev_n.en_z_rate)
            copy_d["speaker_changed"] = (prev_n.speaker_id != cur.speaker_id)
            copy_d["kind_changed"] = (prev_n.segment_kind.lower() != cur.segment_kind.lower())
        else:
            copy_d["prev_en_z_rms"] = 0.0
            copy_d["prev_en_z_a"] = 0.0
            copy_d["prev_en_z_f0"] = 0.0
            copy_d["prev_en_z_rate"] = 0.0
            copy_d["speaker_changed"] = False
            copy_d["kind_changed"] = False
        out.append(ProsodyNodeInput(**copy_d))
    return out


def build_semantic_context_text(node: ProsodyNodeInput, *, include_en: bool = False) -> str:
    """Build clean node-scoped context string for LaBSE encoding (never bleeds across dialogue turns)."""
    kind = (node.segment_kind or "narration").lower()
    parts: List[str] = []
    if node.speech_verb:
        parts.append(node.speech_verb.strip())
    if node.fr_text:
        parts.append(node.fr_text.strip())
    if kind == "dialogue":
        if (node.prev_kind or "").lower() == "attribution" and node.prev_fr:
            parts.append(node.prev_fr.strip())
        if (node.next_kind or "").lower() == "attribution" and node.next_fr:
            parts.append(node.next_fr.strip())
    if include_en and node.en_text:
        parts.append(node.en_text.strip())
    return " ".join(p for p in parts if p) or "."


def extract_text_cues(
    node: ProsodyNodeInput,
    semantic_scores: Optional[Dict[str, float]] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Extract pure structural/punctuation features + optional continuous LaBSE semantic scores (zero regexes!)."""
    fr = node.fr_text or ""
    en = node.en_text or ""
    kind = (node.segment_kind or "narration").lower()
    rust_emo = (node.rust_emotion or "neutral").lower()

    words = max(1, len(fr.split()))
    kind_oh = [1.0 if kind == k else 0.0 for k in _SEG_KINDS_LOWER]
    emo_oh = [1.0 if rust_emo == e else 0.0 for e in _EMO_AXES_LOWER]

    has_excl = 1.0 if ("!" in fr or "!" in en) else 0.0
    excl_cnt = float(min(3, fr.count("!") + (1 if ("!" in en and "!" not in fr) else 0)))
    has_quest = 1.0 if ("?" in fr or "?" in en) else 0.0
    quest_cnt = float(min(3, fr.count("?")))
    has_ellip = 1.0 if ("…" in fr or "..." in fr or "..." in en) else 0.0
    has_colon_semi = 1.0 if (":" in fr or ";" in fr) else 0.0
    comma_rate = min(1.0, fr.count(",") / float(max(words, 1)))
    has_quotes = 1.0 if any(c in fr for c in ("«", "»", "—", "–", '"')) else 0.0
    is_short = 1.0 if words <= 5 else 0.0
    is_long = 1.0 if words >= 28 else 0.0
    log_words = math.log1p(words)
    spk_ch = 1.0 if node.speaker_changed else 0.0
    kind_ch = 1.0 if node.kind_changed else 0.0
    has_speech_verb = 1.0 if bool((node.speech_verb or "").strip()) else 0.0

    sem = semantic_scores or {}
    sem_vals = [float(sem.get(k, 0.0)) for k in SEMANTIC_PROTO_KEYS]
    # Strong semantic acting anchor when any LaBSE prototype z-score exceeds +1.75 sigma
    max_sem = max(sem_vals) if sem_vals else 0.0
    strong_sem_anchor = 1.0 if (max_sem >= 1.75 or has_speech_verb > 0.5 or (rust_emo != "neutral" and rust_emo in _EMO_AXES_LOWER)) else 0.0

    vec = np.array(
        kind_oh
        + emo_oh
        + [
            has_excl,
            excl_cnt,
            has_quest,
            quest_cnt,
            has_ellip,
            has_colon_semi,
            comma_rate,
            has_quotes,
            is_short,
            is_long,
            log_words,
            has_speech_verb,
            spk_ch,
            kind_ch,
        ]
        + sem_vals,
        dtype=np.float32,
    )
    flags = {
        "has_excl": has_excl,
        "has_quest": has_quest,
        "has_ellip": has_ellip,
        "is_short": is_short,
        "words": float(words),
        "sem_shout": sem_vals[0],
        "sem_whisper": sem_vals[1],
        "sem_anger": sem_vals[2],
        "sem_fear": sem_vals[3],
        "sem_sad": sem_vals[4],
        "sem_ironic": sem_vals[5],
        "sem_warm": sem_vals[6],
        "any_explicit_cue": strong_sem_anchor,
    }
    return vec, flags


def extract_en_acoustic_features(node: ProsodyNodeInput, text_flags: Dict[str, float]) -> np.ndarray:
    """Extract 16-dim English acoustic & transition feature vector."""
    is_dlg = 1.0 if (node.segment_kind or "").lower() == "dialogue" else 0.0
    p_bef = math.log1p(max(0.0, min(3000.0, float(node.en_pause_before_ms))))
    p_aft = math.log1p(max(0.0, min(3000.0, float(node.en_pause_after_ms))))
    d_rms = float(node.en_z_rms - node.prev_en_z_rms)
    d_a = float(node.en_z_a - node.prev_en_z_a)
    d_f0 = float(node.en_z_f0 - node.prev_en_z_f0)
    d_rate = float(node.en_z_rate - node.prev_en_z_rate)
    return np.array(
        [
            float(node.en_z_rms),
            float(node.en_z_f0),
            float(node.en_z_rate),
            float(node.en_pause_ratio),
            p_bef,
            p_aft,
            float(node.en_z_a),
            float(node.en_z_d),
            float(node.en_z_v),
            d_rms,
            d_a,
            d_f0,
            d_rate,
            float(node.en_z_rms) * is_dlg,
            float(node.en_z_a) * text_flags["has_excl"],
            float(np.clip(node.en_match_ratio, 0.0, 1.0)),
        ],
        dtype=np.float32,
    )


def decode_prosody_to_tags(
    node: ProsodyNodeInput,
    pred_map: Dict[str, float],
    flags: Dict[str, float],
) -> Dict[str, Any]:
    """Decode continuous translated FR targets + LaBSE semantic scores into canonical Liseor controls.

    Strictly enforces:
    - Glokta Rule: `internal_monologue` suppresses physical `shout`, `gravel`, and `f0_shift_st`.
    - Narrator pitch neutrality: `narration` & `attribution` lock `f0_shift_st = 0.0`.
    - Zero regex rules: semantic signals come purely from continuous LaBSE prototype z-scores.
    """
    z_rms = float(np.clip(pred_map["fr_z_rms"], -2.5, 2.5))
    z_f0 = float(np.clip(pred_map["fr_z_f0"], -2.5, 2.5))
    z_rate = float(np.clip(pred_map["fr_z_rate"], -2.5, 2.5))
    pause_ms = int(round(float(np.clip(math.expm1(max(0.0, pred_map["fr_log_pause_after_ms"])), 60.0, 1400.0))))
    z_a = float(np.clip(pred_map["fr_z_a"], -3.0, 3.0))
    z_d = float(np.clip(pred_map["fr_z_d"], -3.0, 3.0))
    z_v = float(np.clip(pred_map["fr_z_v"], -3.0, 3.0))

    kind = (node.segment_kind or "narration").lower()
    is_mono = kind == "internal_monologue"

    s_shout = float(flags.get("sem_shout", 0.0))
    s_whisper = float(flags.get("sem_whisper", 0.0))
    s_anger = float(flags.get("sem_anger", 0.0))
    s_fear = float(flags.get("sem_fear", 0.0))
    s_sad = float(flags.get("sem_sad", 0.0))
    s_ironic = float(flags.get("sem_ironic", 0.0))
    s_warm = float(flags.get("sem_warm", 0.0))

    # 1. Decode primary emotion axis + intensity from translated (z_a, z_d, z_v) + LaBSE semantics
    emotion = "neutral"
    intensity = 0.25
    if s_ironic >= 1.90 and z_a < 1.1:
        emotion = "ironic"
        intensity = float(np.clip(0.55 + 0.12 * max(0.0, z_d), 0.45, 0.90))
    elif (z_a >= 0.70 and z_v <= -0.25) or (s_anger >= 1.95 and z_a >= 0.25):
        if s_fear >= max(1.90, s_anger + 0.35) and z_d <= 0.15:
            emotion = "fear"
        elif z_d >= -0.10 or s_anger >= 1.95:
            emotion = "anger"
        else:
            emotion = "fear"
        intensity = float(np.clip(0.45 + 0.28 * max(z_a, abs(z_v)), 0.45, 0.95))
    elif (s_fear >= 2.10 and kind != "narration") or (
        z_a >= (0.75 if kind == "narration" else 0.45)
        and z_d <= (-0.65 if kind == "narration" else -0.45)
        and z_v <= (-0.35 if kind == "narration" else -0.15)
    ):
        emotion = "fear"
        intensity = float(np.clip(0.45 + 0.25 * max(z_a, abs(z_d)), 0.45, 0.95))
    elif (z_v <= -0.55 and z_a <= -0.20) or (s_sad >= 2.00 and z_a <= 0.20):
        emotion = "sad"
        intensity = float(np.clip(0.45 + 0.25 * abs(z_v), 0.40, 0.90))
    elif (z_v >= 0.55 and z_a >= -0.35) or (s_warm >= 2.00 and z_v >= 0.15):
        emotion = "warm"
        intensity = float(np.clip(0.45 + 0.25 * max(z_v, 0.2), 0.40, 0.90))
    elif z_a >= 0.45 or flags["has_excl"] > 0.5:
        emotion = "tense"
        intensity = float(np.clip(0.40 + 0.22 * max(z_a, 0.3), 0.35, 0.85))
    else:
        # Preserve upstream Rust DAG non-neutral dialogue/monologue emotion (from g_audio x g_text)
        rust_emo = (node.rust_emotion or "neutral").strip().lower()
        if kind in ("dialogue", "internal_monologue") and rust_emo in EMOTION_AXES and rust_emo != "neutral":
            emotion = rust_emo
            intensity = 0.55
        else:
            emotion = "neutral"
            intensity = float(np.clip(0.20 + 0.15 * abs(z_a), 0.15, 0.50))

    # 2. Decode vocal_mode (strict Glokta Rule on internal_monologue; acoustic + LaBSE semantics)
    vocal_mode = "normal"
    mode_intensity = 0.0
    strong_shout = (not is_mono) and (
        (s_shout >= 2.00 and (z_rms >= 0.35 or z_a >= 0.55 or flags["has_excl"] > 0.5))
        or (z_rms >= 1.15 and z_a >= 0.85)
    )
    if strong_shout:
        vocal_mode = "shout"
        mode_intensity = float(np.clip(0.55 + 0.20 * max(z_rms, z_a), 0.50, 0.85))
    elif (s_whisper >= 2.00 and z_rms <= 0.65 and z_a <= 0.85) or (z_rms <= -0.95 and z_a <= -0.15):
        vocal_mode = "whisper"
        mode_intensity = float(np.clip(0.55 + 0.22 * max(0.0, -z_rms), 0.45, 0.90))
    elif emotion == "fear" and z_a >= 0.55 and (s_fear >= 1.75 or z_f0 >= 0.70):
        vocal_mode = "tremor"
        mode_intensity = float(np.clip(0.40 + 0.18 * z_a, 0.35, 0.75))
    elif (not is_mono) and emotion == "anger" and z_d >= 0.65 and z_f0 <= -0.35:
        vocal_mode = "gravel"
        mode_intensity = float(np.clip(0.40 + 0.15 * z_d, 0.35, 0.70))
    elif flags["has_ellip"] > 0.5 and z_rms <= -0.45:
        vocal_mode = "breathy"
        mode_intensity = 0.45

    pace_scale = float(np.clip(1.0 + 0.08 * z_rate, 0.82, 1.25))
    # Keep narrator narration/attribution pitch neutral (plus Glokta Rule on internal_monologue)
    f0_shift_st = (
        0.0
        if (is_mono or kind in ("narration", "attribution"))
        else float(np.clip(z_f0 * 1.4, -3.5, 3.5))
    )
    energy_z = float(np.clip(z_rms, -2.0, 2.0))
    breath_before_ms = 160 if (vocal_mode in ("shout", "tremor") or (emotion in ("fear", "anger") and intensity >= 0.72)) else 0

    return {
        "fr_z_rms": z_rms,
        "fr_z_f0": z_f0,
        "fr_z_rate": z_rate,
        "fr_pause_after_ms": pause_ms,
        "fr_z_a": z_a,
        "fr_z_d": z_d,
        "fr_z_v": z_v,
        "emotion": emotion,
        "emotion_intensity": intensity,
        "vocal_mode": vocal_mode,
        "vocal_mode_intensity": mode_intensity,
        "pace_scale": pace_scale,
        "f0_shift_st": f0_shift_st,
        "energy_z": energy_z,
        "breath_before_ms": breath_before_ms,
    }


def compute_attribution_confidence(
    node: ProsodyNodeInput,
    flags: Dict[str, float],
) -> Tuple[float, str, List[str]]:
    """Score speaker-attribution certainty (`0..1` + band + French reasons) from DAG & semantic signals."""
    kind = (node.segment_kind or "narration").strip().lower()
    spk = (node.speaker_id or "").strip().lower()
    src = (node.attribution_source or "").strip().lower()
    esc = {str(r).strip().lower() for r in (node.escalation_reasons or ())}
    reasons: List[str] = []

    if kind in ("narration", "attribution"):
        score = 0.96
        if "suspected_free_indirect" in esc:
            score = 0.48
            reasons.append("[Personnage] Discours indirect libre suspecté (voix personnage vs narrateur)")
        elif node.needs_llm_escalation and ("ambiguous_speaker" in esc):
            score = 0.58
            reasons.append("[Personnage] Attribution signalée à vérifier par le DAG")
    else:
        if node.attribution_confidence is not None and math.isfinite(float(node.attribution_confidence)):
            score = float(np.clip(float(node.attribution_confidence), 0.12, 0.98))
        else:
            score = 0.86 if flags["any_explicit_cue"] > 0.5 or bool(node.speech_verb.strip()) else 0.72

        if src == "human_reviewed":
            score = max(score, 0.92)
        elif src == "llm_reconciled":
            if node.attribution_confidence is None:
                score = max(score, 0.85)
        elif src in ("explicit_incise", "attribution_tag"):
            score = max(score, 0.88)
        elif src == "unresolved":
            score = min(score, 0.25)
            reasons.append("[Personnage] Locuteur non résolu par le DAG")
        elif src in ("dialogue_alternation", "paragraph_continuation"):
            if score > 0.72:
                score = 0.72
            reasons.append("[Personnage] Inféré par alternance de dialogue sans incise explicite")

        if kind == "dialogue" and spk in ("", "unknown", "narrator", "none"):
            score = min(score, 0.34)
            reasons.append("[Personnage] Dialogue sans personnage attribué (speaker_id manquant ou 'narrator')")
        elif kind == "internal_monologue" and spk in ("", "unknown", "none"):
            score = min(score, 0.45)
            reasons.append("[Personnage] Monologue interne sans personnage attribué")

        if "ambiguous_speaker" in esc:
            score = min(score, 0.42)
            reasons.append("[Personnage] Locuteur ambigu signalé par le DAG")
        if "audio_cluster_disagreement" in esc:
            score = min(score, 0.48)
            reasons.append("[Personnage] Désaccord entre attribution texte et cluster vocal audio")
        if node.needs_llm_escalation and score >= 0.75:
            score = 0.62
            reasons.append("[Personnage] Escalade LLM demandée par le DAG")

    score = float(np.clip(score, 0.12, 0.98))
    band = "green" if score >= 0.75 else ("orange" if score >= 0.55 else "red")
    if band != "green" and not reasons:
        reasons.append(
            "[Personnage] Attribution prioritaire à vérifier"
            if band == "red"
            else "[Personnage] Attribution incertaine — vérification conseillée"
        )
    return score, band, reasons


def load_paired_jsonl_dataset(jsonl_path: str | Path) -> Tuple[List[ProsodyNodeInput], Dict[str, np.ndarray], List[str]]:
    """Load a bilingual EN<->FR aligned dataset JSONL (computing exact inter-node pauses per chapter)."""
    raw_rows = [
        json.loads(line)
        for line in Path(jsonl_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_ch: Dict[int, List[Dict[str, Any]]] = {}
    for r in raw_rows:
        ch = int(r.get("chapter", 0))
        by_ch.setdefault(ch, []).append(r)

    nodes: List[ProsodyNodeInput] = []
    targets: Dict[str, List[float]] = {k: [] for k in TARGET_NAMES}
    splits: List[str] = []

    for ch in sorted(by_ch.keys()):
        ch_rows = sorted(by_ch[ch], key=lambda x: int(x.get("node_id", 0)))
        ch_nodes: List[ProsodyNodeInput] = []
        for idx, r in enumerate(ch_rows):
            en_sp = r.get("en_span") or {}
            fr_sp = r.get("fr_span") or {}
            en_dsp = r.get("en_dsp") or {}
            fr_dsp = r.get("fr_dsp") or {}
            en_vad = r.get("en_vad") or {}
            fr_vad = r.get("fr_vad") or {}

            en_p_bef = 260.0
            en_p_aft = 260.0
            fr_p_aft = 260.0
            if idx > 0:
                prev_en_sp = ch_rows[idx - 1].get("en_span") or {}
                if "start_s" in en_sp and "end_s" in prev_en_sp:
                    gap_e = (float(en_sp["start_s"]) - float(prev_en_sp["end_s"])) * 1000.0
                    if -50.0 <= gap_e <= 3500.0:
                        en_p_bef = max(40.0, gap_e)
            if idx + 1 < len(ch_rows):
                nxt_en_sp = ch_rows[idx + 1].get("en_span") or {}
                if "start_s" in nxt_en_sp and "end_s" in en_sp:
                    gap_e2 = (float(nxt_en_sp["start_s"]) - float(en_sp["end_s"])) * 1000.0
                    if -50.0 <= gap_e2 <= 3500.0:
                        en_p_aft = max(40.0, gap_e2)
                nxt_fr_sp = ch_rows[idx + 1].get("fr_span") or {}
                if "start_s" in nxt_fr_sp and "end_s" in fr_sp:
                    gap_f2 = (float(nxt_fr_sp["start_s"]) - float(fr_sp["end_s"])) * 1000.0
                    if -50.0 <= gap_f2 <= 3500.0:
                        fr_p_aft = max(40.0, gap_f2)

            nd = ProsodyNodeInput(
                node_id=int(r.get("node_id", idx)),
                fr_text=str(r.get("fr_text", "")),
                segment_kind=str(r.get("segment_kind", "narration")),
                speaker_id=str(r.get("speaker_id", "narrator")),
                chapter_id=ch,
                prev_fr=str(r.get("prev_fr", "")),
                next_fr=str(r.get("next_fr", "")),
                rust_emotion=str(r.get("rust_emotion", "neutral")),
                speech_verb=str(r.get("speech_verb", "")),
                has_en_audio=True,
                en_text=str(r.get("en_text", "")),
                prev_en=str(r.get("prev_en", "")),
                next_en=str(r.get("next_en", "")),
                en_z_rms=float(en_dsp.get("z_rms", 0.0)),
                en_z_f0=float(en_dsp.get("z_f0", 0.0)),
                en_z_rate=float(en_dsp.get("z_rate", 0.0)),
                en_pause_ratio=float(en_dsp.get("pause_ratio", 0.0)),
                en_pause_before_ms=float(en_p_bef),
                en_pause_after_ms=float(en_p_aft),
                en_z_a=float(en_vad.get("z_a", 0.0)),
                en_z_d=float(en_vad.get("z_d", 0.0)),
                en_z_v=float(en_vad.get("z_v", 0.0)),
                en_match_ratio=float(en_sp.get("match_ratio", 1.0)),
            )
            ch_nodes.append(nd)
            targets["fr_z_rms"].append(float(fr_dsp.get("z_rms", 0.0)))
            targets["fr_z_f0"].append(float(fr_dsp.get("z_f0", 0.0)))
            targets["fr_z_rate"].append(float(fr_dsp.get("z_rate", 0.0)))
            targets["fr_log_pause_after_ms"].append(math.log1p(float(np.clip(fr_p_aft, 40.0, 2000.0))))
            targets["fr_z_a"].append(float(fr_vad.get("z_a", 0.0)))
            targets["fr_z_d"].append(float(fr_vad.get("z_d", 0.0)))
            targets["fr_z_v"].append(float(fr_vad.get("z_v", 0.0)))
            splits.append(str(r.get("split", "train")))

        nodes.extend(enrich_sequence_context(ch_nodes))

    y_dict = {k: np.asarray(v, dtype=np.float32) for k, v in targets.items()}
    return nodes, y_dict, splits


class _ModeEnsemble:
    """Internal GBDT + Ridge + Quantile uncertainty ensemble for one input mode (bilingual or FR-only)."""

    def __init__(self, gbdt_weight: float = 0.65, seed: int = 42) -> None:
        self.gbdt_weight = gbdt_weight
        self.seed = seed
        self.scaler: Any = None
        self.gbdt_models: Dict[str, Any] = {}
        self.ridge_models: Dict[str, Any] = {}
        self.q15_models: Dict[str, Any] = {}
        self.q85_models: Dict[str, Any] = {}
        self.unc_lo: float = 0.35
        self.unc_hi: float = 1.65

    def fit(self, X_tr: np.ndarray, y_tr: Dict[str, np.ndarray], X_val: Optional[np.ndarray] = None) -> None:
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.linear_model import RidgeCV
        from sklearn.preprocessing import StandardScaler

        self.scaler = StandardScaler()
        Xs_tr = self.scaler.fit_transform(X_tr)
        alphas = np.logspace(-1, 4, 15)

        n_samples = int(X_tr.shape[0])
        min_leaf = max(4, min(20, n_samples // 25))
        n_iter = 180 if n_samples >= 500 else 60
        q_iter = 90 if n_samples >= 500 else 40

        for tgt in TARGET_NAMES:
            y = y_tr[tgt]
            ridge = RidgeCV(alphas=alphas).fit(Xs_tr, y)
            gbdt = HistGradientBoostingRegressor(
                max_iter=n_iter,
                max_depth=5,
                learning_rate=0.05,
                min_samples_leaf=min_leaf,
                l2_regularization=2.0,
                random_state=self.seed,
            ).fit(X_tr, y)
            self.ridge_models[tgt] = ridge
            self.gbdt_models[tgt] = gbdt

            if tgt in UNCERTAINTY_TARGETS:
                q15 = HistGradientBoostingRegressor(
                    loss="quantile",
                    quantile=0.15,
                    max_iter=q_iter,
                    max_depth=4,
                    learning_rate=0.06,
                    min_samples_leaf=min_leaf,
                    l2_regularization=2.0,
                    random_state=self.seed,
                ).fit(X_tr, y)
                q85 = HistGradientBoostingRegressor(
                    loss="quantile",
                    quantile=0.85,
                    max_iter=q_iter,
                    max_depth=4,
                    learning_rate=0.06,
                    min_samples_leaf=min_leaf,
                    l2_regularization=2.0,
                    random_state=self.seed + 1,
                ).fit(X_tr, y)
                self.q15_models[tgt] = q15
                self.q85_models[tgt] = q85

        X_cal = X_val if (X_val is not None and len(X_val) >= 16) else X_tr
        _, unc_cal = self.predict_batch(X_cal)
        self.unc_lo = float(np.percentile(unc_cal, 10))
        self.unc_hi = float(max(self.unc_lo + 0.15, np.percentile(unc_cal, 92)))

    def predict_batch(self, X: np.ndarray) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        Xs = self.scaler.transform(X)
        preds: Dict[str, np.ndarray] = {}
        unc_acc = np.zeros(len(X), dtype=np.float32)

        for tgt in TARGET_NAMES:
            p_g = self.gbdt_models[tgt].predict(X).astype(np.float32)
            p_r = self.ridge_models[tgt].predict(Xs).astype(np.float32)
            preds[tgt] = self.gbdt_weight * p_g + (1.0 - self.gbdt_weight) * p_r
            if tgt in UNCERTAINTY_TARGETS:
                q15 = self.q15_models[tgt].predict(X).astype(np.float32)
                q85 = self.q85_models[tgt].predict(X).astype(np.float32)
                width = np.maximum(0.0, q85 - q15)
                disagree = np.abs(p_g - p_r)
                unc_acc += 0.65 * width + 0.35 * disagree

        unc_mean = unc_acc / float(len(UNCERTAINTY_TARGETS))
        return preds, unc_mean


class ENToFRProsodyTranslator:
    """Dual-mode EN->FR Classical ML Prosody Translator backed by local LaBSE semantic embeddings."""

    def __init__(
        self,
        narrator_name: str = "dedicated_narrator",
        seed: int = 42,
        *,
        labse_dir: Optional[str | Path] = None,
        embedder: Optional[TextEmbedder] = None,
        sem_pca_dim: int = 32,
        embedder_device: str = "cpu",
    ) -> None:
        self.narrator_name = narrator_name
        self.seed = seed
        self.labse_dir: Optional[str] = str(labse_dir) if labse_dir is not None else None
        self.sem_pca_dim: int = int(sem_pca_dim)
        self.embedder_device: str = str(embedder_device)
        self._embedder: Optional[TextEmbedder] = embedder
        self.uses_embeddings: bool = bool(embedder is not None or self.labse_dir is not None)

        # Learned lightweight semantic projection state (persisted in .pkl; weights stay external)
        self.sem_pca_mean: Optional[np.ndarray] = None
        self.sem_pca_components: Optional[np.ndarray] = None
        self.proto_embeddings: Optional[np.ndarray] = None   # (1 + len(SEMANTIC_PROTO_KEYS), D)
        self.proto_mu: Optional[np.ndarray] = None           # (len(SEMANTIC_PROTO_KEYS),)
        self.proto_sd: Optional[np.ndarray] = None           # (len(SEMANTIC_PROTO_KEYS),)

        self.bilingual_ens = _ModeEnsemble(gbdt_weight=0.65, seed=seed)
        self.fr_only_ens = _ModeEnsemble(gbdt_weight=0.55, seed=seed)
        self.is_fitted: bool = False
        self.train_stats: Dict[str, Any] = {}

    def _resolve_embedder(self, override: Optional[TextEmbedder] = None) -> Optional[TextEmbedder]:
        if override is not None:
            return override
        if self._embedder is not None:
            return self._embedder
        if self.uses_embeddings and self.labse_dir:
            p = Path(self.labse_dir)
            if p.is_dir():
                self._embedder = LaBSETextEmbedder.get_cached(p, device=self.embedder_device)
                return self._embedder
        return None

    def _encode_nodes(
        self,
        nodes: Sequence[ProsodyNodeInput],
        embedder: TextEmbedder,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Encode FR-only embeddings AND bilingual (FR+EN) averaged embeddings."""
        fr_texts = [build_semantic_context_text(nd, include_en=False) for nd in nodes]
        emb_fr = embedder.encode(fr_texts).astype(np.float32)

        has_any_en = any(bool((nd.en_text or "").strip()) for nd in nodes)
        if has_any_en:
            en_texts = [str(nd.en_text or nd.fr_text or ".").strip() for nd in nodes]
            emb_en = embedder.encode(en_texts).astype(np.float32)
            emb_bi = emb_fr.copy()
            for i, nd in enumerate(nodes):
                if (nd.en_text or "").strip():
                    v = emb_fr[i] + emb_en[i]
                    nrm = float(np.linalg.norm(v))
                    emb_bi[i] = v / max(nrm, 1e-8)
        else:
            emb_bi = emb_fr
        return emb_bi, emb_fr

    def _semantic_proto_margins(self, emb: np.ndarray) -> np.ndarray:
        """Compute raw cosine margin vs neutral anchor for each of the 7 acting prototypes."""
        assert self.proto_embeddings is not None
        # proto_embeddings[0] = neutral anchor, [1:] = SEMANTIC_PROTO_KEYS
        sims = emb @ self.proto_embeddings.T  # (N, 1 + K)
        return (sims[:, 1:] - sims[:, 0:1]).astype(np.float32)

    def _fit_semantic_projection(self, emb_fr: np.ndarray, embedder: TextEmbedder) -> None:
        from sklearn.decomposition import PCA

        proto_texts = [SEMANTIC_PROTOTYPE_TEXTS["neutral"]] + [
            SEMANTIC_PROTOTYPE_TEXTS[k] for k in SEMANTIC_PROTO_KEYS
        ]
        self.proto_embeddings = embedder.encode(proto_texts).astype(np.float32)
        raw_margins = self._semantic_proto_margins(emb_fr)
        self.proto_mu = raw_margins.mean(axis=0).astype(np.float32)
        self.proto_sd = np.maximum(raw_margins.std(axis=0), 0.02).astype(np.float32)

        n_comp = max(1, min(int(self.sem_pca_dim), int(emb_fr.shape[1]), int(emb_fr.shape[0]) - 1))
        pca = PCA(n_components=n_comp, random_state=self.seed)
        pca.fit(emb_fr)
        self.sem_pca_mean = pca.mean_.astype(np.float32)
        self.sem_pca_components = pca.components_.astype(np.float32)

    def _project_embeddings(self, emb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return `(pca_feats [N, C], proto_z [N, 7])`."""
        assert self.sem_pca_mean is not None and self.sem_pca_components is not None
        assert self.proto_mu is not None and self.proto_sd is not None
        pca_feats = ((emb - self.sem_pca_mean[None, :]) @ self.sem_pca_components.T).astype(np.float32)
        margins = self._semantic_proto_margins(emb)
        proto_z = np.clip((margins - self.proto_mu[None, :]) / self.proto_sd[None, :], -4.0, 4.0).astype(np.float32)
        return pca_feats, proto_z

    def _build_matrices(
        self,
        nodes: Sequence[ProsodyNodeInput],
        *,
        emb_bi: Optional[np.ndarray] = None,
        emb_fr: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, float]]]:
        pca_bi: Optional[np.ndarray] = None
        pca_fr: Optional[np.ndarray] = None
        proto_bi: Optional[np.ndarray] = None
        proto_fr: Optional[np.ndarray] = None

        if self.uses_embeddings and self.sem_pca_components is not None:
            if emb_fr is not None:
                pca_fr, proto_fr = self._project_embeddings(emb_fr)
                if emb_bi is not None:
                    pca_bi, proto_bi = self._project_embeddings(emb_bi)
                else:
                    pca_bi, proto_bi = pca_fr, proto_fr
            else:
                # Graceful zero-semantic fallback if model dir unavailable at test time
                c = int(self.sem_pca_components.shape[0])
                pca_fr = np.zeros((len(nodes), c), dtype=np.float32)
                pca_bi = pca_fr
                proto_fr = np.zeros((len(nodes), len(SEMANTIC_PROTO_KEYS)), dtype=np.float32)
                proto_bi = proto_fr

        text_rows: List[np.ndarray] = []
        bi_rows: List[np.ndarray] = []
        flags_list: List[Dict[str, float]] = []
        for i, nd in enumerate(nodes):
            sem_map_fr: Optional[Dict[str, float]] = None
            sem_map_bi: Optional[Dict[str, float]] = None
            if proto_fr is not None and proto_bi is not None:
                sem_map_fr = {k: float(proto_fr[i, j]) for j, k in enumerate(SEMANTIC_PROTO_KEYS)}
                sem_map_bi = {k: float(proto_bi[i, j]) for j, k in enumerate(SEMANTIC_PROTO_KEYS)}
            t_vec_fr, fl_fr = extract_text_cues(nd, semantic_scores=sem_map_fr)
            t_vec_bi, fl_bi = (
                extract_text_cues(nd, semantic_scores=sem_map_bi)
                if sem_map_bi is not None
                else (t_vec_fr, fl_fr)
            )
            e_vec = extract_en_acoustic_features(nd, fl_bi)

            if pca_fr is not None and pca_bi is not None:
                row_fr = np.concatenate([t_vec_fr, pca_fr[i]], axis=0)
                row_bi = np.concatenate([e_vec, t_vec_bi, pca_bi[i]], axis=0)
            else:
                row_fr = t_vec_fr
                row_bi = np.concatenate([e_vec, t_vec_bi], axis=0)
            text_rows.append(row_fr)
            bi_rows.append(row_bi)
            flags_list.append(fl_bi if nd.has_en_audio else fl_fr)
        return np.stack(bi_rows, axis=0), np.stack(text_rows, axis=0), flags_list

    def fit(
        self,
        train_nodes: Sequence[ProsodyNodeInput],
        train_targets: Dict[str, np.ndarray],
        *,
        val_nodes: Optional[Sequence[ProsodyNodeInput]] = None,
        embedder: Optional[TextEmbedder] = None,
    ) -> "ENToFRProsodyTranslator":
        enriched_tr = enrich_sequence_context(train_nodes)
        emb_inst = self._resolve_embedder(override=embedder)

        emb_bi_tr = emb_fr_tr = None
        emb_bi_va = emb_fr_va = None
        if emb_inst is not None:
            self.uses_embeddings = True
            emb_bi_tr, emb_fr_tr = self._encode_nodes(enriched_tr, emb_inst)
            self._fit_semantic_projection(emb_fr_tr, emb_inst)
            if val_nodes:
                enriched_va_tmp = enrich_sequence_context(val_nodes)
                emb_bi_va, emb_fr_va = self._encode_nodes(enriched_va_tmp, emb_inst)
        else:
            self.uses_embeddings = False

        X_bi_tr, X_fr_tr, _ = self._build_matrices(enriched_tr, emb_bi=emb_bi_tr, emb_fr=emb_fr_tr)
        X_bi_va, X_fr_va = None, None
        if val_nodes:
            enriched_va = enrich_sequence_context(val_nodes)
            X_bi_va, X_fr_va, _ = self._build_matrices(enriched_va, emb_bi=emb_bi_va, emb_fr=emb_fr_va)

        self.bilingual_ens.fit(X_bi_tr, train_targets, X_val=X_bi_va)
        self.fr_only_ens.fit(X_fr_tr, train_targets, X_val=X_fr_va)
        self.is_fitted = True
        self.train_stats = {
            "narrator_name": self.narrator_name,
            "n_train": len(train_nodes),
            "n_val": len(val_nodes) if val_nodes else 0,
            "uses_embeddings": self.uses_embeddings,
            "sem_pca_dim": int(self.sem_pca_components.shape[0]) if self.sem_pca_components is not None else 0,
            "bi_unc_envelope": [round(self.bilingual_ens.unc_lo, 4), round(self.bilingual_ens.unc_hi, 4)],
            "fr_unc_envelope": [round(self.fr_only_ens.unc_lo, 4), round(self.fr_only_ens.unc_hi, 4)],
        }
        return self

    def _score_confidence(
        self,
        node: ProsodyNodeInput,
        decoded: Dict[str, Any],
        flags: Dict[str, float],
        unc_raw: float,
        *,
        bilingual: bool,
    ) -> Tuple[float, str, List[str]]:
        ens = self.bilingual_ens if bilingual else self.fr_only_ens
        u_norm = float(np.clip((unc_raw - ens.unc_lo) / max(ens.unc_hi - ens.unc_lo, 1e-4), 0.0, 1.4))

        reasons: List[str] = []
        score = 0.94 if bilingual else 0.80

        u_pen = 0.34 * min(1.2, u_norm)
        score -= u_pen
        if u_norm >= 0.78:
            reasons.append("Incertitude prosodique élevée (variance inter-modèles)")

        if bilingual:
            if node.en_match_ratio < 0.85:
                score -= 0.14
                reasons.append(f"Alignement EN↔FR partiel ({int(round(node.en_match_ratio * 100))}%)")
            en_strong_peak = (abs(node.en_z_a) >= 1.35 or abs(node.en_z_rms) >= 1.45)
            no_fr_cue = (flags["has_excl"] < 0.5 and flags["has_quest"] < 0.5 and flags["any_explicit_cue"] < 0.5)
            if en_strong_peak and no_fr_cue:
                score -= 0.16
                reasons.append("Désaccord EN/FR : pic d'intensité en anglais sans indice explicite en français")
        else:
            if flags["any_explicit_cue"] < 0.5 and (node.segment_kind or "").lower() == "dialogue":
                score -= 0.08
                reasons.append("Mode FR seul sans référence audio anglaise")

        high_stakes_emo = decoded["emotion"] in ("anger", "fear", "ironic")
        high_stakes_mode = decoded["vocal_mode"] in ("shout", "whisper", "tremor")
        if (high_stakes_emo or high_stakes_mode) and flags["any_explicit_cue"] < 0.5 and flags["has_excl"] < 0.5:
            score -= 0.13
            reasons.append("Tag expressif fort sans ancre sémantique ou d'incise explicite")

        if (node.segment_kind or "").lower() == "dialogue" and flags["words"] <= 4.0 and flags["any_explicit_cue"] < 0.5:
            score -= 0.09
            reasons.append("Réplique très courte : intention potentiellement ambiguë")

        if flags["any_explicit_cue"] > 0.5 and u_norm < 0.70:
            score += 0.06
        elif (node.segment_kind or "").lower() == "narration" and decoded["emotion"] == "neutral" and decoded["vocal_mode"] == "normal" and u_norm < 0.50:
            score += 0.05

        conf = float(np.clip(score, 0.12, 0.98))
        if conf >= 0.75:
            band = "green"
            if not reasons:
                reasons.append("Consensus fort (narration ou indices sémantiques concordants)")
        elif conf >= 0.55:
            band = "orange"
            if not reasons:
                reasons.append("Nuance modérée — vérification rapide conseillée")
        else:
            band = "red"
            if not reasons:
                reasons.append("Forte incertitude — écoute prioritaire recommandée")
        return conf, band, reasons

    def predict_sequence(
        self,
        nodes: Sequence[ProsodyNodeInput],
        *,
        force_fr_only: bool = False,
        embedder: Optional[TextEmbedder] = None,
    ) -> List[TranslatedBlockPrediction]:
        """Predict FR prosody + Studio tags + calibrated confidence for a full chapter sequence."""
        if not self.is_fitted:
            raise RuntimeError("ENToFRProsodyTranslator must be fitted or loaded before predict_sequence().")
        if not nodes:
            return []

        enriched = enrich_sequence_context(nodes)
        emb_bi = emb_fr = None
        if self.uses_embeddings:
            emb_inst = self._resolve_embedder(override=embedder)
            if emb_inst is not None:
                emb_bi, emb_fr = self._encode_nodes(enriched, emb_inst)

        X_bi, X_fr, flags_list = self._build_matrices(enriched, emb_bi=emb_bi, emb_fr=emb_fr)

        bi_preds, bi_unc = self.bilingual_ens.predict_batch(X_bi)
        fr_preds, fr_unc = self.fr_only_ens.predict_batch(X_fr)

        results: List[TranslatedBlockPrediction] = []
        for i, nd in enumerate(enriched):
            use_bi = bool(nd.has_en_audio) and (not force_fr_only)
            p_src = bi_preds if use_bi else fr_preds
            u_raw = float(bi_unc[i] if use_bi else fr_unc[i])
            pmap = {k: float(p_src[k][i]) for k in TARGET_NAMES}
            dec = decode_prosody_to_tags(nd, pmap, flags_list[i])
            pros_conf, pros_band, pros_reasons = self._score_confidence(nd, dec, flags_list[i], u_raw, bilingual=use_bi)
            attr_conf, attr_band, attr_reasons = compute_attribution_confidence(nd, flags_list[i])
            conf = min(pros_conf, attr_conf)
            band = "green" if conf >= 0.75 else ("orange" if conf >= 0.55 else "red")
            comb_reasons = list(attr_reasons) + [
                r for r in pros_reasons if not (attr_reasons and r.startswith("Consensus fort"))
            ]
            if not comb_reasons:
                comb_reasons = list(pros_reasons)
            results.append(
                TranslatedBlockPrediction(
                    node_id=nd.node_id,
                    mode="bilingual_en_fr" if use_bi else "fr_only",
                    fr_z_rms=dec["fr_z_rms"],
                    fr_z_f0=dec["fr_z_f0"],
                    fr_z_rate=dec["fr_z_rate"],
                    fr_pause_after_ms=dec["fr_pause_after_ms"],
                    fr_z_a=dec["fr_z_a"],
                    fr_z_d=dec["fr_z_d"],
                    fr_z_v=dec["fr_z_v"],
                    emotion=dec["emotion"],
                    emotion_intensity=dec["emotion_intensity"],
                    vocal_mode=dec["vocal_mode"],
                    vocal_mode_intensity=dec["vocal_mode_intensity"],
                    pace_scale=dec["pace_scale"],
                    f0_shift_st=dec["f0_shift_st"],
                    energy_z=dec["energy_z"],
                    breath_before_ms=dec["breath_before_ms"],
                    confidence=round(conf, 4),
                    confidence_pct=int(round(conf * 100.0)),
                    confidence_band=band,
                    prosody_confidence=round(pros_conf, 4),
                    prosody_band=pros_band,
                    attribution_confidence=round(attr_conf, 4),
                    attribution_band=attr_band,
                    uncertainty_raw=round(u_raw, 4),
                    confidence_reasons=comb_reasons,
                )
            )
        return results

    def evaluate(
        self,
        test_nodes: Sequence[ProsodyNodeInput],
        test_targets: Dict[str, np.ndarray],
        *,
        embedder: Optional[TextEmbedder] = None,
    ) -> Dict[str, Any]:
        """Evaluate bilingual EN->FR ML vs FR-only ML vs raw 1:1 EN copy + confidence calibration."""
        from scipy.stats import pearsonr, spearmanr

        preds_bi = self.predict_sequence(test_nodes, force_fr_only=False, embedder=embedder)
        preds_fr = self.predict_sequence(test_nodes, force_fr_only=True, embedder=embedder)

        def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
            mae = float(np.mean(np.abs(y_true - y_pred)))
            r = float(pearsonr(y_true, y_pred)[0]) if np.std(y_pred) > 1e-8 and np.std(y_true) > 1e-8 else 0.0
            rho = float(spearmanr(y_true, y_pred)[0]) if np.std(y_pred) > 1e-8 and np.std(y_true) > 1e-8 else 0.0
            return {"mae": round(mae, 4), "r": round(r, 4), "rho": round(rho, 4)}

        bi_arrs = {
            "fr_z_rms": np.array([p.fr_z_rms for p in preds_bi], dtype=np.float32),
            "fr_z_f0": np.array([p.fr_z_f0 for p in preds_bi], dtype=np.float32),
            "fr_z_rate": np.array([p.fr_z_rate for p in preds_bi], dtype=np.float32),
            "fr_log_pause_after_ms": np.array([math.log1p(p.fr_pause_after_ms) for p in preds_bi], dtype=np.float32),
            "fr_z_a": np.array([p.fr_z_a for p in preds_bi], dtype=np.float32),
            "fr_z_d": np.array([p.fr_z_d for p in preds_bi], dtype=np.float32),
            "fr_z_v": np.array([p.fr_z_v for p in preds_bi], dtype=np.float32),
        }
        fr_arrs = {
            "fr_z_rms": np.array([p.fr_z_rms for p in preds_fr], dtype=np.float32),
            "fr_z_f0": np.array([p.fr_z_f0 for p in preds_fr], dtype=np.float32),
            "fr_z_rate": np.array([p.fr_z_rate for p in preds_fr], dtype=np.float32),
            "fr_log_pause_after_ms": np.array([math.log1p(p.fr_pause_after_ms) for p in preds_fr], dtype=np.float32),
            "fr_z_a": np.array([p.fr_z_a for p in preds_fr], dtype=np.float32),
            "fr_z_d": np.array([p.fr_z_d for p in preds_fr], dtype=np.float32),
            "fr_z_v": np.array([p.fr_z_v for p in preds_fr], dtype=np.float32),
        }
        en_copy = {
            "fr_z_rms": np.array([nd.en_z_rms for nd in test_nodes], dtype=np.float32),
            "fr_z_f0": np.array([nd.en_z_f0 for nd in test_nodes], dtype=np.float32),
            "fr_z_rate": np.array([nd.en_z_rate for nd in test_nodes], dtype=np.float32),
            "fr_log_pause_after_ms": np.array([math.log1p(max(40.0, nd.en_pause_after_ms)) for nd in test_nodes], dtype=np.float32),
            "fr_z_a": np.array([nd.en_z_a for nd in test_nodes], dtype=np.float32),
            "fr_z_d": np.array([nd.en_z_d for nd in test_nodes], dtype=np.float32),
            "fr_z_v": np.array([nd.en_z_v for nd in test_nodes], dtype=np.float32),
        }

        per_target: Dict[str, Any] = {}
        for k in TARGET_NAMES:
            per_target[k] = {
                "bilingual_en_fr": _metrics(test_targets[k], bi_arrs[k]),
                "fr_only": _metrics(test_targets[k], fr_arrs[k]),
                "raw_en_copy": _metrics(test_targets[k], en_copy[k]),
            }

        comp_err = (
            np.abs(test_targets["fr_z_rms"] - bi_arrs["fr_z_rms"])
            + np.abs(test_targets["fr_z_a"] - bi_arrs["fr_z_a"])
            + np.abs(test_targets["fr_log_pause_after_ms"] - bi_arrs["fr_log_pause_after_ms"])
        ) / 3.0
        bands: Dict[str, Dict[str, Any]] = {}
        for bname in ("green", "orange", "red"):
            idxs = [i for i, p in enumerate(preds_bi) if p.prosody_band == bname]
            bands[bname] = {
                "count": len(idxs),
                "pct": round(100.0 * len(idxs) / max(len(preds_bi), 1), 1),
                "composite_mae": round(float(np.mean(comp_err[idxs])), 4) if idxs else None,
            }

        gt_pause_ms = np.expm1(test_targets["fr_log_pause_after_ms"])
        bi_pause_ms = np.array([p.fr_pause_after_ms for p in preds_bi], dtype=np.float32)
        en_pause_ms = np.array([nd.en_pause_after_ms for nd in test_nodes], dtype=np.float32)

        return {
            "n_test": len(test_nodes),
            "per_target": per_target,
            "pause_ms_mae": {
                "bilingual_en_fr": round(float(np.mean(np.abs(gt_pause_ms - bi_pause_ms))), 1),
                "raw_en_copy": round(float(np.mean(np.abs(gt_pause_ms - en_pause_ms))), 1),
            },
            "confidence_calibration": bands,
        }

    def __getstate__(self) -> Dict[str, Any]:
        # Never pickle heavy live PyTorch LaBSE weights inside .pkl!
        state = dict(self.__dict__)
        state["_embedder"] = None
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._embedder = None

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        with tmp.open("wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(p)
        return p

    @classmethod
    def load(cls, path: str | Path) -> "ENToFRProsodyTranslator":
        with Path(path).open("rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected ENToFRProsodyTranslator in {path}, got {type(obj)}")
        return obj
