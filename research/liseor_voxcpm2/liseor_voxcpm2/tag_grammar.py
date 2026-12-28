"""Open-vocabulary French Semantic Director tag compiler for VoxCPM2.

Translates Liseor DAG structural & acoustic attributes (segment kind, narrator
emotional contamination, 7-axis emotion, 6-axis vocal mode, pace/F0/RMS prosody,
measured final F0 cadence, pause duration in ms, and focal stretched words) into
varied natural-language French parenthetical instructions `(...)`.

During training, deterministic per-sample RNG varies synonyms (e.g. "aboie",
"hurle", "crie sèchement", "tonne") so MiniCPM4's semantic embedding space
generalizes across open-vocabulary French acting directions at inference time.
"""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any, Dict, List, Optional, Sequence


@dataclass
class SceneTurnSpec:
    """One expressive sub-turn inside a continuous multi-turn VoxCPM2 scene."""

    text: str
    instruction: str = ""
    segment_kind: str = "narration"
    exact_pause_before_ms: Optional[int] = None
    stretched_word: Optional[str] = None
    speaker_id: str = "narrator"

    def formatted_prompt(self) -> str:
        inst = self.instruction.strip()
        if inst.startswith("(") and inst.endswith(")"):
            inst = inst[1:-1].strip()
        txt = self.text.strip()
        return f"({inst}) {txt}" if inst else txt


_ROLE_SYNONYMS: Dict[str, List[str]] = {
    "narration_calm": [
        "narration calme et posée",
        "lecture littéraire fluide",
        "narration ample et mesurée",
        "récit posé au timbre chaud",
    ],
    "narration_contaminated_fear": [
        "narration tendue gagnée par la peur",
        "récit nerveux contaminé par l'angoisse",
        "narration retenue sous haute tension",
    ],
    "narration_contaminated_anger": [
        "narration sombre et nerveuse",
        "récit tendu au ton grave et pressant",
        "narration sèche chargée de tension",
    ],
    "dialogue_neutral": [
        "dialogue naturel et vivant",
        "réplique parlée directe",
        "prise de parole claire",
    ],
    "attribution": [
        "incise narrative plus basse et rapide",
        "incise glissée sobrement en retrait",
        "incise courte à voix contenue",
    ],
    "internal_monologue": [
        "monologue intérieur intime et proche",
        "pensée interne feutrée à mi-voix",
        "réflexion intérieure retenue près du micro",
    ],
}

_SHOUT_ANGER_SYNONYMS: List[str] = [
    "voix rauque qui aboie sèchement avec fureur",
    "hurle avec colère et autorité",
    "crie d'un ton furieux et tranchant",
    "tonne d'une voix grave et menaçante",
    "éructe avec rage contenue",
]

_FEAR_TREMOR_SYNONYMS: List[str] = [
    "voix chevrotante et haletante, prise de panique",
    "ton tremblant d'effroi, souffle court et pressé",
    "voix brisée par la peur et l'urgence",
    "parole fébrile et essoufflée d'angoisse",
]

_WHISPER_SYNONYMS: List[str] = [
    "chuchotement étouffé et pressé",
    "murmure rauque à voix très basse",
    "souffle discret presque silencieux",
    "voix chuchotée sous tension",
]

_SAD_TENDER_SYNONYMS: List[str] = [
    "voix douce et mélancolique",
    "ton grave empreint de tristesse",
    "voix fatiguée et voilée d'émotion",
]

_IRONIC_COLD_SYNONYMS: List[str] = [
    "ton mordant, ironique et hautain",
    "voix froide au sarcasme tranquille",
    "inflexion narquoise et sèche",
]

_WARM_SYNONYMS: List[str] = [
    "ton chaleureux, rassurant et posé",
    "voix bienveillante et apaisée",
]

_GRAVEL_AGED_SYNONYMS: List[str] = [
    "grain grave et rocailleux",
    "timbre râpeux et marqué",
    "voix rugueuse au grain prononcé",
]

_ELDERLY_CRACKED_SYNONYMS: List[str] = [
    "voix âgée cassée et chevrotante",
    "vieille voix fragile au grain sec et tremblant",
]


def _pick(rng: random.Random, options: Sequence[str]) -> str:
    return options[rng.randrange(len(options))]


def compile_turn_instruction(
    *,
    segment_kind: str = "narration",
    emotions: Optional[Dict[str, float]] = None,
    vocal_modes: Optional[Dict[str, float]] = None,
    pace_ratio: float = 1.0,
    f0_shift_st: float = 0.0,
    rms_rel_db: float = 0.0,
    final_f0_slope_st: float = 0.0,
    ends_with_excl: bool = False,
    ends_with_question: bool = False,
    leading_pause_ms: int = 0,
    stretched_word: Optional[str] = None,
    stretch_ratio: float = 1.0,
    narrator_contamination: Optional[str] = None,
    is_elderly_cracked: bool = False,
    ears_clip_stem: Optional[str] = None,
    seed: int = 0,
    allow_empty_neutral_prob: float = 0.0,
) -> str:
    """Synthesize a rich French acting instruction string (without outer parentheses)."""
    rng = random.Random(seed)
    emo = emotions or {}
    modes = vocal_modes or {}

    anger = float(emo.get("anger", 0.0))
    fear = float(emo.get("fear", 0.0))
    sad = float(emo.get("sad", 0.0))
    tense = float(emo.get("tense", 0.0))
    ironic = float(emo.get("ironic", 0.0))
    warm = float(emo.get("warm", 0.0))

    whisper = float(modes.get("whisper", 0.0))
    shout = float(modes.get("shout", 0.0))
    gravel = float(modes.get("gravel", 0.0))
    tremble = float(modes.get("tremble", 0.0))
    breathy = float(modes.get("breathy", 0.0))

    # Boost ground-truth style cues from EARS stems when present
    if ears_clip_stem:
        st = ears_clip_stem.lower()
        if "whisper" in st:
            whisper = max(whisper, 0.92)
        elif "loud" in st or "anger" in st:
            shout = max(shout, 0.85)
            anger = max(anger, 0.75)
        elif "fear" in st or "panic" in st:
            fear = max(fear, 0.85)
            tremble = max(tremble, 0.65)
            breathy = max(breathy, 0.60)
        elif "sad" in st or "guilt" in st:
            sad = max(sad, 0.80)
        elif "amusement" in st or "disgust" in st:
            ironic = max(ironic, 0.70)
        elif "serenity" in st or "adoration" in st or "relief" in st:
            warm = max(warm, 0.80)
        elif "_slow" in st:
            pace_ratio = min(pace_ratio, 0.76)
        elif "_fast" in st:
            pace_ratio = max(pace_ratio, 1.26)
        elif "_lowpitch" in st:
            f0_shift_st = min(f0_shift_st, -2.5)
        elif "_highpitch" in st:
            f0_shift_st = max(f0_shift_st, 2.5)

    parts: List[str] = []

    # 1. Leading pause clock cue (when >= 240 ms)
    if leading_pause_ms >= 240:
        q_ms = int(round(leading_pause_ms / 50.0) * 50)
        pause_templates = [
            f"pause de {q_ms}ms",
            f"après {q_ms}ms de silence",
            f"pause {q_ms}ms",
        ]
        parts.append(_pick(rng, pause_templates))

    # 2. Literary role & narrator contamination
    sk = segment_kind.lower().strip()
    if sk == "internal_monologue":
        parts.append(_pick(rng, _ROLE_SYNONYMS["internal_monologue"]))
    elif sk == "attribution":
        parts.append(_pick(rng, _ROLE_SYNONYMS["attribution"]))
    elif sk == "narration":
        if narrator_contamination == "fear" or (fear + tense >= 0.38):
            parts.append(_pick(rng, _ROLE_SYNONYMS["narration_contaminated_fear"]))
        elif narrator_contamination == "anger" or (anger >= 0.28):
            parts.append(_pick(rng, _ROLE_SYNONYMS["narration_contaminated_anger"]))
        else:
            parts.append(_pick(rng, _ROLE_SYNONYMS["narration_calm"]))
    else:
        # Spoken dialogue: only add generic label if no strong emotional verb takes over
        if max(whisper, shout, anger, fear, ironic, sad, warm) < 0.32:
            parts.append(_pick(rng, _ROLE_SYNONYMS["dialogue_neutral"]))

    # 3. Primary expressive vocal mode & emotion
    # Glokta Rule: physical vocal projection (shouting/raspy bark) applies to spoken dialogue, not internal monologue.
    is_mono = sk == "internal_monologue"
    if whisper >= 0.50 or (rms_rel_db <= -7.5 and breathy >= 0.40):
        parts.append(_pick(rng, _WHISPER_SYNONYMS))
    elif not is_mono and (shout >= 0.55 or (anger >= 0.40 and rms_rel_db >= 2.5) or (ends_with_excl and anger >= 0.32)):
        parts.append(_pick(rng, _SHOUT_ANGER_SYNONYMS))
    elif fear >= 0.35 or (tremble >= 0.50 and tense >= 0.30):
        parts.append(_pick(rng, _FEAR_TREMOR_SYNONYMS))
    elif ironic >= 0.35:
        parts.append(_pick(rng, _IRONIC_COLD_SYNONYMS))
    elif sad >= 0.38:
        parts.append(_pick(rng, _SAD_TENDER_SYNONYMS))
    elif warm >= 0.42:
        parts.append(_pick(rng, _WARM_SYNONYMS))
    elif tense >= 0.35:
        parts.append(_pick(rng, ["ton tendu et contenu", "voix basse sous tension", "intensité grave et retenue"]))

    # 4. Vocal texture / age register
    if is_elderly_cracked and not is_mono:
        parts.append(_pick(rng, _ELDERLY_CRACKED_SYNONYMS))
    elif gravel >= 0.58 and not is_mono and whisper < 0.50:
        parts.append(_pick(rng, _GRAVEL_AGED_SYNONYMS))

    # 5. Pace & pitch deviations
    if pace_ratio <= 0.82:
        parts.append(_pick(rng, ["débit lent et posé", "rythme ralenti et pesant"]))
    elif pace_ratio >= 1.20:
        parts.append(_pick(rng, ["débit rapide et pressant", "rythme vif et tendu"]))

    if f0_shift_st <= -2.0 and not is_mono:
        parts.append("registre plus grave")
    elif f0_shift_st >= 2.2 and not is_mono:
        parts.append("registre plus aigu")

    # 6. Final melodic cadence (fixes unintentional rising exclamation pitch in French threats)
    if ends_with_question and final_f0_slope_st >= 1.2:
        parts.append(_pick(rng, ["intonation interrogative montante", "question nette en fin de phrase"]))
    elif ends_with_excl and final_f0_slope_st <= -1.0:
        parts.append(_pick(rng, ["chute grave finale", "finale descendante sèche et ferme"]))

    # 7. Focal stretched word (`<etire>`)
    if stretched_word:
        w_clean = stretched_word.strip(" «»\"'.,!?;:—-")
        if len(w_clean) >= 2:
            stretch_templates = [
                f"en étirant longuement le mot « {w_clean} »",
                f"voyelle allongée avec emphase sur « {w_clean} »",
                f"mot « {w_clean} » étiré {max(1.6, min(2.6, stretch_ratio)):.1f}x",
            ]
            parts.append(_pick(rng, stretch_templates))

    # Allow occasional empty control prompt on purely calm single-turn samples to preserve vanilla behavior
    is_pure_calm = (
        leading_pause_ms < 240
        and stretched_word is None
        and len(parts) == 1
        and sk == "narration"
        and narrator_contamination is None
    )
    if is_pure_calm and allow_empty_neutral_prob > 0.0 and rng.random() < allow_empty_neutral_prob:
        return ""

    return ", ".join(parts)
