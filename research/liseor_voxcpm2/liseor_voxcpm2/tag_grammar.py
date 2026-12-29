"""Open-vocabulary French Semantic Director tag compiler for VoxCPM2 (Mono-Reader Continuous).

Translates Liseor DAG structural & acoustic attributes (segment kind, narrator
emotional contamination, 7-axis emotion, 6-axis vocal mode, speaker-calibrated
pace/F0/RMS prosody, measured final F0 cadence, focal stretched words, and
single-narrator CastBible vocal incarnation) into varied natural-language French
parenthetical instructions `(...)`.

Architectural invariants (Mono-Lecteur Théâtral Pur Continu):
- Timing pauses (`exact_pause_before_ms`) are enforced strictly by the 40 ms
  causal AudioVAE latent-frame subtractive clock in `multiturn_engine.py`, NEVER
  emitted as `(pause de Xms)` prose inside the prompt (prevents triple-counting).
- Spoken text is sanitized to contain zero `(` or `)` characters and zero HTML
  tags so `formatted_prompt()` has at most ONE leading `(...)` block -> 0% tag
  leakage and 0% swallowed parenthetical prose.
- Glokta Rule: physical vocal traits (shout, gravel, elderly creak, F0 register
  shift, character vocal incarnation) apply to spoken `Dialogue` and are
  suppressed on `InternalMonologue` unless explicitly overridden.
"""

from __future__ import annotations

from dataclasses import dataclass
import random
import re
from typing import Dict, List, Optional, Sequence

_HTML_ITALIC_RE = re.compile(r"</?(?:i|em)\b[^>]*>", flags=re.IGNORECASE)
_INLINE_PAREN_RE = re.compile(r"\(\s*([^()]+?)\s*\)")
_MULTI_WS_RE = re.compile(r"\s+")
_SPACE_BEFORE_COMMA_RE = re.compile(r"\s+,")
_DUP_COMMA_RE = re.compile(r",\s*,+")


def sanitize_instruction_text(instruction: str) -> str:
    """Strip outer/inner parentheses and normalize whitespace inside a director instruction."""
    inst = _HTML_ITALIC_RE.sub("", str(instruction or "")).strip()
    while inst.startswith("(") and inst.endswith(")"):
        inst = inst[1:-1].strip()
    inst = inst.replace("(", "").replace(")", "")
    inst = _MULTI_WS_RE.sub(" ", inst).strip(" ,")
    return inst


def sanitize_spoken_text(text: str) -> str:
    """Sanitize spoken prose so zero `(` / `)` or HTML tags ever collide with `(...)` directives.

    - Strips `<i>` / `<em>` tags.
    - Unwraps a full-string outer parenthetical `(phrase)` cleanly.
    - Converts any inline parenthetical `foo (aside) bar` into `foo, aside, bar`.
    - Strips any remaining unbalanced `(` or `)` characters.
    """
    t = _HTML_ITALIC_RE.sub("", str(text or "")).strip()
    if not t:
        return ""
    # Unwrap full outer parentheses repeatedly if balanced around entire string
    while t.startswith("(") and t.endswith(")") and len(t) >= 2:
        depth = 0
        wraps_all = True
        for idx, ch in enumerate(t):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and idx + 1 < len(t):
                    wraps_all = False
                    break
        if wraps_all and depth == 0:
            t = t[1:-1].strip()
        else:
            break

    # Convert inline balanced parentheses to comma-delimited clauses
    prev = None
    while prev != t:
        prev = t
        t = _INLINE_PAREN_RE.sub(r", \1,", t)

    # Strip any remaining unbalanced parentheses
    t = t.replace("(", "").replace(")", "")
    t = _SPACE_BEFORE_COMMA_RE.sub(",", t)
    t = _DUP_COMMA_RE.sub(",", t)
    t = _MULTI_WS_RE.sub(" ", t).strip()
    if t.startswith(","):
        t = t.lstrip(", ").strip()
    # Clean `, .` / `, !` / `, ?` artifacts if an inline parenthetical sat at clause end
    t = re.sub(r",\s*([.!?…;:])", r"\1", t)
    return t


@dataclass
class SceneTurnSpec:
    """One expressive sub-turn inside a continuous mono-reader VoxCPM2 scene."""

    text: str
    instruction: str = ""
    segment_kind: str = "narration"
    exact_pause_before_ms: Optional[int] = None
    stretched_word: Optional[str] = None
    speaker_id: str = "narrator"
    dynamic_level: str = "normal"  # "whisper" | "soft" | "normal" | "firm" | "intense" | "shout"
    cfg_override: Optional[float] = None
    is_paragraph_start: bool = False
    display_text: Optional[str] = None
    source_node_id: Optional[int] = None
    anchor_key: Optional[str] = None  # optional same-mic derived anchor key ("narr"|"char_low"|...)
    lora_scale_override: Optional[float] = None  # optional per-turn LoRA scale (applied on clean KV prefill)
    instruction_en: Optional[str] = None  # optional English acting cue (for CosyVoice 3 port only)
    instruction_vivid_fr: Optional[str] = None  # vivid pure-French gender-locked acting cue (for lora=0.0 VoxCPM 2!)

    def formatted_prompt(self, *, use_english: bool = False, use_vivid_fr: bool = False) -> str:
        """Build `({inst}) {spoken_text}` with strict single-leading-parenthesis guarantee."""
        if use_vivid_fr and self.instruction_vivid_fr:
            raw_inst = self.instruction_vivid_fr
        elif use_english and self.instruction_en:
            raw_inst = self.instruction_en
        else:
            raw_inst = self.instruction
        inst = sanitize_instruction_text(raw_inst)
        txt = sanitize_spoken_text(self.text)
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

# Reserved STRICTLY for genuine high-projection shouting/screaming (never calm +2.5 dB narration)
_SHOUT_ANGER_SYNONYMS: List[str] = [
    "hurle à pleins poumons avec fureur",
    "voix rauque qui aboie violemment avec rage",
    "crie à pleine voix d'un ton furieux et explosif",
    "tonne puissamment d'une voix menaçante",
]

# Separate non-shouted stern/firm anger register (fixes Bug #3 false-positive shouts)
_FIRM_ASSERTIVE_SYNONYMS: List[str] = [
    "ton ferme et appuyé",
    "voix sèche, autoritaire et tranchante",
    "ton dur et nerveux",
    "voix pressante et irritée",
]

_FEAR_TREMOR_SYNONYMS: List[str] = [
    "voix chevrotante et haletante, prise de panique",
    "ton tremblant d'effroi, souffle court et pressé",
    "voix brisée par la peur et l'urgence",
    "parole fébrile et essoufflée d'angoisse",
]

_PAIN_DISTRESS_SYNONYMS: List[str] = [
    "voix étranglée de douleur et de détresse, souffle haché",
    "ton brisé et tremblant de souffrance",
    "voix gémissante et fébrile sous l'angoisse",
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

_AMUSED_WARM_SYNONYMS: List[str] = [
    "voix amusée et chaleureuse au sourire audible",
    "ton enjoué, léger et souriant",
]

_CONFUSED_HESITANT_SYNONYMS: List[str] = [
    "ton hésitant et perplexe",
    "voix incertaine marquée par le doute",
]

_INTIMATE_BREATHY_SYNONYMS: List[str] = [
    "voix douce, proche et légèrement soufflée",
    "ton intime et feutré au souffle léger",
]

_GRAVEL_AGED_SYNONYMS: List[str] = [
    "grain grave et rocailleux",
    "timbre râpeux et marqué",
    "voix rugueuse au grain prononcé",
]

_ELDERLY_CRACKED_SYNONYMS: List[str] = [
    "voix très âgée cassée et chevrotante",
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
    pace_band: Optional[str] = None,
    f0_shift_st: float = 0.0,
    f0_register: Optional[str] = None,
    rms_rel_db: float = 0.0,
    final_f0_slope_st: float = 0.0,
    ends_with_excl: bool = False,
    ends_with_question: bool = False,
    leading_pause_ms: int = 0,
    stretched_word: Optional[str] = None,
    stretch_ratio: float = 1.0,
    narrator_contamination: Optional[str] = None,
    character_cue: Optional[str] = None,
    is_elderly_cracked: bool = False,
    apply_physical_on_monologue: bool = False,
    ears_clip_stem: Optional[str] = None,
    seed: int = 0,
    allow_empty_neutral_prob: float = 0.0,
    max_instruction_chars: int = 120,
) -> str:
    """Synthesize a rich French acting instruction string (without outer parentheses).

    Notes:
    - `leading_pause_ms` is accepted for API compatibility but NOT written as text into
      the prompt (pause timing is enforced with 40 ms precision by `multiturn_engine.py`).
    - `f0_shift_st` and `final_f0_slope_st` are in **true semitones** (not divided by 6).
    - `rms_rel_db` is calibrated relative to the speaker's own median sub-turn speech RMS.
    """
    del leading_pause_ms  # Pause clock lives strictly in AudioVAE latent-frame layer (Bug #4).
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
    # Fix HIGH-02: canonical VOCAL_MODE_AXES key is "tremor" (keep "tremble" alias for callers)
    tremor = max(float(modes.get("tremor", 0.0)), float(modes.get("tremble", 0.0)))
    breathy = float(modes.get("breathy", 0.0))

    # Boost ground-truth style cues from EARS stems cleanly (non-exclusive checks + all curated stems)
    ears_style_tag: Optional[str] = None
    if ears_clip_stem:
        st = ears_clip_stem.lower()
        if "whisper" in st:
            whisper = max(whisper, 0.94)
            breathy = max(breathy, 0.80)
            shout = 0.0
        if "loud" in st or "anger" in st:
            shout = max(shout, 0.88)
            anger = max(anger, 0.78)
            rms_rel_db = max(rms_rel_db, 5.5)
        if "fear" in st or "panic" in st:
            fear = max(fear, 0.86)
            tremor = max(tremor, 0.78)
            breathy = max(breathy, 0.65)
        if "pain" in st or "distress" in st:
            ears_style_tag = "pain_distress"
            fear = max(fear, 0.50)
            sad = max(sad, 0.55)
            tremor = max(tremor, 0.80)
            breathy = max(breathy, 0.65)
        if "sad" in st or "guilt" in st:
            sad = max(sad, 0.82)
        if "disgust" in st:
            ironic = max(ironic, 0.74)
        if "amusement" in st:
            # Fix HIGH-04: EARS emo_amusement is warm joyful laughter, NOT cold sarcasm!
            ears_style_tag = "amused_warm"
            warm = max(warm, 0.85)
        if "serenity" in st or "adoration" in st or "relief" in st or "contentment" in st:
            warm = max(warm, 0.82)
        if "desire" in st:
            ears_style_tag = "intimate_breathy"
            warm = max(warm, 0.65)
            breathy = max(breathy, 0.82)
        if "confusion" in st:
            ears_style_tag = "confused_hesitant"
            tense = max(tense, 0.65)
        if "_slow" in st:
            pace_ratio = min(pace_ratio, 0.76)
            pace_band = "slow"
        if "_fast" in st:
            pace_ratio = max(pace_ratio, 1.26)
            pace_band = "fast"
        if "_lowpitch" in st:
            f0_shift_st = min(f0_shift_st, -3.0)
            f0_register = "low"
        if "_highpitch" in st:
            f0_shift_st = max(f0_shift_st, 3.0)
            f0_register = "high"

    parts: List[str] = []

    # 1. Literary role & narrator emotional contamination
    sk = segment_kind.lower().strip()
    is_mono = sk == "internal_monologue"
    suppress_physical = is_mono and not apply_physical_on_monologue

    if is_mono:
        parts.append(_pick(rng, _ROLE_SYNONYMS["internal_monologue"]))
    elif sk == "attribution":
        parts.append(_pick(rng, _ROLE_SYNONYMS["attribution"]))
    elif sk == "narration":
        if narrator_contamination == "fear" or (fear + tense >= 0.42):
            parts.append(_pick(rng, _ROLE_SYNONYMS["narration_contaminated_fear"]))
        elif narrator_contamination == "anger" or (anger >= 0.34):
            parts.append(_pick(rng, _ROLE_SYNONYMS["narration_contaminated_anger"]))
        else:
            parts.append(_pick(rng, _ROLE_SYNONYMS["narration_calm"]))
    else:
        # Spoken dialogue: emit character vocal incarnation cue if provided, else generic neutral role when calm
        if character_cue and not suppress_physical:
            clean_cue = sanitize_instruction_text(character_cue)
            if clean_cue:
                parts.append(clean_cue)
        elif max(whisper, shout, anger, fear, ironic, sad, warm, tremor) < 0.32 and ears_style_tag is None:
            parts.append(_pick(rng, _ROLE_SYNONYMS["dialogue_neutral"]))

    # 2. Primary expressive vocal mode & emotion
    # Bug #3 fix: separate TRUE high-energy shouts from firm/assertive exclamation speech!
    is_true_whisper = whisper >= 0.50 or (rms_rel_db <= -6.0 and breathy >= 0.38)
    is_true_shout = (not suppress_physical) and (
        shout >= 0.55
        or (anger >= 0.45 and rms_rel_db >= 4.0)
        or (rms_rel_db >= 5.5 and (anger >= 0.25 or ends_with_excl))
    )
    is_firm_angry = (not is_true_shout) and (
        anger >= 0.32 or (ends_with_excl and anger >= 0.22) or (ends_with_excl and rms_rel_db >= 2.2)
    )

    if is_true_whisper:
        parts.append(_pick(rng, _WHISPER_SYNONYMS))
    elif is_true_shout:
        parts.append(_pick(rng, _SHOUT_ANGER_SYNONYMS))
    elif ears_style_tag == "pain_distress":
        parts.append(_pick(rng, _PAIN_DISTRESS_SYNONYMS))
    elif fear >= 0.35 or (tremor >= 0.45 and (tense >= 0.25 or fear >= 0.18)):
        parts.append(_pick(rng, _FEAR_TREMOR_SYNONYMS))
    elif is_firm_angry:
        if not suppress_physical:
            parts.append(_pick(rng, _FIRM_ASSERTIVE_SYNONYMS))
        else:
            parts.append(_pick(rng, ["colère froide et rentrée", "tension intérieure amère"]))
    elif ears_style_tag == "amused_warm":
        parts.append(_pick(rng, _AMUSED_WARM_SYNONYMS))
    elif ears_style_tag == "intimate_breathy":
        parts.append(_pick(rng, _INTIMATE_BREATHY_SYNONYMS))
    elif ears_style_tag == "confused_hesitant":
        parts.append(_pick(rng, _CONFUSED_HESITANT_SYNONYMS))
    elif ironic >= 0.35:
        parts.append(_pick(rng, _IRONIC_COLD_SYNONYMS))
    elif sad >= 0.38:
        parts.append(_pick(rng, _SAD_TENDER_SYNONYMS))
    elif warm >= 0.42:
        parts.append(_pick(rng, _WARM_SYNONYMS))
    elif tense >= 0.35:
        parts.append(_pick(rng, ["ton tendu et contenu", "voix basse sous tension", "intensité grave et retenue"]))

    # 3. Focal stretched word (`<etire>`) — promoted high so attention attends strongly (Bug #6)
    if stretched_word:
        w_clean = sanitize_spoken_text(stretched_word).strip(" «»\"'.,!?;:—-")
        if len(w_clean) >= 2:
            if stretch_ratio >= 2.0:
                stretch_templates = [
                    f"en étirant très longuement le mot « {w_clean} »",
                    f"voyelle fortement allongée avec emphase sur « {w_clean} »",
                    f"allongement vocalique appuyé sur le mot « {w_clean} »",
                ]
            else:
                stretch_templates = [
                    f"en étirant longuement le mot « {w_clean} »",
                    f"voyelle nettement allongée sur « {w_clean} »",
                ]
            parts.append(_pick(rng, stretch_templates))

    # 4. Vocal texture / age register (Glokta Rule: suppressed on InternalMonologue)
    cue_low_str = (character_cue or "").lower()
    if not suppress_physical:
        if is_elderly_cracked and "âgée" not in cue_low_str:
            parts.append(_pick(rng, _ELDERLY_CRACKED_SYNONYMS))
        elif gravel >= 0.58 and not is_true_whisper and not any(w in cue_low_str for w in ("rocailleu", "râpeu", "rugueu")):
            parts.append(_pick(rng, _GRAVEL_AGED_SYNONYMS))

    # 5. Speaker-calibrated pace & pitch deviations (Bugs #1 & #2)
    eff_pace_band = pace_band
    if eff_pace_band is None:
        if pace_ratio <= 0.87:
            eff_pace_band = "slow"
        elif pace_ratio >= 1.14:
            eff_pace_band = "fast"
    if eff_pace_band == "slow":
        parts.append(_pick(rng, ["débit lent et posé", "rythme ralenti et pesant"]))
    elif eff_pace_band == "fast":
        parts.append(_pick(rng, ["débit rapide et pressant", "rythme vif et tendu"]))

    if not suppress_physical:
        eff_f0_reg = f0_register
        if eff_f0_reg is None:
            if f0_shift_st <= -2.0:
                eff_f0_reg = "low"
            elif f0_shift_st >= 2.0:
                eff_f0_reg = "high"
        # Avoid stacking redundant pitch tags when character_cue already states pitch register
        cue_low_str = (character_cue or "").lower()
        if eff_f0_reg == "low" and "grave" not in cue_low_str:
            parts.append(_pick(rng, ["registre plus grave", "timbre posé plus bas"]))
        elif eff_f0_reg == "high" and not any(w in cue_low_str for w in ("claire", "aigu", "haute", "pincée")):
            parts.append(_pick(rng, ["registre plus aigu", "timbre plus clair et haut"]))

    # 6. Final melodic cadence (true semitones; fixes unintentional rising French threat pitch)
    if ends_with_question and final_f0_slope_st >= 1.5:
        parts.append(_pick(rng, ["intonation interrogative montante", "question nette en fin de phrase"]))
    elif ends_with_excl and final_f0_slope_st <= -1.2:
        parts.append(_pick(rng, ["chute grave finale", "finale descendante sèche et ferme"]))

    # Allow occasional empty control prompt on purely calm single-turn samples to preserve vanilla behavior
    is_pure_calm = (
        stretched_word is None
        and character_cue is None
        and len(parts) == 1
        and sk == "narration"
        and narrator_contamination is None
    )
    if is_pure_calm and allow_empty_neutral_prob > 0.0 and rng.random() < allow_empty_neutral_prob:
        return ""

    # Anti-OOD cap: keep concise natural instructions so short turns never trigger runaway babbling
    joined = sanitize_instruction_text(", ".join(parts))
    if max_instruction_chars > 0 and len(joined) > max_instruction_chars:
        kept: List[str] = []
        for piece in parts:
            cp = sanitize_instruction_text(piece)
            if not cp:
                continue
            cand = ", ".join(kept + [cp]) if kept else cp
            if len(cand) <= max_instruction_chars or not kept:
                kept.append(cp)
        joined = sanitize_instruction_text(", ".join(kept))
    return joined
