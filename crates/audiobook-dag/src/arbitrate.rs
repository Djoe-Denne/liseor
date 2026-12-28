//! Three-Source **Valence × Arousal (+ Dominance)** Emotion Arbitration Engine (`G_text ⊕ G_audio ⊕ emotion2vec+`).
//!
//! Reconciles three orthogonal signals into a single auditable [`DeliveryDirective`] per DAG node
//! while keeping zero-LLM provenance and explicit escalation only for genuine subtext conflicts:
//!
//! 1. **Arousal (`G_audio` DSP)** — Objective physical activation (`Whisper`, `Low`, `Moderate`,
//!    `High`) computed from robust chapter-normalized `z_f0`, `z_rms`, `rms_p90_z`, `z_rate`, and
//!    `AcousticEnergyHint`.
//! 2. **Acoustic Valence (`emotion2vec+` SER)** — 9-class speech emotion probabilities gated by
//!    an **OOD Abstention Gate** (`unknown`/`other`/low-confidence abstain cleanly) and an
//!    **Arousal Coherence Gate** (high-arousal labels like `angry`/`happy` on flat low-arousal
//!    narration are rejected as prosody-contradicted false positives, while low-arousal `sad` is
//!    corroborated by low energy).
//! 3. **Semantic & Narrative Prior (`G_text` + Character State + Optional `BookCastBible`)** —
//!    Lexical/verb/punctuation cues, narratological perspective (`Narration` vs `Dialogue`),
//!    per-character arousal & physical exertion momentum, and optional Layer 2/3 `CoreTemperament`
//!    governing the **Dominance** tie-breaker between hostile `Anger` and panicked `Fear`.

use std::collections::HashMap;

use audiobook_prosody::{
    AcousticEnergyHint, AcousticPacingHint, ProsodicSpanSummary, SerEmotionLabel, SerEmotionScores,
};
use audiobook_tts::{EmotionBucket, Pacing, SegmentKind};
use serde::{Deserialize, Serialize};

use crate::character_sheet::{BookCastBible, TemperamentKind};
use crate::characters::NARRATOR_ID;
use crate::reconcile::{
    emotion_arousal_level, has_calming_cue, has_exertion_cue, infer_scene_narratology,
    smooth_dag_emotions, SmoothingConfig,
};
use crate::schema::{AttributionSource, ChapterDag, EscalationReason};

/// Coarse objective physical activation band measured from `G_audio` DSP prosody.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArousalBand {
    Whisper,
    Low,
    Moderate,
    High,
}

/// Strength of the deterministic `G_text` semantic cue.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CueStrength {
    None,
    Weak,
    Moderate,
    Strong,
}

/// Semantic valence category inferred from `G_text` (speech verb + punctuation + lexicon).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TextValence {
    Neutral,
    Whisper,
    Positive,
    NegativeSomber,
    NegativeFear,
    NegativeHostile,
    Tension,
    Ironic,
    /// Interjections whose true emotional polarity depends on vocal delivery
    /// (e.g. `"Diable!"`, `"Good Lord!"`, `"Mon Dieu!"`, `"Eh bien!"`).
    AmbiguousExclamation,
}

/// Outcome of the `emotion2vec+` acoustic valence gate before 3-source arbitration.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum SerValenceVote {
    Unavailable,
    AbstainedOod { score: f32 },
    AbstainedLowConf { score: f32 },
    RejectedByArousalGate { label: SerEmotionLabel, score: f32 },
    NeutralVeto { score: f32 },
    Expressive { label: SerEmotionLabel, score: f32 },
}

/// Machine-readable identifier of the exact arbitration rule that resolved a node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArbitrationRule {
    AttributionBypass,
    InternalMonologueDefault,
    AudioWhisperOverride,
    AudioDubitativeOverride,
    SerHappyDisambiguatedExclamation,
    SerHappyResolvedWarm,
    PanicStateReframedHappyAsUrgency,
    DominanceRoutedAngryToFear,
    DominanceRoutedAngryToAnger,
    SerFearfulConfirmed,
    NarrationCappedSerNegative,
    SerSadLowArousalAccepted,
    SerSadOnNeutralNarrationKeptCalm,
    SerDisgustedToIronic,
    SerSurprisedResolved,
    NeutralSerVetoedWeakText,
    TextAndArousalWonOverNeutralSer,
    CharacterMomentumHighArousal,
    TextAndArousalFallback,
    TextAudioValenceConflict,
}

/// Auditable provenance trace attached to a [`crate::schema::DeliveryNode`] after arbitration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmotionArbitrationTrace {
    pub arousal_band: ArousalBand,
    pub text_valence: TextValence,
    pub text_strength: CueStrength,
    pub ser_vote: SerValenceVote,
    pub rule: ArbitrationRule,
    pub resolved_emotion: EmotionBucket,
    pub resolved_intensity: f32,
    pub flagged_conflict: bool,
}

/// Structured deterministic text-valence analysis for a single node.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TextValenceSignal {
    pub valence: TextValence,
    pub strength: CueStrength,
    pub suggested_bucket: EmotionBucket,
    pub base_intensity: f32,
    pub is_relief_or_positive: bool,
}

/// Tunable thresholds for the 3-source Valence × Arousal (+ Dominance) Arbitration Engine.
#[derive(Debug, Clone, Copy)]
pub struct ArbitrationConfig {
    /// Gain applied to chapter-normalized source-audiobook prosody z-scores (`1.0` default).
    pub audio_arousal_weight: f32,
    /// Minimum `neutral` SER probability to veto weak low-arousal lexical hits.
    pub ser_neutral_veto_min: f32,
    /// Minimum expressive SER probability required to cast an acoustic valence vote.
    pub ser_min_expressive_prob: f32,
    /// Stricter `sad` threshold on narration (avoids turning dry exposition melancholic).
    pub ser_narration_sad_min: f32,
    /// Minimum `sad` threshold on spoken dialogue.
    pub ser_dialogue_sad_min: f32,
    /// Smoothing config applied immediately after arbitration.
    pub smoothing: SmoothingConfig,
}

impl Default for ArbitrationConfig {
    fn default() -> Self {
        Self {
            audio_arousal_weight: 1.0,
            ser_neutral_veto_min: 0.85,
            ser_min_expressive_prob: 0.55,
            ser_narration_sad_min: 0.75,
            ser_dialogue_sad_min: 0.58,
            smoothing: SmoothingConfig::default(),
        }
    }
}

/// Summary statistics returned by [`arbitrate_dag_emotions`].
#[derive(Debug, Clone, Default)]
pub struct ArbitrationSummary {
    pub total_nodes: usize,
    pub ser_available_nodes: usize,
    pub emotion_changed_nodes: usize,
    pub conflict_nodes: usize,
    pub rule_counts: HashMap<ArbitrationRule, usize>,
}

#[derive(Debug, Clone, Copy)]
struct SpeakerValenceState {
    arousal: f32,
    physical_exertion: f32,
    recent_negative_valence: bool,
    turns_spoken: usize,
}

impl Default for SpeakerValenceState {
    fn default() -> Self {
        Self {
            arousal: 1.0,
            physical_exertion: 0.0,
            recent_negative_valence: false,
            turns_spoken: 0,
        }
    }
}

/// Classify physical activation (`ArousalBand`) strictly from `G_audio` DSP features.
pub fn classify_arousal(prosody: Option<&ProsodicSpanSummary>, weight: f32) -> ArousalBand {
    let Some(p) = prosody else {
        return ArousalBand::Low;
    };
    let w = weight.clamp(0.4, 2.0);
    if p.energy_hint == AcousticEnergyHint::Whisper {
        return ArousalBand::Whisper;
    }
    if p.energy_hint == AcousticEnergyHint::Quiet {
        return ArousalBand::Low;
    }
    let z_rms = p.z_rms * w;
    let z_f0 = p.z_f0 * w;
    let rms_p90 = p.rms_p90_z * w;
    if p.energy_hint == AcousticEnergyHint::Loud
        || z_rms >= 1.0
        || z_f0 >= 1.6
        || (p.energy_hint == AcousticEnergyHint::Elevated && z_f0 >= 1.0)
    {
        ArousalBand::High
    } else if p.energy_hint == AcousticEnergyHint::Elevated
        || z_rms >= 0.58
        || z_f0 >= 0.75
        || rms_p90 >= 0.95
        || p.z_rate >= 1.1
    {
        ArousalBand::Moderate
    } else {
        ArousalBand::Low
    }
}

/// Deterministic zero-LLM `G_text` semantic valence & cue-strength classifier.
pub fn classify_text_valence(
    fr_text: &str,
    en_text: &str,
    kind: SegmentKind,
    speech_verb: Option<&str>,
) -> TextValenceSignal {
    let verb = speech_verb.unwrap_or("").to_ascii_lowercase();
    let has_exclam = fr_text.contains('!') || en_text.contains('!');
    let has_question = fr_text.contains('?') || en_text.contains('?');
    let combined = format!(
        "{} {}",
        fr_text.to_ascii_lowercase(),
        en_text.to_ascii_lowercase()
    );

    if matches!(
        verb.as_str(),
        "murmura"
            | "murmurait"
            | "murmure"
            | "chuchota"
            | "chuchote"
            | "souffla"
            | "souffle"
            | "marmonne"
            | "marmotte"
            | "whispered"
            | "murmured"
            | "muttered"
    ) {
        return TextValenceSignal {
            valence: TextValence::Whisper,
            strength: CueStrength::Strong,
            suggested_bucket: EmotionBucket::Whisper,
            base_intensity: 0.78,
            is_relief_or_positive: false,
        };
    }

    if matches!(
        verb.as_str(),
        "hurla"
            | "hurle"
            | "grogna"
            | "grogne"
            | "grommela"
            | "grommelle"
            | "aboya"
            | "aboie"
            | "gronda"
            | "gronde"
            | "tonna"
            | "tonne"
            | "maugréa"
            | "maugrée"
            | "fulmina"
            | "fulmine"
            | "cracha"
            | "crache"
            | "rugit"
            | "protesta"
            | "proteste"
            | "snapped"
            | "growled"
            | "yelled"
            | "screamed"
            | "snarled"
    ) {
        return TextValenceSignal {
            valence: TextValence::NegativeHostile,
            strength: CueStrength::Strong,
            suggested_bucket: EmotionBucket::Anger,
            base_intensity: 0.82,
            is_relief_or_positive: false,
        };
    }

    if matches!(
        verb.as_str(),
        "ricana"
            | "ricane"
            | "railla"
            | "raille"
            | "ironisa"
            | "ironise"
            | "plaisanta"
            | "plaisante"
            | "persifla"
            | "persifle"
            | "moqua"
            | "moque"
            | "sneered"
            | "mocked"
            | "scoffed"
    ) {
        return TextValenceSignal {
            valence: TextValence::Ironic,
            strength: CueStrength::Strong,
            suggested_bucket: EmotionBucket::Ironic,
            base_intensity: 0.72,
            is_relief_or_positive: false,
        };
    }

    fn contains_cue_word_safe(haystack: &str, kw: &str) -> bool {
        // Short bare stems MUST respect word boundaries so `"courage"`, `"orage"`, `"foule"`,
        // `"fleet"`, `"fleeting"` are never misclassified as anger or fear (HIGH-12).
        let needs_boundary = matches!(
            kw,
            "rage" | "fou" | "fool" | "mort" | "morts" | "dead" | "flee" | "fuir"
        );
        if !needs_boundary {
            return haystack.contains(kw);
        }
        let mut start = 0usize;
        while let Some(rel) = haystack[start..].find(kw) {
            let abs = start + rel;
            let end = abs + kw.len();
            let left_ok = abs == 0
                || !haystack[..abs]
                    .chars()
                    .next_back()
                    .is_some_and(char::is_alphabetic);
            let right_ok = end == haystack.len()
                || !haystack[end..]
                    .chars()
                    .next()
                    .is_some_and(char::is_alphabetic);
            if left_ok && right_ok {
                return true;
            }
            start = end;
        }
        false
    }

    // Explicit hostility / anger lexicon
    const HOSTILE_CUES: &[&str] = &[
        "tais-toi",
        "taisez-vous",
        "shut up",
        "imbécile",
        "idiot",
        "fool",
        "maudit",
        "damn you",
        "furieux",
        "furious",
        "colère",
        "rage",
        "ça suffit",
        "enough!",
        "misérable",
        "insolent",
    ];
    let hostile_hits = HOSTILE_CUES
        .iter()
        .filter(|&&kw| contains_cue_word_safe(&combined, kw))
        .count();
    if hostile_hits >= 1 && (kind == SegmentKind::Dialogue || hostile_hits >= 2) {
        return TextValenceSignal {
            valence: TextValence::NegativeHostile,
            strength: if has_exclam || hostile_hits >= 2 {
                CueStrength::Strong
            } else {
                CueStrength::Moderate
            },
            suggested_bucket: if kind == SegmentKind::Narration {
                EmotionBucket::Tense
            } else {
                EmotionBucket::Anger
            },
            base_intensity: if has_exclam { 0.84 } else { 0.72 },
            is_relief_or_positive: false,
        };
    }

    // Explicit relief / warmth / positive lexicon
    const POSITIVE_CUES: &[&str] = &[
        "bonne affaire",
        "that's good",
        "that’s good",
        "good job",
        "heureux",
        "soulagé",
        "sauvé",
        "sauvés",
        "dieu merci",
        "thank god",
        "relieved",
        "saved",
        "wonderful",
        "merveilleux",
        "je suis content",
        "i am glad",
        "i'm glad",
        "sourire",
        "smiled",
    ];
    let positive_hits = POSITIVE_CUES
        .iter()
        .filter(|&&kw| combined.contains(kw))
        .count();

    // Strong terror / alarm / panic lexicon (unambiguous threat cues)
    const STRONG_FEAR_CUES: &[&str] = &[
        "ciel!",
        "good heavens",
        "rôtis",
        "roasted",
        "s'échapper",
        "s’échapper",
        "escape",
        "horreur",
        "terreur",
        "effroi",
        "épouvantable",
        "dreadful",
        "panique",
        "panic",
        "danger",
        "fuir",
        "flee",
        "follement",
        "wildly",
    ];
    let strong_fear_hits = STRONG_FEAR_CUES
        .iter()
        .filter(|&&kw| contains_cue_word_safe(&combined, kw))
        .count();

    let alarming_verb = matches!(
        verb.as_str(),
        "s'écria"
            | "s’écria"
            | "s'écrie"
            | "s’écrie"
            | "cria"
            | "cria-t-il"
            | "crie"
            | "crie-t-il"
            | "crie-t-elle"
            | "s'exclama"
            | "s’exclama"
            | "s'exclame"
            | "s’exclame"
            | "clama"
            | "clame"
            | "cried"
            | "shouted"
            | "exclaimed"
    );

    if strong_fear_hits >= 1
        && (kind == SegmentKind::Dialogue || has_exclam || strong_fear_hits >= 2)
    {
        let is_narration = kind == SegmentKind::Narration;
        return TextValenceSignal {
            valence: TextValence::NegativeFear,
            strength: if has_exclam || strong_fear_hits >= 2 || alarming_verb {
                CueStrength::Strong
            } else {
                CueStrength::Moderate
            },
            suggested_bucket: if is_narration {
                EmotionBucket::Tense
            } else {
                EmotionBucket::Fear
            },
            base_intensity: if is_narration {
                0.70
            } else if has_exclam {
                0.84
            } else {
                0.72
            },
            is_relief_or_positive: false,
        };
    }

    // Ambiguous interjections whose polarity depends on acoustic valence & speaker state
    const AMBIGUOUS_EXCL: &[&str] = &[
        "diable!",
        "good lord",
        "mon dieu!",
        "bon sang!",
        "parbleu!",
        "my goodness",
        "eh bien!",
        "voyons!",
    ];
    if kind == SegmentKind::Dialogue
        && !alarming_verb
        && AMBIGUOUS_EXCL.iter().any(|&kw| combined.contains(kw))
    {
        return TextValenceSignal {
            valence: TextValence::AmbiguousExclamation,
            strength: CueStrength::Weak,
            suggested_bucket: EmotionBucket::Tense,
            base_intensity: 0.62,
            is_relief_or_positive: positive_hits >= 1,
        };
    }

    if alarming_verb {
        return TextValenceSignal {
            valence: if has_exclam {
                TextValence::NegativeFear
            } else {
                TextValence::Tension
            },
            strength: CueStrength::Strong,
            suggested_bucket: if has_exclam && kind == SegmentKind::Dialogue {
                EmotionBucket::Fear
            } else {
                EmotionBucket::Tense
            },
            base_intensity: 0.76,
            is_relief_or_positive: false,
        };
    }

    if positive_hits >= 1 && (kind == SegmentKind::Dialogue || positive_hits >= 2) {
        return TextValenceSignal {
            valence: TextValence::Positive,
            strength: if has_exclam || positive_hits >= 2 {
                CueStrength::Strong
            } else {
                CueStrength::Moderate
            },
            suggested_bucket: EmotionBucket::Warm,
            base_intensity: 0.66,
            is_relief_or_positive: true,
        };
    }

    // Weak dark / eerie / unsettling lexicon (never auto-triggers panic timbre on calm narration)
    const WEAK_EERIE_CUES: &[&str] = &[
        "étrange", "strange", "terrible", "mort", "morts", "dead", "hallucin", "lunatic", "fou",
    ];
    let weak_eerie_hits = WEAK_EERIE_CUES
        .iter()
        .filter(|&&kw| contains_cue_word_safe(&combined, kw))
        .count();

    // Dynamic suspense / urgent action lexicon (generic across novels, no story-specific nouns)
    const TENSE_ACTION_CUES: &[&str] = &[
        "dévissait",
        "unscrewing",
        "screwed out",
        "soudain",
        "suddenly",
        "at once",
        "immédiatement",
        "sans perdre",
        "hurried",
        "courir",
        "running",
        "surgit",
        "hissing",
        "sifflement",
        "brûl",
        "flamme",
        "flame",
        "chaleur",
        "heat",
        "tressaillement",
        "heart into his mouth",
        "cœur à la gorge",
    ];
    let tense_hits = TENSE_ACTION_CUES
        .iter()
        .filter(|&&kw| combined.contains(kw))
        .count();

    if has_exclam && (tense_hits >= 1 || kind == SegmentKind::Dialogue) {
        return TextValenceSignal {
            valence: TextValence::Tension,
            strength: if tense_hits >= 1 {
                CueStrength::Strong
            } else {
                CueStrength::Moderate
            },
            suggested_bucket: EmotionBucket::Tense,
            base_intensity: if tense_hits >= 1 { 0.78 } else { 0.70 },
            is_relief_or_positive: positive_hits >= 1,
        };
    }

    if tense_hits >= 2 || (tense_hits >= 1 && weak_eerie_hits >= 1) {
        return TextValenceSignal {
            valence: TextValence::Tension,
            strength: CueStrength::Weak,
            suggested_bucket: EmotionBucket::Tense,
            base_intensity: 0.60,
            is_relief_or_positive: false,
        };
    }

    // Somber / helpless / melancholic lexicon (genuine grief/helplessness, not quiet observation)
    const SOMBER_CUES: &[&str] = &[
        "triste",
        "tristesse",
        "larmes",
        "pleur",
        "désespoir",
        "impossible de",
        "unable to",
        "cendres",
        "ruines",
        "sorrow",
        "melanchol",
        "helpless",
        "weary",
        "chagrin",
        "deuil",
    ];
    if SOMBER_CUES.iter().any(|&kw| combined.contains(kw)) {
        return TextValenceSignal {
            valence: TextValence::NegativeSomber,
            strength: CueStrength::Weak,
            suggested_bucket: EmotionBucket::Sad,
            base_intensity: 0.56,
            is_relief_or_positive: false,
        };
    }

    if weak_eerie_hits >= 1 || (has_question && kind == SegmentKind::Dialogue) {
        return TextValenceSignal {
            valence: TextValence::Tension,
            strength: CueStrength::Weak,
            suggested_bucket: EmotionBucket::Tense,
            base_intensity: 0.56,
            is_relief_or_positive: false,
        };
    }

    TextValenceSignal {
        valence: TextValence::Neutral,
        strength: CueStrength::None,
        suggested_bucket: EmotionBucket::Neutral,
        base_intensity: 0.45,
        is_relief_or_positive: positive_hits >= 1,
    }
}

/// Apply the **OOD Abstention Gate** and **Arousal Coherence Gate** to raw `emotion2vec+` scores.
pub fn evaluate_ser_vote(
    ser: Option<SerEmotionScores>,
    prosody: Option<&ProsodicSpanSummary>,
    arousal: ArousalBand,
    text_sig: TextValenceSignal,
    kind: SegmentKind,
    cfg: &ArbitrationConfig,
) -> SerValenceVote {
    let Some(s) = ser else {
        return SerValenceVote::Unavailable;
    };

    // Gate 1: Out-of-distribution abstention (`unknown` / `other`, e.g. theatrical gasping)
    if matches!(
        s.top_label,
        SerEmotionLabel::Unknown | SerEmotionLabel::Other
    ) {
        return SerValenceVote::AbstainedOod { score: s.top_score };
    }

    // Gate 2: High-confidence neutral veto
    if s.neutral >= cfg.ser_neutral_veto_min {
        return SerValenceVote::NeutralVeto { score: s.neutral };
    }

    let (exp_lbl, exp_p) = s.strongest_expressive();
    let ood_mass = s.unknown + s.other;

    // Gate 3: Confidence & OOD-contamination margin
    if exp_p < cfg.ser_min_expressive_prob || (ood_mass >= 0.30 && exp_p < 0.65) {
        return SerValenceVote::AbstainedLowConf { score: exp_p };
    }

    // Gate 4: Arousal Coherence Gate
    let is_high_arousal_label = matches!(
        exp_lbl,
        SerEmotionLabel::Angry
            | SerEmotionLabel::Fearful
            | SerEmotionLabel::Happy
            | SerEmotionLabel::Surprised
    );
    if is_high_arousal_label
        && arousal == ArousalBand::Low
        && text_sig.strength != CueStrength::Strong
    {
        return SerValenceVote::RejectedByArousalGate {
            label: exp_lbl,
            score: exp_p,
        };
    }

    if exp_lbl == SerEmotionLabel::Sad {
        let z_rms = prosody.map_or(0.0, |p| p.z_rms);
        let min_p = if kind == SegmentKind::Narration {
            cfg.ser_narration_sad_min
        } else {
            cfg.ser_dialogue_sad_min
        };
        if z_rms > 0.45 {
            return SerValenceVote::RejectedByArousalGate {
                label: exp_lbl,
                score: exp_p,
            };
        }
        if exp_p < min_p {
            return SerValenceVote::AbstainedLowConf { score: exp_p };
        }
    }

    SerValenceVote::Expressive {
        label: exp_lbl,
        score: exp_p,
    }
}

fn effective_temperament_for(
    cast_bible: Option<&BookCastBible>,
    speaker_id: &str,
    chapter_index: Option<usize>,
) -> Option<TemperamentKind> {
    let bible = cast_bible?;
    let sheet = bible
        .characters
        .iter()
        .find(|c| c.character_id.eq_ignore_ascii_case(speaker_id))?;
    if let Some(ch) = chapter_index {
        for arc in sheet.arc_modifiers.iter().rev() {
            let after_start = ch >= arc.start_chapter;
            let before_end = arc.end_chapter.is_none_or(|end| ch <= end);
            if after_start && before_end {
                if let Some(ov) = arc.temperament_override {
                    return Some(ov);
                }
            }
        }
    }
    Some(sheet.temperament.primary)
}

fn map_pacing(kind: SegmentKind, prosody: Option<&ProsodicSpanSummary>) -> Pacing {
    if kind == SegmentKind::Attribution {
        return Pacing::Normal;
    }
    match prosody.map(|p| p.pacing_hint) {
        Some(AcousticPacingHint::Slow) => Pacing::Slow,
        Some(AcousticPacingHint::Fast) => Pacing::Fast,
        Some(AcousticPacingHint::Urgent) => Pacing::Urgent,
        _ => Pacing::Normal,
    }
}

fn calibrate_intensity(base: f32, prosody: Option<&ProsodicSpanSummary>) -> f32 {
    let Some(p) = prosody else {
        return base.clamp(0.45, 0.95);
    };
    let boost = ((p.z_rms.max(0.0) + p.z_f0.max(0.0) * 0.5 + p.z_rate.max(0.0) * 0.3) * 0.12)
        .clamp(0.0, 0.28);
    (base + boost).clamp(0.45, 0.95)
}

/// Run the full 3-source **Valence × Arousal (+ Dominance)** Arbitration Engine across every node
/// of `dag`, attaching an auditable [`EmotionArbitrationTrace`] to each node, updating escalation
/// reasons & chapter stats, and finishing with [`smooth_dag_emotions`].
pub fn arbitrate_dag_emotions(
    dag: &mut ChapterDag,
    cast_bible: Option<&BookCastBible>,
    chapter_index: Option<usize>,
    cfg: &ArbitrationConfig,
) -> ArbitrationSummary {
    infer_scene_narratology(dag);

    let mut summary = ArbitrationSummary {
        total_nodes: dag.nodes.len(),
        ..Default::default()
    };
    if dag.nodes.is_empty() {
        return summary;
    }

    let focal_default = dag
        .scenes
        .first()
        .and_then(|s| s.focal_character_id.clone());
    let mut active_focal = focal_default;
    let mut states: HashMap<String, SpeakerValenceState> = HashMap::new();
    let mut prev_para = dag.nodes[0].paragraph_id;

    for node in &mut dag.nodes {
        let prev_emotion = node.directive.emotion;
        if node.prosody.as_ref().and_then(|p| p.ser_emotion).is_some() {
            summary.ser_available_nodes += 1;
        }

        if node.paragraph_id != prev_para {
            for st in states.values_mut() {
                st.arousal = 1.0 + (st.arousal - 1.0) * 0.88;
                st.physical_exertion *= 0.88;
                if st.arousal < 1.55 && st.physical_exertion < 0.25 {
                    st.recent_negative_valence = false;
                }
            }
            prev_para = node.paragraph_id;
        }

        // Track narrative physical exertion / calming cues on the active focal character
        if node.segment_kind == SegmentKind::Narration {
            if let Some(ref focal) = active_focal {
                let st = states.entry(focal.clone()).or_default();
                if has_exertion_cue(&node.fr_text, &node.en_text) {
                    st.physical_exertion = (st.physical_exertion + 0.78).min(1.0);
                    st.arousal = st.arousal.max(2.4);
                    st.recent_negative_valence = true;
                } else if has_calming_cue(&node.fr_text, &node.en_text) {
                    st.arousal = 1.0 + (st.arousal - 1.0) * 0.65;
                    st.physical_exertion *= 0.72;
                }
            }
        }

        let arousal = classify_arousal(node.prosody.as_ref(), cfg.audio_arousal_weight);
        let text_sig = classify_text_valence(
            &node.fr_text,
            &node.en_text,
            node.segment_kind,
            node.speech_verb.as_deref(),
        );
        let ser_vote = evaluate_ser_vote(
            node.prosody.as_ref().and_then(|p| p.ser_emotion),
            node.prosody.as_ref(),
            arousal,
            text_sig,
            node.segment_kind,
            cfg,
        );

        let spk_state = if node.segment_kind == SegmentKind::Dialogue
            && node.speaker_id != NARRATOR_ID
            && node.speaker_id != "unknown"
        {
            states.get(&node.speaker_id).copied().unwrap_or_default()
        } else {
            SpeakerValenceState::default()
        };
        let in_panic_or_exerted = spk_state.physical_exertion >= 0.35
            || (spk_state.arousal >= 2.0 && spk_state.recent_negative_valence);
        let temperament = effective_temperament_for(cast_bible, &node.speaker_id, chapter_index);
        let hostile_temperament = matches!(
            temperament,
            Some(
                TemperamentKind::Choleric
                    | TemperamentKind::BitingGruff
                    | TemperamentKind::Malicious
            )
        );

        let (emotion, intensity, mut rule, mut note, conflict) = resolve_node_arbitration(
            node.segment_kind,
            node.prosody.as_ref(),
            arousal,
            text_sig,
            ser_vote,
            in_panic_or_exerted,
            hostile_temperament,
        );

        // Epistemic / Dubitative detection: annotate `free_note` & rule trace without forcing a
        // mid-paragraph ICL anchor swap on plain calm narration (switching to a lower-pitched
        // `ironic` anchor between adjacent sentences of a single paragraph creates audible stitch
        // cliffs on Base ICL; reserve `EmotionBucket::Ironic` for explicit sarcastic verbs or SER
        // `disgusted` votes, while keeping the dubitative prosody features available for instruct
        // models and diagnostics).
        if emotion == EmotionBucket::Neutral
            && matches!(
                node.segment_kind,
                SegmentKind::Narration | SegmentKind::Dialogue
            )
            && !conflict
            && has_epistemic_doubt_cue(&node.fr_text, &node.en_text)
            && is_acoustic_dubitative(node.prosody.as_ref(), &node.fr_text, &node.en_text)
        {
            rule = ArbitrationRule::AudioDubitativeOverride;
            note = Some(
                "dubitative/skeptical cadence (suspended declarative tail + epistemic cue)"
                    .to_string(),
            );
        }

        // Update directive cleanly while preserving acoustic pacing
        node.directive.segment_kind = node.segment_kind;
        node.directive.pacing = map_pacing(node.segment_kind, node.prosody.as_ref());
        node.directive.emotion = emotion;
        node.directive.intensity = intensity;
        node.directive.free_note = note;

        // Refresh TextAudioConflict escalation cleanly without wiping speaker/cluster reasons
        node.escalation_reasons
            .retain(|r| *r != EscalationReason::TextAudioConflict);
        if conflict {
            node.escalation_reasons
                .push(EscalationReason::TextAudioConflict);
            summary.conflict_nodes += 1;
        }
        node.needs_llm_escalation = !node.escalation_reasons.is_empty()
            || node.attribution_source == AttributionSource::Unresolved;

        node.arbitration = Some(EmotionArbitrationTrace {
            arousal_band: arousal,
            text_valence: text_sig.valence,
            text_strength: text_sig.strength,
            ser_vote,
            rule,
            resolved_emotion: emotion,
            resolved_intensity: intensity,
            flagged_conflict: conflict,
        });

        *summary.rule_counts.entry(rule).or_insert(0) += 1;

        // Update speaker's per-character state from their own arbitrated dialogue turn
        if node.segment_kind == SegmentKind::Dialogue
            && node.speaker_id != NARRATOR_ID
            && node.speaker_id != "unknown"
        {
            let st = states.entry(node.speaker_id.clone()).or_default();
            let lvl = emotion_arousal_level(emotion, intensity);
            let lvl_f = lvl as f32;
            st.arousal = (st.arousal * 0.45 + lvl_f * 0.55).max(if lvl >= 3 { 2.6 } else { 0.0 });
            if lvl >= 3 && matches!(emotion, EmotionBucket::Fear | EmotionBucket::Anger) {
                st.physical_exertion = st.physical_exertion.max(0.55);
                st.recent_negative_valence = true;
            } else if emotion == EmotionBucket::Warm {
                st.recent_negative_valence = false;
            } else if matches!(emotion, EmotionBucket::Fear | EmotionBucket::Anger) {
                st.recent_negative_valence = true;
            }
            st.turns_spoken += 1;
            if active_focal.is_none() {
                active_focal = Some(node.speaker_id.clone());
            }
        }

        if node.directive.emotion != prev_emotion {
            summary.emotion_changed_nodes += 1;
        }
    }

    // Apply temporal narrative smoothing (Narration Peak Cap, anti-flicker, anti-cliff)
    smooth_dag_emotions(dag, cfg.smoothing);

    // Sync final post-smoothing emotions into traces & refresh conflict stats
    let mut final_conflicts = 0usize;
    let mut final_escalations = 0usize;
    for node in &mut dag.nodes {
        if let Some(ref mut trace) = node.arbitration {
            trace.resolved_emotion = node.directive.emotion;
            trace.resolved_intensity = node.directive.intensity;
        }
        if node
            .escalation_reasons
            .contains(&EscalationReason::TextAudioConflict)
        {
            final_conflicts += 1;
        }
        if node.needs_llm_escalation {
            final_escalations += 1;
        }
    }
    dag.stats.text_audio_conflicts = final_conflicts;
    dag.stats.llm_escalation_count = final_escalations;
    dag.stats.total_resolved_without_llm = dag.nodes.len().saturating_sub(final_escalations);
    let total = dag.nodes.len().max(1) as f32;
    dag.stats.llm_escalation_pct = (final_escalations as f32 * 100.0) / total;
    dag.stats.total_resolved_without_llm_pct =
        (dag.stats.total_resolved_without_llm as f32 * 100.0) / total;

    summary
}

/// Detect French/English lexical cues of epistemic doubt, perplexity, or puzzled observation
/// (e.g. `"paraissaient figés"`, `"n'arrivais pas"`, `"seemed"`, `"could not get"`).
pub fn has_epistemic_doubt_cue(fr_text: &str, en_text: &str) -> bool {
    let fr = fr_text.to_ascii_lowercase();
    let en = en_text.to_ascii_lowercase();
    const FR_CUES: &[&str] = &[
        "paraissait",
        "paraissaient",
        "semblait",
        "semblaient",
        "n’arrivais pas",
        "n'arrivais pas",
        "ne parvenais pas",
        "n’y comprenais",
        "n'y comprenais",
        "étrange",
        "bizarre",
        "curieusement",
        "pourtant",
        "sans doute",
        "peut-être",
        "dubitatif",
        "perplexe",
        "incertain",
        "impossible de",
    ];
    const EN_CUES: &[&str] = &[
        "seemed",
        "appeared",
        "could not get",
        "couldn't get",
        "couldn’t get",
        "could not tell",
        "strangely",
        "oddly",
        "puzzled",
        "uncertain",
        "doubtful",
        "dubious",
    ];
    FR_CUES.iter().any(|&k| fr.contains(k)) || EN_CUES.iter().any(|&k| en.contains(k))
}

/// Detect the physical acoustic fingerprint of a dubitative / perplexed declarative utterance:
/// non-interrogative clause whose final F0 remains suspended (`final_f0_slope_st_per_sec >= -3.5`,
/// `final_f0_delta_st >= -1.8`) with sustained final energy (`rms_tail_db >= -1.5 dB`) rather than
/// a confident declarative fall.
pub fn is_acoustic_dubitative(
    prosody: Option<&ProsodicSpanSummary>,
    fr_text: &str,
    en_text: &str,
) -> bool {
    let Some(p) = prosody else {
        return false;
    };
    let fr_t = fr_text.trim_end();
    let en_t = en_text.trim_end();
    if fr_t.ends_with('?') || fr_t.ends_with('!') || en_t.ends_with('?') || en_t.ends_with('!') {
        return false;
    }
    if p.word_count < 4 || p.speech_duration_ms < 900 || p.voiced_ratio < 0.25 {
        return false;
    }
    p.final_f0_slope_st_per_sec >= -3.5 && p.final_f0_delta_st >= -1.8 && p.rms_tail_db >= -1.5
}

#[allow(clippy::too_many_arguments)]
fn resolve_node_arbitration(
    kind: SegmentKind,
    prosody: Option<&ProsodicSpanSummary>,
    arousal: ArousalBand,
    text_sig: TextValenceSignal,
    ser_vote: SerValenceVote,
    in_panic_or_exerted: bool,
    hostile_temperament: bool,
) -> (EmotionBucket, f32, ArbitrationRule, Option<String>, bool) {
    match kind {
        SegmentKind::Attribution => (
            EmotionBucket::Neutral,
            0.35,
            ArbitrationRule::AttributionBypass,
            None,
            false,
        ),
        SegmentKind::InternalMonologue => {
            let emo = if text_sig.valence != TextValence::Neutral {
                text_sig.suggested_bucket
            } else {
                EmotionBucket::Whisper
            };
            (
                emo,
                text_sig.base_intensity.clamp(0.65, 0.85),
                ArbitrationRule::InternalMonologueDefault,
                Some("inward reflective thought".to_string()),
                false,
            )
        }
        _ => {
            // Only switch vocal timbre to `Whisper` on Dialogue/FreeIndirect or explicit whisper
            // speech verbs (`chuchota`, `murmura`, `whispered`). Quiet plain narration keeps the
            // narrator's normal baritone timbre and relies on gentle `target_rms_db` softening.
            if arousal == ArousalBand::Whisper
                && (kind != SegmentKind::Narration || text_sig.valence == TextValence::Whisper)
            {
                return (
                    EmotionBucket::Whisper,
                    0.78,
                    ArbitrationRule::AudioWhisperOverride,
                    Some("hushed whisper matched to source audio".to_string()),
                    false,
                );
            }

            match ser_vote {
                SerValenceVote::Expressive {
                    label: SerEmotionLabel::Happy,
                    score,
                } => {
                    // Rule B: Excitement-vs-Panic disambiguation
                    let strong_neg_text = matches!(
                        text_sig.valence,
                        TextValence::NegativeFear | TextValence::NegativeHostile
                    ) && text_sig.strength == CueStrength::Strong;
                    if kind == SegmentKind::Dialogue
                        && in_panic_or_exerted
                        && !text_sig.is_relief_or_positive
                    {
                        let (emo, int) = if arousal == ArousalBand::High {
                            (EmotionBucket::Fear, 0.86)
                        } else {
                            (EmotionBucket::Tense, 0.76)
                        };
                        (
                            emo,
                            int,
                            ArbitrationRule::PanicStateReframedHappyAsUrgency,
                            Some(format!(
                                "reframed animated happy SER ({score:.2}) as breathless urgency via character panic state"
                            )),
                            false,
                        )
                    } else if strong_neg_text {
                        (
                            text_sig.suggested_bucket,
                            calibrate_intensity(text_sig.base_intensity, prosody),
                            ArbitrationRule::TextAudioValenceConflict,
                            Some(format!(
                                "valence clash: negative text vs happy SER ({score:.2})"
                            )),
                            true,
                        )
                    } else {
                        let rule = if text_sig.valence == TextValence::AmbiguousExclamation {
                            ArbitrationRule::SerHappyDisambiguatedExclamation
                        } else {
                            ArbitrationRule::SerHappyResolvedWarm
                        };
                        let int = (0.58 + score * 0.24).clamp(0.58, 0.85);
                        (
                            EmotionBucket::Warm,
                            int,
                            rule,
                            Some(format!(
                                "emotion2vec+ happy valence ({score:.2}) resolved warm/jovial delivery"
                            )),
                            false,
                        )
                    }
                }

                SerValenceVote::Expressive {
                    label: SerEmotionLabel::Angry,
                    score,
                } => {
                    if kind == SegmentKind::Narration {
                        let conflict = text_sig.valence == TextValence::Neutral
                            && arousal == ArousalBand::High;
                        return (
                            EmotionBucket::Tense,
                            (0.64 + score * 0.14).clamp(0.64, 0.78),
                            ArbitrationRule::NarrationCappedSerNegative,
                            Some(format!(
                                "narration capped high-arousal angry SER ({score:.2}) to tense"
                            )),
                            conflict,
                        );
                    }
                    // Sarcasm / irony polarity clash (positive text spoken angrily)
                    if text_sig.valence == TextValence::Positive
                        && text_sig.strength == CueStrength::Strong
                    {
                        return (
                            EmotionBucket::Ironic,
                            0.78,
                            ArbitrationRule::TextAudioValenceConflict,
                            Some(format!(
                                "sarcasm/irony conflict: positive text with angry SER ({score:.2})"
                            )),
                            true,
                        );
                    }
                    // Dominance axis: hostile cue / choleric temperament -> Anger; panic / alarm -> Fear
                    let route_to_anger = text_sig.valence == TextValence::NegativeHostile
                        || (hostile_temperament
                            && text_sig.valence != TextValence::NegativeFear
                            && !in_panic_or_exerted);
                    if !route_to_anger
                        && (text_sig.valence == TextValence::NegativeFear || in_panic_or_exerted)
                    {
                        (
                            EmotionBucket::Fear,
                            (0.74 + score * 0.16).clamp(0.74, 0.92),
                            ArbitrationRule::DominanceRoutedAngryToFear,
                            Some(format!(
                                "dominance routed high-arousal angry SER ({score:.2}) to urgent fear"
                            )),
                            false,
                        )
                    } else {
                        (
                            EmotionBucket::Anger,
                            (0.68 + score * 0.24).clamp(0.68, 0.92),
                            ArbitrationRule::DominanceRoutedAngryToAnger,
                            Some(format!(
                                "emotion2vec+ angry valence ({score:.2}) confirmed forceful anger"
                            )),
                            false,
                        )
                    }
                }

                SerValenceVote::Expressive {
                    label: SerEmotionLabel::Fearful,
                    score,
                } => {
                    if kind == SegmentKind::Narration {
                        let conflict = text_sig.valence == TextValence::Neutral
                            && arousal == ArousalBand::High;
                        (
                            EmotionBucket::Tense,
                            (0.64 + score * 0.14).clamp(0.64, 0.78),
                            ArbitrationRule::NarrationCappedSerNegative,
                            Some(format!(
                                "narration capped fearful SER ({score:.2}) to tense"
                            )),
                            conflict,
                        )
                    } else {
                        let conflict = text_sig.valence == TextValence::Positive
                            && text_sig.strength == CueStrength::Strong;
                        (
                            EmotionBucket::Fear,
                            (0.68 + score * 0.24).clamp(0.68, 0.92),
                            if conflict {
                                ArbitrationRule::TextAudioValenceConflict
                            } else {
                                ArbitrationRule::SerFearfulConfirmed
                            },
                            Some(format!("emotion2vec+ fearful valence ({score:.2})")),
                            conflict,
                        )
                    }
                }

                SerValenceVote::Expressive {
                    label: SerEmotionLabel::Sad,
                    score,
                } => {
                    if text_sig.valence == TextValence::Positive
                        && text_sig.strength == CueStrength::Strong
                    {
                        (
                            EmotionBucket::Sad,
                            0.68,
                            ArbitrationRule::TextAudioValenceConflict,
                            Some(format!(
                                "bittersweet conflict: positive text with sad SER ({score:.2})"
                            )),
                            true,
                        )
                    } else if kind == SegmentKind::Narration
                        && text_sig.valence != TextValence::NegativeSomber
                    {
                        // emotion2vec+ has no "contemplative/quiet" class and maps calm low-F0
                        // observational narration onto `sad`; keep neutral literary cadence unless
                        // G_text corroborates genuine sadness/helplessness.
                        (
                            EmotionBucket::Neutral,
                            0.48,
                            ArbitrationRule::SerSadOnNeutralNarrationKeptCalm,
                            Some(format!(
                                "quiet contemplative narration (sad SER {score:.2} without somber text) kept calm neutral"
                            )),
                            false,
                        )
                    } else {
                        (
                            EmotionBucket::Sad,
                            (0.58 + score * 0.22).clamp(0.58, 0.80),
                            ArbitrationRule::SerSadLowArousalAccepted,
                            Some(format!(
                                "low-arousal emotion2vec+ sad valence ({score:.2}) corroborated"
                            )),
                            false,
                        )
                    }
                }

                SerValenceVote::Expressive {
                    label: SerEmotionLabel::Disgusted,
                    score,
                } => {
                    let conflict = text_sig.valence == TextValence::Positive;
                    (
                        EmotionBucket::Ironic,
                        (0.60 + score * 0.22).clamp(0.60, 0.84),
                        if conflict {
                            ArbitrationRule::TextAudioValenceConflict
                        } else {
                            ArbitrationRule::SerDisgustedToIronic
                        },
                        Some(format!(
                            "emotion2vec+ disgusted/acerbic valence ({score:.2}) mapped to ironic"
                        )),
                        conflict,
                    )
                }

                SerValenceVote::Expressive {
                    label: SerEmotionLabel::Surprised,
                    score,
                } => {
                    let emo = if kind == SegmentKind::Dialogue
                        && (in_panic_or_exerted || text_sig.valence == TextValence::NegativeFear)
                    {
                        EmotionBucket::Fear
                    } else {
                        EmotionBucket::Tense
                    };
                    (
                        emo,
                        (0.62 + score * 0.22).clamp(0.62, 0.86),
                        ArbitrationRule::SerSurprisedResolved,
                        Some(format!("emotion2vec+ surprised valence ({score:.2})")),
                        false,
                    )
                }

                SerValenceVote::NeutralVeto { score } => {
                    if arousal == ArousalBand::Low
                        && matches!(text_sig.strength, CueStrength::None | CueStrength::Weak)
                    {
                        (
                            EmotionBucket::Neutral,
                            0.45,
                            ArbitrationRule::NeutralSerVetoedWeakText,
                            None,
                            false,
                        )
                    } else if text_sig.valence != TextValence::Neutral {
                        let emo = if kind == SegmentKind::Narration
                            && matches!(
                                text_sig.suggested_bucket,
                                EmotionBucket::Fear | EmotionBucket::Anger
                            ) {
                            EmotionBucket::Tense
                        } else {
                            text_sig.suggested_bucket
                        };
                        (
                            emo,
                            calibrate_intensity(text_sig.base_intensity, prosody),
                            ArbitrationRule::TextAndArousalWonOverNeutralSer,
                            Some(format!(
                                "text/arousal preserved despite neutral SER ({score:.2})"
                            )),
                            false,
                        )
                    } else if kind == SegmentKind::Dialogue
                        && in_panic_or_exerted
                        && arousal == ArousalBand::High
                    {
                        (
                            EmotionBucket::Fear,
                            0.84,
                            ArbitrationRule::CharacterMomentumHighArousal,
                            Some("high arousal sustained panicked character momentum".to_string()),
                            false,
                        )
                    } else if arousal == ArousalBand::High {
                        (
                            EmotionBucket::Tense,
                            0.72,
                            ArbitrationRule::TextAndArousalWonOverNeutralSer,
                            Some("elevated prosodic energy over neutral text".to_string()),
                            kind == SegmentKind::Narration,
                        )
                    } else {
                        (
                            EmotionBucket::Neutral,
                            0.45,
                            ArbitrationRule::NeutralSerVetoedWeakText,
                            None,
                            false,
                        )
                    }
                }

                // SER abstained (OOD / low confidence), rejected by Arousal Gate, or unavailable
                SerValenceVote::Unavailable
                | SerValenceVote::AbstainedOod { .. }
                | SerValenceVote::AbstainedLowConf { .. }
                | SerValenceVote::RejectedByArousalGate { .. }
                | SerValenceVote::Expressive {
                    label:
                        SerEmotionLabel::Neutral | SerEmotionLabel::Other | SerEmotionLabel::Unknown,
                    ..
                } => {
                    if text_sig.valence != TextValence::Neutral {
                        let emo = if kind == SegmentKind::Narration
                            && matches!(
                                text_sig.suggested_bucket,
                                EmotionBucket::Fear | EmotionBucket::Anger
                            ) {
                            EmotionBucket::Tense
                        } else {
                            text_sig.suggested_bucket
                        };
                        (
                            emo,
                            calibrate_intensity(text_sig.base_intensity, prosody),
                            ArbitrationRule::TextAndArousalFallback,
                            None,
                            false,
                        )
                    } else if kind == SegmentKind::Dialogue
                        && in_panic_or_exerted
                        && arousal == ArousalBand::High
                    {
                        (
                            EmotionBucket::Fear,
                            0.84,
                            ArbitrationRule::CharacterMomentumHighArousal,
                            Some(
                                "breathless character momentum confirmed by high DSP arousal"
                                    .to_string(),
                            ),
                            false,
                        )
                    } else if arousal == ArousalBand::High {
                        let conflict = kind == SegmentKind::Narration;
                        let emo = if prosody.is_some_and(|p| {
                            p.pacing_hint == AcousticPacingHint::Urgent || p.z_f0 >= 1.8
                        }) {
                            EmotionBucket::Tense
                        } else {
                            EmotionBucket::Warm
                        };
                        (
                            emo,
                            0.72,
                            ArbitrationRule::TextAndArousalFallback,
                            Some(
                                "elevated prosodic energy detected in source audiobook".to_string(),
                            ),
                            conflict,
                        )
                    } else if prosody.is_some_and(|p| {
                        p.energy_hint == AcousticEnergyHint::Quiet
                            && p.pacing_hint == AcousticPacingHint::Slow
                    }) {
                        (
                            EmotionBucket::Tense,
                            0.55,
                            ArbitrationRule::TextAndArousalFallback,
                            Some("quiet deliberate suspense".to_string()),
                            false,
                        )
                    } else {
                        (
                            EmotionBucket::Neutral,
                            0.45,
                            ArbitrationRule::TextAndArousalFallback,
                            None,
                            false,
                        )
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::character_sheet::{
        CharacterSheet, CoreTemperament, PhysicalVocalAnatomy, TemperamentKind,
    };
    use crate::schema::{DagCoverageStats, DeliveryNode, NarrativePerspective, SceneNode};
    use audiobook_tts::DeliveryDirective;

    fn mk_pros(
        z_f0: f32,
        z_rms: f32,
        energy: AcousticEnergyHint,
        ser: Option<[f32; 9]>,
    ) -> ProsodicSpanSummary {
        ProsodicSpanSummary {
            start_word: 0,
            end_word_exclusive: 5,
            start_ms: 0,
            end_ms: 1500,
            duration_ms: 1500,
            word_count: 5,
            pause_before_ms: 150,
            pause_after_ms: 150,
            rms_db: -20.0,
            z_rms,
            f0_median_hz: Some(120.0),
            f0_range_semitones: 2.5,
            z_f0,
            voiced_ratio: 0.75,
            spectral_tilt_db: -10.0,
            z_tilt: 0.0,
            words_per_sec: 3.0,
            z_rate: 0.0,
            pacing_hint: AcousticPacingHint::Normal,
            energy_hint: energy,
            internal_change_point_words: vec![],
            speech_duration_ms: 1200,
            art_chars_per_sec: 16.5,
            art_rate_ratio: 1.0,
            internal_pause_count: 0,
            internal_pause_total_ms: 0,
            max_internal_pause_ms: 0,
            pause_ratio: 0.2,
            f0_p90_semitones: z_f0 * 1.5,
            f0_slope_st_per_sec: 0.0,
            rms_p90_z: z_rms,
            rms_dynamic_range_db: 4.5,
            final_f0_slope_st_per_sec: -10.0,
            final_f0_delta_st: -2.5,
            rms_tail_db: -3.5,
            hnr_db: 4.0,
            f0_iqr_semitones: 2.0,
            ser_emotion: ser.map(|p| SerEmotionScores::from_probs(&p)),
            emphasized_words: Vec::new(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn mk_node(
        id: usize,
        para: usize,
        kind: SegmentKind,
        speaker: &str,
        fr: &str,
        en: &str,
        verb: Option<&str>,
        pros: ProsodicSpanSummary,
    ) -> DeliveryNode {
        DeliveryNode {
            node_id: id,
            paragraph_id: para,
            source_unit_index: id,
            fr_text: fr.to_string(),
            en_text: en.to_string(),
            segment_kind: kind,
            speaker_id: speaker.to_string(),
            addressee_id: None,
            attribution_source: if kind == SegmentKind::Dialogue {
                AttributionSource::ExplicitIncise
            } else {
                AttributionSource::NarratorDefault
            },
            attribution_confidence: 0.96,
            speech_verb: verb.map(ToString::to_string),
            audio_voice_cluster: None,
            narrator_voice_similarity: None,
            prosody: Some(pros),
            word_emphases: Vec::new(),
            directive: DeliveryDirective::new(EmotionBucket::Neutral).with_segment_kind(kind),
            rhetorical_stance: None,
            arbitration: None,
            vad_ml: None,
            pause_before_ms: 150,
            pause_after_ms: 150,
            needs_llm_escalation: false,
            escalation_reasons: vec![],
        }
    }

    fn wrap_dag(nodes: Vec<DeliveryNode>, focal: Option<&str>) -> ChapterDag {
        let total = nodes.len();
        ChapterDag {
            scenes: vec![SceneNode {
                scene_id: 0,
                paragraph_ids: (0..=nodes.iter().map(|n| n.paragraph_id).max().unwrap_or(0))
                    .collect(),
                active_character_ids: vec!["narrator".into(), "ogilvy".into(), "henderson".into()],
                narrator_id: "narrator".into(),
                focal_character_id: focal.map(ToString::to_string),
                perspective: NarrativePerspective::FirstPersonRetrospective,
            }],
            paragraphs: vec![],
            nodes,
            edges: vec![],
            characters: vec![],
            audio_clusters: vec![],
            stats: DagCoverageStats {
                total_nodes: total,
                narration_nodes: 0,
                dialogue_nodes: 0,
                attribution_nodes: 0,
                internal_monologue_nodes: 0,
                free_indirect_nodes: 0,
                characters_discovered: 2,
                dialogue_attributed_without_llm: 0,
                dialogue_attribution_pct: 100.0,
                total_resolved_without_llm: total,
                total_resolved_without_llm_pct: 100.0,
                llm_escalation_count: 0,
                llm_escalation_pct: 0.0,
                audio_clusters_found: 0,
                text_audio_conflicts: 0,
            },
        }
    }

    #[test]
    fn arousal_gate_rejects_flat_narration_ser_hallucinations_while_accepting_low_arousal_sad() {
        // N30 (angry=0.96 on calm narration), N32 (happy=0.94 on calm narration),
        // N09 (neutral=1.00 vetoing weak "étrange"), N24 (sad=1.00 on calm narration).
        let n09 = mk_node(
            0,
            0,
            SegmentKind::Narration,
            "narrator",
            "Cependant, la plus étrange de toutes les choses dut tomber.",
            "Yet this strangest of all things must have fallen.",
            None,
            mk_pros(
                -0.1,
                -0.25,
                AcousticEnergyHint::Normal,
                Some([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
            ),
        );
        let n24 = mk_node(
            1,
            1,
            SegmentKind::Narration,
            "narrator",
            "Il restait debout autour du trou, déconcerté par son étrange aspect.",
            "He remained standing at the edge of the pit.",
            None,
            mk_pros(
                -0.4,
                -0.5,
                AcousticEnergyHint::Normal,
                Some([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
            ),
        );
        let n30 = mk_node(
            2,
            2,
            SegmentKind::Narration,
            "narrator",
            "Pendant un moment, il ne put comprendre ce que cela signifiait.",
            "For a minute he scarcely realised what this meant.",
            None,
            mk_pros(
                0.1,
                -0.16,
                AcousticEnergyHint::Normal,
                Some([0.96, 0.0, 0.0, 0.0, 0.04, 0.0, 0.0, 0.0, 0.0]),
            ),
        );
        let n32 = mk_node(
            3,
            3,
            SegmentKind::Narration,
            "narrator",
            "Alors il s'aperçut que très lentement le sommet tournait.",
            "And then he perceived that very slowly the circular top was rotating.",
            None,
            mk_pros(
                -0.4,
                -0.55,
                AcousticEnergyHint::Normal,
                Some([0.0, 0.0, 0.0, 0.94, 0.06, 0.0, 0.0, 0.0, 0.0]),
            ),
        );

        let n75 = mk_node(
            4,
            4,
            SegmentKind::Narration,
            "narrator",
            "Naturellement il leur était absolument impossible de faire quoi que ce soit.",
            "Of course the two were quite unable to do anything.",
            None,
            mk_pros(
                -0.5,
                -0.58,
                AcousticEnergyHint::Normal,
                Some([0.0, 0.0, 0.0, 0.0, 0.03, 0.01, 0.95, 0.0, 0.01]),
            ),
        );

        let mut dag = wrap_dag(vec![n09, n24, n30, n32, n75], Some("ogilvy"));
        arbitrate_dag_emotions(&mut dag, None, Some(2), &ArbitrationConfig::default());

        assert_eq!(dag.nodes[0].directive.emotion, EmotionBucket::Neutral);
        assert_eq!(
            dag.nodes[0].arbitration.as_ref().unwrap().rule,
            ArbitrationRule::NeutralSerVetoedWeakText
        );
        // N24: contemplative observational narration without somber text -> kept calm Neutral!
        assert_eq!(dag.nodes[1].directive.emotion, EmotionBucket::Neutral);
        assert_eq!(
            dag.nodes[1].arbitration.as_ref().unwrap().rule,
            ArbitrationRule::SerSadOnNeutralNarrationKeptCalm
        );
        assert_eq!(dag.nodes[2].directive.emotion, EmotionBucket::Neutral);
        assert!(matches!(
            dag.nodes[2].arbitration.as_ref().unwrap().ser_vote,
            SerValenceVote::RejectedByArousalGate { .. }
        ));
        assert_eq!(dag.nodes[3].directive.emotion, EmotionBucket::Neutral);
        assert!(matches!(
            dag.nodes[3].arbitration.as_ref().unwrap().ser_vote,
            SerValenceVote::RejectedByArousalGate { .. }
        ));
        // N75: corroborated somber text ("impossible de") + SER sad(0.95) -> Sad!
        assert_eq!(dag.nodes[4].directive.emotion, EmotionBucket::Sad);
        assert_eq!(
            dag.nodes[4].arbitration.as_ref().unwrap().rule,
            ArbitrationRule::SerSadLowArousalAccepted
        );
        assert!(matches!(
            dag.nodes[3].arbitration.as_ref().unwrap().ser_vote,
            SerValenceVote::RejectedByArousalGate { .. }
        ));
    }

    #[test]
    fn excitement_vs_panic_and_dominance_disambiguate_ogilvy_vs_henderson_and_choleric_villain() {
        // 1) N39 OOD panic (unknown=0.85) -> Fear (abstention)
        let n39 = mk_node(
            0,
            0,
            SegmentKind::Dialogue,
            "ogilvy",
            "Il y a des hommes là-dedans! à demi rôtis, qui cherchent à s'échapper!",
            "There's men in it! Half roasted to death! Trying to escape!",
            Some("s'écria"),
            mk_pros(
                3.4,
                0.9,
                AcousticEnergyHint::Elevated,
                Some([0.03, 0.0, 0.01, 0.03, 0.02, 0.01, 0.05, 0.0, 0.85]),
            ),
        );
        // 2) N44 running narration -> fuels Ogilvy's physical exertion
        let n44 = mk_node(
            1,
            1,
            SegmentKind::Narration,
            "narrator",
            "Il escalada le talus et se mit à courir follement vers Woking.",
            "He scrambled up the bank and set off running wildly into Woking.",
            None,
            mk_pros(
                0.8,
                0.96,
                AcousticEnergyHint::Elevated,
                Some([0.0, 0.33, 0.06, 0.05, 0.10, 0.02, 0.32, 0.0, 0.12]),
            ),
        );
        // 3) N56 Ogilvy urgent call with SER=angry(0.95) -> Dominance routes to Fear
        let n56 = mk_node(
            2,
            2,
            SegmentKind::Dialogue,
            "ogilvy",
            "Il est là-bas, sur la lande, maintenant.",
            "It's out on Horsell Common now.",
            None,
            mk_pros(
                2.6,
                1.8,
                AcousticEnergyHint::Loud,
                Some([0.95, 0.0, 0.0, 0.0, 0.03, 0.01, 0.0, 0.0, 0.01]),
            ),
        );
        // 4) N57 Calm Henderson "Diable!" with SER=happy(0.95) -> Warm (replaces lexical hack!)
        let n57 = mk_node(
            3,
            3,
            SegmentKind::Dialogue,
            "henderson",
            "Diable!",
            "Good Lord!",
            Some("fit"),
            mk_pros(
                1.0,
                1.6,
                AcousticEnergyHint::Loud,
                Some([0.0, 0.0, 0.0, 0.95, 0.03, 0.01, 0.0, 0.0, 0.01]),
            ),
        );
        // 5) N63 Panicked Ogilvy with SER=happy(0.94) -> reframed as breathless Fear, NOT Warm!
        let n63 = mk_node(
            4,
            4,
            SegmentKind::Dialogue,
            "ogilvy",
            "Et il y a quelque chose à l'intérieur.",
            "And there's something inside.",
            None,
            mk_pros(
                3.0,
                1.5,
                AcousticEnergyHint::Loud,
                Some([0.0, 0.0, 0.0, 0.94, 0.03, 0.0, 0.03, 0.0, 0.0]),
            ),
        );
        // 6) Choleric captain with SER=angry(0.92) -> Dominance routes to Anger!
        let n_cap = mk_node(
            5,
            5,
            SegmentKind::Dialogue,
            "captain",
            "Vous n'avez rien à faire ici.",
            "You have no business here.",
            None,
            mk_pros(
                1.8,
                1.5,
                AcousticEnergyHint::Loud,
                Some([0.92, 0.0, 0.01, 0.0, 0.05, 0.01, 0.0, 0.01, 0.0]),
            ),
        );
        // 7) Sarcasm conflict: explicit Warm text with Angry SER -> Ironic + TextAudioConflict!
        let n_sarc = mk_node(
            6,
            6,
            SegmentKind::Dialogue,
            "henderson",
            "Merveilleux, je suis content que tout soit sauvé!",
            "Wonderful, I'm glad everything is saved!",
            None,
            mk_pros(
                1.9,
                1.4,
                AcousticEnergyHint::Loud,
                Some([0.88, 0.02, 0.0, 0.0, 0.08, 0.01, 0.0, 0.01, 0.0]),
            ),
        );

        let bible = BookCastBible {
            book_title: "Test".into(),
            characters: vec![CharacterSheet {
                character_id: "captain".into(),
                canonical_name: "Captain".into(),
                aliases: vec![],
                social_role: None,
                social_posture: crate::character_sheet::SocialPosture::Neutral,
                anatomy: PhysicalVocalAnatomy::default(),
                temperament: CoreTemperament {
                    primary: TemperamentKind::Choleric,
                    secondary_traits: vec![],
                },
                arc_modifiers: vec![],
                voice_design: None,
            }],
            vocal_sheets: vec![],
            relations: vec![],
        };

        let mut dag = wrap_dag(vec![n39, n44, n56, n57, n63, n_cap, n_sarc], Some("ogilvy"));
        arbitrate_dag_emotions(
            &mut dag,
            Some(&bible),
            Some(2),
            &ArbitrationConfig::default(),
        );

        assert_eq!(dag.nodes[0].directive.emotion, EmotionBucket::Fear);
        assert!(matches!(
            dag.nodes[0].arbitration.as_ref().unwrap().ser_vote,
            SerValenceVote::AbstainedOod { .. }
        ));
        assert_eq!(dag.nodes[1].directive.emotion, EmotionBucket::Tense);
        assert_eq!(dag.nodes[2].directive.emotion, EmotionBucket::Fear);
        assert_eq!(
            dag.nodes[2].arbitration.as_ref().unwrap().rule,
            ArbitrationRule::DominanceRoutedAngryToFear
        );
        assert_eq!(dag.nodes[3].directive.emotion, EmotionBucket::Warm);
        assert_eq!(
            dag.nodes[3].arbitration.as_ref().unwrap().rule,
            ArbitrationRule::SerHappyDisambiguatedExclamation
        );
        assert_eq!(dag.nodes[4].directive.emotion, EmotionBucket::Fear);
        assert_eq!(
            dag.nodes[4].arbitration.as_ref().unwrap().rule,
            ArbitrationRule::PanicStateReframedHappyAsUrgency
        );
        assert_eq!(dag.nodes[5].directive.emotion, EmotionBucket::Anger);
        assert_eq!(
            dag.nodes[5].arbitration.as_ref().unwrap().rule,
            ArbitrationRule::DominanceRoutedAngryToAnger
        );
        assert_eq!(dag.nodes[6].directive.emotion, EmotionBucket::Ironic);
        assert!(dag.nodes[6]
            .escalation_reasons
            .contains(&EscalationReason::TextAudioConflict));
    }

    #[test]
    fn quiet_expository_narration_never_triggers_whisper_while_dialogue_does() {
        let n_narr = mk_node(
            0,
            0,
            SegmentKind::Narration,
            "narrator",
            "On le vit, dans le petit matin, passer au-dessus de Winchester.",
            "It was seen early in the morning, rushing over Winchester eastward.",
            None,
            mk_pros(
                -0.2,
                -2.1,
                AcousticEnergyHint::Whisper,
                Some([0.0, 0.0, 0.0, 0.0, 0.96, 0.0, 0.0, 0.0, 0.04]),
            ),
        );
        let n_dlg = mk_node(
            1,
            1,
            SegmentKind::Dialogue,
            "ogilvy",
            "Ne faites pas de bruit.",
            "Keep quiet.",
            Some("chuchota"),
            mk_pros(
                -0.3,
                -2.2,
                AcousticEnergyHint::Whisper,
                Some([0.0, 0.0, 0.0, 0.0, 0.90, 0.0, 0.0, 0.0, 0.10]),
            ),
        );

        let mut dag = wrap_dag(vec![n_narr, n_dlg], Some("ogilvy"));
        arbitrate_dag_emotions(&mut dag, None, None, &ArbitrationConfig::default());

        assert_eq!(dag.nodes[0].directive.emotion, EmotionBucket::Neutral);
        assert_eq!(dag.nodes[1].directive.emotion, EmotionBucket::Whisper);
        assert_eq!(
            dag.nodes[1].arbitration.as_ref().unwrap().rule,
            ArbitrationRule::AudioWhisperOverride
        );
    }

    #[test]
    fn dubitative_suspended_declarative_contour_routes_neutral_to_ironic() {
        // Confident falling declarative narration stays Neutral
        let n_plain = mk_node(
            0,
            0,
            SegmentKind::Narration,
            NARRATOR_ID,
            "Le vent sec traversait la vallée en silence.",
            "The dry wind crossed the valley in silence.",
            None,
            mk_pros(
                0.0,
                0.0,
                AcousticEnergyHint::Normal,
                Some([0.0, 0.0, 0.0, 0.0, 0.94, 0.0, 0.0, 0.0, 0.06]),
            ),
        );
        // Dubitative observation: suspended final F0 + sustained tail energy + epistemic lexeme
        let mut p_dub = mk_pros(
            -0.3,
            0.0,
            AcousticEnergyHint::Normal,
            Some([0.0, 0.0, 0.0, 0.0, 0.92, 0.0, 0.0, 0.0, 0.08]),
        );
        p_dub.final_f0_slope_st_per_sec = -1.0;
        p_dub.final_f0_delta_st = -0.4;
        p_dub.rms_tail_db = 0.3;
        p_dub.hnr_db = 2.1;
        let n_dub = mk_node(
            1,
            0,
            SegmentKind::Narration,
            NARRATOR_ID,
            "Les silhouettes paraissaient immobiles au loin, sans jamais se rapprocher.",
            "The silhouettes seemed motionless in the distance, never drawing closer.",
            None,
            p_dub,
        );

        let mut dag = wrap_dag(vec![n_plain, n_dub], None);
        arbitrate_dag_emotions(&mut dag, None, None, &ArbitrationConfig::default());

        assert_eq!(dag.nodes[0].directive.emotion, EmotionBucket::Neutral);
        assert_eq!(dag.nodes[1].directive.emotion, EmotionBucket::Neutral);
        assert_eq!(
            dag.nodes[1].arbitration.as_ref().unwrap().rule,
            ArbitrationRule::AudioDubitativeOverride
        );
        assert!(dag.nodes[1]
            .directive
            .free_note
            .as_deref()
            .is_some_and(|n| n.contains("dubitative")));
    }

    #[test]
    fn french_present_tense_speech_verbs_classify_valence() {
        let bark =
            classify_text_valence("Avancez !", "Move!", SegmentKind::Dialogue, Some("aboie"));
        assert_eq!(bark.valence, TextValence::NegativeHostile);
        assert_eq!(bark.suggested_bucket, EmotionBucket::Anger);

        let hush =
            classify_text_valence("Silence.", "Quiet.", SegmentKind::Dialogue, Some("murmure"));
        assert_eq!(hush.valence, TextValence::Whisper);
        assert_eq!(hush.suggested_bucket, EmotionBucket::Whisper);

        let sneer =
            classify_text_valence("Bravo.", "Bravo.", SegmentKind::Dialogue, Some("ricane"));
        assert_eq!(sneer.valence, TextValence::Ironic);
        assert_eq!(sneer.suggested_bucket, EmotionBucket::Ironic);

        let shout = classify_text_valence("Vite !", "Quick!", SegmentKind::Dialogue, Some("crie"));
        assert_eq!(shout.valence, TextValence::NegativeFear);
        assert_eq!(shout.suggested_bucket, EmotionBucket::Fear);
    }

    #[test]
    fn word_boundary_cues_reject_courage_orage_foule_and_ecran_false_positives() {
        // HIGH-12: substring collisions must NEVER trigger anger/fear/exertion!
        let calm_courage = classify_text_valence(
            "Le courage face à l'orage sur l'écran devant la foule.",
            "Courage facing the storm on the screen before the crowd.",
            SegmentKind::Narration,
            None,
        );
        assert_eq!(
            calm_courage.valence,
            TextValence::Neutral,
            "courage/orage/foule/écran must stay Neutral, got {calm_courage:?}"
        );
        assert!(
            !has_exertion_cue(
                "La pluie fouettait l'écran devant la foule.",
                "Rain lashed the screen before the crowd."
            ),
            "foule/écran must not trigger physical exertion"
        );
        let calm_fleet = classify_text_valence(
            "La flotte franchit la baie !",
            "The fleet crossed the bay with fleeting light!",
            SegmentKind::Narration,
            None,
        );
        assert_eq!(
            calm_fleet.valence,
            TextValence::Neutral,
            "fleet/fleeting must not match 'flee', got {calm_fleet:?}"
        );
    }
}
