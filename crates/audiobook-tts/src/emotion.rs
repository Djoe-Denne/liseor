//! Controlled emotional taxonomy and delivery directives for audiobook TTS synthesis.
//!
//! Compiles structured narrative/DAG intent into vivid natural-language instructions
//! suitable for Qwen3-TTS (`VoiceDesign` and `1.7B-CustomVoice`) and resolves anchor-bank
//! keys for `Base` ICL voice cloning.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::voice_registry::PersonaVoiceSpec;

/// Controlled emotion buckets for audiobook acting and voice-clone anchor banks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EmotionBucket {
    #[default]
    Neutral,
    Ominous,
    Tense,
    Whisper,
    Ironic,
    Fear,
    Anger,
    Sad,
    Warm,
    Cold,
}

impl EmotionBucket {
    pub const ALL: [Self; 10] = [
        Self::Neutral,
        Self::Ominous,
        Self::Tense,
        Self::Whisper,
        Self::Ironic,
        Self::Fear,
        Self::Anger,
        Self::Sad,
        Self::Warm,
        Self::Cold,
    ];

    /// Core 5-bucket anchor set for fast voice-bank bootstrapping.
    pub const CORE_ANCHOR_SET: [Self; 5] = [
        Self::Neutral,
        Self::Tense,
        Self::Whisper,
        Self::Ironic,
        Self::Fear,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Neutral => "neutral",
            Self::Ominous => "ominous",
            Self::Tense => "tense",
            Self::Whisper => "whisper",
            Self::Ironic => "ironic",
            Self::Fear => "fear",
            Self::Anger => "anger",
            Self::Sad => "sad",
            Self::Warm => "warm",
            Self::Cold => "cold",
        }
    }

    /// Concise English acting cue tuned for `1.7B-CustomVoice` (short prompts avoid
    /// over-slowed syllable stretching on preset speakers).
    pub const fn short_custom_cue(self) -> &'static str {
        match self {
            Self::Neutral => "calm, natural storytelling voice",
            Self::Ominous => "slow, heavy, ominous suspenseful voice",
            Self::Tense => "tense, focused, alert tone",
            Self::Whisper => "soft, hushed whisper",
            Self::Ironic => "dry, ironic, slightly amused tone",
            Self::Fear => "fearful, breathless, urgent dread",
            Self::Anger => "sharp, angry, forceful tone",
            Self::Sad => "somber, weary, melancholic tone",
            Self::Warm => "warm, friendly, reassured tone",
            Self::Cold => "cold, detached, clinical tone",
        }
    }

    /// Default natural-language English acting cue for Qwen3-TTS `VoiceDesign` `instruct`.
    pub const fn base_cue(self) -> &'static str {
        match self {
            Self::Neutral => "calm, clear, measured literary narration with natural breathing",
            Self::Ominous => {
                "slow, heavy, deliberate ominous awe and creeping dread with weighted pauses"
            }
            Self::Tense => "tense, focused, urgent undertone with taut pacing and quiet alertness",
            Self::Whisper => {
                "soft, hushed, intimate whisper close to the microphone, restrained breath"
            }
            Self::Ironic => "dry, understated irony and subtle wry amusement, crisp articulation",
            Self::Fear => {
                "anxious, unsettled, hushed dread with slight vocal tension and apprehension"
            }
            Self::Anger => "sharp, forceful, indignant tone with firm vocal edge and emphasis",
            Self::Sad => "somber, heavy, weary tone with gentle melancholy and slower cadence",
            Self::Warm => "warm, reassuring, animated expression with genuine curiosity and ease",
            Self::Cold => "detached, clinical, precise analytical delivery with flat affect",
        }
    }

    /// Short French anchor script designed to elicit a 5-8s expressive reference clip
    /// when bootstrapping an emotional anchor bank with `VoiceDesign`.
    pub const fn french_anchor_sentence(self) -> &'static str {
        match self {
            Self::Neutral => {
                "La nuit était claire et silencieuse au-dessus de la lande, et personne ne se doutait encore de ce qui approchait."
            }
            Self::Ominous => {
                "Le silence retomba sur la lande... quelque chose, au fond du cratère, venait de bouger lentement dans l'ombre."
            }
            Self::Tense => {
                "Ne bougez surtout pas, écoutez ce grondement sourd sous la terre, quelque chose est en train de s'ouvrir là-bas."
            }
            Self::Whisper => {
                "Chut, parle plus bas, s'ils nous entendent dans l'obscurité, nous n'aurons pas une seconde pour fuir."
            }
            Self::Ironic => {
                "Admirable démonstration de sang-froid, vraiment, je n'aurais pas imaginé qu'on puisse se tromper avec autant d'assurance."
            }
            Self::Fear => {
                "Mon Dieu, regardez cette lueur verte qui monte du cratère, ça bouge, ça sort du cylindre, reculez vite !"
            }
            Self::Anger => {
                "Ça suffit maintenant ! Vous refusez de voir l'évidence alors que tout s'effondre devant nos yeux !"
            }
            Self::Sad => {
                "Il ne restait plus rien de la maison ni des jardins, seulement des cendres froides et un silence interminable."
            }
            Self::Warm => {
                "Je suis tellement heureux de te revoir sain et sauf, assieds-toi près du feu et raconte-moi tout depuis le début."
            }
            Self::Cold => {
                "Les calculs confirment l'hypothèse initiale : la trajectoire est parfaitement stable et aucune erreur n'est tolérée."
            }
        }
    }
}

impl fmt::Display for EmotionBucket {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for EmotionBucket {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "neutral" | "neutre" => Ok(Self::Neutral),
            "ominous" | "tense_slow" | "lourd" | "menacant" | "menaçant" => Ok(Self::Ominous),
            "tense" | "tendu" | "suspense" => Ok(Self::Tense),
            "whisper" | "chuchote" | "chuchoté" | "intime" => Ok(Self::Whisper),
            "ironic" | "ironique" | "sarcastic" | "sarcastique" => Ok(Self::Ironic),
            "fear" | "peur" | "dread" => Ok(Self::Fear),
            "anger" | "colere" | "colère" | "angry" => Ok(Self::Anger),
            "sad" | "triste" | "somber" => Ok(Self::Sad),
            "warm" | "chaleureux" | "joy" | "joie" => Ok(Self::Warm),
            "cold" | "froid" | "clinical" | "ai" => Ok(Self::Cold),
            other => anyhow::bail!("Unknown emotion bucket: '{other}'"),
        }
    }
}

/// Narrative segment type coming from the text/audio DAG.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SegmentKind {
    #[default]
    Narration,
    Dialogue,
    InternalMonologue,
    FreeIndirect,
    Attribution,
}

impl SegmentKind {
    pub const fn style_hint(self) -> &'static str {
        match self {
            Self::Narration => "audiobook storytelling cadence",
            Self::Dialogue => "natural spoken character dialogue",
            Self::InternalMonologue => "quiet, inward, reflective internal thought",
            Self::FreeIndirect => "close third-person narrative with subtle character coloring",
            Self::Attribution => "brief, understated narrative attribution tag",
        }
    }
}

impl FromStr for SegmentKind {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "narration" => Ok(Self::Narration),
            "dialogue" => Ok(Self::Dialogue),
            "internal_monologue" | "monologue" | "thought" => Ok(Self::InternalMonologue),
            "free_indirect" => Ok(Self::FreeIndirect),
            "attribution" | "incise" => Ok(Self::Attribution),
            other => anyhow::bail!("Unknown segment kind: '{other}'"),
        }
    }
}

/// Relative pacing target derived from narrative context or source audiobook rate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Pacing {
    Slow,
    #[default]
    Normal,
    Fast,
    Urgent,
}

impl Pacing {
    pub const fn cue(self) -> &'static str {
        match self {
            Self::Slow => "slow, deliberate pace with unhurried pauses",
            Self::Normal => "steady, natural conversational pace",
            Self::Fast => "brisk, energetic pace",
            Self::Urgent => "hurried, breathless urgent pace",
        }
    }
}

impl FromStr for Pacing {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "slow" | "lent" => Ok(Self::Slow),
            "normal" | "steady" => Ok(Self::Normal),
            "fast" | "rapide" => Ok(Self::Fast),
            "urgent" | "rushed" => Ok(Self::Urgent),
            other => anyhow::bail!("Unknown pacing: '{other}'"),
        }
    }
}

/// Complete acting/delivery instruction attached to a single clause node in the DAG.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeliveryDirective {
    #[serde(default)]
    pub emotion: EmotionBucket,
    /// Emotional intensity in `[0.0, 1.0]` (`0.2` = subtle, `0.5` = moderate, `0.9` = intense).
    #[serde(default = "default_intensity")]
    pub intensity: f32,
    #[serde(default)]
    pub pacing: Pacing,
    #[serde(default)]
    pub segment_kind: SegmentKind,
    /// Optional free-form acting direction (e.g. extracted by an Audio-LLM from the English audiobook).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub free_note: Option<String>,
}

fn default_intensity() -> f32 {
    0.55
}

impl Default for DeliveryDirective {
    fn default() -> Self {
        Self {
            emotion: EmotionBucket::Neutral,
            intensity: default_intensity(),
            pacing: Pacing::Normal,
            segment_kind: SegmentKind::Narration,
            free_note: None,
        }
    }
}

impl DeliveryDirective {
    pub fn new(emotion: EmotionBucket) -> Self {
        Self {
            emotion,
            ..Self::default()
        }
    }

    pub fn with_segment_kind(mut self, kind: SegmentKind) -> Self {
        self.segment_kind = kind;
        self
    }

    pub fn with_pacing(mut self, pacing: Pacing) -> Self {
        self.pacing = pacing;
        self
    }

    pub fn with_intensity(mut self, intensity: f32) -> Self {
        self.intensity = intensity.clamp(0.0, 1.0);
        self
    }

    pub fn with_free_note(mut self, note: impl Into<String>) -> Self {
        let s = note.into();
        let trimmed = s.trim();
        self.free_note = if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        };
        self
    }

    /// Compile this directive into a concise English `instruct` string
    /// for `Qwen3-TTS-12Hz-1.7B-CustomVoice`.
    ///
    /// Keeping `CustomVoice` instructions concise (roughly 5–12 words) avoids
    /// syllable-by-syllable over-slowing observed with verbose prose cues.
    pub fn to_custom_voice_instruct(&self) -> String {
        let mut parts = vec![format!("Speak in a {}", self.emotion.short_custom_cue())];

        match self.pacing {
            Pacing::Slow => parts.push("slightly slower".to_string()),
            Pacing::Fast => parts.push("brisk pace".to_string()),
            Pacing::Urgent => parts.push("hurried and urgent".to_string()),
            Pacing::Normal => {}
        }

        if self.segment_kind == SegmentKind::InternalMonologue {
            parts.push("quiet inward thought".to_string());
        }

        if let Some(ref note) = self.free_note {
            parts.push(note.clone());
        }

        parts.join(", ")
    }

    /// Compile persona traits + rich delivery directive into a full `VoiceDesign` prompt
    /// for `Qwen3-TTS-12Hz-1.7B-VoiceDesign`.
    pub fn to_voice_design_instruct(&self, persona: &PersonaVoiceSpec) -> String {
        let strength = if self.intensity >= 0.78 {
            "strongly expressive"
        } else if self.intensity <= 0.30 {
            "subtle, restrained"
        } else {
            "moderately expressive"
        };

        let mut parts = vec![
            format!("Speak in a {strength} tone: {}", self.emotion.base_cue()),
            self.segment_kind.style_hint().to_string(),
            self.pacing.cue().to_string(),
        ];

        if let Some(ref note) = self.free_note {
            parts.push(note.clone());
        }

        format!(
            "{}. {}",
            persona.voice_description.trim().trim_end_matches('.'),
            parts.join("; ")
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emotion_parsing_supports_english_and_french_aliases() {
        assert_eq!(
            "whisper".parse::<EmotionBucket>().unwrap(),
            EmotionBucket::Whisper
        );
        assert_eq!(
            "chuchoté".parse::<EmotionBucket>().unwrap(),
            EmotionBucket::Whisper
        );
        assert_eq!(
            "ironique".parse::<EmotionBucket>().unwrap(),
            EmotionBucket::Ironic
        );
        assert_eq!(
            "peur".parse::<EmotionBucket>().unwrap(),
            EmotionBucket::Fear
        );
        assert!("unknown".parse::<EmotionBucket>().is_err());
    }

    #[test]
    fn delivery_directive_compiles_custom_and_voice_design_instructs() {
        let persona = PersonaVoiceSpec {
            id: "narrator".into(),
            display_name: "Narrator".into(),
            voice_description: "A mature French male baritone narrator, warm and clear".into(),
            custom_speaker: None,
            default_seed: 42,
            default_temperature: 0.75,
            anchors: Default::default(),
        };
        let directive = DeliveryDirective::new(EmotionBucket::Fear)
            .with_segment_kind(SegmentKind::Dialogue)
            .with_pacing(Pacing::Urgent)
            .with_intensity(0.85)
            .with_free_note("slight tremor at the end");

        let custom = directive.to_custom_voice_instruct();
        assert!(custom.contains("dread"));
        assert!(custom.contains("hurried"));
        assert!(custom.contains("slight tremor at the end"));

        let design = directive.to_voice_design_instruct(&persona);
        assert!(design.starts_with("A mature French male baritone narrator"));
        assert!(design.contains("strongly expressive"));
        assert!(design.contains("dread"));
        assert!(design.contains("slight tremor at the end"));
    }
}
