//! Voice casting registry and per-character emotional anchor bank.
//!
//! Decouples narrative speaker IDs (`"narrator"`, `"ogilvy"`, `"ai_entity"`) from the
//! underlying TTS engine (`VoiceDesign`, `CustomVoice`, or `Base` ICL voice cloning).

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use qwen3_tts::Speaker;
use serde::{Deserialize, Serialize};

use crate::emotion::EmotionBucket;

/// Serializable wrapper for Qwen3-TTS built-in `CustomVoice` speakers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CustomSpeakerId {
    Ryan,
    Serena,
    Vivian,
    Aiden,
    UncleFu,
    OnoAnna,
    Sohee,
    Eric,
    Dylan,
}

impl From<CustomSpeakerId> for Speaker {
    fn from(id: CustomSpeakerId) -> Self {
        match id {
            CustomSpeakerId::Ryan => Speaker::Ryan,
            CustomSpeakerId::Serena => Speaker::Serena,
            CustomSpeakerId::Vivian => Speaker::Vivian,
            CustomSpeakerId::Aiden => Speaker::Aiden,
            CustomSpeakerId::UncleFu => Speaker::UncleFu,
            CustomSpeakerId::OnoAnna => Speaker::OnoAnna,
            CustomSpeakerId::Sohee => Speaker::Sohee,
            CustomSpeakerId::Eric => Speaker::Eric,
            CustomSpeakerId::Dylan => Speaker::Dylan,
        }
    }
}

impl std::str::FromStr for CustomSpeakerId {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "ryan" => Ok(Self::Ryan),
            "serena" => Ok(Self::Serena),
            "vivian" => Ok(Self::Vivian),
            "aiden" => Ok(Self::Aiden),
            "uncle_fu" | "unclefu" => Ok(Self::UncleFu),
            "ono_anna" | "onoanna" => Ok(Self::OnoAnna),
            "sohee" => Ok(Self::Sohee),
            "eric" => Ok(Self::Eric),
            "dylan" => Ok(Self::Dylan),
            other => anyhow::bail!("Unknown CustomVoice speaker: '{other}'"),
        }
    }
}

/// One reference audio clip (5-10s WAV + exact transcript) for ICL voice cloning.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiceAnchorClip {
    /// Path to the reference WAV file (relative to the manifest directory or absolute).
    pub wav_path: PathBuf,
    /// Exact spoken transcript of `wav_path` for ICL mode (`None` falls back to x-vector-only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ref_text: Option<String>,
}

/// Complete vocal identity specification for a narrator or story character.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PersonaVoiceSpec {
    pub id: String,
    pub display_name: String,
    /// Persistent physical/timbre voice description used by `VoiceDesign`.
    pub voice_description: String,
    /// Optional preset speaker mapping when rendering via `CustomVoice`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub custom_speaker: Option<CustomSpeakerId>,
    /// Fixed default seed per persona to improve timbre stability across runs.
    #[serde(default = "default_seed")]
    pub default_seed: u64,
    #[serde(default = "default_temperature")]
    pub default_temperature: f64,
    /// Emotional anchor bank (`emotion -> reference WAV + ref_text`) for `Base` ICL cloning.
    #[serde(default)]
    pub anchors: HashMap<EmotionBucket, VoiceAnchorClip>,
}

fn default_seed() -> u64 {
    42
}

fn default_temperature() -> f64 {
    0.75
}

impl PersonaVoiceSpec {
    /// Resolve the best reference anchor for a requested emotion, walking a semantic fallback
    /// chain (`Anger -> Tense -> Fear`, `Fear -> Tense`, `Ominous -> Tense -> Sad`, `Sad -> Ominous`,
    /// `Cold -> Ominous`) before falling back to `Neutral` and finally any available anchor.
    pub fn resolve_anchor(
        &self,
        emotion: EmotionBucket,
    ) -> Option<(EmotionBucket, &VoiceAnchorClip)> {
        if let Some(clip) = self.anchors.get(&emotion) {
            return Some((emotion, clip));
        }
        let fallbacks: &[EmotionBucket] = match emotion {
            EmotionBucket::Anger => &[EmotionBucket::Tense, EmotionBucket::Fear],
            EmotionBucket::Fear => &[EmotionBucket::Tense],
            EmotionBucket::Ominous => &[EmotionBucket::Tense, EmotionBucket::Sad],
            EmotionBucket::Sad => &[EmotionBucket::Ominous],
            EmotionBucket::Cold => &[EmotionBucket::Ominous],
            _ => &[],
        };
        for &fb in fallbacks {
            if let Some(clip) = self.anchors.get(&fb) {
                return Some((fb, clip));
            }
        }
        if let Some(clip) = self.anchors.get(&EmotionBucket::Neutral) {
            return Some((EmotionBucket::Neutral, clip));
        }
        self.anchors
            .iter()
            .next()
            .map(|(&bucket, clip)| (bucket, clip))
    }
}

/// Serializable voice casting manifest (`voices.json`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct VoiceLibrary {
    pub personas: HashMap<String, PersonaVoiceSpec>,
}

impl VoiceLibrary {
    pub fn load(path: &Path) -> Result<Self> {
        let data = fs::read_to_string(path)
            .with_context(|| format!("Failed to read voice library at {}", path.display()))?;
        let lib: Self = serde_json::from_str(&data)
            .with_context(|| format!("Failed to parse voice library JSON at {}", path.display()))?;
        Ok(lib)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let json = serde_json::to_string_pretty(self)?;
        fs::write(path, format!("{json}\n"))
            .with_context(|| format!("Failed to write voice library to {}", path.display()))?;
        Ok(())
    }

    pub fn get(&self, voice_id: &str) -> Result<&PersonaVoiceSpec> {
        self.personas
            .get(voice_id)
            .ok_or_else(|| anyhow::anyhow!("Voice persona '{voice_id}' not found in voice library"))
    }

    pub fn get_mut(&mut self, voice_id: &str) -> Result<&mut PersonaVoiceSpec> {
        self.personas
            .get_mut(voice_id)
            .ok_or_else(|| anyhow::anyhow!("Voice persona '{voice_id}' not found in voice library"))
    }

    pub fn upsert(&mut self, spec: PersonaVoiceSpec) {
        self.personas.insert(spec.id.clone(), spec);
    }

    /// Resolve a clip path against an optional manifest base directory.
    pub fn resolve_wav_path(base_dir: Option<&Path>, wav_path: &Path) -> PathBuf {
        if wav_path.is_absolute() {
            wav_path.to_path_buf()
        } else if let Some(base) = base_dir {
            base.join(wav_path)
        } else {
            wav_path.to_path_buf()
        }
    }

    /// Starter French audiobook voice cast tailored for testing on *La Guerre des Mondes*
    /// and classic/hard sci-fi narration.
    pub fn starter_french_audiobook() -> Self {
        let mut lib = Self::default();
        lib.upsert(PersonaVoiceSpec {
            id: "narrator".into(),
            display_name: "Narrateur Principal".into(),
            voice_description: "A 42-year-old native Metropolitan French male literary audiobook narrator from France, pure Parisian French pronunciation with zero English or foreign accent, warm resonant baritone, crisp studio diction, poised storytelling delivery".into(),
            custom_speaker: Some(CustomSpeakerId::Ryan),
            default_seed: 101,
            default_temperature: 0.70,
            anchors: HashMap::new(),
        });
        lib.upsert(PersonaVoiceSpec {
            id: "ogilvy".into(),
            display_name: "Ogilvy (Astronome)".into(),
            voice_description: "A 55-year-old native Metropolitan French male astronomer from France, pure standard French accent with zero English accent, slightly raspy thoughtful tenor-baritone, intellectual curiosity and expressive articulation".into(),
            custom_speaker: Some(CustomSpeakerId::Eric),
            default_seed: 202,
            default_temperature: 0.74,
            anchors: HashMap::new(),
        });
        lib.upsert(PersonaVoiceSpec {
            id: "henderson".into(),
            display_name: "Henderson (Journaliste)".into(),
            voice_description: "A 35-year-old native Metropolitan French male journalist from France, pure standard French accent with zero English accent, bright brisk baritone-tenor, pragmatic energetic cadence".into(),
            custom_speaker: Some(CustomSpeakerId::Aiden),
            default_seed: 303,
            default_temperature: 0.76,
            anchors: HashMap::new(),
        });
        lib.upsert(PersonaVoiceSpec {
            id: "narrator_female".into(),
            display_name: "Narratrice SF".into(),
            voice_description: "A 38-year-old native Metropolitan French female audiobook narrator from France, pure standard French accent with zero English accent, expressive clear alto voice, natural warmth, poised storytelling delivery".into(),
            custom_speaker: Some(CustomSpeakerId::Serena),
            default_seed: 404,
            default_temperature: 0.70,
            anchors: HashMap::new(),
        });
        lib.upsert(PersonaVoiceSpec {
            id: "ai_entity".into(),
            display_name: "Entité IA / Synthétique".into(),
            voice_description: "An androgynous native Metropolitan French voice from France, pure standard French accent with zero English accent, smooth crystal-clear timbre, precise diction, cool analytical detachment".into(),
            custom_speaker: Some(CustomSpeakerId::Vivian),
            default_seed: 505,
            default_temperature: 0.65,
            anchors: HashMap::new(),
        });
        lib
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn starter_library_roundtrips_json_and_resolves_fallback_anchors() {
        let mut lib = VoiceLibrary::starter_french_audiobook();
        assert!(lib.get("narrator").is_ok());
        assert!(lib.get("ogilvy").is_ok());

        lib.get_mut("narrator").unwrap().anchors.insert(
            EmotionBucket::Neutral,
            VoiceAnchorClip {
                wav_path: PathBuf::from("narrator/neutral.wav"),
                ref_text: Some("Bonjour le monde.".into()),
            },
        );

        // Missing Fear bucket cleanly falls back to Neutral anchor when no Tense exists.
        let (resolved_bucket, clip) = lib
            .get("narrator")
            .unwrap()
            .resolve_anchor(EmotionBucket::Fear)
            .expect("neutral fallback");
        assert_eq!(resolved_bucket, EmotionBucket::Neutral);
        assert_eq!(clip.wav_path, PathBuf::from("narrator/neutral.wav"));

        // When Tense exists, missing Anger resolves semantically to Tense instead of flat Neutral.
        lib.get_mut("narrator").unwrap().anchors.insert(
            EmotionBucket::Tense,
            VoiceAnchorClip {
                wav_path: PathBuf::from("narrator/tense.wav"),
                ref_text: Some("Attention !".into()),
            },
        );
        let (anger_bucket, anger_clip) = lib
            .get("narrator")
            .unwrap()
            .resolve_anchor(EmotionBucket::Anger)
            .expect("tense semantic fallback");
        assert_eq!(anger_bucket, EmotionBucket::Tense);
        assert_eq!(anger_clip.wav_path, PathBuf::from("narrator/tense.wav"));

        let json = serde_json::to_string(&lib).unwrap();
        let decoded: VoiceLibrary = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded.personas.len(), lib.personas.len());
    }
}
