//! `CustomVoiceEngine` — preset speakers with natural-language emotional/style `instruct`
//! powered by `Qwen3-TTS-12Hz-1.7B-CustomVoice` (or `0.6B-CustomVoice`).

use std::time::Instant;

use anyhow::Result;
use qwen3_tts::{Language, ModelType, Qwen3TTS, Speaker};

use crate::emotion::DeliveryDirective;
use crate::voice_registry::{CustomSpeakerId, PersonaVoiceSpec};
use crate::{load_qwen3_model, ModelSource, SynthesisConfig, SynthesizedClip};

/// Default HuggingFace repo ID for 1.7B CustomVoice (supports `instruct`).
pub const DEFAULT_CUSTOM_VOICE_MODEL_ID: &str = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice";

/// High-level wrapper for Qwen3-TTS `CustomVoice` synthesis with emotional direction.
pub struct CustomVoiceEngine {
    model: Qwen3TTS,
}

impl CustomVoiceEngine {
    /// Load a `CustomVoice` model from a local directory or HuggingFace Hub.
    pub fn load(source: &ModelSource, device_spec: &str) -> Result<Self> {
        let model = load_qwen3_model(source, device_spec)?;
        if let Some(mt) = model.model_type() {
            if *mt != ModelType::CustomVoice {
                anyhow::bail!(
                    "CustomVoiceEngine expects a CustomVoice checkpoint, but loaded {:?}. \
                     Use '{}' or a matching local directory.",
                    mt,
                    DEFAULT_CUSTOM_VOICE_MODEL_ID
                );
            }
        }
        Ok(Self { model })
    }

    /// Synthesize text with an explicit built-in speaker and optional delivery directive.
    pub fn synthesize(
        &self,
        text: &str,
        speaker: CustomSpeakerId,
        language: Language,
        directive: Option<&DeliveryDirective>,
        config: SynthesisConfig,
    ) -> Result<SynthesizedClip> {
        let instruct = directive.map(DeliveryDirective::to_custom_voice_instruct);
        self.synthesize_raw(text, speaker, language, instruct.as_deref(), config)
    }

    /// Synthesize text for a `PersonaVoiceSpec` using its mapped `custom_speaker` (defaults to `Ryan`).
    pub fn synthesize_persona(
        &self,
        text: &str,
        persona: &PersonaVoiceSpec,
        language: Language,
        directive: Option<&DeliveryDirective>,
        mut config: SynthesisConfig,
    ) -> Result<SynthesizedClip> {
        let speaker = persona.custom_speaker.unwrap_or(CustomSpeakerId::Ryan);
        if config.seed.is_none() {
            config.seed = Some(persona.default_seed);
        }
        if config.temperature.is_none() {
            config.temperature = Some(persona.default_temperature);
        }
        self.synthesize(text, speaker, language, directive, config)
    }

    /// Low-level synthesis with an arbitrary raw `instruct` string.
    pub fn synthesize_raw(
        &self,
        text: &str,
        speaker: CustomSpeakerId,
        language: Language,
        instruct: Option<&str>,
        config: SynthesisConfig,
    ) -> Result<SynthesizedClip> {
        let qwen_speaker: Speaker = speaker.into();
        let t0 = Instant::now();
        let (audio, timing) = self.model.synthesize_custom_voice_with_instruct_timing(
            text,
            qwen_speaker,
            language,
            instruct,
            Some(config.into_qwen_options()),
        )?;
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(SynthesizedClip::from_parts(
            audio,
            timing,
            wall_ms,
            instruct.map(ToOwned::to_owned),
        ))
    }

    pub fn inner(&self) -> &Qwen3TTS {
        &self.model
    }
}
