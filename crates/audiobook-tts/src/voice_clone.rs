//! `VoiceCloneEngine` — long-form voice-locked synthesis powered by `Qwen3-TTS-12Hz-1.7B-Base`
//! (or `0.6B-Base`) with per-`(persona, emotion)` cached `VoiceClonePrompt`s.

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result};
use qwen3_tts::{AudioBuffer, Language, QuantizeMode, Qwen3TTS, VoiceClonePrompt};

use crate::emotion::EmotionBucket;
use crate::postprocess::time_scale_wsola;
use crate::voice_registry::{PersonaVoiceSpec, VoiceLibrary};
use crate::{load_qwen3_model_quantized, ModelSource, SynthesisConfig, SynthesizedClip};

/// Default HuggingFace repo ID for 1.7B Base (voice cloning).
pub const DEFAULT_VOICE_CLONE_MODEL_ID: &str = "Qwen/Qwen3-TTS-12Hz-1.7B-Base";

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct PromptCacheKey {
    persona_id: String,
    emotion: EmotionBucket,
    icl: bool,
    /// Quantized WSOLA pace multiplier applied to the ICL reference anchor (`880` = 0.88x slow,
    /// `1000` = 1.00x native, `1120` = 1.12x brisk).
    pace_milli: u16,
}

/// Quantize a continuous English-derived pace ratio into 5 clean cached WSOLA anchor tiers
/// (`0.88x` / `0.94x` / `1.00x` / `1.06x` / `1.12x`) so Qwen3-TTS generates at the target
/// speaking rate with zero DSP applied to the final output.
pub fn quantize_icl_pace(pace_multiplier: f32) -> (u16, f32) {
    if pace_multiplier <= 0.90 {
        (880, 0.88)
    } else if pace_multiplier <= 0.96 {
        (940, 0.94)
    } else if pace_multiplier >= 1.10 {
        (1120, 1.12)
    } else if pace_multiplier >= 1.04 {
        (1060, 1.06)
    } else {
        (1000, 1.00)
    }
}

/// High-level wrapper for Qwen3-TTS `Base` ICL / x-vector voice cloning with prompt caching.
pub struct VoiceCloneEngine {
    model: Qwen3TTS,
    prompt_cache: HashMap<PromptCacheKey, VoiceClonePrompt>,
}

impl VoiceCloneEngine {
    /// Load a `Base` checkpoint (with ECAPA-TDNN speaker encoder) from disk or HuggingFace Hub.
    pub fn load(source: &ModelSource, device_spec: &str) -> Result<Self> {
        Self::load_quantized(source, device_spec, QuantizeMode::None)
    }

    /// Load a `Base` checkpoint with optional on-the-fly quantization (`Q8_0` / `Q4K`).
    pub fn load_quantized(
        source: &ModelSource,
        device_spec: &str,
        quantize: QuantizeMode,
    ) -> Result<Self> {
        let model = load_qwen3_model_quantized(source, device_spec, quantize)?;
        if !model.supports_voice_cloning() {
            anyhow::bail!(
                "VoiceCloneEngine requires a Base checkpoint with a speaker encoder (e.g. '{}').",
                DEFAULT_VOICE_CLONE_MODEL_ID
            );
        }
        Ok(Self {
            model,
            prompt_cache: HashMap::new(),
        })
    }

    /// Synthesize text using a persona's emotional anchor bank at native anchor pace (`1.0x`).
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_persona(
        &mut self,
        text: &str,
        persona: &PersonaVoiceSpec,
        requested_emotion: EmotionBucket,
        library_base_dir: Option<&Path>,
        language: Language,
        use_icl: bool,
        config: SynthesisConfig,
    ) -> Result<SynthesizedClip> {
        self.synthesize_persona_paced(
            text,
            persona,
            requested_emotion,
            library_base_dir,
            language,
            use_icl,
            1.0,
            config,
        )
    }

    /// Synthesize text using a persona's emotional anchor bank with optional WSOLA pace
    /// conditioning (`pace_multiplier`: `<1.0` slower/deliberate, `>1.0` brisker) applied ONLY
    /// to the cached ICL reference prompt so output speech remains 100% pure neural vocoder audio.
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_persona_paced(
        &mut self,
        text: &str,
        persona: &PersonaVoiceSpec,
        requested_emotion: EmotionBucket,
        library_base_dir: Option<&Path>,
        language: Language,
        use_icl: bool,
        pace_multiplier: f32,
        mut config: SynthesisConfig,
    ) -> Result<SynthesizedClip> {
        let (resolved_emotion, anchor) = persona
            .resolve_anchor(requested_emotion)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Persona '{}' has no reference audio anchors registered. Run `build-bank` or add WAV clips first.",
                    persona.id
                )
            })?;

        let icl_active = use_icl && anchor.ref_text.is_some() && self.model.has_speech_encoder();
        let (pace_milli, pace_factor) = if icl_active {
            quantize_icl_pace(pace_multiplier)
        } else {
            (1000, 1.0)
        };
        let cache_key = PromptCacheKey {
            persona_id: persona.id.clone(),
            emotion: resolved_emotion,
            icl: icl_active,
            pace_milli,
        };

        if !self.prompt_cache.contains_key(&cache_key) {
            let wav_path = VoiceLibrary::resolve_wav_path(library_base_dir, &anchor.wav_path);
            let mut ref_audio = AudioBuffer::load(&wav_path).with_context(|| {
                format!(
                    "Failed to load reference anchor WAV for '{}': {}",
                    persona.id,
                    wav_path.display()
                )
            })?;
            if pace_milli != 1000 {
                let scaled =
                    time_scale_wsola(&ref_audio.samples, ref_audio.sample_rate, pace_factor);
                tracing::info!(
                    "WSOLA ICL anchor conditioning: {}:{}:pace={:.2}x ({:.2}s -> {:.2}s)",
                    persona.id,
                    resolved_emotion.as_str(),
                    pace_factor,
                    ref_audio.duration(),
                    scaled.len() as f32 / ref_audio.sample_rate.max(1) as f32
                );
                ref_audio = AudioBuffer::new(scaled, ref_audio.sample_rate);
            }
            let ref_text = if icl_active {
                anchor.ref_text.as_deref()
            } else {
                None
            };
            let prompt = self.model.create_voice_clone_prompt(&ref_audio, ref_text)?;
            self.prompt_cache.insert(cache_key.clone(), prompt);
        }

        if config.seed.is_none() {
            config.seed = Some(persona.default_seed);
        }
        if config.temperature.is_none() {
            config.temperature = Some(persona.default_temperature);
        }

        let prompt = self
            .prompt_cache
            .get(&cache_key)
            .expect("prompt just inserted into cache");
        let t0 = Instant::now();
        let (audio, timing) = self.model.synthesize_voice_clone_with_timing(
            text,
            prompt,
            language,
            Some(config.into_qwen_options()),
        )?;
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;

        Ok(SynthesizedClip::from_parts(
            audio,
            timing,
            wall_ms,
            Some(format!(
                "clone:{}:{}:{}:p{:.2}",
                persona.id,
                resolved_emotion.as_str(),
                if icl_active { "icl" } else { "xvec" },
                pace_factor
            )),
        ))
    }

    /// Direct one-off voice clone from an arbitrary reference WAV file.
    pub fn synthesize_from_wav(
        &self,
        text: &str,
        ref_wav: &Path,
        ref_text: Option<&str>,
        language: Language,
        config: SynthesisConfig,
    ) -> Result<SynthesizedClip> {
        let ref_audio = AudioBuffer::load(ref_wav)
            .with_context(|| format!("Failed to load reference WAV {}", ref_wav.display()))?;
        let prompt = self.model.create_voice_clone_prompt(&ref_audio, ref_text)?;
        let t0 = Instant::now();
        let (audio, timing) = self.model.synthesize_voice_clone_with_timing(
            text,
            &prompt,
            language,
            Some(config.into_qwen_options()),
        )?;
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(SynthesizedClip::from_parts(
            audio,
            timing,
            wall_ms,
            Some(format!("clone_wav:{}", ref_wav.display())),
        ))
    }

    pub fn cached_prompt_count(&self) -> usize {
        self.prompt_cache.len()
    }

    pub fn clear_cache(&mut self) {
        self.prompt_cache.clear();
    }

    pub fn inner(&self) -> &Qwen3TTS {
        &self.model
    }
}
