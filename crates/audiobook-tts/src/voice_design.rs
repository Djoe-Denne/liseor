//! `VoiceDesignEngine` — persona-to-voice generation and emotional anchor-bank bootstrapping
//! powered by `Qwen3-TTS-12Hz-1.7B-VoiceDesign`.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use qwen3_tts::{AudioBuffer, Language, ModelType, Qwen3TTS};

use crate::emotion::{DeliveryDirective, EmotionBucket, SegmentKind};
use crate::postprocess::{apply_edge_fades, normalize_rms_db, trim_silence};
use crate::voice_registry::{PersonaVoiceSpec, VoiceAnchorClip};
use crate::{load_qwen3_model, ModelSource, SynthesisConfig, SynthesizedClip};

/// Default HuggingFace repo ID for 1.7B VoiceDesign.
pub const DEFAULT_VOICE_DESIGN_MODEL_ID: &str = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign";

/// High-level wrapper for Qwen3-TTS `VoiceDesign` synthesis and anchor-bank creation.
pub struct VoiceDesignEngine {
    model: Qwen3TTS,
}

impl VoiceDesignEngine {
    /// Load a `VoiceDesign` model from a local directory or HuggingFace Hub.
    pub fn load(source: &ModelSource, device_spec: &str) -> Result<Self> {
        let model = load_qwen3_model(source, device_spec)?;
        if let Some(mt) = model.model_type() {
            if *mt != ModelType::VoiceDesign {
                anyhow::bail!(
                    "VoiceDesignEngine expects a VoiceDesign checkpoint, but loaded {:?}. \
                     Use '{}' or a matching local directory.",
                    mt,
                    DEFAULT_VOICE_DESIGN_MODEL_ID
                );
            }
        }
        Ok(Self { model })
    }

    /// Synthesize text conditioned on a character persona + delivery directive.
    pub fn synthesize(
        &self,
        text: &str,
        persona: &PersonaVoiceSpec,
        directive: &DeliveryDirective,
        language: Language,
        mut config: SynthesisConfig,
    ) -> Result<SynthesizedClip> {
        if config.seed.is_none() {
            config.seed = Some(persona.default_seed);
        }
        if config.temperature.is_none() {
            config.temperature = Some(persona.default_temperature);
        }
        let instruct = directive.to_voice_design_instruct(persona);
        self.synthesize_raw(text, &instruct, language, config)
    }

    /// Direct synthesis using an arbitrary natural-language voice description prompt.
    pub fn synthesize_raw(
        &self,
        text: &str,
        instruct: &str,
        language: Language,
        config: SynthesisConfig,
    ) -> Result<SynthesizedClip> {
        let t0 = Instant::now();
        let (audio, timing) = self.model.synthesize_voice_design_with_timing(
            text,
            instruct,
            language,
            Some(config.into_qwen_options()),
        )?;
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(SynthesizedClip::from_parts(
            audio,
            timing,
            wall_ms,
            Some(instruct.to_string()),
        ))
    }

    /// Bootstrap an emotional anchor bank (`<out_dir>/<persona.id>/<emotion>.wav`) using
    /// `VoiceDesign`, then register each mastered clip in `persona.anchors` so `VoiceCloneEngine`
    /// (`1.7B-Base`) can lock that voice identity across an entire 40-hour audiobook.
    ///
    /// Returns the list of `(EmotionBucket, saved_wav_path, rtf)` entries generated.
    pub fn build_anchor_bank(
        &self,
        persona: &mut PersonaVoiceSpec,
        emotions: &[EmotionBucket],
        out_dir: &Path,
        manifest_base_dir: Option<&Path>,
        language: Language,
        config: SynthesisConfig,
    ) -> Result<Vec<(EmotionBucket, PathBuf, f64)>> {
        let persona_dir = out_dir.join(&persona.id);
        fs::create_dir_all(&persona_dir).with_context(|| {
            format!(
                "Failed to create persona anchor directory {}",
                persona_dir.display()
            )
        })?;

        let mut results = Vec::with_capacity(emotions.len());
        for (idx, &emotion) in emotions.iter().enumerate() {
            let sample_text = emotion.french_anchor_sentence();
            let directive = DeliveryDirective::new(emotion)
                .with_segment_kind(if emotion == EmotionBucket::Whisper {
                    SegmentKind::InternalMonologue
                } else {
                    SegmentKind::Dialogue
                })
                .with_intensity(if emotion == EmotionBucket::Neutral {
                    0.45
                } else {
                    0.80
                });

            let base_seed = config
                .seed
                .unwrap_or_else(|| persona.default_seed.wrapping_add(idx as u64));

            // Guard against missed-EOS runaway frames (e.g. quiet whisper tails):
            // cap anchor length to 200 frames (~16s) and retry up to 3 seeds if an
            // anchor hits the frame ceiling or falls outside [2.5s, 13.5s].
            const ANCHOR_MAX_FRAMES: usize = 200;
            const MIN_ANCHOR_SECS: f64 = 2.5;
            const MAX_ANCHOR_SECS: f64 = 13.5;
            const MAX_ATTEMPTS: u64 = 3;

            let mut best_clip: Option<SynthesizedClip> = None;
            for attempt in 0..MAX_ATTEMPTS {
                let mut clip_cfg = config;
                clip_cfg.seed = Some(base_seed.wrapping_add(attempt * 97));
                clip_cfg.max_frames = clip_cfg.max_frames.min(ANCHOR_MAX_FRAMES);

                let candidate =
                    self.synthesize(sample_text, persona, &directive, language, clip_cfg)?;
                let hit_ceiling = candidate.timing.generation_frames + 2 >= ANCHOR_MAX_FRAMES;
                let in_window = candidate.duration_secs >= MIN_ANCHOR_SECS
                    && candidate.duration_secs <= MAX_ANCHOR_SECS;

                if !hit_ceiling && in_window {
                    best_clip = Some(candidate);
                    break;
                }
                tracing::warn!(
                    "Anchor {}/{} attempt {} out of target window (dur={:.2}s, frames={}), retrying...",
                    persona.id,
                    emotion.as_str(),
                    attempt + 1,
                    candidate.duration_secs,
                    candidate.timing.generation_frames
                );
                best_clip = Some(candidate);
            }
            let clip = best_clip.expect("MAX_ATTEMPTS >= 1");
            let trimmed = trim_silence(&clip.audio.samples, clip.audio.sample_rate, -42.0, 50);
            let mut mastered = normalize_rms_db(&trimmed, -20.0, -1.0);
            apply_edge_fades(&mut mastered, clip.audio.sample_rate, 6);
            let buf = AudioBuffer::new(mastered, clip.audio.sample_rate);

            let wav_path = persona_dir.join(format!("{}.wav", emotion.as_str()));
            buf.save(&wav_path)
                .with_context(|| format!("Failed to save anchor WAV {}", wav_path.display()))?;

            let stored_path = manifest_base_dir
                .and_then(|base| wav_path.strip_prefix(base).ok())
                .map(Path::to_path_buf)
                .unwrap_or_else(|| wav_path.clone());

            persona.anchors.insert(
                emotion,
                VoiceAnchorClip {
                    wav_path: stored_path,
                    ref_text: Some(sample_text.to_string()),
                },
            );

            results.push((emotion, wav_path, clip.rtf));
        }

        Ok(results)
    }

    pub fn inner(&self) -> &Qwen3TTS {
        &self.model
    }
}
