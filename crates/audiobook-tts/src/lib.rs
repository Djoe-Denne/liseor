//! # audiobook-tts
//!
//! Modular Rust TTS layer built on top of `TrevorS/qwen3-tts-rs` (`candle` CUDA/CPU) for
//! expressive multi-character French audiobook synthesis:
//!
//! - [`VoiceDesignEngine`] — synthesize novel French voices from character descriptions and
//!   bootstrap emotional anchor banks (`VoiceDesign` 1.7B).
//! - [`CustomVoiceEngine`] — preset speakers steered by natural-language emotional/pacing
//!   `instruct` directives (`CustomVoice` 1.7B/0.6B).
//! - [`VoiceCloneEngine`] — long-form voice-locked ICL / x-vector cloning with cached
//!   `VoiceClonePrompt`s per `(persona, emotion)` (`Base` 1.7B/0.6B).
//! - [`VoiceLibrary`] & [`DeliveryDirective`] — DAG-ready voice casting & acting contracts.
//! - [`postprocess`] — silence trimming, RMS loudness matching, internal-monologue FX, and
//!   pause-accurate clause stitching.

pub mod custom_voice;
pub mod emotion;
pub mod postprocess;
pub mod tonic_stress;
pub mod voice_clone;
pub mod voice_design;
pub mod voice_registry;

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
pub use qwen3_tts::{
    AudioBuffer, Language, ModelType, QuantizeMode, Qwen3TTS, SynthesisOptions, SynthesisTiming,
};
use serde::{Deserialize, Serialize};

pub use custom_voice::{CustomVoiceEngine, DEFAULT_CUSTOM_VOICE_MODEL_ID};
pub use emotion::{DeliveryDirective, EmotionBucket, Pacing, SegmentKind};
pub use postprocess::{stitch_clauses, StitchedClause};
pub use tonic_stress::{
    apply_tonic_emphases_to_clip, elongate_tonic_vowel_td_psola, find_french_tonic_vowel,
    FrenchTonicVowel, TonicEmphasisTarget, TonicStretchReport,
};
pub use voice_clone::{VoiceCloneEngine, DEFAULT_VOICE_CLONE_MODEL_ID};
pub use voice_design::{VoiceDesignEngine, DEFAULT_VOICE_DESIGN_MODEL_ID};
pub use voice_registry::{CustomSpeakerId, PersonaVoiceSpec, VoiceAnchorClip, VoiceLibrary};

/// Where to load a Qwen3-TTS checkpoint from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelSource {
    /// Local directory containing `model.safetensors`, `config.json`, `speech_tokenizer/`, etc.
    LocalDir {
        model_dir: PathBuf,
        tokenizer_dir: Option<PathBuf>,
    },
    /// Download (or reuse local HuggingFace Hub cache) by repo ID (requires `hub` feature).
    HuggingFace { repo_id: String },
}

impl ModelSource {
    pub fn local(model_dir: impl Into<PathBuf>) -> Self {
        Self::LocalDir {
            model_dir: model_dir.into(),
            tokenizer_dir: None,
        }
    }

    pub fn huggingface(repo_id: impl Into<String>) -> Self {
        Self::HuggingFace {
            repo_id: repo_id.into(),
        }
    }
}

/// Reusable sampling & generation controls.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SynthesisConfig {
    pub temperature: Option<f64>,
    pub top_k: usize,
    pub top_p: f64,
    pub repetition_penalty: f64,
    pub max_frames: usize,
    pub seed: Option<u64>,
    /// Optional override for residual RVQ `CodePredictor` (`subtalker`) sampling temperature
    /// (`None` preserves the vendored official default `0.9`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subtalker_temperature: Option<f64>,
}

impl Default for SynthesisConfig {
    fn default() -> Self {
        Self {
            temperature: None,
            top_k: 50,
            top_p: 0.9,
            repetition_penalty: 1.05,
            max_frames: 1024,
            seed: None,
            subtalker_temperature: None,
        }
    }
}

impl SynthesisConfig {
    pub fn into_qwen_options(self) -> SynthesisOptions {
        let mut opts = SynthesisOptions {
            max_length: self.max_frames,
            temperature: self.temperature.unwrap_or(0.75),
            top_k: self.top_k,
            top_p: self.top_p,
            repetition_penalty: self.repetition_penalty,
            seed: self.seed,
            ..SynthesisOptions::default()
        };
        if let Some(st) = self.subtalker_temperature {
            opts.subtalker.dosample = true;
            opts.subtalker.temperature = st.clamp(0.1, 1.5);
        }
        opts
    }
}

/// Output of a single TTS synthesis call with timing and Real-Time Factor metrics.
#[derive(Debug, Clone)]
pub struct SynthesizedClip {
    pub audio: AudioBuffer,
    pub timing: SynthesisTiming,
    pub wall_ms: f64,
    pub duration_secs: f64,
    /// Real-Time Factor (`wall_secs / audio_duration_secs`; `< 1.0` = faster than real time).
    pub rtf: f64,
    pub used_instruct: Option<String>,
}

impl SynthesizedClip {
    pub(crate) fn from_parts(
        audio: AudioBuffer,
        timing: SynthesisTiming,
        wall_ms: f64,
        used_instruct: Option<String>,
    ) -> Self {
        let duration_secs = audio.duration() as f64;
        let rtf = if duration_secs > 1e-6 {
            (wall_ms / 1000.0) / duration_secs
        } else {
            0.0
        };
        Self {
            audio,
            timing,
            wall_ms,
            duration_secs,
            rtf,
            used_instruct,
        }
    }

    pub fn save_wav(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        self.audio
            .save(path)
            .with_context(|| format!("Failed to save WAV file to {}", path.display()))
    }
}

/// Shared loader converting a [`ModelSource`] + device string (`"auto"`, `"cuda"`, `"cpu"`)
/// into an initialized [`Qwen3TTS`] instance.
pub(crate) fn load_qwen3_model(source: &ModelSource, device_spec: &str) -> Result<Qwen3TTS> {
    load_qwen3_model_quantized(source, device_spec, QuantizeMode::None)
}

pub(crate) fn load_qwen3_model_quantized(
    source: &ModelSource,
    device_spec: &str,
    quantize: QuantizeMode,
) -> Result<Qwen3TTS> {
    let device = qwen3_tts::parse_device(device_spec)?;
    tracing::info!(
        "Target device: {} (quantize={})",
        qwen3_tts::device_info(&device),
        quantize.as_str()
    );
    let free_before = qwen3_tts::cuda_memory_info(&device).map(|(f, _)| f);
    let t0 = std::time::Instant::now();

    let model = match source {
        ModelSource::LocalDir {
            model_dir,
            tokenizer_dir,
        } => {
            let model_str = model_dir.to_string_lossy();
            let tok_str = tokenizer_dir.as_ref().map(|p| p.to_string_lossy());
            Qwen3TTS::from_pretrained_quantized(&model_str, tok_str.as_deref(), device, quantize)?
        }
        ModelSource::HuggingFace { repo_id } => {
            #[cfg(feature = "hub")]
            {
                let paths = qwen3_tts::ModelPaths::download(Some(repo_id))?;
                if quantize != QuantizeMode::None {
                    let dir = paths
                        .model_weights
                        .parent()
                        .context("Downloaded model path has no parent directory")?;
                    Qwen3TTS::from_pretrained_quantized(
                        &dir.to_string_lossy(),
                        None,
                        device,
                        quantize,
                    )?
                } else {
                    Qwen3TTS::from_paths(&paths, device)?
                }
            }
            #[cfg(not(feature = "hub"))]
            {
                let _ = repo_id;
                anyhow::bail!(
                    "HuggingFace downloads require the `hub` feature (enabled by default)."
                )
            }
        }
    };
    if let Some((free_b, total_b)) = qwen3_tts::cuda_memory_info(model.device()) {
        let delta_mb = free_before
            .map(|fb| (fb as i64 - free_b as i64) as f64 / (1024.0 * 1024.0))
            .unwrap_or(0.0);
        println!(
            "Qwen3-TTS loaded (quantize={}) in {:.2}s | VRAM delta={:+.0} MiB (free={:.2} / {:.2} GiB)",
            quantize.as_str(),
            t0.elapsed().as_secs_f64(),
            delta_mb,
            free_b as f64 / (1024.0 * 1024.0 * 1024.0),
            total_b as f64 / (1024.0 * 1024.0 * 1024.0)
        );
    }
    Ok(model)
}
