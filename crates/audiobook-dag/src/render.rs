//! Brick #5: End-to-End `ChapterDag -> Qwen3-TTS VoiceDesign` expressive French audiobook renderer.
//!
//! Features:
//! - Automatic character voice casting from `ChapterDag.characters[*].voice_design_hint` merged
//!   with an optional curated `VoiceLibrary` (`voices.json`), enforcing pure Metropolitan French
//!   pronunciation (zero English accent) across all characters.
//! - French literary typography sanitization (`--` -> ` — `, `.....` -> `...`, stray italics).
//! - Per-node checkpointed WAV caching (`nodes/node_XXXX.wav`) for instant resumption and
//!   selective node re-rendering.
//! - Adaptive duration & EOS runaway guard (char-rate `max_frames` + `[min_secs..max_secs]`
//!   validation + up to 3 deterministic seed retries).
//! - Studio mastering & transition-aware stitching (dynamic loudness per emotion/role,
//!   internal-monologue HPF intimacy FX, 8 ms cosine edge fades, and calibrated pauses blended
//!   with measured English audiobook prosody).

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use audiobook_align::{tokenize_french_words, ProjectedWordEmphasis};
use audiobook_prosody::{hz_to_semitones, segment_pitch_guard_metrics, AcousticEnergyHint};
use audiobook_tts::postprocess::{
    apply_adaptive_eos_tail_decay, apply_asymmetric_cosine_fades, apply_edge_fades,
    apply_internal_monologue_fx, apply_parenthetical_aside_window, apply_soft_noise_expander,
    apply_split_band_deesser, apply_vocoder_defizz_lpf, mix_studio_room_tone, normalize_rms_db,
    trim_silence, trim_silence_asymmetric,
};
use audiobook_tts::{
    apply_tonic_emphases_to_clip, AudioBuffer, EmotionBucket, Language, Pacing, PersonaVoiceSpec,
    SegmentKind, SynthesisConfig, TonicEmphasisTarget, VoiceCloneEngine, VoiceDesignEngine,
    VoiceLibrary,
};
use serde::{Deserialize, Serialize};

use crate::anchor_qc::validate_anchor_bank;
use crate::character_sheet::{
    resolve_vocal_direction, AgeBand, BaseCadence, BookCastBible, CharacterGender, SocialPosture,
    VocalPlacement,
};
use crate::enrich::ensure_native_french_voice_prompt;
use crate::micropause_ml::{inject_ml_micropauses, InjectedMicroPause, MicroPauseConfig};
use crate::normalize_fr::PronunciationGlossary;
use crate::reconcile::emotion_arousal_level;
use crate::schema::{ChapterDag, DagEdge, DeliveryNode, GenderHint, TransitionKind};

/// Voice mastering preset controlling high-frequency filtering and noise gating.
///
/// Separate from [`ReadingProfile`] so clean human studio voices (e.g. gravelly or airy narrators)
/// keep their natural `8-12 kHz` vocal grain (`StudioRaw`), while noisy or synthetic reference
/// voices keep aggressive vocoder de-fizzing (`DefizzClean`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum MasteringPreset {
    /// 4th-order `8.4 kHz` Butterworth defizz LPF + `-33 dBFS` split-band de-esser + `-44 dBFS`
    /// soft noise expander (ideal for synthetic/cloud anchors with high-frequency vocoder fizz).
    #[default]
    DefizzClean,
    /// Preserves full `8-12 kHz` natural studio vocal grain and organic breath tails; applies
    /// only a gentle `-24 dBFS` safety de-esser above `4.8 kHz` for extreme sibilant spikes.
    StudioRaw,
}

impl MasteringPreset {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::DefizzClean => "defizz-clean",
            Self::StudioRaw => "studio-raw",
        }
    }
}

impl std::str::FromStr for MasteringPreset {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "defizz-clean" | "defizz" | "clean" => Ok(Self::DefizzClean),
            "studio-raw" | "studio" | "raw" => Ok(Self::StudioRaw),
            other => anyhow::bail!(
                "Unknown mastering preset '{other}'. Expected 'defizz-clean' or 'studio-raw'."
            ),
        }
    }
}

/// High-level narrator delivery style orthogonal to voice identity (same 8 audio anchors,
/// different per-anchor thresholds, pause ceilings, block-split rules, and dynamic range).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum ReadingStyle {
    /// Sober, steady cadence: stays on the `neutral` anchor unless intensity is very high,
    /// tight pauses, narrow pitch/RMS/tempo variance, zero synthetic breaths.
    Neutral,
    /// Balanced literary audiobook default: natural beats up to `1.35 s`, moderate expressivity.
    #[default]
    Literary,
    /// Vivid dramatic performance: activates expressive anchors earlier, preserves long
    /// theatrical silences up to `2.0 s`, wider loudness/tempo/pitch range, subtle breaths.
    Theatrical,
    /// Maximum source-actor rhythm fidelity (`EN -> FR` or `FR -> FR` transfer): follows measured
    /// source pauses up to `2.2 s` and splits blocks on long intra-paragraph beats (`>= 600 ms`).
    Faithful,
}

impl ReadingStyle {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Neutral => "neutral",
            Self::Literary => "literary",
            Self::Theatrical => "theatrical",
            Self::Faithful => "faithful",
        }
    }
}

impl std::str::FromStr for ReadingStyle {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "neutral" | "sober" => Ok(Self::Neutral),
            "literary" | "balanced" | "default" => Ok(Self::Literary),
            "theatrical" | "dramatic" => Ok(Self::Theatrical),
            "faithful" | "dubbing" => Ok(Self::Faithful),
            other => anyhow::bail!(
                "Unknown reading style '{other}'. Expected 'neutral', 'literary', 'theatrical', or 'faithful'."
            ),
        }
    }
}

/// Per-anchor delivery parameters associated with one [`EmotionBucket`] inside a [`ReadingProfile`].
///
/// The underlying voice bank uses the exact same 8 WAV anchors across all profiles; each profile
/// governs when an anchor activates, how loud/wide it can get, and how much pause precedes it.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct AnchorProfileRule {
    /// Minimum block intensity required to leave `EmotionBucket::Neutral` for this anchor.
    pub min_intensity: f32,
    /// Extra loudness offset in dB added on top of the arousal baseline for this anchor.
    pub rms_offset_db: f32,
    /// Allowed `(min_med_st, max_med_st, max_p95_st)` pitch excursion vs the narrator's neutral F0.
    pub pitch_bounds_st: (f32, f32, f32),
    /// Multiplier applied to the inter-block pause before a block rendered with this anchor.
    pub pause_multiplier: f32,
}

/// Complete narrator delivery profile controlling pause budgets, block splitting, per-anchor
/// expressivity thresholds, loudness/tempo dynamics, and synthetic breaths.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReadingProfile {
    pub style: ReadingStyle,
    /// Global scale factor applied to measured source `en_pause_before_ms`.
    pub pause_scale: f32,
    /// Upper clamp (ms) for pauses before/after dialogue turn switches.
    pub max_dialogue_pause_ms: u32,
    /// Upper clamp (ms) for pauses between sentences inside the same paragraph.
    pub max_sentence_pause_ms: u32,
    /// Upper clamp (ms) for pauses at paragraph breaks.
    pub max_para_pause_ms: u32,
    /// Minimum measured source pause (ms) between two complete sentences in the same paragraph
    /// that triggers a block split (preserving the exact same anchor while honoring the silence).
    pub split_pause_threshold_ms: u32,
    /// Max ±dB continuous loudness modulation from source `en_z_rms`.
    pub rms_dynamic_range_db: f32,
    /// Lower/upper bounds for calm-narration `icl_pace_multiplier`.
    pub pace_min: f32,
    pub pace_max: f32,
    /// Minimum rising arousal jump `|ΔL|` required to insert a soft studio breath (`None` = off).
    pub breath_delta_l_threshold: Option<u8>,
    /// Air-pad silence subtracted from inter-block silence to compensate for `trim_silence_asymmetric`
    /// head+tail padding (`110 ms` preserves acoustic decay without over-crushing short pauses).
    pub air_pad_compensation_ms: u32,
}

impl Default for ReadingProfile {
    fn default() -> Self {
        Self::from_style(ReadingStyle::Literary)
    }
}

impl ReadingProfile {
    pub fn from_style(style: ReadingStyle) -> Self {
        match style {
            ReadingStyle::Neutral => Self {
                style,
                pause_scale: 0.85,
                max_dialogue_pause_ms: 580,
                max_sentence_pause_ms: 700,
                max_para_pause_ms: 950,
                split_pause_threshold_ms: 1_150,
                rms_dynamic_range_db: 1.5,
                pace_min: 0.96,
                pace_max: 1.04,
                breath_delta_l_threshold: None,
                air_pad_compensation_ms: 110,
            },
            ReadingStyle::Literary => Self {
                style,
                pause_scale: 0.95,
                max_dialogue_pause_ms: 920,
                max_sentence_pause_ms: 1_050,
                max_para_pause_ms: 1_400,
                split_pause_threshold_ms: 820,
                rms_dynamic_range_db: 2.4,
                pace_min: 0.92,
                pace_max: 1.08,
                breath_delta_l_threshold: Some(2),
                air_pad_compensation_ms: 110,
            },
            ReadingStyle::Theatrical => Self {
                style,
                pause_scale: 1.00,
                max_dialogue_pause_ms: 1_450,
                max_sentence_pause_ms: 1_350,
                max_para_pause_ms: 2_000,
                split_pause_threshold_ms: 650,
                rms_dynamic_range_db: 3.6,
                pace_min: 0.86,
                pace_max: 1.14,
                breath_delta_l_threshold: Some(1),
                air_pad_compensation_ms: 110,
            },
            ReadingStyle::Faithful => Self {
                style,
                pause_scale: 1.00,
                max_dialogue_pause_ms: 1_650,
                max_sentence_pause_ms: 1_550,
                max_para_pause_ms: 2_200,
                split_pause_threshold_ms: 600,
                rms_dynamic_range_db: 3.0,
                pace_min: 0.85,
                pace_max: 1.15,
                breath_delta_l_threshold: Some(2),
                air_pad_compensation_ms: 110,
            },
        }
    }

    /// Resolve per-anchor activation threshold, loudness offset, pitch bounds, and pause multiplier
    /// for the given emotion anchor under this reading profile.
    pub fn anchor_rule(&self, emotion: EmotionBucket, has_dialogue: bool) -> AnchorProfileRule {
        let base_bounds = block_pitch_bounds_st(emotion, has_dialogue).unwrap_or((-3.2, 1.5, 7.5));
        match self.style {
            ReadingStyle::Neutral => {
                let (min_i, rms_off, bounds) = match emotion {
                    EmotionBucket::Neutral => (0.0, 0.0, (-2.8, 1.4, 6.5)),
                    EmotionBucket::Ominous
                    | EmotionBucket::Sad
                    | EmotionBucket::Warm
                    | EmotionBucket::Ironic
                    | EmotionBucket::Cold => (0.86, 0.0, (-3.0, 1.8, 7.0)),
                    EmotionBucket::Whisper => (0.80, -0.8, (-3.2, 2.2, 7.0)),
                    EmotionBucket::Tense => (0.82, 0.2, (-2.2, 2.8, 7.5)),
                    EmotionBucket::Fear | EmotionBucket::Anger => (0.78, 0.4, (-1.0, 3.6, 8.5)),
                };
                AnchorProfileRule {
                    min_intensity: min_i,
                    rms_offset_db: rms_off,
                    pitch_bounds_st: bounds,
                    pause_multiplier: 1.0,
                }
            }
            ReadingStyle::Literary => {
                let (min_i, rms_off, pause_m) = match emotion {
                    EmotionBucket::Neutral => (0.0, 0.0, 1.0),
                    EmotionBucket::Ominous => (0.58, -0.3, 1.12),
                    EmotionBucket::Sad => (0.62, -0.4, 1.10),
                    EmotionBucket::Ironic => (0.72, 0.0, 1.00),
                    EmotionBucket::Warm | EmotionBucket::Cold => (0.65, 0.0, 1.00),
                    EmotionBucket::Whisper => (0.58, -1.2, 1.08),
                    EmotionBucket::Tense => (0.56, 0.3, 0.96),
                    EmotionBucket::Fear | EmotionBucket::Anger => (0.60, 0.6, 0.92),
                };
                AnchorProfileRule {
                    min_intensity: min_i,
                    rms_offset_db: rms_off,
                    pitch_bounds_st: base_bounds,
                    pause_multiplier: pause_m,
                }
            }
            ReadingStyle::Theatrical => {
                let (min_i, rms_off, pause_m, widen) = match emotion {
                    EmotionBucket::Neutral => (0.0, 0.0, 1.00, 1.2),
                    EmotionBucket::Ominous => (0.45, -0.8, 1.22, 1.4),
                    EmotionBucket::Sad => (0.48, -0.9, 1.20, 1.4),
                    EmotionBucket::Ironic => (0.50, 0.1, 1.08, 1.4),
                    EmotionBucket::Warm | EmotionBucket::Cold => (0.50, 0.0, 1.05, 1.2),
                    EmotionBucket::Whisper => (0.45, -2.0, 1.18, 1.4),
                    EmotionBucket::Tense => (0.45, 0.6, 0.94, 1.6),
                    EmotionBucket::Fear | EmotionBucket::Anger => (0.48, 1.0, 0.85, 2.0),
                };
                AnchorProfileRule {
                    min_intensity: min_i,
                    rms_offset_db: rms_off,
                    pitch_bounds_st: (
                        base_bounds.0 - widen,
                        base_bounds.1 + widen,
                        base_bounds.2 + widen,
                    ),
                    pause_multiplier: pause_m,
                }
            }
            ReadingStyle::Faithful => {
                let (min_i, rms_off) = match emotion {
                    EmotionBucket::Neutral => (0.0, 0.0),
                    EmotionBucket::Ominous | EmotionBucket::Sad => (0.52, -0.4),
                    EmotionBucket::Whisper => (0.52, -1.4),
                    EmotionBucket::Ironic | EmotionBucket::Warm | EmotionBucket::Cold => {
                        (0.58, 0.0)
                    }
                    EmotionBucket::Tense => (0.50, 0.4),
                    EmotionBucket::Fear | EmotionBucket::Anger => (0.54, 0.7),
                };
                AnchorProfileRule {
                    min_intensity: min_i,
                    rms_offset_db: rms_off,
                    pitch_bounds_st: (
                        base_bounds.0 - 1.0,
                        base_bounds.1 + 1.0,
                        base_bounds.2 + 1.2,
                    ),
                    pause_multiplier: 1.0,
                }
            }
        }
    }
}

/// Configuration controlling chapter audio rendering and mastering.
#[derive(Debug, Clone)]
pub struct ChapterRenderConfig {
    pub out_dir: PathBuf,
    pub output_wav_name: String,
    pub start_node: Option<usize>,
    pub end_node: Option<usize>,
    pub resume: bool,
    pub max_retries: u64,
    pub repetition_penalty: f64,
}

impl Default for ChapterRenderConfig {
    fn default() -> Self {
        Self {
            out_dir: PathBuf::from("demo_out/render"),
            output_wav_name: "chapter_fr.wav".to_string(),
            start_node: None,
            end_node: None,
            resume: true,
            max_retries: 3,
            repetition_penalty: 1.05,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RenderedNodeEntry {
    pub node_id: usize,
    pub paragraph_id: usize,
    pub speaker_id: String,
    pub segment_kind: SegmentKind,
    pub emotion: EmotionBucket,
    pub pacing: Pacing,
    pub sanitized_text: String,
    pub instruct: String,
    pub wav_path: PathBuf,
    pub cached: bool,
    pub attempts: u64,
    pub duration_secs: f64,
    pub wall_ms: f64,
    pub rtf: f64,
    pub timeline_start_ms: u64,
    pub timeline_end_ms: u64,
    pub pause_before_ms: u32,
    pub pause_after_ms: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChapterRenderManifest {
    pub output_wav: PathBuf,
    pub sample_rate: u32,
    pub total_nodes_rendered: usize,
    pub cached_nodes_reused: usize,
    pub total_audio_secs: f64,
    pub total_render_wall_secs: f64,
    pub mean_live_rtf: f64,
    pub nodes: Vec<RenderedNodeEntry>,
}

/// Sanitize & normalize French literary and Hard Sci-Fi typography (`--`, `.....`, `_word_`,
/// abbreviations, numbers, units, coordinates, Roman numerals, scientific notation) before TTS,
/// then strip decorative inline quotation marks (`“”«»"`) so scare-quoted words (e.g. `“chat”`)
/// never trigger neural TTS pronunciation glitches.
pub fn sanitize_fr_for_tts(raw: &str) -> String {
    let norm = crate::normalize_fr::normalize_fr_for_tts(raw);
    let mut stripped = String::with_capacity(norm.len());
    for ch in norm.chars() {
        if !matches!(ch, '“' | '”' | '«' | '»' | '"') {
            stripped.push(ch);
        }
    }
    stripped
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .replace(" ,", ",")
        .replace(" .", ".")
}

/// Build a complete `VoiceLibrary` for every speaking character in `dag`, merging an optional
/// user-curated `base_library` with automatic casting from `character.voice_design_hint`.
pub fn build_cast_for_dag(dag: &ChapterDag, base_library: Option<&VoiceLibrary>) -> VoiceLibrary {
    let mut cast = base_library
        .cloned()
        .unwrap_or_else(VoiceLibrary::starter_french_audiobook);

    // Guarantee native Metropolitan French accent wording on every existing persona too.
    for spec in cast.personas.values_mut() {
        spec.voice_description = ensure_native_french_voice_prompt(&spec.voice_description);
    }

    for ch in &dag.characters {
        if cast.personas.contains_key(&ch.id) {
            // If Gemini generated a richer character voice description and the persona isn't the
            // hand-tuned narrator, keep the curated starter if present, else use Gemini's hint.
            continue;
        }
        let fallback_desc = match ch.gender_hint {
            GenderHint::Female => {
                "A native Metropolitan French female audiobook voice actress from France, clear natural diction, expressive delivery"
            }
            GenderHint::Male => {
                "A native Metropolitan French male audiobook voice actor from France, clear natural diction, expressive delivery"
            }
            _ => {
                "A native Metropolitan French audiobook voice actor from France, clear natural diction, expressive delivery"
            }
        };
        let raw_desc = ch.voice_design_hint.as_deref().unwrap_or(fallback_desc);
        let seed = deterministic_persona_seed(&ch.id);

        cast.upsert(PersonaVoiceSpec {
            id: ch.id.clone(),
            display_name: ch.canonical_name.clone(),
            voice_description: ensure_native_french_voice_prompt(raw_desc),
            custom_speaker: None,
            default_seed: seed,
            default_temperature: 0.74,
            anchors: HashMap::new(),
        });
    }

    cast
}

/// Render all selected nodes of `dag` through `VoiceDesignEngine` with per-node WAV caching,
/// runaway-EOS protection, and studio-grade dynamic mastering + stitching.
pub fn render_chapter_dag(
    dag: &ChapterDag,
    cast: &VoiceLibrary,
    engine: &VoiceDesignEngine,
    cfg: &ChapterRenderConfig,
) -> Result<ChapterRenderManifest> {
    let t_total = Instant::now();
    let nodes_dir = cfg.out_dir.join("nodes");
    fs::create_dir_all(&nodes_dir).with_context(|| {
        format!(
            "Failed to create node cache directory {}",
            nodes_dir.display()
        )
    })?;

    // Map incoming transition kind per node_id from DAG `NextDelivery` edges.
    let mut incoming_transition: HashMap<usize, TransitionKind> = HashMap::new();
    for edge in &dag.edges {
        if let DagEdge::NextDelivery {
            to_node,
            transition,
            ..
        } = edge
        {
            incoming_transition.insert(*to_node, *transition);
        }
    }

    let start_id = cfg.start_node.unwrap_or(0);
    let end_id = cfg.end_node.unwrap_or(usize::MAX);
    let selected: Vec<&DeliveryNode> = dag
        .nodes
        .iter()
        .filter(|n| n.node_id >= start_id && n.node_id <= end_id)
        .collect();
    anyhow::ensure!(
        !selected.is_empty(),
        "No DAG nodes selected in range [{start_id}..={end_id}]"
    );

    let mut entries: Vec<RenderedNodeEntry> = Vec::with_capacity(selected.len());
    let mut stitched_samples: Vec<f32> = Vec::new();
    let mut sample_rate: u32 = 24_000;
    let mut cached_reused = 0usize;
    let mut live_wall_secs = 0.0f64;
    let mut live_audio_secs = 0.0f64;

    for (idx, node) in selected.iter().enumerate() {
        let clean_text = sanitize_fr_for_tts(&node.fr_text);
        if clean_text.is_empty() {
            continue;
        }

        let persona = cast
            .personas
            .get(&node.speaker_id)
            .or_else(|| cast.personas.get("narrator"))
            .context("Cast library missing fallback 'narrator' persona")?;
        let instruct = node.directive.to_voice_design_instruct(persona);
        let node_wav = nodes_dir.join(format!("node_{:04}.wav", node.node_id));

        let (raw_audio, cached, attempts, wall_ms, rtf) =
            if cfg.resume && node_wav.exists() && is_non_empty_file(&node_wav) {
                let buf = AudioBuffer::load(&node_wav).with_context(|| {
                    format!("Failed to load cached node WAV {}", node_wav.display())
                })?;
                cached_reused += 1;
                (buf, true, 0, 0.0, 0.0)
            } else {
                let (clip, tries) = synthesize_guarded(
                    engine,
                    &clean_text,
                    persona,
                    &instruct,
                    node.directive.pacing,
                    cfg.max_retries,
                    cfg.repetition_penalty,
                )?;
                clip.save_wav(&node_wav)?;
                live_wall_secs += clip.wall_ms / 1000.0;
                live_audio_secs += clip.duration_secs;
                (clip.audio, false, tries, clip.wall_ms, clip.rtf)
            };

        sample_rate = raw_audio.sample_rate;
        let trans = incoming_transition
            .get(&node.node_id)
            .copied()
            .unwrap_or(TransitionKind::SmoothContinuation);
        let (pause_before_ms, pause_after_ms) =
            calibrated_node_pauses(node, trans, idx == 0, idx + 1 == selected.len());

        // Studio mastering per node
        let pre_zeros = ((sample_rate as u64 * pause_before_ms as u64) / 1000) as usize;
        stitched_samples.resize(stitched_samples.len() + pre_zeros, 0.0);

        let timeline_start_ms =
            ((stitched_samples.len() as u64) * 1000) / (sample_rate as u64).max(1);

        let trimmed = trim_silence(&raw_audio.samples, sample_rate, -42.0, 35);
        let target_db = dynamic_target_rms_db(node);
        let mut mastered = normalize_rms_db(&trimmed, target_db, -1.0);
        if node.segment_kind == SegmentKind::InternalMonologue {
            mastered = apply_internal_monologue_fx(&mastered, sample_rate);
        }
        apply_edge_fades(&mut mastered, sample_rate, 8);
        let dur_secs = mastered.len() as f64 / sample_rate as f64;
        stitched_samples.extend_from_slice(&mastered);

        let timeline_end_ms =
            ((stitched_samples.len() as u64) * 1000) / (sample_rate as u64).max(1);

        let post_zeros = ((sample_rate as u64 * pause_after_ms as u64) / 1000) as usize;
        stitched_samples.resize(stitched_samples.len() + post_zeros, 0.0);

        println!(
            "  [{:02}/{:02}] N{:03} {:<11} {:<10} {:<7} | {:>5.2}s | {} | {}",
            idx + 1,
            selected.len(),
            node.node_id,
            format!("{:?}", node.segment_kind).to_ascii_lowercase(),
            node.speaker_id,
            node.directive.emotion.as_str(),
            dur_secs,
            if cached {
                "CACHED   ".to_string()
            } else {
                format!("RTF={rtf:.2} ({attempts}x)")
            },
            clean_text.chars().take(52).collect::<String>()
        );

        entries.push(RenderedNodeEntry {
            node_id: node.node_id,
            paragraph_id: node.paragraph_id,
            speaker_id: node.speaker_id.clone(),
            segment_kind: node.segment_kind,
            emotion: node.directive.emotion,
            pacing: node.directive.pacing,
            sanitized_text: clean_text,
            instruct,
            wav_path: node_wav,
            cached,
            attempts,
            duration_secs: dur_secs,
            wall_ms,
            rtf,
            timeline_start_ms,
            timeline_end_ms,
            pause_before_ms,
            pause_after_ms,
        });
    }

    let out_wav = cfg.out_dir.join(&cfg.output_wav_name);
    let final_buf = AudioBuffer::new(stitched_samples, sample_rate);
    final_buf
        .save(&out_wav)
        .with_context(|| format!("Failed to save stitched chapter WAV {}", out_wav.display()))?;

    let total_audio_secs = final_buf.duration() as f64;
    let total_render_wall_secs = t_total.elapsed().as_secs_f64();
    let mean_live_rtf = if live_audio_secs > 1e-6 {
        live_wall_secs / live_audio_secs
    } else {
        0.0
    };

    let manifest = ChapterRenderManifest {
        output_wav: out_wav,
        sample_rate,
        total_nodes_rendered: entries.len(),
        cached_nodes_reused: cached_reused,
        total_audio_secs,
        total_render_wall_secs,
        mean_live_rtf,
        nodes: entries,
    };

    let manifest_path = cfg.out_dir.join("render_manifest.json");
    fs::write(&manifest_path, serde_json::to_string_pretty(&manifest)?)?;

    Ok(manifest)
}

/// One cohesive spoken block fused for **single-narrator** audiobook performance
/// (keeps short dialogue + incises like `"Ciel ! s'écria Ogilvy,"` intact in one continuous
/// breath while preserving full DAG speaker, arousal level, emotion, pacing, and pause metadata).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SingleNarratorBlock {
    pub block_id: usize,
    pub paragraph_id: usize,
    pub node_ids: Vec<usize>,
    pub speaker_roles: Vec<String>,
    /// Primary non-narrator character ID speaking in this block (`None` for pure narration).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub primary_character_id: Option<String>,
    /// Primary addressee character ID when speaking to a known listener (`None` for narration).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub primary_addressee_id: Option<String>,
    /// Optional single-narrator character vocal sheet cue (Layers 1-3 + Glokta Rule) from `BookCastBible`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub character_vocal_cue: Option<String>,
    pub has_dialogue: bool,
    /// True when this block contains an attribution incise (e.g. `"s'écria Ogilvy,"`, `"fit Henderson"`).
    /// Under the Pro Audiobook "Throwaway" Rule, attribution blocks must NEVER be pitch-boosted
    /// or speed-compressed globally!
    #[serde(default)]
    pub has_attribution: bool,
    /// Optional explanatory parenthetical aside detected strictly inside narration
    /// (e.g. `"il avait laissé tomber son chapeau dans le trou"` inside `— ... —`), styled with
    /// Pro Rule #3 ("The Box": slightly lower pitch, quieter, slightly brisker).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parenthetical_aside: Option<String>,
    pub text: String,
    pub emotion: EmotionBucket,
    /// Ordered 4-level arousal (`0=Whisper`, `1=Neutral`, `2=Tense`, `3=Peak`).
    #[serde(default = "default_arousal_level")]
    pub arousal_level: u8,
    pub intensity: f32,
    pub pacing: Pacing,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub acting_note: Option<String>,
    pub pause_before_ms: u32,
    pub pause_after_ms: u32,
    pub is_sudden_shift: bool,
    /// True when a subtle natural inhalation breath is appropriate right before speech onset.
    #[serde(default)]
    pub insert_soft_breath: bool,
    pub target_rms_db: f32,
    /// Relative speech-only articulation rate from the English actor (`1.0` = chapter median).
    #[serde(default = "default_one_f32")]
    pub en_art_rate_ratio: f32,
    /// Longest internal dramatic pause (ms) measured in the English actor's corresponding span.
    #[serde(default)]
    pub en_max_internal_pause_ms: u64,
    /// Mean energy z-score measured from the English actor.
    #[serde(default)]
    pub en_z_rms: f32,
    /// Peak 90th-percentile pitch excursion (semitones) from the English actor.
    #[serde(default)]
    pub en_f0_p90_st: f32,
    /// WSOLA pace multiplier (`0.88` / `1.00` / `1.12`) applied to the ICL reference anchor.
    #[serde(default = "default_one_f32")]
    pub icl_pace_multiplier: f32,
    /// Per-character pitch shift in semitones (`[-2.5..=+2.5]`) derived from `BookCastBible`
    /// Layer 1–3 vocal sheets and applied strictly to the cached ICL reference anchor.
    #[serde(default)]
    pub character_pitch_shift_st: f32,
    /// Per-character baseline cadence scale (`0.94` / `1.00` / `1.06`) from `BookCastBible`.
    #[serde(default = "default_one_f32")]
    pub character_pace_scale: f32,
    /// Auditable list of prosodic micro-pauses injected by the classic ML ensemble (`micropause_ml`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ml_micropauses: Vec<InjectedMicroPause>,
    /// Projected source-language word elongations to apply strictly on the French tonic vowel nucleus.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub word_emphases: Vec<ProjectedWordEmphasis>,
}

fn default_arousal_level() -> u8 {
    1
}

fn default_one_f32() -> f32 {
    1.0
}

/// Fuse atomic DAG `DeliveryNode`s into smooth single-narrator spoken blocks following
/// Generic Rules #2 (protected syntactic boundaries) & #4 (`|ΔL|`-driven acoustic transitions):
/// - Never cuts a short dialogue exclamation from its adjacent `Attribution` incise.
/// - Never splits a single `Narration` sentence mid-comma (even across weak acoustic markers).
/// - Keeps emotionally coherent sentences grouped cleanly up to ~240 chars.
/// - Scales reset pauses proportionally to `|ΔL|` (`+180 ms * |ΔL|`) and flags subtle breaths.
pub fn build_single_narrator_blocks(
    dag: &ChapterDag,
    start_node: Option<usize>,
    end_node: Option<usize>,
) -> Vec<SingleNarratorBlock> {
    build_single_narrator_blocks_with_profile(dag, start_node, end_node, &ReadingProfile::default())
}

/// Fuse atomic DAG `DeliveryNode`s into smooth single-narrator spoken blocks parameterized by a
/// [`ReadingProfile`] (pause ceilings, pause-triggered block splits, per-anchor expressivity
/// thresholds, RMS dynamic range, and breath cadence).
pub fn build_single_narrator_blocks_with_profile(
    dag: &ChapterDag,
    start_node: Option<usize>,
    end_node: Option<usize>,
    profile: &ReadingProfile,
) -> Vec<SingleNarratorBlock> {
    build_blocks_with_options(dag, start_node, end_node, profile, false)
}

/// Same as [`build_single_narrator_blocks_with_profile`], additionally allowing multi-voice
/// speaker-boundary splitting (`split_speaker_changes = true`) so attribution incises
/// (`"dit-il"`, `"remarque X"`) and speaker switches never inherit the previous character's voice.
pub fn build_blocks_with_options(
    dag: &ChapterDag,
    start_node: Option<usize>,
    end_node: Option<usize>,
    profile: &ReadingProfile,
    split_speaker_changes: bool,
) -> Vec<SingleNarratorBlock> {
    let mut incoming_transition: HashMap<usize, TransitionKind> = HashMap::new();
    for edge in &dag.edges {
        if let DagEdge::NextDelivery {
            to_node,
            transition,
            ..
        } = edge
        {
            incoming_transition.insert(*to_node, *transition);
        }
    }

    let start_id = start_node.unwrap_or(0);
    let end_id = end_node.unwrap_or(usize::MAX);
    let selected: Vec<&DeliveryNode> = dag
        .nodes
        .iter()
        .filter(|n| n.node_id >= start_id && n.node_id <= end_id)
        .collect();

    let mut groups: Vec<Vec<&DeliveryNode>> = Vec::new();
    for node in selected {
        let clean = sanitize_fr_for_tts(&node.fr_text);
        if clean.is_empty() {
            continue;
        }
        let trans = incoming_transition
            .get(&node.node_id)
            .copied()
            .unwrap_or(TransitionKind::SmoothContinuation);
        let measured_pause_ms = node
            .prosody
            .as_ref()
            .map(|p| p.pause_before_ms as u32)
            .filter(|&v| v > 0)
            .unwrap_or(node.pause_before_ms);

        let should_split = match groups.last() {
            None => true,
            Some(cur) => {
                let prev = *cur.last().unwrap();
                let cur_chars: usize = cur.iter().map(|n| n.fr_text.len() + 1).sum();
                let is_attribution_attach = node.segment_kind == SegmentKind::Attribution
                    && prev.segment_kind == SegmentKind::Dialogue;
                let prev_was_incise = prev.segment_kind == SegmentKind::Attribution;
                let prev_ends_comma = prev.fr_text.trim_end().ends_with(',');
                let same_narration_comma = prev.segment_kind == SegmentKind::Narration
                    && node.segment_kind == SegmentKind::Narration
                    && prev_ends_comma;
                let dialogue_speaker_switch = split_speaker_changes
                    && ((prev.segment_kind == SegmentKind::Dialogue
                        && node.segment_kind == SegmentKind::Dialogue
                        && !prev.speaker_id.eq_ignore_ascii_case(&node.speaker_id))
                        || ((prev.segment_kind == SegmentKind::InternalMonologue)
                            != (node.segment_kind == SegmentKind::InternalMonologue))
                        || (prev.segment_kind == SegmentKind::Dialogue
                            && node.segment_kind != SegmentKind::Dialogue)
                        || (prev.segment_kind != SegmentKind::Dialogue
                            && node.segment_kind == SegmentKind::Dialogue));
                let prev_l =
                    emotion_arousal_level(prev.directive.emotion, prev.directive.intensity);
                let cur_l = emotion_arousal_level(node.directive.emotion, node.directive.intensity);

                let prev_is_high_energy_shout = prev.segment_kind == SegmentKind::Dialogue
                    && (prev.directive.emotion == EmotionBucket::Anger
                        && prev.directive.intensity >= 0.85
                        || prev
                            .prosody
                            .as_ref()
                            .is_some_and(|p| p.f0_p90_semitones >= 12.0)
                        || prev.speech_verb.as_deref().is_some_and(|v| {
                            matches!(
                                v.to_lowercase().as_str(),
                                "aboie"
                                    | "aboya"
                                    | "hurle"
                                    | "hurla"
                                    | "crie"
                                    | "cria"
                                    | "rugit"
                                    | "tonne"
                                    | "tonna"
                            )
                        }));

                if is_attribution_attach {
                    // Multi-voice cast mode always splits dialogue from narrator attribution incises.
                    // Single-narrator mode splits only high-energy shouts followed by a >=350ms beat.
                    split_speaker_changes || (prev_is_high_energy_shout && measured_pause_ms >= 350)
                } else if dialogue_speaker_switch {
                    true
                } else if same_narration_comma {
                    // Generic Rule #2: Never split a single narration sentence mid-comma!
                    false
                } else if node.paragraph_id != prev.paragraph_id
                    || trans == TransitionKind::SuddenShift
                {
                    true
                } else if prev_was_incise && prev_ends_comma && cur_chars < 220 {
                    // Keep `"Henderson! cria-t-il, avez-vous vu le météore?"` welded in single-narrator mode
                    split_speaker_changes
                } else if (cur_l as i32 - prev_l as i32).abs() >= 2 && !prev_ends_comma {
                    // Never weld two complete sentences with a large arousal gap
                    true
                } else if measured_pause_ms >= profile.split_pause_threshold_ms && !prev_ends_comma
                {
                    // Honor genuine long intra-paragraph silences from the source actor by
                    // splitting cleanly on the sentence boundary (same voice anchor -> zero cliff).
                    true
                } else {
                    // Split long multi-sentence narration paragraphs cleanly between sentences
                    cur_chars + clean.len() > 240 && !prev_ends_comma
                }
            }
        };

        if should_split {
            groups.push(vec![node]);
        } else {
            groups.last_mut().unwrap().push(node);
        }
    }

    let total_blocks = groups.len();
    let mut blocks: Vec<SingleNarratorBlock> = Vec::with_capacity(total_blocks);

    for (b_idx, grp) in groups.into_iter().enumerate() {
        let first = grp[0];
        let trans = incoming_transition
            .get(&first.node_id)
            .copied()
            .unwrap_or(TransitionKind::SmoothContinuation);

        // Aggregate rich English acoustic rhythm & dynamic features across the fused block
        let mut art_ratio_num = 0.0f32;
        let mut art_ratio_den = 0.0f32;
        let mut en_max_internal_pause_ms = 0u64;
        let mut z_rms_sum = 0.0f32;
        let mut z_rms_cnt = 0usize;
        let mut en_f0_p90_st = 0.0f32;
        let mut en_pause_before_ms = first.pause_before_ms;

        for n in &grp {
            if let Some(ref p) = n.prosody {
                if n.segment_kind != SegmentKind::Attribution {
                    let w = (p.speech_duration_ms.max(100)) as f32;
                    if p.art_rate_ratio > 0.1 {
                        art_ratio_num += p.art_rate_ratio * w;
                        art_ratio_den += w;
                    }
                    en_max_internal_pause_ms =
                        en_max_internal_pause_ms.max(p.max_internal_pause_ms);
                    z_rms_sum += p.z_rms;
                    z_rms_cnt += 1;
                    if p.f0_p90_semitones > en_f0_p90_st {
                        en_f0_p90_st = p.f0_p90_semitones;
                    }
                }
            }
        }
        if let Some(ref p0) = first.prosody {
            if p0.pause_before_ms > 0 {
                en_pause_before_ms = p0.pause_before_ms as u32;
            }
        }
        let en_art_rate_ratio = if art_ratio_den > 0.0 {
            (art_ratio_num / art_ratio_den).clamp(0.65, 1.45)
        } else {
            1.0
        };
        let en_z_rms = if z_rms_cnt > 0 {
            z_rms_sum / z_rms_cnt as f32
        } else {
            0.0
        };

        let mut text_parts = Vec::with_capacity(grp.len());
        let mut word_emphases: Vec<ProjectedWordEmphasis> = Vec::new();
        let mut word_offset = 0usize;
        for n in &grp {
            let clean_part = sanitize_fr_for_tts(&n.fr_text);
            let part_words = tokenize_french_words(&clean_part);
            if n.segment_kind != SegmentKind::Attribution && !n.word_emphases.is_empty() {
                for we in &n.word_emphases {
                    let local_idx = part_words
                        .get(we.fr_word_index)
                        .filter(|w| w.eq_ignore_ascii_case(&we.fr_word))
                        .map(|_| we.fr_word_index)
                        .or_else(|| {
                            part_words
                                .iter()
                                .position(|w| w.eq_ignore_ascii_case(&we.fr_word))
                        });
                    if let Some(li) = local_idx {
                        let mut shifted = we.clone();
                        shifted.fr_word_index = word_offset + li;
                        word_emphases.push(shifted);
                    }
                }
            }
            word_offset += part_words.len();
            text_parts.push(clean_part);
        }
        let mut text = text_parts.join(" ");
        let total_blk_words = word_offset.max(1);
        for we in &mut word_emphases {
            we.fr_relative_pos = if total_blk_words <= 1 {
                0.5
            } else {
                we.fr_word_index as f32 / (total_blk_words - 1) as f32
            };
        }

        let has_dialogue = grp.iter().any(|n| n.segment_kind == SegmentKind::Dialogue);
        let has_attribution = grp
            .iter()
            .any(|n| n.segment_kind == SegmentKind::Attribution);
        // Detect em-dash / parenthetical asides ("La Boîte") BEFORE replacing ` — ` with `... `
        // so French em-dash clauses like `— jusqu’à ce que je les eusse arrêtés —` are captured!
        let parenthetical_aside = if !has_dialogue {
            detect_parenthetical_aside(&text)
        } else {
            None
        };

        // If the English actor inserted a genuine dramatic beat (>= 220ms) on em-dashes,
        // cue the TTS cleanly with ellipses so it honors the rhythmic beat natively.
        if en_max_internal_pause_ms >= 220 && text.contains(" — ") {
            text = text.replace(" — ", "... ");
        }

        // Dominant emotion: prefer strongest non-neutral dialogue/narration emotion in the block
        let dominant = grp
            .iter()
            .filter(|n| n.segment_kind != SegmentKind::Attribution)
            .max_by(|a, b| {
                let sa = emotion_salience(a.directive.emotion, a.directive.intensity);
                let sb = emotion_salience(b.directive.emotion, b.directive.intensity);
                sa.partial_cmp(&sb).unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap_or(&first);

        // 2D Emotion x Tempo routing: slow heavy English tension (`art_rate_ratio <= 0.86`) on
        // NARRATION maps to `EmotionBucket::Ominous`; keep Dialogue exclamations (e.g. `"Ciel!"`)
        // crisp on `Tense` so they never sound dragged or muted!
        let candidate_emotion = if !has_dialogue
            && dominant.directive.emotion == EmotionBucket::Tense
            && en_art_rate_ratio <= 0.86
        {
            EmotionBucket::Ominous
        } else {
            dominant.directive.emotion
        };

        // Per-anchor intensity gate from the active ReadingProfile (same 8 audio anchors,
        // different activation thresholds & dynamic rules per reader style).
        let candidate_rule = profile.anchor_rule(candidate_emotion, has_dialogue);
        let (resolved_emotion, anchor_rule) = if candidate_emotion != EmotionBucket::Neutral
            && dominant.directive.intensity < candidate_rule.min_intensity
        {
            (
                EmotionBucket::Neutral,
                profile.anchor_rule(EmotionBucket::Neutral, has_dialogue),
            )
        } else {
            (candidate_emotion, candidate_rule)
        };

        let arousal_level = emotion_arousal_level(resolved_emotion, dominant.directive.intensity);

        // Initial ICL pace multiplier (`1.00` default; refined below via intra-paragraph calm
        // tempo smoothing bounded by `profile.pace_min..=profile.pace_max`).
        let icl_pace_multiplier = 1.00f32;

        let mut speaker_roles: Vec<String> = Vec::new();
        for n in &grp {
            if !speaker_roles.contains(&n.speaker_id) {
                speaker_roles.push(n.speaker_id.clone());
            }
        }
        let primary_character_id = grp
            .iter()
            .find(|n| {
                matches!(
                    n.segment_kind,
                    SegmentKind::Dialogue | SegmentKind::InternalMonologue
                ) && n.speaker_id != "narrator"
                    && n.speaker_id != "unknown"
            })
            .map(|n| n.speaker_id.clone());
        let primary_addressee_id = grp
            .iter()
            .find(|n| {
                n.segment_kind == SegmentKind::Dialogue
                    && n.addressee_id.as_deref().is_some_and(|a| {
                        a != "narrator"
                            && a != "unknown"
                            && Some(a) != primary_character_id.as_deref()
                    })
            })
            .and_then(|n| n.addressee_id.clone());
        let acting_note = grp
            .iter()
            .filter(|n| n.segment_kind != SegmentKind::Attribution)
            .find_map(|n| n.directive.free_note.clone());

        let (prev_arousal, prev_para) = blocks
            .last()
            .map(|p| (p.arousal_level, p.paragraph_id))
            .unwrap_or((arousal_level, first.paragraph_id));
        let delta_l = (arousal_level as i32 - prev_arousal as i32).unsigned_abs();
        let rising = arousal_level > prev_arousal;
        let is_para_break = b_idx > 0 && first.paragraph_id != prev_para;
        let prev_ended_mid_sentence = blocks.last().is_some_and(|p| {
            let t = p.text.trim_end();
            t.ends_with(',') || t.ends_with('—') || t.ends_with('-') || t.ends_with(':')
        });
        // Preserve sharp 75ms SuddenShift ONLY on mid-sentence splits or genuine rising Peak shocks;
        // do not let stale pre-smoothing SuddenShift edges crush normal neutral/cooldown sentence pauses.
        let is_sudden_shift = prev_ended_mid_sentence
            || (trans == TransitionKind::SuddenShift && arousal_level >= 3 && rising);

        // Profile-governed inter-block pause budget (no double-counting with `pause_after_ms`!):
        // respects genuine source-actor beats up to the profile's dialogue/sentence/paragraph caps.
        let prev_had_dialogue = blocks.last().is_some_and(|p| p.has_dialogue);
        let prev_was_attribution = blocks
            .last()
            .is_some_and(|p| p.has_attribution && !p.has_dialogue);
        let is_attribution_only = has_attribution && !has_dialogue;
        let is_inline_incise_switch = split_speaker_changes
            && b_idx > 0
            && !is_para_break
            && ((prev_had_dialogue && is_attribution_only)
                || (prev_was_attribution && has_dialogue));
        let is_dialogue_turn_switch = b_idx > 0 && (has_dialogue || prev_had_dialogue);
        let scaled_en_pause =
            ((en_pause_before_ms as f32) * profile.pause_scale * anchor_rule.pause_multiplier)
                .round() as u32;
        let pause_before_ms = if b_idx == 0 {
            200
        } else if is_inline_incise_switch {
            // Crisp handoff between character dialogue and narrator attribution incise (~105-165ms).
            scaled_en_pause.clamp(115, 165)
        } else if is_sudden_shift {
            75
        } else if is_dialogue_turn_switch {
            let floor = (300 + delta_l * 80).min(profile.max_dialogue_pause_ms);
            let en_real = scaled_en_pause.clamp(240, profile.max_dialogue_pause_ms);
            floor.max(en_real)
        } else if is_para_break {
            let floor = (500 + delta_l * 110).min(profile.max_para_pause_ms);
            let en_real = scaled_en_pause.clamp(420, profile.max_para_pause_ms);
            floor.max(en_real)
        } else {
            let floor = (340 + delta_l * 100).min(profile.max_sentence_pause_ms);
            let en_real = scaled_en_pause.clamp(280, profile.max_sentence_pause_ms);
            floor.max(en_real)
        };

        // Intermediate blocks carry zero extra `pause_after_ms` because `next.pause_before_ms`
        // already owns the full inter-block silence budget (plus asymmetric trim pads).
        let pause_after_ms = if b_idx + 1 == total_blocks { 420 } else { 0 };

        // Synthetic inhalation breaths controlled by `profile.breath_delta_l_threshold`
        let insert_soft_breath = b_idx > 0
            && !is_sudden_shift
            && rising
            && profile
                .breath_delta_l_threshold
                .is_some_and(|thr| delta_l >= thr as u32);

        // Propagate furious shout emotion across the SAME paragraph & SAME speaker when an inline
        // shout incise (`hurla`, `rugit`, `aboya`, `gronda`, `brailla`, `vociféra`, `gueula`,
        // `tonna`, `cria`) split a single angry tirade into pre-incise + post-incise blocks.
        let mut resolved_emotion = resolved_emotion;
        let mut arousal_level = arousal_level;
        let mut block_intensity = dominant.directive.intensity;
        if has_dialogue && !has_attribution && resolved_emotion != EmotionBucket::Anger {
            let prev_incise_shout = blocks
                .last()
                .filter(|p| {
                    p.paragraph_id == first.paragraph_id && p.has_attribution && !p.has_dialogue
                })
                .is_some_and(|inc| is_shout_incise_text(&inc.text));
            let prev_para_speaker_shout = blocks
                .iter()
                .rev()
                .take_while(|p| p.paragraph_id == first.paragraph_id)
                .any(|p| {
                    p.has_dialogue
                        && p.primary_character_id == primary_character_id
                        && p.emotion == EmotionBucket::Anger
                });
            if prev_incise_shout || prev_para_speaker_shout {
                resolved_emotion = EmotionBucket::Anger;
                arousal_level = arousal_level.max(3);
                block_intensity = block_intensity.max(0.78);
            }
        }

        // Continuous source-guided loudness contour bounded by `profile.rms_dynamic_range_db`.
        // Isolated high-energy shouts (`Anger`, no trailing calm incise, `intensity >= 0.74` or
        // `en_f0_p90_st >= 12 st`) unlock a higher `-14.8 dB` ceiling so barks/shouts genuinely cut
        // above tense dialogue instead of sounding flat!
        let is_isolated_shout = resolved_emotion == EmotionBucket::Anger
            && !has_attribution
            && (block_intensity >= 0.74 || en_f0_p90_st >= 12.0);
        let shout_boost_db = if is_isolated_shout { 1.6 } else { 0.0 };
        let rms_ceil_db = if is_isolated_shout { -14.8 } else { -16.5 };
        let target_rms_db = (arousal_target_rms_db(arousal_level)
            + anchor_rule.rms_offset_db
            + shout_boost_db
            + (en_z_rms * 1.0).clamp(-profile.rms_dynamic_range_db, profile.rms_dynamic_range_db))
        .clamp(-25.0, rms_ceil_db);

        blocks.push(SingleNarratorBlock {
            block_id: b_idx,
            paragraph_id: first.paragraph_id,
            node_ids: grp.iter().map(|n| n.node_id).collect(),
            speaker_roles,
            primary_character_id,
            primary_addressee_id,
            character_vocal_cue: None,
            has_dialogue,
            has_attribution,
            parenthetical_aside,
            text,
            emotion: resolved_emotion,
            arousal_level,
            intensity: block_intensity,
            pacing: dominant.directive.pacing,
            acting_note,
            pause_before_ms,
            pause_after_ms,
            is_sudden_shift,
            insert_soft_breath,
            target_rms_db,
            en_art_rate_ratio,
            en_max_internal_pause_ms,
            en_z_rms,
            en_f0_p90_st,
            icl_pace_multiplier,
            character_pitch_shift_st: 0.0,
            character_pace_scale: 1.0,
            ml_micropauses: Vec::new(),
            word_emphases,
        });
    }

    smooth_calm_narration_pace_with_bounds(&mut blocks, profile.pace_min, profile.pace_max);

    blocks
}

/// Smooth `icl_pace_multiplier` across calm low-intensity (`Neutral`, `L <= 1`) narration blocks
/// within the same paragraph so isolated single-sentence English rate jitter stays rock-steady at
/// `1.00x`, while genuinely sustained slow/fast passages glide smoothly into `0.94x`/`1.06x` (or
/// `0.88x`/`1.12x` only on strong sustained shifts) without creating flat/erratic contrast.
#[cfg_attr(not(test), allow(dead_code))]
fn smooth_calm_narration_pace(blocks: &mut [SingleNarratorBlock]) {
    smooth_calm_narration_pace_with_bounds(blocks, 0.88, 1.12);
}

fn smooth_calm_narration_pace_with_bounds(
    blocks: &mut [SingleNarratorBlock],
    pace_min: f32,
    pace_max: f32,
) {
    let n = blocks.len();
    if n == 0 {
        return;
    }
    let is_calm_neutral = |b: &SingleNarratorBlock| -> bool {
        b.emotion == EmotionBucket::Neutral
            && !b.has_dialogue
            && !b.has_attribution
            && b.arousal_level <= 1
            && !b.is_sudden_shift
    };
    let raw_ratios: Vec<f32> = blocks.iter().map(|b| b.en_art_rate_ratio).collect();
    let para_ids: Vec<usize> = blocks.iter().map(|b| b.paragraph_id).collect();
    let calm_flags: Vec<bool> = blocks.iter().map(is_calm_neutral).collect();

    for i in 0..n {
        if !calm_flags[i] {
            blocks[i].icl_pace_multiplier = 1.00;
            continue;
        }
        let has_prev = i > 0 && para_ids[i - 1] == para_ids[i] && calm_flags[i - 1];
        let has_next = i + 1 < n && para_ids[i + 1] == para_ids[i] && calm_flags[i + 1];
        let smoothed = match (has_prev, has_next) {
            (true, true) => {
                0.25 * raw_ratios[i - 1] + 0.50 * raw_ratios[i] + 0.25 * raw_ratios[i + 1]
            }
            (true, false) => 0.35 * raw_ratios[i - 1] + 0.65 * raw_ratios[i],
            (false, true) => 0.65 * raw_ratios[i] + 0.35 * raw_ratios[i + 1],
            (false, false) => raw_ratios[i],
        };
        let raw_pace: f32 = if smoothed <= 0.74 {
            0.88
        } else if smoothed <= 0.82 {
            0.94
        } else if smoothed >= 1.28 {
            1.12
        } else if smoothed >= 1.18 {
            1.06
        } else {
            1.00
        };
        blocks[i].icl_pace_multiplier = raw_pace.clamp(pace_min, pace_max);
    }
}

fn normalize_cast_key(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.trim().to_lowercase().chars() {
        let mapped = match ch {
            'à' | 'á' | 'â' | 'ä' => 'a',
            'ç' => 'c',
            'è' | 'é' | 'ê' | 'ë' => 'e',
            'ì' | 'í' | 'î' | 'ï' => 'i',
            'ò' | 'ó' | 'ô' | 'ö' => 'o',
            'ù' | 'ú' | 'û' | 'ü' => 'u',
            'œ' => {
                out.push_str("oe");
                continue;
            }
            'æ' => {
                out.push_str("ae");
                continue;
            }
            '\'' | '’' | '-' | '_' | ' ' => continue,
            c if c.is_alphanumeric() => c,
            _ => continue,
        };
        out.push(mapped);
    }
    out
}

fn contains_cast_token(haystack_lower: &str, needle_lower: &str) -> bool {
    if needle_lower.len() < 3 {
        return false;
    }
    let mut search_from = 0usize;
    while let Some(rel) = haystack_lower[search_from..].find(needle_lower) {
        let start = search_from + rel;
        let end = start + needle_lower.len();
        let before_ok = haystack_lower[..start]
            .chars()
            .next_back()
            .is_none_or(|c| !c.is_alphanumeric());
        let after_ok = haystack_lower[end..]
            .chars()
            .next()
            .is_none_or(|c| !c.is_alphanumeric());
        if before_ok && after_ok {
            return true;
        }
        search_from = end;
    }
    false
}

fn find_cast_sheet_index(cast_bible: &BookCastBible, candidate_id: &str) -> Option<usize> {
    if let Some(idx) = cast_bible
        .characters
        .iter()
        .position(|c| c.character_id.eq_ignore_ascii_case(candidate_id))
    {
        return Some(idx);
    }
    let norm_cand = normalize_cast_key(candidate_id);
    if norm_cand.is_empty() {
        return None;
    }
    cast_bible.characters.iter().position(|c| {
        normalize_cast_key(&c.character_id) == norm_cand
            || normalize_cast_key(&c.canonical_name) == norm_cand
            || c.aliases.iter().any(|a| normalize_cast_key(a) == norm_cand)
    })
}

/// Deterministically resolve cross-lingual DAG speaker IDs (e.g. English speaker IDs emitted by
/// triple-source `EN -> FR` DAG parsing) onto matching French `BookCastBible` `character_id`s
/// via paired `en_text <-> fr_text` bitext co-occurrence and attribution incises (`0 LLM`, `0 VRAM`).
pub fn resolve_cross_lingual_cast_map(
    dag: &ChapterDag,
    cast_bible: &BookCastBible,
) -> HashMap<String, String> {
    let mut resolved: HashMap<String, String> = HashMap::new();
    let mut by_para: HashMap<usize, Vec<&DeliveryNode>> = HashMap::new();
    let mut unmatched_speakers: Vec<String> = Vec::new();
    for node in &dag.nodes {
        by_para.entry(node.paragraph_id).or_default().push(node);
        let sid = node.speaker_id.as_str();
        if sid != "narrator"
            && sid != "unknown"
            && sid != "protagonist"
            && find_cast_sheet_index(cast_bible, sid).is_none()
            && !unmatched_speakers.iter().any(|s| s == sid)
        {
            unmatched_speakers.push(sid.to_string());
        }
    }

    if unmatched_speakers.is_empty() {
        return resolved;
    }

    let mut votes: HashMap<String, HashMap<String, usize>> = HashMap::new();

    // Signal 1: Direct parallel-bitext co-occurrence across ALL aligned `en_text <-> fr_text` nodes
    // (when an English speaker name appears in `en_text`, vote for any CastBible character whose
    // French canonical name or alias appears in the aligned `fr_text` of the exact same node).
    for sid in &unmatched_speakers {
        let en_spaced = sid.replace('_', " ").to_lowercase();
        let en_hyphen = sid.replace('_', "-").to_lowercase();
        for node in &dag.nodes {
            let en_low = node.en_text.to_lowercase();
            if !contains_cast_token(&en_low, &en_spaced)
                && !contains_cast_token(&en_low, &en_hyphen)
            {
                continue;
            }
            let fr_low = node.fr_text.to_lowercase();
            for sheet in &cast_bible.characters {
                let matched = contains_cast_token(&fr_low, &sheet.canonical_name.to_lowercase())
                    || sheet
                        .aliases
                        .iter()
                        .any(|a| contains_cast_token(&fr_low, &a.to_lowercase()));
                if matched {
                    *votes
                        .entry(sid.clone())
                        .or_default()
                        .entry(sheet.character_id.clone())
                        .or_insert(0) += 3;
                }
            }
        }
    }

    // Signal 2: Paragraph-level Attribution incise co-occurrence (`"dit X"`, `"demanda X"`).
    for node in &dag.nodes {
        let sid = node.speaker_id.as_str();
        if !unmatched_speakers.iter().any(|s| s == sid) {
            continue;
        }
        if !matches!(
            node.segment_kind,
            SegmentKind::Dialogue | SegmentKind::InternalMonologue
        ) {
            continue;
        }
        let para_nodes = by_para
            .get(&node.paragraph_id)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        for pnode in para_nodes {
            let weight = match pnode.segment_kind {
                SegmentKind::Attribution => 4usize,
                _ => 0usize,
            };
            if weight == 0 {
                continue;
            }
            let fr_low = pnode.fr_text.to_lowercase();
            let en_low = pnode.en_text.to_lowercase();
            for sheet in &cast_bible.characters {
                let mut matched =
                    contains_cast_token(&fr_low, &sheet.canonical_name.to_lowercase())
                        || contains_cast_token(&en_low, &sheet.canonical_name.to_lowercase());
                if !matched {
                    for alias in &sheet.aliases {
                        let al = alias.to_lowercase();
                        if contains_cast_token(&fr_low, &al) || contains_cast_token(&en_low, &al) {
                            matched = true;
                            break;
                        }
                    }
                }
                if matched {
                    *votes
                        .entry(sid.to_string())
                        .or_default()
                        .entry(sheet.character_id.clone())
                        .or_insert(0) += weight;
                }
            }
        }
    }

    for (sid, tally) in votes {
        let mut ranked: Vec<(String, usize)> = tally.into_iter().collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        if let Some((best_id, best_score)) = ranked.first() {
            let runner_up = ranked.get(1).map(|(_, s)| *s).unwrap_or(0);
            if *best_score >= 4 && *best_score > runner_up {
                resolved.insert(sid, best_id.clone());
            }
        }
    }
    resolved
}

/// Attach compiled Layer 1-3 character vocal cues (including the Glokta Rule and active chapter
/// arcs) from a whole-book [`BookCastBible`] onto dialogue/internal-monologue blocks.
pub fn attach_cast_vocal_cues(
    blocks: &mut [SingleNarratorBlock],
    cast_bible: &BookCastBible,
    chapter_index: usize,
) -> usize {
    attach_cast_vocal_cues_with_aliases(blocks, cast_bible, chapter_index, &HashMap::new())
}

/// Attach compiled Layer 1-3 character vocal cues using paired `EN <-> FR` cross-lingual speaker
/// resolution from [`ChapterDag`] so translated novels match French `BookCastBible` sheets.
pub fn attach_cast_vocal_cues_with_dag(
    blocks: &mut [SingleNarratorBlock],
    dag: &ChapterDag,
    cast_bible: &BookCastBible,
    chapter_index: usize,
) -> usize {
    let cross_map = resolve_cross_lingual_cast_map(dag, cast_bible);
    attach_cast_vocal_cues_with_aliases(blocks, cast_bible, chapter_index, &cross_map)
}

fn attach_cast_vocal_cues_with_aliases(
    blocks: &mut [SingleNarratorBlock],
    cast_bible: &BookCastBible,
    chapter_index: usize,
    cross_lingual_map: &HashMap<String, String>,
) -> usize {
    let mut attached = 0usize;
    for blk in blocks.iter_mut() {
        let Some(ref cid) = blk.primary_character_id else {
            continue;
        };
        let lookup_id = cross_lingual_map
            .get(cid)
            .map(String::as_str)
            .unwrap_or(cid.as_str());
        let Some(char_idx) = find_cast_sheet_index(cast_bible, lookup_id) else {
            continue;
        };
        let sheet = &cast_bible.characters[char_idx];
        let Some(vocal) = cast_bible
            .vocal_sheets
            .iter()
            .find(|v| v.character_id.eq_ignore_ascii_case(&sheet.character_id))
        else {
            continue;
        };
        let seg_kind = if blk.has_dialogue {
            SegmentKind::Dialogue
        } else {
            SegmentKind::InternalMonologue
        };
        let dir = resolve_vocal_direction(sheet, vocal, chapter_index, seg_kind, blk.emotion, None);
        // Strip boilerplate wrapper & local-emotion suffix (already compiled into the block tag)
        let compact = dir
            .combined_acting_prompt
            .trim_start_matches("single locked narrator performing character, ")
            .split(", local emotion:")
            .next()
            .unwrap_or(&dir.combined_acting_prompt)
            .trim()
            .to_string();
        if !compact.is_empty() {
            blk.character_vocal_cue = Some(format!(
                "subtle voice shift for {}: {compact}",
                sheet.canonical_name
            ));
            attached += 1;
        }

        // Local Engine A ICL conditioning derived from Layer 1-3 VocalSheet + SocialPosture +
        // explicit HITL/LLM overrides.
        // Respects the "Glokta Rule": apply physical vocal pitch/cadence/loudness shifts to spoken
        // Dialogue only, keeping InternalMonologue crisp on the narrator's baseline voice.
        if blk.has_dialogue {
            let base_pitch = match vocal.placement {
                VocalPlacement::ChestDeep => match sheet.anatomy.gender {
                    CharacterGender::Female => 1.5_f32,
                    _ if sheet.anatomy.age_band == AgeBand::Child => 1.5_f32,
                    _ if sheet.social_posture == SocialPosture::SubmissiveWhiny => 0.0_f32,
                    _ => -1.5_f32,
                },
                VocalPlacement::LightSoft => match sheet.anatomy.gender {
                    CharacterGender::Female => 2.5,
                    _ => 1.5,
                },
                VocalPlacement::Neutral => match (sheet.anatomy.gender, sheet.anatomy.age_band) {
                    (CharacterGender::Female, _) => 2.0,
                    (_, AgeBand::Elderly) => -1.0,
                    (_, AgeBand::Child) => 2.5,
                    (_, AgeBand::YoungAdult) => 0.5,
                    _ => 0.0,
                },
            };
            let posture_pitch_delta = match sheet.social_posture {
                SocialPosture::SubmissiveWhiny => 1.2,
                SocialPosture::Deferential => 0.6,
                SocialPosture::MenacingCalm => -0.8,
                SocialPosture::Commanding => -0.6,
                SocialPosture::Weary => -0.4,
                SocialPosture::Mocking => 0.4,
                SocialPosture::Neutral => 0.0,
            };
            let pitch = vocal
                .pitch_shift_override_st
                .unwrap_or(base_pitch + posture_pitch_delta);
            let eff_pitch = pitch;

            let base_pace = match vocal.cadence {
                BaseCadence::Unhurried => 0.94_f32,
                BaseCadence::Measured => 1.00,
                BaseCadence::Brisk => 1.06,
            };
            let posture_pace_scale = match sheet.social_posture {
                SocialPosture::MenacingCalm => 0.96,
                SocialPosture::Weary => 0.94,
                SocialPosture::SubmissiveWhiny => 1.03,
                _ => 1.00,
            };
            let mut eff_pace = vocal
                .pace_scale_override
                .unwrap_or(base_pace * posture_pace_scale);

            let posture_rms_delta = match sheet.social_posture {
                SocialPosture::Commanding => 0.8,
                SocialPosture::SubmissiveWhiny => -1.2,
                SocialPosture::Deferential => -0.6,
                _ => 0.0,
            };
            let mut rms_delta = vocal
                .rms_offset_override_db
                .unwrap_or(posture_rms_delta)
                .clamp(-3.0, 3.0);

            // Directed Character Relationship Graph modulation (Glokta Rule: spoken Dialogue only).
            // Modulates cadence, loudness, acting cue, and emotion ONLY — never stacks DSP pitch
            // shifts onto ICL anchors (which causes vocoder artifacts).
            if let Some(ref raw_addr) = blk.primary_addressee_id {
                let addr_lookup = cross_lingual_map
                    .get(raw_addr)
                    .map(String::as_str)
                    .unwrap_or(raw_addr.as_str());
                if let Some(rel) = cast_bible.relation_between(&sheet.character_id, addr_lookup) {
                    let w = rel.intensity.clamp(0.0, 1.0);
                    let is_dark_dread = blk.intensity >= 0.65 || text_has_dark_dread_cue(&blk.text);
                    use crate::character_sheet::RelationKind;
                    match rel.kind {
                        RelationKind::Affinity => {
                            eff_pace *= 1.0 - 0.03 * w;
                            rms_delta -= 0.6 * w;
                            if blk.emotion == EmotionBucket::Neutral && w >= 0.70 && !is_dark_dread
                            {
                                blk.emotion = EmotionBucket::Warm;
                            }
                        }
                        RelationKind::Intimacy => {
                            eff_pace *= 1.0 - 0.05 * w;
                            rms_delta -= 1.2 * w;
                            if blk.emotion == EmotionBucket::Neutral && w >= 0.55 && !is_dark_dread
                            {
                                blk.emotion = EmotionBucket::Warm;
                            }
                        }
                        RelationKind::Mentor => {
                            eff_pace *= 1.0 - 0.05 * w;
                            rms_delta += 0.3 * w;
                        }
                        RelationKind::Hierarchy => {
                            eff_pace *= 1.0 + 0.02 * w;
                            rms_delta -= 0.5 * w;
                        }
                        RelationKind::Rivalry => {
                            eff_pace *= 1.0 + 0.03 * w;
                            rms_delta += 0.6 * w;
                        }
                        RelationKind::Contempt => {
                            eff_pace *= 1.0 + 0.01 * w;
                            rms_delta += 0.9 * w;
                        }
                    }
                    let tag = format!("rel({}->{})={:?}({w:.2})", rel.from_id, rel.to_id, rel.kind);
                    if let Some(ref mut cue) = blk.character_vocal_cue {
                        cue.push_str(" | ");
                        cue.push_str(&tag);
                    } else {
                        blk.character_vocal_cue = Some(tag);
                    }
                }
            }

            blk.character_pitch_shift_st = eff_pitch.clamp(-3.0, 3.0);
            blk.character_pace_scale = eff_pace.clamp(0.84, 1.18);
            rms_delta = rms_delta.clamp(-3.0, 3.0);
            if rms_delta.abs() > 0.05 {
                blk.target_rms_db = (blk.target_rms_db + rms_delta).clamp(-25.0, -14.8);
            }

            // Optional per-character default emotional anchor bias on unmarked Neutral dialogue
            if blk.emotion == EmotionBucket::Neutral {
                if let Some(bias) = vocal.anchor_bias {
                    blk.emotion = bias;
                }
            }
        } else {
            blk.character_pitch_shift_st = 0.0;
            blk.character_pace_scale = 1.00;
        }
    }
    attached
}

/// Safe downward F0 floor (Hz) for character ICL anchor pitch shifting so already-deep
/// bass-baritone narrators (`<= 102 Hz`) never get pushed below `95 Hz` into muffled codec mud.
pub const MIN_CHARACTER_ICL_F0_HZ: f32 = 95.0;

/// Clamp a requested character pitch shift against the narrator's measured neutral F0 so upward
/// shifts retain full contrast while downward shifts never push deep voices below `95 Hz`.
pub fn clamp_character_pitch_for_narrator_f0(requested_st: f32, neutral_f0_hz: Option<f32>) -> f32 {
    if requested_st >= 0.0 {
        return requested_st.clamp(0.0, 2.5);
    }
    let Some(nf0) = neutral_f0_hz.filter(|&f| f > 40.0) else {
        return requested_st.clamp(-2.5, 0.0);
    };
    if nf0 <= MIN_CHARACTER_ICL_F0_HZ {
        return 0.0;
    }
    let max_down_st = 12.0 * (MIN_CHARACTER_ICL_F0_HZ / nf0).log2();
    requested_st.max(max_down_st).clamp(-2.5, 0.0)
}

/// Apply the embedded Pure-Rust classic ML micro-pause predictor (`L2 LogReg + Depth-3 GBDT`)
/// across fused single-narrator blocks, returning the total count of injected micro-pauses.
pub fn apply_ml_micropauses_to_blocks(
    blocks: &mut [SingleNarratorBlock],
    cfg: &MicroPauseConfig,
) -> usize {
    let mut total = 0usize;
    for blk in blocks.iter_mut() {
        // Keep parenthetical aside punctuation untouched so "The Box" aside matcher stays exact.
        if blk.parenthetical_aside.is_some() {
            continue;
        }
        let (enriched, recs) = inject_ml_micropauses(
            &blk.text,
            blk.has_dialogue,
            blk.arousal_level,
            blk.en_max_internal_pause_ms,
            cfg,
        );
        if !recs.is_empty() {
            total += recs.len();
            blk.text = enriched;
            blk.ml_micropauses = recs;
        }
    }
    total
}

fn arousal_target_rms_db(level: u8) -> f32 {
    match level {
        0 => -23.5,
        1 => -20.5,
        2 => -19.5,
        _ => -18.3,
    }
}

/// Synthesize an ultra-subtle pink-shaped studio inhalation breath (`~170 ms` at `-36 dBFS`)
/// to cushion major register transitions or paragraph resets organically.
pub fn generate_soft_breath(sample_rate: u32, duration_ms: u32, peak_db: f32) -> Vec<f32> {
    let n = ((sample_rate as u64 * duration_ms as u64) / 1000) as usize;
    if n < 32 {
        return Vec::new();
    }
    let target_peak = 10.0_f32.powf(peak_db / 20.0);
    // Deterministic xorshift noise -> simple pink/bandpass shape (250 Hz..2.5 kHz air band)
    let mut state: u32 = 0x5EED_B4EA;
    let mut b0 = 0.0f32;
    let mut b1 = 0.0f32;
    let mut b2 = 0.0f32;
    let mut hp_prev_x = 0.0f32;
    let mut hp_prev_y = 0.0f32;
    let mut raw = Vec::with_capacity(n);

    for _ in 0..n {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        let white = ((state as f32) / (u32::MAX as f32)) * 2.0 - 1.0;
        // Paul Kellet pink filter approximation
        b0 = 0.997 * b0 + white * 0.029;
        b1 = 0.985 * b1 + white * 0.032;
        b2 = 0.950 * b2 + white * 0.048;
        let pink = b0 + b1 + b2 + white * 0.02;
        // High-pass ~300 Hz to remove sub-rumble
        let hp = 0.92 * (hp_prev_y + pink - hp_prev_x);
        hp_prev_x = pink;
        hp_prev_y = hp;
        raw.push(hp);
    }

    let max_abs = raw.iter().map(|s| s.abs()).fold(1e-6f32, f32::max);
    for (i, s) in raw.iter_mut().enumerate() {
        let t = i as f32 / (n - 1) as f32;
        // Smooth asymmetric breath envelope (gentle rise, soft taper)
        let env = (std::f32::consts::PI * t).sin().powf(1.6);
        *s = (*s / max_abs) * target_peak * env;
    }
    raw
}

fn emotion_salience(e: EmotionBucket, intensity: f32) -> f32 {
    let base = match e {
        EmotionBucket::Neutral => 0.0,
        _ => 1.0,
    };
    base + intensity
}

/// Detect a mid-sentence narrative parenthetical aside bounded by paired em-dashes (` — ... — `)
/// or parentheses (` (...) `) with `15..=110` characters, for Pro Rule #3 ("The Box" melodic dip).
pub fn detect_parenthetical_aside(text: &str) -> Option<String> {
    // Check paired ` — ... — ` first (must have non-empty text both before and after!)
    if let Some(first) = text.find(" — ") {
        let rest_start = first + " — ".len();
        if let Some(rel_end) = text[rest_start..].find(" — ") {
            let aside = text[rest_start..rest_start + rel_end].trim();
            let after = text[rest_start + rel_end + " — ".len()..].trim();
            if !text[..first].trim().is_empty()
                && !after.is_empty()
                && (15..=110).contains(&aside.chars().count())
            {
                return Some(aside.to_string());
            }
        }
    }
    // Check paired `(...)`
    if let Some(open) = text.find('(') {
        if let Some(rel_close) = text[open + 1..].find(')') {
            let aside = text[open + 1..open + 1 + rel_close].trim();
            if (15..=110).contains(&aside.chars().count()) {
                return Some(aside.to_string());
            }
        }
    }
    None
}

/// Compute approximate character-proportional `[start_ratio, end_ratio]` bounds of a detected
/// parenthetical aside inside a narration block's text (used to guide Pure-Rust "La Boîte" DSP).
pub fn parenthetical_aside_char_ratios(full_text: &str, aside: &str) -> Option<(f32, f32)> {
    let byte_idx = full_text.find(aside)?;
    let total_chars = full_text.chars().count();
    if total_chars < 20 {
        return None;
    }
    let start_chars = full_text[..byte_idx].chars().count();
    let aside_chars = aside.chars().count();
    let start_ratio = start_chars as f32 / total_chars as f32;
    let end_ratio = (start_chars + aside_chars) as f32 / total_chars as f32;
    if start_ratio >= 0.05 && end_ratio <= 0.98 && (end_ratio - start_ratio) >= 0.08 {
        Some((start_ratio, end_ratio))
    } else {
        None
    }
}

/// Apply optional per-book phonetic pronunciation overrides to every spoken block right before
/// TTS rendering (keeping `dag.json` and `CastBible` canonical literary text untouched).
pub fn apply_glossary_to_blocks(
    blocks: &mut [SingleNarratorBlock],
    glossary: &PronunciationGlossary,
) -> usize {
    if glossary.is_empty() {
        return 0;
    }
    let mut total = 0usize;
    for blk in blocks.iter_mut() {
        let (new_text, count) = glossary.apply(&blk.text);
        if count > 0 {
            blk.text = new_text;
            total += count;
            if let Some(ref aside) = blk.parenthetical_aside {
                let (new_aside, _) = glossary.apply(aside);
                blk.parenthetical_aside = Some(new_aside);
            }
        }
    }
    total
}

/// Map a fused block's emotion & parenthetical-aside state to the exact inline LoRA style control
/// tag used during Qwen3-TTS LoRA training (`[neutral]`, `[ominous]`, `[tense]`, `[panicked]`,
/// `[casual]`, `[aside]`).
pub fn lora_inline_tag_for_block(blk: &SingleNarratorBlock) -> &'static str {
    if blk.parenthetical_aside.is_some() {
        return "[aside]";
    }
    match blk.emotion {
        EmotionBucket::Ominous => "[ominous]",
        EmotionBucket::Fear | EmotionBucket::Anger => "[panicked]",
        EmotionBucket::Tense => "[tense]",
        EmotionBucket::Warm | EmotionBucket::Ironic => "[casual]",
        EmotionBucket::Neutral
        | EmotionBucket::Whisper
        | EmotionBucket::Sad
        | EmotionBucket::Cold => "[neutral]",
    }
}

/// Apply the selected [`MasteringPreset`] to a normalized mono speech block.
pub fn apply_mastering_preset(samples: &mut [f32], sample_rate: u32, preset: MasteringPreset) {
    match preset {
        MasteringPreset::DefizzClean => {
            apply_vocoder_defizz_lpf(samples, sample_rate, 8_400.0);
            apply_split_band_deesser(samples, sample_rate, 3_900.0, -33.0, -7.5);
            apply_soft_noise_expander(samples, sample_rate, -44.0, 2.6, -18.0);
        }
        MasteringPreset::StudioRaw => {
            // Preserve natural 8-12 kHz studio vocal grain & organic breath tails;
            // only tame extreme > -24 dBFS harsh sibilant spikes gently.
            apply_split_band_deesser(samples, sample_rate, 4_800.0, -24.0, -3.5);
        }
    }
}

/// Render fused single-narrator blocks through `Qwen3-TTS-12Hz-1.7B-Base` ICL (`VoiceCloneEngine`),
/// locking 100% identical narrator voice across narration, incises, and character dialogue,
/// with automatic Anchor QC (Rule #3) and `|ΔL|` pause + subtle breath transitions (Rule #4).
#[allow(clippy::too_many_arguments)]
pub fn render_single_narrator_clone(
    blocks: &[SingleNarratorBlock],
    narrator: &PersonaVoiceSpec,
    library_base_dir: Option<&Path>,
    engine: &mut VoiceCloneEngine,
    out_dir: &Path,
    clips_subdir: &str,
    out_wav_name: &str,
    breath_enabled: bool,
    use_lora_inline_tags: bool,
    resume: bool,
) -> Result<ChapterRenderManifest> {
    render_single_narrator_clone_with_profile(
        blocks,
        narrator,
        library_base_dir,
        engine,
        out_dir,
        clips_subdir,
        out_wav_name,
        breath_enabled,
        use_lora_inline_tags,
        resume,
        &ReadingProfile::default(),
        MasteringPreset::DefizzClean,
    )
}

/// Render fused single-narrator blocks using an explicit [`ReadingProfile`] (per-anchor pitch
/// guard bounds & air-pad pause compensation) and [`MasteringPreset`] (`DefizzClean` vs `StudioRaw`).
#[allow(clippy::too_many_arguments)]
pub fn render_single_narrator_clone_with_profile(
    blocks: &[SingleNarratorBlock],
    narrator: &PersonaVoiceSpec,
    library_base_dir: Option<&Path>,
    engine: &mut VoiceCloneEngine,
    out_dir: &Path,
    clips_subdir: &str,
    out_wav_name: &str,
    breath_enabled: bool,
    use_lora_inline_tags: bool,
    resume: bool,
    profile: &ReadingProfile,
    mastering: MasteringPreset,
) -> Result<ChapterRenderManifest> {
    render_single_narrator_clone_with_options(
        blocks,
        narrator,
        library_base_dir,
        engine,
        out_dir,
        clips_subdir,
        out_wav_name,
        breath_enabled,
        use_lora_inline_tags,
        resume,
        profile,
        mastering,
        true,
    )
}

/// Result of synthesizing and mastering a single audition block in-memory for interactive review.
#[derive(Debug, Clone)]
pub struct AuditionSynthesizedAudio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub duration_secs: f64,
    pub wall_ms: f64,
    pub rtf: f64,
    pub attempts: u64,
    pub effective_pitch_st: f32,
    pub effective_pace: f32,
    pub used_emotion: EmotionBucket,
    pub used_custom_anchor: bool,
}

/// Synthesize and studio-master a single [`SingleNarratorBlock`] in-memory through a warm
/// [`VoiceCloneEngine`], sharing the exact same pitch guard, isolated-shout lift, optional
/// custom per-character anchor override, TD-PSOLA tonic-vowel elongation, and adaptive EOS decay
/// as [`render_single_narrator_clone_with_options`].
#[allow(clippy::too_many_arguments)]
pub fn synthesize_single_audition_block(
    blk: &SingleNarratorBlock,
    narrator: &PersonaVoiceSpec,
    neutral_f0_hz: Option<f32>,
    custom_anchor: Option<(&Path, Option<&str>)>,
    engine: &mut VoiceCloneEngine,
    profile: &ReadingProfile,
    mastering: MasteringPreset,
    tonic_emphasis_enabled: bool,
    seed_override: Option<u64>,
) -> Result<AuditionSynthesizedAudio> {
    let clean_text = sanitize_fr_for_tts(&blk.text);
    if clean_text.trim().is_empty() {
        anyhow::bail!("Cannot audition an empty French text line");
    }

    let mut effective_persona = narrator.clone();
    if let Some(seed) = seed_override {
        effective_persona.default_seed = seed;
    }
    let mut used_custom_anchor = false;
    if let Some((wav_path, ref_text)) = custom_anchor {
        if wav_path.exists() {
            effective_persona.anchors.insert(
                blk.emotion,
                audiobook_tts::VoiceAnchorClip {
                    wav_path: wav_path.to_path_buf(),
                    ref_text: ref_text
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string),
                },
            );
            used_custom_anchor = true;
        }
    }

    let is_isolated_shout = blk.emotion == EmotionBucket::Anger
        && !blk.has_attribution
        && (blk.intensity >= 0.88 || blk.en_f0_p90_st >= 12.0);
    let shout_pitch_lift = if is_isolated_shout && blk.en_f0_p90_st >= 12.0 {
        0.6_f32
    } else {
        0.0
    };
    let shout_pace_lift = if is_isolated_shout && blk.en_f0_p90_st >= 12.0 {
        1.06_f32
    } else {
        1.0
    };
    let effective_char_pitch = clamp_character_pitch_for_narrator_f0(
        blk.character_pitch_shift_st + shout_pitch_lift,
        neutral_f0_hz,
    );
    let pitch_guard = if used_custom_anchor {
        None
    } else {
        neutral_f0_hz.map(|nf0| {
            let (mut lo, hi, p95_hi) = profile
                .anchor_rule(blk.emotion, blk.has_dialogue)
                .pitch_bounds_st;
            if is_isolated_shout {
                lo = lo.max(0.4);
            }
            (
                nf0,
                lo + effective_char_pitch,
                hi + effective_char_pitch,
                p95_hi + effective_char_pitch.max(0.0),
            )
        })
    };
    let effective_pace =
        (blk.icl_pace_multiplier * blk.character_pace_scale * shout_pace_lift).clamp(0.84, 1.18);

    // Interactive auditioning caps retries at 3 so latency stays responsive (~1.5-4s).
    let (clip, attempts) = synthesize_clone_guarded(
        engine,
        &clean_text,
        &clean_text,
        &effective_persona,
        blk.emotion,
        None,
        blk.pacing,
        effective_pace,
        effective_char_pitch,
        pitch_guard,
        None,
        3,
        true,
        Language::French,
        None,
    )?;

    let sample_rate = clip.audio.sample_rate;
    let trimmed = trim_silence_asymmetric(&clip.audio.samples, sample_rate, -60.0, 90, 140);
    let mut mastered = normalize_rms_db(&trimmed, blk.target_rms_db, -1.0);
    apply_mastering_preset(&mut mastered, sample_rate, mastering);
    if let Some(ref aside) = blk.parenthetical_aside {
        if let Some((sr_ratio, er_ratio)) = parenthetical_aside_char_ratios(&clean_text, aside) {
            mastered = apply_parenthetical_aside_window(&mastered, sample_rate, sr_ratio, er_ratio);
        }
    }
    if tonic_emphasis_enabled && !blk.word_emphases.is_empty() {
        let targets: Vec<TonicEmphasisTarget> = blk
            .word_emphases
            .iter()
            .map(|we| TonicEmphasisTarget {
                fr_word: we.fr_word.clone(),
                fr_word_index: we.fr_word_index,
                target_add_ms: we.target_vowel_stretch_ms,
            })
            .collect();
        let (stretched, _reps) =
            apply_tonic_emphases_to_clip(&mastered, sample_rate, &clean_text, &targets, None);
        mastered = stretched;
    }
    apply_asymmetric_cosine_fades(&mut mastered, sample_rate, 22, 0);
    let _extended_tail = apply_adaptive_eos_tail_decay(&mut mastered, sample_rate);
    let duration_secs = mastered.len() as f64 / f64::from(sample_rate.max(1));

    Ok(AuditionSynthesizedAudio {
        samples: mastered,
        sample_rate,
        duration_secs,
        wall_ms: clip.wall_ms,
        rtf: clip.rtf,
        attempts,
        effective_pitch_st: effective_char_pitch,
        effective_pace,
        used_emotion: blk.emotion,
        used_custom_anchor,
    })
}

/// Parse an optional Qwen3-TTS target language label (e.g. `"Russian"`, `"it"`, `"French"`),
/// falling back to `Language::French` when unset or unrecognized.
pub fn parse_qwen_language(spec: Option<&str>) -> Language {
    let Some(raw) = spec.map(str::trim).filter(|s| !s.is_empty()) else {
        return Language::French;
    };
    raw.parse::<Language>().unwrap_or_else(|_| {
        tracing::warn!("Unrecognized Qwen3-TTS language override '{raw}'; falling back to French");
        Language::French
    })
}

fn text_has_bark_verb(text: &str) -> bool {
    let low = text.to_lowercase();
    [
        "aboie", "aboya", "hurle", "hurla", "crie", "cria", "rugit", "tonne", "tonna", "beugle",
        "tempête",
    ]
    .iter()
    .any(|v| low.contains(v))
}

/// Long-term relative band-energy signature used to seat heterogeneous cast voices inside the
/// narrator's exact studio microphone booth (`0 VRAM`, pure Rust RBJ biquad matching).
#[derive(Debug, Clone, Copy)]
struct BoothEqProfile {
    low_db: f32,  // 50..220 Hz chest body
    pres_db: f32, // 1000..4000 Hz nasal/megaphone presence
    air_db: f32,  // 4000..10000 Hz top-end sheen
}

fn fft_radix2(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let ang = -2.0 * std::f32::consts::PI / (len as f32);
        let wlen_r = ang.cos();
        let wlen_i = ang.sin();
        let half = len >> 1;
        for i in (0..n).step_by(len) {
            let mut wr = 1.0f32;
            let mut wi = 0.0f32;
            for k in 0..half {
                let u_r = re[i + k];
                let u_i = im[i + k];
                let v_r = re[i + k + half] * wr - im[i + k + half] * wi;
                let v_i = re[i + k + half] * wi + im[i + k + half] * wr;
                re[i + k] = u_r + v_r;
                im[i + k] = u_i + v_i;
                re[i + k + half] = u_r - v_r;
                im[i + k + half] = u_i - v_i;
                let next_wr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = next_wr;
            }
        }
        len <<= 1;
    }
}

fn compute_booth_eq_profile(samples: &[f32], sample_rate: u32) -> Option<BoothEqProfile> {
    const N: usize = 1024;
    if samples.len() < N || sample_rate == 0 {
        return None;
    }
    let hann: Vec<f32> = (0..N)
        .map(|i| 0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / (N - 1) as f32).cos()))
        .collect();
    let mut re = vec![0.0f32; N];
    let mut im = vec![0.0f32; N];
    let mut e_low = 0.0f64;
    let mut e_pres = 0.0f64;
    let mut e_air = 0.0f64;
    let mut e_tot = 0.0f64;
    let mut frames = 0usize;
    let bin_hz = sample_rate as f32 / N as f32;
    let hop = N / 2;
    let active_thr = 10.0_f32.powf(-45.0 / 20.0);

    let mut pos = 0usize;
    while pos + N <= samples.len() {
        let seg = &samples[pos..pos + N];
        if compute_rms(seg) >= active_thr {
            for i in 0..N {
                re[i] = seg[i] * hann[i];
                im[i] = 0.0;
            }
            fft_radix2(&mut re, &mut im);
            for k in 1..=(N / 2) {
                let f = k as f32 * bin_hz;
                let p = (re[k] * re[k] + im[k] * im[k]) as f64;
                e_tot += p;
                if (50.0..220.0).contains(&f) {
                    e_low += p;
                } else if (1_000.0..4_000.0).contains(&f) {
                    e_pres += p;
                } else if (4_000.0..10_000.0).contains(&f) {
                    e_air += p;
                }
            }
            frames += 1;
        }
        pos += hop;
    }
    if frames == 0 || e_tot <= 1e-12 {
        return None;
    }
    Some(BoothEqProfile {
        low_db: (10.0 * (e_low / e_tot + 1e-12).log10()) as f32,
        pres_db: (10.0 * (e_pres / e_tot + 1e-12).log10()) as f32,
        air_db: (10.0 * (e_air / e_tot + 1e-12).log10()) as f32,
    })
}

fn apply_biquad_in_place(samples: &mut [f32], b0: f32, b1: f32, b2: f32, a1: f32, a2: f32) {
    let mut x1 = 0.0f32;
    let mut x2 = 0.0f32;
    let mut y1 = 0.0f32;
    let mut y2 = 0.0f32;
    for s in samples.iter_mut() {
        let x0 = *s;
        let y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
        x2 = x1;
        x1 = x0;
        y2 = y1;
        y1 = y0;
        *s = y0;
    }
}

fn apply_low_shelf(samples: &mut [f32], sr: f32, freq: f32, gain_db: f32) {
    if gain_db.abs() < 0.2 {
        return;
    }
    let a = 10.0_f32.powf(gain_db / 40.0);
    let w0 = 2.0 * std::f32::consts::PI * freq / sr;
    let cw = w0.cos();
    let sw = w0.sin();
    let alpha = sw / 2.0 * ((a + 1.0 / a) * (1.0 / 0.75 - 1.0) + 2.0).max(0.0).sqrt();
    let sa = 2.0 * a.sqrt() * alpha;
    let a0 = (a + 1.0) + (a - 1.0) * cw + sa;
    let b0 = (a * ((a + 1.0) - (a - 1.0) * cw + sa)) / a0;
    let b1 = (2.0 * a * ((a - 1.0) - (a + 1.0) * cw)) / a0;
    let b2 = (a * ((a + 1.0) - (a - 1.0) * cw - sa)) / a0;
    let a1 = (-2.0 * ((a - 1.0) + (a + 1.0) * cw)) / a0;
    let a2 = ((a + 1.0) + (a - 1.0) * cw - sa) / a0;
    apply_biquad_in_place(samples, b0, b1, b2, a1, a2);
}

fn apply_high_shelf(samples: &mut [f32], sr: f32, freq: f32, gain_db: f32) {
    if gain_db.abs() < 0.2 {
        return;
    }
    let a = 10.0_f32.powf(gain_db / 40.0);
    let w0 = 2.0 * std::f32::consts::PI * freq / sr;
    let cw = w0.cos();
    let sw = w0.sin();
    let alpha = sw / 2.0 * ((a + 1.0 / a) * (1.0 / 0.75 - 1.0) + 2.0).max(0.0).sqrt();
    let sa = 2.0 * a.sqrt() * alpha;
    let a0 = (a + 1.0) - (a - 1.0) * cw + sa;
    let b0 = (a * ((a + 1.0) + (a - 1.0) * cw + sa)) / a0;
    let b1 = (-2.0 * a * ((a - 1.0) + (a + 1.0) * cw)) / a0;
    let b2 = (a * ((a + 1.0) + (a - 1.0) * cw - sa)) / a0;
    let a1 = (2.0 * ((a - 1.0) - (a + 1.0) * cw)) / a0;
    let a2 = ((a + 1.0) - (a - 1.0) * cw - sa) / a0;
    apply_biquad_in_place(samples, b0, b1, b2, a1, a2);
}

fn apply_peaking_eq(samples: &mut [f32], sr: f32, freq: f32, q: f32, gain_db: f32) {
    if gain_db.abs() < 0.2 {
        return;
    }
    let a = 10.0_f32.powf(gain_db / 40.0);
    let w0 = 2.0 * std::f32::consts::PI * freq / sr;
    let cw = w0.cos();
    let alpha = w0.sin() / (2.0 * q);
    let a0 = 1.0 + alpha / a;
    let b0 = (1.0 + alpha * a) / a0;
    let b1 = (-2.0 * cw) / a0;
    let b2 = (1.0 - alpha * a) / a0;
    let a1 = (-2.0 * cw) / a0;
    let a2 = (1.0 - alpha / a) / a0;
    apply_biquad_in_place(samples, b0, b1, b2, a1, a2);
}

fn text_has_dark_dread_cue(text: &str) -> bool {
    let low = text.to_lowercase();
    const DREAD_CUES: &[&str] = &[
        "personne ne sortira vivant",
        "faits comme des rats",
        "morts",
        "mourir",
        "crever",
        "égorger",
        "fosse",
        "catastrophe",
        "piège",
        "sang",
        "cadavre",
        "tuer",
        "menace",
        "déjà là",
        "trop tard",
    ];
    DREAD_CUES.iter().any(|c| low.contains(c))
}

fn apply_booth_eq_match(
    samples: &mut [f32],
    sample_rate: u32,
    target: &BoothEqProfile,
    gentle_icl: bool,
) -> (f32, f32, f32) {
    let Some(cur) = compute_booth_eq_profile(samples, sample_rate) else {
        return (0.0, 0.0, 0.0);
    };
    let (low_g, pres_g, air_g) = if gentle_icl {
        // Clean studio ICL anchors already share mic acoustics; keep EQ subtle so deep 80 Hz
        // gravelly bass and higher young voices retain their full natural spectral identity.
        (
            ((target.low_db - cur.low_db) * 0.25).clamp(-2.0, 2.0),
            ((target.pres_db - cur.pres_db) * 0.25).clamp(-2.5, 2.0),
            ((target.air_db - cur.air_db) * 0.25).clamp(-1.5, 1.5),
        )
    } else {
        (
            ((target.low_db - cur.low_db) * 0.55).clamp(-4.5, 6.0),
            ((target.pres_db - cur.pres_db) * 0.65).clamp(-7.5, 4.0),
            ((target.air_db - cur.air_db) * 0.45).clamp(-3.5, 4.0),
        )
    };
    let sr = sample_rate as f32;
    apply_low_shelf(samples, sr, 220.0, low_g);
    apply_peaking_eq(samples, sr, 2_100.0, 0.80, pres_g);
    apply_high_shelf(samples, sr, 5_500.0, air_g);
    (low_g, pres_g, air_g)
}

/// Transparent soft-knee sample limiter: linear below `knee = 0.78 * ceil`, smoothly saturating
/// via `tanh` into `[0, ceil]` above `knee` so an isolated consonant plosive spike never drags
/// an entire shouted turn down by 4–5 dB while guaranteeing zero hard clipping.
#[inline]
fn soft_limit_sample(x: f32, ceil: f32) -> f32 {
    let ax = x.abs();
    let knee = ceil * 0.78;
    if ax <= knee {
        return x;
    }
    let headroom = (ceil - knee).max(1e-4);
    let excess = ax - knee;
    let limited = knee + headroom * (excess / headroom).tanh();
    x.signum() * limited.min(ceil)
}

fn normalize_active_rms_db(
    samples: &[f32],
    sample_rate: u32,
    target_db: f32,
    peak_ceil_db: f32,
) -> Vec<f32> {
    if samples.is_empty() || sample_rate == 0 {
        return samples.to_vec();
    }
    let hop = ((sample_rate as usize) * 20 / 1000).max(32);
    let thr = 10.0_f32.powf(-45.0 / 20.0);
    let mut sum_sq = 0.0f64;
    let mut count = 0usize;
    let mut active_frames = 0usize;
    for chunk in samples.chunks_exact(hop) {
        if compute_rms(chunk) >= thr {
            for &s in chunk {
                sum_sq += (s as f64) * (s as f64);
            }
            count += chunk.len();
            active_frames += 1;
        }
    }
    if active_frames < 3 || count == 0 {
        return normalize_rms_db(samples, target_db, peak_ceil_db);
    }
    let active_rms = (sum_sq / count as f64).sqrt() as f32;
    if active_rms <= 1e-6 {
        return samples.to_vec();
    }
    let desired_gain = (10.0_f32.powf(target_db / 20.0) / active_rms).clamp(0.15, 6.0);
    let peak_ceil = 10.0_f32.powf(peak_ceil_db / 20.0);
    samples
        .iter()
        .map(|&s| soft_limit_sample(s * desired_gain, peak_ceil))
        .collect()
}

fn is_shout_incise_text(incise: &str) -> bool {
    let lower = incise.to_lowercase();
    const VERBS: &[&str] = &[
        "hurla",
        "hurlait",
        "rugit",
        "rugissait",
        "aboya",
        "aboyait",
        "gronda",
        "grondait",
        "brailla",
        "braillait",
        "vociféra",
        "vociférait",
        "gueula",
        "gueulait",
        "tonna",
        "tonnait",
        "cria",
        "criait",
        "écria",
        "fulmina",
        "tempêta",
    ];
    VERBS.iter().any(|v| lower.contains(v))
}

fn is_isolated_shout_block(blk: &SingleNarratorBlock) -> bool {
    blk.emotion == EmotionBucket::Anger
        && !blk.has_attribution
        && (blk.intensity >= 0.74 || blk.en_f0_p90_st >= 12.0)
}

/// Resolve the effective synthesis voice, ICL/x-vector mode, target [`Language`], whether a
/// custom CastBible anchor is active, and output speaker ID for one block.
///
/// Preserves the **Glokta Rule**: only spoken `Dialogue` selects a character's custom voice;
/// `Narration`, `Attribution`, and `InternalMonologue` remain on `"narrator"`.
/// When a dialogue block is an isolated high-energy shout and `custom_anchor_anger_wav` exists,
/// routes to that French shouted anchor in `ICL` mode so genuine shout prosody transfers cleanly.
pub fn resolve_cast_block_voice(
    blk: &SingleNarratorBlock,
    narrator: &PersonaVoiceSpec,
    cast_bible: Option<&BookCastBible>,
    use_cast_voices: bool,
    cross_lingual_map: Option<&HashMap<String, String>>,
) -> (PersonaVoiceSpec, bool, Language, bool, String) {
    let fallback = || {
        (
            narrator.clone(),
            true,
            Language::French,
            false,
            narrator.id.clone(),
        )
    };
    if !use_cast_voices {
        return fallback();
    }
    let Some(bible) = cast_bible else {
        return fallback();
    };

    let make_custom = |char_id: &str, vocal: &crate::character_sheet::VocalSheet, shout: bool| {
        if shout {
            if let (Some(aw), Some(at)) = (
                vocal
                    .custom_anchor_anger_wav
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty() && Path::new(s).exists()),
                vocal
                    .custom_anchor_anger_text
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty()),
            ) {
                let mut anchors = HashMap::new();
                anchors.insert(
                    EmotionBucket::Anger,
                    audiobook_tts::VoiceAnchorClip {
                        wav_path: PathBuf::from(aw),
                        ref_text: Some(at.to_string()),
                    },
                );
                let spec = PersonaVoiceSpec {
                    id: format!("cast_{char_id}"),
                    display_name: format!("Cast shout voice {char_id}"),
                    voice_description: vocal.display_en.clone().unwrap_or_default(),
                    custom_speaker: None,
                    default_seed: narrator.default_seed,
                    default_temperature: 0.85,
                    anchors,
                };
                return Some((spec, true, Language::French, true, char_id.to_string()));
            }
        }
        let wav = vocal.custom_anchor_wav.as_deref()?.trim();
        if wav.is_empty() || !Path::new(wav).exists() {
            return None;
        }
        let ref_text = vocal
            .custom_anchor_text
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let requested_icl = !vocal.custom_anchor_xvec_only.unwrap_or(false);
        let use_icl = requested_icl && ref_text.is_some();
        let lang = parse_qwen_language(vocal.custom_anchor_language.as_deref());
        let mut anchors = HashMap::new();
        anchors.insert(
            EmotionBucket::Neutral,
            audiobook_tts::VoiceAnchorClip {
                wav_path: PathBuf::from(wav),
                ref_text,
            },
        );
        let spec = PersonaVoiceSpec {
            id: format!("cast_{char_id}"),
            display_name: format!("Cast voice {char_id}"),
            voice_description: vocal.display_en.clone().unwrap_or_default(),
            custom_speaker: None,
            default_seed: narrator.default_seed,
            default_temperature: 0.85,
            anchors,
        };
        Some((spec, use_icl, lang, true, char_id.to_string()))
    };

    let find_vocal = |id: &str| {
        bible
            .vocal_sheets
            .iter()
            .find(|v| v.character_id.eq_ignore_ascii_case(id))
    };

    if blk.has_dialogue {
        if let Some(ref raw_cid) = blk.primary_character_id {
            let lookup_id = cross_lingual_map
                .and_then(|m| m.get(raw_cid).map(String::as_str))
                .unwrap_or(raw_cid.as_str());
            if let Some(idx) = find_cast_sheet_index(bible, lookup_id) {
                let sheet = &bible.characters[idx];
                let sheet_id = sheet.character_id.as_str();
                let choleric_tense_shout = blk.emotion == EmotionBucket::Tense
                    && !blk.has_attribution
                    && blk.intensity >= 0.74
                    && blk.text.contains('!')
                    && (matches!(
                        sheet.temperament.primary,
                        crate::character_sheet::TemperamentKind::Choleric
                            | crate::character_sheet::TemperamentKind::BitingGruff
                    ) || matches!(
                        sheet.social_posture,
                        crate::character_sheet::SocialPosture::Commanding
                    ));
                let shout = is_isolated_shout_block(blk) || choleric_tense_shout;
                if let Some(vocal) = find_vocal(sheet_id) {
                    if let Some(resolved) = make_custom(sheet_id, vocal, shout) {
                        return resolved;
                    }
                }
            }
        }
    }

    if let Some(vocal) = find_vocal("narrator") {
        if let Some(resolved) = make_custom("narrator", vocal, false) {
            return resolved;
        }
    }
    fallback()
}

/// Same as [`render_single_narrator_clone_with_profile`], additionally allowing explicit control
/// over surgical TD-PSOLA French tonic-vowel elongation (`tonic_emphasis_enabled`).
#[allow(clippy::too_many_arguments)]
pub fn render_single_narrator_clone_with_options(
    blocks: &[SingleNarratorBlock],
    narrator: &PersonaVoiceSpec,
    library_base_dir: Option<&Path>,
    engine: &mut VoiceCloneEngine,
    out_dir: &Path,
    clips_subdir: &str,
    out_wav_name: &str,
    breath_enabled: bool,
    use_lora_inline_tags: bool,
    resume: bool,
    profile: &ReadingProfile,
    mastering: MasteringPreset,
    tonic_emphasis_enabled: bool,
) -> Result<ChapterRenderManifest> {
    render_single_narrator_clone_with_cast(
        blocks,
        narrator,
        library_base_dir,
        engine,
        out_dir,
        clips_subdir,
        out_wav_name,
        breath_enabled,
        use_lora_inline_tags,
        resume,
        profile,
        mastering,
        tonic_emphasis_enabled,
        None,
        false,
        None,
        None,
    )
}

/// Render fused single-narrator blocks with optional per-character synthetic `VoiceDesign`
/// anchors from [`BookCastBible`] (`use_cast_voices = true`) and optional `subtalker_temperature`
/// override for residual RVQ texture control.
#[allow(clippy::too_many_arguments)]
pub fn render_single_narrator_clone_with_cast(
    blocks: &[SingleNarratorBlock],
    narrator: &PersonaVoiceSpec,
    library_base_dir: Option<&Path>,
    engine: &mut VoiceCloneEngine,
    out_dir: &Path,
    clips_subdir: &str,
    out_wav_name: &str,
    breath_enabled: bool,
    use_lora_inline_tags: bool,
    resume: bool,
    profile: &ReadingProfile,
    mastering: MasteringPreset,
    tonic_emphasis_enabled: bool,
    cast_bible: Option<&BookCastBible>,
    use_cast_voices: bool,
    subtalker_temperature: Option<f64>,
    cross_lingual_map: Option<&HashMap<String, String>>,
) -> Result<ChapterRenderManifest> {
    let t_total = Instant::now();
    let clips_dir = out_dir.join(clips_subdir);
    fs::create_dir_all(&clips_dir)?;

    // Generic Rule #3: Report acoustic anchor calibration status before rendering
    // and capture the narrator's baseline `neutral` F0 for per-block anti-drift pitch QC.
    let mut neutral_f0_hz: Option<f32> = None;
    if !narrator.anchors.is_empty() {
        if let Ok(qc_list) = validate_anchor_bank(&narrator.anchors, library_base_dir) {
            if !qc_list.is_empty() {
                println!("  Anchor Acoustic QC (Rule #3):");
                for v in &qc_list {
                    if v.emotion == EmotionBucket::Neutral {
                        neutral_f0_hz = v.acoustics.median_f0_hz;
                    }
                    let st_str = v
                        .pitch_delta_st
                        .map(|s| format!("{s:+.1}st"))
                        .unwrap_or_else(|| "  n/a".into());
                    let status = if v.passed {
                        "PASS".to_string()
                    } else {
                        format!("WARN({})", v.issues.join("; "))
                    };
                    println!(
                        "    - {:<7} art={:>5.1} car/s ({:.2}x, pause={:>2.0}%) | F0={:>5.1}Hz ({:>6}) | {}",
                        v.emotion.as_str(),
                        v.acoustics.art_chars_per_sec,
                        v.rate_ratio_vs_neutral,
                        v.acoustics.pause_ratio * 100.0,
                        v.acoustics.median_f0_hz.unwrap_or(0.0),
                        st_str,
                        status
                    );
                }
            }
        }
    }

    let mut stitched_samples: Vec<f32> = Vec::new();
    let mut entries: Vec<RenderedNodeEntry> = Vec::with_capacity(blocks.len());
    let mut sample_rate = 24_000u32;
    let mut cached_reused = 0usize;
    let mut live_wall_secs = 0.0f64;
    let mut live_audio_secs = 0.0f64;
    let mut narrator_booth_eq: Option<BoothEqProfile> = None;
    let mut carryover_remaining_ms: u64 = 0;
    let mut carryover_is_incise_next = false;
    let mut prev_high_arousal_dialogue = false;
    let effective_subtalker_temp =
        subtalker_temperature.or(if use_cast_voices { Some(0.85) } else { None });

    for (idx, blk) in blocks.iter().enumerate() {
        let clip_wav = clips_dir.join(format!("block_{:04}.wav", blk.block_id));
        let is_blk_shout = blk.has_dialogue && is_isolated_shout_block(blk);
        let (
            mut effective_persona,
            mut use_icl,
            mut target_lang,
            mut used_custom_anchor,
            mut effective_speaker_id,
        ) = resolve_cast_block_voice(
            blk,
            narrator,
            cast_bible,
            use_cast_voices,
            cross_lingual_map,
        );

        // Empirical audiobook emotional carryover: when a character shouts or delivers high-arousal
        // dramatic dialogue (`Fear`/`Tense`/`Anger`), the immediately following narrator incise
        // (`hurla Marek.`, `bafouilla Soren...`, `couina Soren...`) rides the dramatic tension via
        // the narrator's tense ICL anchor instead of snapping cold back to flat calm neutral.
        let mut carryover_rms_boost_db = 0.0f32;
        let mut used_carryover_icl = false;
        let is_dramatic_narrator_incise =
            !blk.has_dialogue && blk.has_attribution && prev_high_arousal_dialogue;
        let is_tense_narration = !blk.has_dialogue
            && !blk.has_attribution
            && matches!(
                blk.emotion,
                EmotionBucket::Tense | EmotionBucket::Fear | EmotionBucket::Anger
            )
            && blk.arousal_level >= 2;
        if use_cast_voices
            && !blk.has_dialogue
            && (is_dramatic_narrator_incise
                || is_tense_narration
                || (carryover_remaining_ms > 0
                    && (carryover_is_incise_next || text_has_bark_verb(&blk.text))))
        {
            carryover_rms_boost_db = if carryover_is_incise_next {
                1.2
            } else if is_dramatic_narrator_incise {
                0.5
            } else {
                0.3
            };
            if let Some(bible) = cast_bible {
                if let Some(narr_vocal) = bible
                    .vocal_sheets
                    .iter()
                    .find(|v| v.character_id.eq_ignore_ascii_case("narrator"))
                {
                    if let (Some(aw), Some(at)) = (
                        narr_vocal
                            .custom_anchor_anger_wav
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| !s.is_empty() && Path::new(s).exists()),
                        narr_vocal
                            .custom_anchor_anger_text
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| !s.is_empty()),
                    ) {
                        let mut anchors = HashMap::new();
                        anchors.insert(
                            EmotionBucket::Anger,
                            audiobook_tts::VoiceAnchorClip {
                                wav_path: PathBuf::from(aw),
                                ref_text: Some(at.to_string()),
                            },
                        );
                        effective_persona = PersonaVoiceSpec {
                            id: "cast_narrator".to_string(),
                            display_name: "Narrator carryover tense voice".to_string(),
                            voice_description: String::new(),
                            custom_speaker: None,
                            default_seed: narrator.default_seed,
                            default_temperature: 0.78,
                            anchors,
                        };
                        use_icl = true;
                        target_lang = Language::French;
                        used_custom_anchor = true;
                        effective_speaker_id = "narrator".to_string();
                        used_carryover_icl = true;
                    }
                }
            }
        }
        let (raw_audio, cached, attempts, wall_ms, rtf, used_instruct) =
            if resume && clip_wav.exists() && is_non_empty_file(&clip_wav) {
                let buf = AudioBuffer::load(&clip_wav)?;
                cached_reused += 1;
                (buf, true, 0, 0.0, 0.0, "cached".to_string())
            } else {
                let is_isolated_shout = is_isolated_shout_block(blk);
                let shout_pitch_lift =
                    if !used_custom_anchor && is_isolated_shout && blk.en_f0_p90_st >= 12.0 {
                        0.6_f32
                    } else {
                        0.0
                    };
                let shout_pace_lift =
                    if !used_custom_anchor && is_isolated_shout && blk.en_f0_p90_st >= 12.0 {
                        1.06_f32
                    } else {
                        1.0
                    };
                // Never apply destructive >1.2 st DSP pitch shifting onto ICL reference anchors;
                // bespoke cast anchors stay at exact 0.0 st!
                let effective_char_pitch = if used_custom_anchor {
                    0.0
                } else {
                    clamp_character_pitch_for_narrator_f0(
                        (blk.character_pitch_shift_st + shout_pitch_lift).clamp(-1.2, 1.2),
                        neutral_f0_hz,
                    )
                };
                let pitch_guard = if used_custom_anchor {
                    None
                } else {
                    neutral_f0_hz.map(|nf0| {
                        let (mut lo, hi, p95_hi) = profile
                            .anchor_rule(blk.emotion, blk.has_dialogue)
                            .pitch_bounds_st;
                        if is_isolated_shout {
                            // Reject flat mumbled takes of screamed/barked dialogue so Qwen3 rerolls for projection!
                            lo = lo.max(0.4);
                        }
                        (
                            nf0,
                            lo + effective_char_pitch,
                            hi + effective_char_pitch,
                            p95_hi + effective_char_pitch.max(0.0),
                        )
                    })
                };
                let synth_text = if use_lora_inline_tags {
                    format!("{} {}", lora_inline_tag_for_block(blk), blk.text)
                } else {
                    blk.text.clone()
                };
                // Keep bespoke cast anchors untouched (zero WSOLA stretch/pitch-shift).
                let effective_pace = if used_custom_anchor {
                    1.0
                } else {
                    (blk.icl_pace_multiplier * blk.character_pace_scale * shout_pace_lift)
                        .clamp(0.84, 1.18)
                };
                let anchor_emotion = if used_custom_anchor {
                    if effective_persona
                        .anchors
                        .contains_key(&EmotionBucket::Anger)
                    {
                        EmotionBucket::Anger
                    } else {
                        EmotionBucket::Neutral
                    }
                } else {
                    blk.emotion
                };
                let effective_base_dir = if used_custom_anchor {
                    None
                } else {
                    library_base_dir
                };
                let max_internal_silence_ms = if is_isolated_shout
                    || matches!(blk.pacing, Pacing::Urgent | Pacing::Fast)
                    || (blk.has_dialogue && blk.arousal_level >= 2)
                {
                    Some(460u32)
                } else {
                    None
                };
                let (clip, tries) = synthesize_clone_guarded(
                    engine,
                    &synth_text,
                    &blk.text,
                    &effective_persona,
                    anchor_emotion,
                    effective_base_dir,
                    blk.pacing,
                    effective_pace,
                    effective_char_pitch,
                    pitch_guard,
                    max_internal_silence_ms,
                    5,
                    use_icl,
                    target_lang,
                    effective_subtalker_temp,
                )?;
                clip.save_wav(&clip_wav)?;
                live_wall_secs += clip.wall_ms / 1000.0;
                live_audio_secs += clip.duration_secs;
                let instr = clip.used_instruct.unwrap_or_default();
                (clip.audio, false, tries, clip.wall_ms, clip.rtf, instr)
            };

        sample_rate = raw_audio.sample_rate;
        // Compensate for the natural air pad preserved by `trim_silence_asymmetric` without
        // crushing short pauses down to zero.
        let effective_pre_ms = if idx == 0 {
            blk.pause_before_ms
        } else if blk.pause_before_ms == 0 {
            0
        } else {
            blk.pause_before_ms
                .saturating_sub(profile.air_pad_compensation_ms)
                .max(35)
        };
        let pre_zeros = ((sample_rate as u64 * effective_pre_ms as u64) / 1000) as usize;
        if breath_enabled && blk.insert_soft_breath && blk.pause_before_ms >= 240 {
            // Place a subtle 165ms studio inhalation breath ~45ms before speech onset
            let breath = generate_soft_breath(sample_rate, 165, -36.0);
            let tail_gap = ((sample_rate as u64 * 45) / 1000) as usize;
            let lead_zeros = pre_zeros.saturating_sub(breath.len() + tail_gap);
            stitched_samples.resize(stitched_samples.len() + lead_zeros, 0.0);
            stitched_samples.extend_from_slice(&breath);
            stitched_samples.resize(stitched_samples.len() + tail_gap, 0.0);
        } else {
            stitched_samples.resize(stitched_samples.len() + pre_zeros, 0.0);
        }
        let timeline_start_ms =
            ((stitched_samples.len() as u64) * 1000) / (sample_rate as u64).max(1);

        // Preserve generous 90 ms natural air head-pad at -60 dBFS so soft initial fricatives
        // (/s, f, ʃ/) keep their full neural onset, then smooth abrupt EOS endings via adaptive
        // fricative / studio room-decay release instead of fade-chopping into final consonants.
        let mut trimmed = trim_silence_asymmetric(&raw_audio.samples, sample_rate, -60.0, 90, 140);

        // Unified Studio Booth EQ Matching: measure long-term band energy on the first calm
        // narrator clip, then gently glue non-narrator cast clips into the same close-mic booth
        // (subtle +/-2 dB for clean matched ICL studio anchors; stronger for mismatched xvec).
        if use_cast_voices {
            if !blk.has_dialogue && effective_speaker_id == "narrator" && !used_carryover_icl {
                if narrator_booth_eq.is_none() && trimmed.len() >= (sample_rate as usize) {
                    narrator_booth_eq = compute_booth_eq_profile(&trimmed, sample_rate);
                }
            } else if let Some(ref target_eq) = narrator_booth_eq {
                let (low_g, pres_g, air_g) =
                    apply_booth_eq_match(&mut trimmed, sample_rate, target_eq, use_icl);
                if low_g.abs() >= 0.8 || pres_g.abs() >= 0.8 {
                    tracing::info!(
                        "BoothEQ B{:02} ({effective_speaker_id}): low={low_g:+.1}dB pres={pres_g:+.1}dB air={air_g:+.1}dB",
                        blk.block_id
                    );
                }
            }
        }

        // Normalize on active speech frames (> -45 dBFS) with soft-knee limiting so single
        // plosive spikes never drag shouts below narration; keep shout punch realistic (+3 dB).
        let eff_target_rms_db = if use_cast_voices {
            let base = if is_blk_shout {
                -17.5_f32
            } else if blk.has_dialogue && blk.emotion == EmotionBucket::Fear {
                -21.0_f32
            } else if !blk.has_dialogue {
                -20.4_f32
            } else {
                blk.target_rms_db.clamp(-21.2, -18.5)
            };
            (base + carryover_rms_boost_db).clamp(-22.0, -17.0)
        } else {
            blk.target_rms_db
        };
        let mut mastered = if use_cast_voices {
            normalize_active_rms_db(&trimmed, sample_rate, eff_target_rms_db, -1.0)
        } else {
            normalize_rms_db(&trimmed, eff_target_rms_db, -1.0)
        };
        apply_mastering_preset(&mut mastered, sample_rate, mastering);
        if let Some(ref aside) = blk.parenthetical_aside {
            if let Some((sr_ratio, er_ratio)) = parenthetical_aside_char_ratios(&blk.text, aside) {
                mastered =
                    apply_parenthetical_aside_window(&mastered, sample_rate, sr_ratio, er_ratio);
            }
        }
        if tonic_emphasis_enabled && !blk.word_emphases.is_empty() {
            let targets: Vec<TonicEmphasisTarget> = blk
                .word_emphases
                .iter()
                .map(|we| TonicEmphasisTarget {
                    fr_word: we.fr_word.clone(),
                    fr_word_index: we.fr_word_index,
                    target_add_ms: we.target_vowel_stretch_ms,
                })
                .collect();
            let (stretched, reps) =
                apply_tonic_emphases_to_clip(&mastered, sample_rate, &blk.text, &targets, None);
            if !reps.is_empty() {
                mastered = stretched;
                for rep in &reps {
                    println!(
                        "    [TonicStress] B{:02} '{}' (/{}/) +{:.0}ms ({} periods @ {:.0}Hz, t={}ms)",
                        blk.block_id,
                        rep.word,
                        rep.grapheme,
                        rep.added_ms,
                        rep.periods_inserted,
                        rep.pitch_hz,
                        rep.nucleus_center_ms
                    );
                }
            }
        }
        apply_asymmetric_cosine_fades(&mut mastered, sample_rate, 22, 0);
        let _extended_tail = apply_adaptive_eos_tail_decay(&mut mastered, sample_rate);
        let dur_secs = mastered.len() as f64 / sample_rate as f64;
        stitched_samples.extend_from_slice(&mastered);

        let timeline_end_ms =
            ((stitched_samples.len() as u64) * 1000) / (sample_rate as u64).max(1);
        let post_zeros = ((sample_rate as u64 * blk.pause_after_ms as u64) / 1000) as usize;
        stitched_samples.resize(stitched_samples.len() + post_zeros, 0.0);

        if is_blk_shout {
            carryover_remaining_ms = 2_400;
            carryover_is_incise_next = true;
        } else if carryover_remaining_ms > 0 {
            carryover_is_incise_next = false;
            let elapsed_ms = (dur_secs * 1000.0) as u64 + u64::from(blk.pause_before_ms);
            carryover_remaining_ms = carryover_remaining_ms.saturating_sub(elapsed_ms);
        }
        prev_high_arousal_dialogue = blk.has_dialogue && (is_blk_shout || blk.arousal_level >= 2);

        let char_tag = if used_carryover_icl {
            format!(" [{effective_speaker_id}:carryover-icl:{target_lang:?}]")
        } else if used_custom_anchor {
            format!(
                " [{effective_speaker_id}:{}:{target_lang:?}]",
                if use_icl { "icl" } else { "xvec" }
            )
        } else if blk.character_pitch_shift_st.abs() >= 0.25 {
            format!(" st={:+.1}", blk.character_pitch_shift_st)
        } else {
            String::new()
        };
        println!(
            "  [A {:02}/{:02}] B{:02} {:<7} p={:.2}x{} ({:.2}) | {:>5.2}s | {} | {}",
            idx + 1,
            blocks.len(),
            blk.block_id,
            blk.emotion.as_str(),
            if used_custom_anchor {
                1.0
            } else {
                (blk.icl_pace_multiplier * blk.character_pace_scale).clamp(0.84, 1.16)
            },
            char_tag,
            blk.intensity,
            dur_secs,
            if cached {
                "CACHED   ".to_string()
            } else {
                format!("RTF={rtf:.2} ({attempts}x)")
            },
            blk.text.chars().take(50).collect::<String>()
        );

        entries.push(RenderedNodeEntry {
            node_id: blk.block_id,
            paragraph_id: blk.paragraph_id,
            speaker_id: effective_speaker_id,
            segment_kind: if blk.has_dialogue {
                SegmentKind::Dialogue
            } else {
                SegmentKind::Narration
            },
            emotion: blk.emotion,
            pacing: blk.pacing,
            sanitized_text: blk.text.clone(),
            instruct: used_instruct,
            wav_path: clip_wav,
            cached,
            attempts,
            duration_secs: dur_secs,
            wall_ms,
            rtf,
            timeline_start_ms,
            timeline_end_ms,
            pause_before_ms: blk.pause_before_ms,
            pause_after_ms: blk.pause_after_ms,
        });
    }

    let room_tone_db = match mastering {
        MasteringPreset::StudioRaw => -60.0,
        MasteringPreset::DefizzClean => -74.0,
    };
    mix_studio_room_tone(&mut stitched_samples, room_tone_db);
    let out_wav = out_dir.join(out_wav_name);
    let final_buf = AudioBuffer::new(stitched_samples, sample_rate);
    final_buf.save(&out_wav)?;

    let total_audio_secs = final_buf.duration() as f64;
    let manifest = ChapterRenderManifest {
        output_wav: out_wav,
        sample_rate,
        total_nodes_rendered: entries.len(),
        cached_nodes_reused: cached_reused,
        total_audio_secs,
        total_render_wall_secs: t_total.elapsed().as_secs_f64(),
        mean_live_rtf: if live_audio_secs > 1e-6 {
            live_wall_secs / live_audio_secs
        } else {
            0.0
        },
        nodes: entries,
    };
    let manifest_stem = out_wav_name.trim_end_matches(".wav");
    fs::write(
        out_dir.join(format!("manifest_{manifest_stem}.json")),
        serde_json::to_string_pretty(&manifest)?,
    )?;
    Ok(manifest)
}

/// Allowed `(min_med_st, max_med_st, max_p95_st)` pitch deviation (in semitones vs the narrator's
/// `neutral` anchor) for a synthesized block before triggering a deterministic seed retry.
/// - `max_med_st` catches whole-block register jumps (e.g. `+3.9 st` on neutral `B19`).
/// - `max_p95_st` catches brief falsetto screams (e.g. `248 Hz` on `"Ciel!"` in `B29`) hidden by a
///   normal baritone attribution incise.
pub fn block_pitch_bounds_st(
    emotion: EmotionBucket,
    has_dialogue: bool,
) -> Option<(f32, f32, f32)> {
    match emotion {
        EmotionBucket::Neutral => Some((-3.5, 2.2, 9.0)),
        EmotionBucket::Ominous => Some((-4.0, 2.4, 9.0)),
        EmotionBucket::Warm | EmotionBucket::Ironic | EmotionBucket::Sad | EmotionBucket::Cold => {
            Some((-4.0, 3.0, 9.5))
        }
        EmotionBucket::Tense => {
            if has_dialogue {
                Some((-2.8, 5.5, 10.5))
            } else {
                Some((-2.8, 3.6, 9.5))
            }
        }
        EmotionBucket::Fear => Some((0.0, 6.0, 12.0)),
        EmotionBucket::Anger => Some((-1.8, 6.0, 12.0)),
        EmotionBucket::Whisper => Some((-4.5, 3.5, 9.5)),
    }
}

/// Detect artificial TTS dead-silence dropouts (`>= 260 ms` below `-48 dBFS`) that cut off a short
/// orphaned word tail (`40..=480 ms`) at the end of a block with no punctuation in the last 24
/// characters (e.g. `"Henderson et Ogilvy n'étaient [350ms DEAD] pas là."`).
///
/// Returns `Some(gap_ms)` when a spurious dropout is detected so `synthesize_clone_guarded`
/// automatically re-rolls with the next deterministic seed (`0 VRAM`, `< 0.3 ms`).
pub fn detect_orphan_tail_dropout_ms(
    samples: &[f32],
    sample_rate: u32,
    spoken_text: &str,
) -> Option<u32> {
    if samples.is_empty() || sample_rate == 0 {
        return None;
    }
    let body = spoken_text
        .trim()
        .trim_end_matches(['.', '!', '?', '…', ' ']);
    let tail_chars: Vec<char> = body.chars().rev().take(24).collect();
    if tail_chars
        .iter()
        .any(|c| matches!(c, ',' | ';' | ':' | '.' | '!' | '?' | '—' | '…'))
    {
        return None;
    }

    let trimmed = trim_silence(samples, sample_rate, -42.0, 15);
    let hop = ((sample_rate as f32 * 0.020).round() as usize).max(16);
    let n_frames = trimmed.len() / hop;
    if n_frames < 50 {
        return None;
    }
    let mut silent = vec![false; n_frames];
    for (idx, flag) in silent.iter_mut().enumerate() {
        let frame = &trimmed[idx * hop..(idx + 1) * hop];
        let rms = compute_rms(frame);
        let db = 20.0 * (rms + 1e-9).log10();
        *flag = db < -48.0;
    }

    let mut i = 0usize;
    while i < n_frames {
        if !silent[i] {
            i += 1;
            continue;
        }
        let start = i;
        while i < n_frames && silent[i] {
            i += 1;
        }
        let end = i;
        let pre_ms = (start * 20) as u32;
        let gap_ms = ((end - start) * 20) as u32;
        let tail_ms = ((n_frames - end) * 20) as u32;
        if pre_ms >= 500 && gap_ms >= 260 && (40..=480).contains(&tail_ms) {
            return Some(gap_ms);
        }
    }
    None
}

/// Detect severe unvoiced high-frequency neural vocoder click/snap bursts (peak sample-to-sample
/// derivative normalized to `-20 dBFS` exceeding `0.65` on an unvoiced `ZCR > 0.38` frame).
///
/// Conservative threshold ignores normal crisp French `/s/` consonants (which are smoothed cleanly
/// by `apply_split_band_deesser`) and only forces a seed retry on harsh codec glitches (`0 VRAM`).
pub fn detect_hf_vocoder_spike(samples: &[f32], sample_rate: u32) -> Option<f32> {
    if samples.len() < 64 || sample_rate == 0 {
        return None;
    }
    let trimmed = trim_silence(samples, sample_rate, -42.0, 15);
    let clip_rms = compute_rms(&trimmed);
    if clip_rms < 0.005 {
        return None;
    }
    let scale = 0.1 / clip_rms; // normalize to -20 dBFS reference
    let hop = ((sample_rate as f32 * 0.020).round() as usize).max(32);
    let mut worst = 0.0f32;
    for chunk in trimmed.chunks_exact(hop) {
        let mut dmax = 0.0f32;
        let mut crossings = 0usize;
        for w in chunk.windows(2) {
            let d = (w[1] - w[0]).abs();
            if d > dmax {
                dmax = d;
            }
            if (w[0] < 0.0 && w[1] >= 0.0) || (w[0] >= 0.0 && w[1] < 0.0) {
                crossings += 1;
            }
        }
        let norm_dmax = dmax * scale;
        let zcr = crossings as f32 / (chunk.len() - 1) as f32;
        if norm_dmax > 0.65 && zcr > 0.38 && norm_dmax > worst {
            worst = norm_dmax;
        }
    }
    if worst > 0.0 {
        Some(worst)
    } else {
        None
    }
}

/// Measure the longest internal dead-silence span (`< -44 dBFS`) strictly inside trimmed speech
/// (ignoring leading/trailing silence). Used to catch mid-turn neural dropouts (`600-700 ms` holes)
/// on urgent or angry dialogue turns and trigger a deterministic seed retry (`0 VRAM`, `< 0.3 ms`).
pub fn detect_internal_dead_silence_ms(
    samples: &[f32],
    sample_rate: u32,
    threshold_ms: u32,
) -> Option<u32> {
    if samples.is_empty() || sample_rate == 0 {
        return None;
    }
    let trimmed = trim_silence(samples, sample_rate, -42.0, 10);
    let hop = ((sample_rate as f32 * 0.020).round() as usize).max(16);
    let n_frames = trimmed.len() / hop;
    if n_frames < 20 {
        return None;
    }
    let thr = 10.0_f32.powf(-44.0 / 20.0);
    let mut max_run = 0usize;
    let mut cur_run = 0usize;
    let mut seen_voice = false;
    for i in 0..n_frames {
        let rms = compute_rms(&trimmed[i * hop..(i + 1) * hop]);
        if rms < thr {
            if seen_voice {
                cur_run += 1;
            }
        } else {
            if seen_voice && cur_run > max_run {
                max_run = cur_run;
            }
            cur_run = 0;
            seen_voice = true;
        }
    }
    let worst_ms = (max_run * 20) as u32;
    if worst_ms >= threshold_ms {
        Some(worst_ms)
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn synthesize_clone_guarded(
    engine: &mut VoiceCloneEngine,
    synth_text: &str,
    spoken_text: &str,
    persona: &PersonaVoiceSpec,
    emotion: EmotionBucket,
    base_dir: Option<&Path>,
    pacing: Pacing,
    icl_pace_multiplier: f32,
    character_pitch_shift_st: f32,
    pitch_guard: Option<(f32, f32, f32, f32)>,
    max_internal_silence_ms: Option<u32>,
    max_retries: u64,
    use_icl: bool,
    language: Language,
    subtalker_temperature: Option<f64>,
) -> Result<(audiobook_tts::SynthesizedClip, u64)> {
    let alnum_chars = spoken_text.chars().filter(|c| c.is_alphanumeric()).count();
    let base_secs = (alnum_chars as f64 / 14.5).max(0.9);
    let pace_mult = match pacing {
        Pacing::Slow => 1.20,
        Pacing::Normal => 1.0,
        Pacing::Fast => 0.90,
        Pacing::Urgent => 0.85,
    };
    let expected_secs = base_secs * pace_mult;
    let max_frames = ((expected_secs * 12.5 * 2.5).ceil() as usize).clamp(64, 520);
    let min_secs = (expected_secs * 0.40).max(0.45);
    let max_secs = (expected_secs * 2.25).max(3.2);

    let attempts = max_retries.max(1);
    let mut best: Option<(audiobook_tts::SynthesizedClip, f64, u64)> = None;

    for attempt in 0..attempts {
        let cfg = SynthesisConfig {
            temperature: Some(persona.default_temperature),
            top_k: 50,
            top_p: 0.9,
            repetition_penalty: 1.05,
            max_frames,
            seed: Some(persona.default_seed.wrapping_add(attempt * 97)),
            subtalker_temperature,
        };
        let clip = engine.synthesize_persona_conditioned(
            synth_text,
            persona,
            emotion,
            base_dir,
            language,
            use_icl,
            icl_pace_multiplier,
            character_pitch_shift_st,
            cfg,
        )?;
        let hit_ceiling = clip.timing.generation_frames + 2 >= max_frames;
        let rms = compute_rms(&clip.audio.samples);

        // Pure-Rust YIN median + p95 + rolling 7-frame sustained peak check (~0.5ms).
        let mut pitch_excursion = 0.0f64;
        let mut pitch_ok = true;
        if let Some((nf0, lo_st, hi_st, p95_hi_st)) = pitch_guard {
            let trimmed = trim_silence(&clip.audio.samples, clip.audio.sample_rate, -42.0, 20);
            let (med_f0, p95_f0, max_sust_f0, voiced) =
                segment_pitch_guard_metrics(&trimmed, clip.audio.sample_rate, 55.0, 420.0);
            if voiced >= 0.20 {
                if let Some(f0) = med_f0 {
                    let st = hz_to_semitones(f0, nf0);
                    if st < lo_st {
                        pitch_ok = false;
                        pitch_excursion += (lo_st - st) as f64;
                    } else if st > hi_st {
                        pitch_ok = false;
                        pitch_excursion += (st - hi_st) as f64;
                    }
                }
                if let Some(p95) = p95_f0 {
                    let p95_st = hz_to_semitones(p95, nf0);
                    if p95_st > p95_hi_st {
                        pitch_ok = false;
                        pitch_excursion += (p95_st - p95_hi_st) as f64;
                    }
                }
                if let Some(sust) = max_sust_f0 {
                    let sust_st = hz_to_semitones(sust, nf0);
                    if sust_st > p95_hi_st {
                        pitch_ok = false;
                        pitch_excursion += (sust_st - p95_hi_st) as f64;
                    }
                    if let Some(f0) = med_f0 {
                        let intra_st = hz_to_semitones(sust, f0);
                        let intra_cap = p95_hi_st + 2.2;
                        if intra_st > intra_cap {
                            pitch_ok = false;
                            pitch_excursion += (intra_st - intra_cap) as f64;
                        }
                    }
                }
            }
        }

        let orphan_gap_ms =
            detect_orphan_tail_dropout_ms(&clip.audio.samples, clip.audio.sample_rate, spoken_text);
        let dead_hole_ms = max_internal_silence_ms.and_then(|thr| {
            detect_internal_dead_silence_ms(&clip.audio.samples, clip.audio.sample_rate, thr)
        });
        let hf_spike = detect_hf_vocoder_spike(&clip.audio.samples, clip.audio.sample_rate);
        let in_window = clip.duration_secs >= min_secs
            && clip.duration_secs <= max_secs
            && !hit_ceiling
            && rms > 0.004
            && pitch_ok
            && orphan_gap_ms.is_none()
            && dead_hole_ms.is_none()
            && hf_spike.is_none();
        if in_window {
            return Ok((clip, attempt + 1));
        }
        let err = (clip.duration_secs - expected_secs).abs()
            + pitch_excursion * 3.0
            + if hit_ceiling { 20.0 } else { 0.0 }
            + if rms <= 0.004 { 50.0 } else { 0.0 }
            + if orphan_gap_ms.is_some() { 15.0 } else { 0.0 }
            + if dead_hole_ms.is_some() { 14.0 } else { 0.0 }
            + hf_spike.map(|s| 12.0 + s * 4.0).unwrap_or(0.0) as f64;
        tracing::warn!(
            "Clone retry {}/{} for '{}': dur={:.2}s (expected ~{:.2}s, frames={}/{}, pitch_exc={:.1}st, orphan_gap={}ms, dead_hole={}ms, hf_spike={:.2})",
            attempt + 1,
            attempts,
            spoken_text.chars().take(36).collect::<String>(),
            clip.duration_secs,
            expected_secs,
            clip.timing.generation_frames,
            max_frames,
            pitch_excursion,
            orphan_gap_ms.unwrap_or(0),
            dead_hole_ms.unwrap_or(0),
            hf_spike.unwrap_or(0.0),
        );
        if best.as_ref().is_none_or(|(_, e, _)| err < *e) {
            best = Some((clip, err, attempt + 1));
        }
    }
    let (clip, _, tries) = best.expect("attempts >= 1");
    Ok((clip, tries))
}

fn synthesize_guarded(
    engine: &VoiceDesignEngine,
    text: &str,
    persona: &PersonaVoiceSpec,
    instruct: &str,
    pacing: Pacing,
    max_retries: u64,
    repetition_penalty: f64,
) -> Result<(audiobook_tts::SynthesizedClip, u64)> {
    let alnum_chars = text.chars().filter(|c| c.is_alphanumeric()).count();
    let base_secs = (alnum_chars as f64 / 14.5).max(0.75);
    let pace_mult = match pacing {
        Pacing::Slow => 1.22,
        Pacing::Normal => 1.0,
        Pacing::Fast => 0.90,
        Pacing::Urgent => 0.85,
    };
    let expected_secs = base_secs * pace_mult;

    // 12.5 Hz codec rate: tight ceiling prevents 80s missed-EOS hallucinations on short shouts.
    let max_frames = ((expected_secs * 12.5 * 2.6).ceil() as usize).clamp(48, 480);
    let min_secs = (expected_secs * 0.35).max(0.28);
    let max_secs = (expected_secs * 2.35).max(2.8);

    let attempts = max_retries.max(1);
    let mut best_clip: Option<(audiobook_tts::SynthesizedClip, f64, u64)> = None;

    for attempt in 0..attempts {
        let cfg = SynthesisConfig {
            temperature: Some(persona.default_temperature),
            top_k: 50,
            top_p: 0.9,
            repetition_penalty,
            max_frames,
            seed: Some(persona.default_seed.wrapping_add(attempt * 97)),
            subtalker_temperature: None,
        };

        let clip = engine.synthesize_raw(text, instruct, Language::French, cfg)?;
        let hit_ceiling = clip.timing.generation_frames + 2 >= max_frames;
        let rms = compute_rms(&clip.audio.samples);
        let in_window = clip.duration_secs >= min_secs
            && clip.duration_secs <= max_secs
            && !hit_ceiling
            && rms > 0.004;

        if in_window {
            return Ok((clip, attempt + 1));
        }

        let err = (clip.duration_secs - expected_secs).abs()
            + if hit_ceiling { 20.0 } else { 0.0 }
            + if rms <= 0.004 { 50.0 } else { 0.0 };

        tracing::warn!(
            "Retry {}/{} for '{}': dur={:.2}s (expected ~{:.2}s, frames={}/{}, rms={:.4})",
            attempt + 1,
            attempts,
            text.chars().take(36).collect::<String>(),
            clip.duration_secs,
            expected_secs,
            clip.timing.generation_frames,
            max_frames,
            rms
        );

        if best_clip.as_ref().is_none_or(|(_, e, _)| err < *e) {
            best_clip = Some((clip, err, attempt + 1));
        }
    }

    let (clip, _, tries) = best_clip.expect("attempts >= 1");
    Ok((clip, tries))
}

fn dynamic_target_rms_db(node: &DeliveryNode) -> f32 {
    if node.segment_kind == SegmentKind::InternalMonologue
        || node.directive.emotion == EmotionBucket::Whisper
    {
        return -23.5;
    }
    if node.segment_kind == SegmentKind::Attribution {
        return -21.0;
    }
    let loud_audio = node
        .prosody
        .as_ref()
        .is_some_and(|p| p.energy_hint == AcousticEnergyHint::Loud || p.z_rms >= 1.2);
    if (matches!(
        node.directive.emotion,
        EmotionBucket::Fear | EmotionBucket::Anger
    ) && node.directive.intensity >= 0.78)
        || loud_audio
    {
        return -18.2;
    }
    -20.0
}

fn calibrated_node_pauses(
    node: &DeliveryNode,
    incoming: TransitionKind,
    is_first: bool,
    is_last: bool,
) -> (u32, u32) {
    let pre = if is_first {
        220
    } else {
        match incoming {
            TransitionKind::SuddenShift => 65,
            TransitionKind::ParagraphBreak => node.pause_before_ms.clamp(480, 950),
            TransitionKind::SpeakerSwitch => {
                if node.segment_kind == SegmentKind::Attribution {
                    85
                } else {
                    150
                }
            }
            TransitionKind::SmoothContinuation => node.pause_before_ms.clamp(90, 260),
        }
    };

    let post = if is_last {
        500
    } else if node.segment_kind == SegmentKind::Attribution {
        110
    } else if node.fr_text.trim_end().ends_with(',') {
        80
    } else {
        node.pause_after_ms.clamp(140, 380)
    };

    (pre, post)
}

fn compute_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples.iter().map(|&s| (s as f64) * (s as f64)).sum();
    (sum_sq / samples.len() as f64).sqrt() as f32
}

fn is_non_empty_file(path: &Path) -> bool {
    fs::metadata(path).map(|m| m.len() > 44).unwrap_or(false)
}

fn deterministic_persona_seed(id: &str) -> u64 {
    let mut h: u64 = 1469598103934665603;
    for b in id.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(1099511628211);
    }
    1000 + (h % 9000)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitizes_french_gutenberg_typography() {
        assert_eq!(
            sanitize_fr_for_tts("--C’est un cylindre--un cylindre artificiel..... _oui_!"),
            "C’est un cylindre — un cylindre artificiel... oui!"
        );
        // Strip decorative scare quotes around words so neural TTS never glitches on `“chat”`
        assert_eq!(
            sanitize_fr_for_tts("ils se mirent à jouer à “chat” au milieu du groupe."),
            "ils se mirent à jouer à chat au milieu du groupe."
        );
        assert_eq!(
            sanitize_fr_for_tts("voir « les hommes morts » sur la lande."),
            "voir les hommes morts sur la lande."
        );
    }

    #[test]
    fn smooths_isolated_calm_narration_pace_while_preserving_sustained_trends() {
        let mk = |id: usize, para: usize, ratio: f32| SingleNarratorBlock {
            block_id: id,
            paragraph_id: para,
            node_ids: vec![id],
            speaker_roles: vec!["narrator".into()],
            primary_character_id: None,
            primary_addressee_id: None,
            character_vocal_cue: None,
            has_dialogue: false,
            has_attribution: false,
            parenthetical_aside: None,
            text: "Phrase calme.".into(),
            emotion: EmotionBucket::Neutral,
            arousal_level: 1,
            intensity: 0.45,
            pacing: Pacing::Normal,
            acting_note: None,
            pause_before_ms: 400,
            pause_after_ms: 0,
            is_sudden_shift: false,
            insert_soft_breath: false,
            target_rms_db: -20.5,
            en_art_rate_ratio: ratio,
            en_max_internal_pause_ms: 150,
            en_z_rms: 0.0,
            en_f0_p90_st: 3.0,
            icl_pace_multiplier: 1.0,
            character_pitch_shift_st: 0.0,
            character_pace_scale: 1.0,
            ml_micropauses: Vec::new(),
            word_emphases: Vec::new(),
        };

        // Ch1 case: single 0.83x sentence flanked by 0.90x and 0.96x -> stays 1.00x (no wobble!)
        let mut ch1 = vec![mk(0, 0, 0.90), mk(1, 0, 0.83), mk(2, 0, 0.96)];
        smooth_calm_narration_pace(&mut ch1);
        assert_eq!(ch1[1].icl_pace_multiplier, 1.00);

        // Ch3 case: single brisk 1.29x sentence after 0.99x -> glides gently to 1.06x (not harsh 1.12x)
        let mut ch3 = vec![mk(0, 0, 0.99), mk(1, 0, 1.29)];
        smooth_calm_narration_pace(&mut ch3);
        assert_eq!(ch3[1].icl_pace_multiplier, 1.06);

        // Genuinely sustained slow paragraph -> glides cleanly to 0.94x (not flattened away!)
        let mut slow_para = vec![mk(0, 1, 0.78), mk(1, 1, 0.79), mk(2, 1, 0.80)];
        smooth_calm_narration_pace(&mut slow_para);
        assert_eq!(slow_para[1].icl_pace_multiplier, 0.94);
    }

    #[test]
    fn detects_orphan_tail_dropout_only_without_nearby_punctuation() {
        let sr = 24_000u32;
        let tone = |ms: usize| -> Vec<f32> {
            let n = (sr as usize * ms) / 1000;
            (0..n)
                .map(|i| 0.25 * (2.0 * std::f32::consts::PI * 120.0 * i as f32 / sr as f32).sin())
                .collect()
        };
        let silence = |ms: usize| -> Vec<f32> { vec![0.0f32; (sr as usize * ms) / 1000] };

        let mut glitched = tone(1800);
        glitched.extend(silence(340));
        glitched.extend(tone(280));

        // Unpunctuated tail ("n'étaient [340ms DEAD] pas là.") -> caught!
        let detected =
            detect_orphan_tail_dropout_ms(&glitched, sr, "Henderson et Ogilvy n’étaient pas là.");
        assert!(
            detected.is_some_and(|ms| ms >= 300),
            "expected orphan dropout >= 300ms, got {detected:?}"
        );

        // Punctuated final clause ("Il se précipita. Ciel !") -> legitimate pause, NOT flagged!
        assert_eq!(
            detect_orphan_tail_dropout_ms(&glitched, sr, "Il se précipita. Ciel !"),
            None
        );

        // Clean continuous speech -> NOT flagged!
        assert_eq!(
            detect_orphan_tail_dropout_ms(&tone(2400), sr, "Henderson et Ogilvy n’étaient pas là."),
            None
        );
    }

    #[test]
    fn detects_severe_hf_vocoder_spike_while_allowing_normal_speech() {
        let sr = 24_000u32;
        let mut speech: Vec<f32> = (0..sr as usize)
            .map(|i| 0.14 * (2.0 * std::f32::consts::PI * 140.0 * i as f32 / sr as f32).sin())
            .collect();
        assert_eq!(detect_hf_vocoder_spike(&speech, sr), None);

        // Inject a violent 25 ms Nyquist-alternating codec snap (dmax > 0.80, ZCR ~ 1.0)
        for (k, s) in speech[12_000..12_600].iter_mut().enumerate() {
            *s = if k % 2 == 0 { 0.55 } else { -0.55 };
        }
        assert!(
            detect_hf_vocoder_spike(&speech, sr).is_some_and(|d| d > 0.65),
            "severe HF codec snap must trigger reroll"
        );
    }

    #[test]
    fn reading_style_and_mastering_preset_parse_cleanly() {
        assert_eq!(
            "neutral".parse::<ReadingStyle>().unwrap(),
            ReadingStyle::Neutral
        );
        assert_eq!(
            "sober".parse::<ReadingStyle>().unwrap(),
            ReadingStyle::Neutral
        );
        assert_eq!(
            "literary".parse::<ReadingStyle>().unwrap(),
            ReadingStyle::Literary
        );
        assert_eq!(
            "theatrical".parse::<ReadingStyle>().unwrap(),
            ReadingStyle::Theatrical
        );
        assert_eq!(
            "faithful".parse::<ReadingStyle>().unwrap(),
            ReadingStyle::Faithful
        );
        assert!("unknown".parse::<ReadingStyle>().is_err());

        assert_eq!(
            "defizz-clean".parse::<MasteringPreset>().unwrap(),
            MasteringPreset::DefizzClean
        );
        assert_eq!(
            "studio-raw".parse::<MasteringPreset>().unwrap(),
            MasteringPreset::StudioRaw
        );
        assert_eq!(
            "raw".parse::<MasteringPreset>().unwrap(),
            MasteringPreset::StudioRaw
        );
        assert!("bogus".parse::<MasteringPreset>().is_err());
    }

    #[test]
    fn reading_profiles_differentiate_pauses_splits_and_anchor_thresholds() {
        use crate::schema::{AttributionSource, DagCoverageStats};
        use audiobook_tts::DeliveryDirective;

        let mk_node = |id: usize,
                       para: usize,
                       kind: SegmentKind,
                       text: &str,
                       emotion: EmotionBucket,
                       intensity: f32,
                       pause_ms: u32| DeliveryNode {
            node_id: id,
            paragraph_id: para,
            source_unit_index: id,
            fr_text: text.to_string(),
            en_text: text.to_string(),
            segment_kind: kind,
            speaker_id: if kind == SegmentKind::Dialogue {
                "speaker_a".to_string()
            } else {
                "narrator".to_string()
            },
            addressee_id: None,
            attribution_source: AttributionSource::NarratorDefault,
            attribution_confidence: 1.0,
            speech_verb: None,
            audio_voice_cluster: None,
            narrator_voice_similarity: None,
            prosody: None,
            word_emphases: Vec::new(),
            directive: DeliveryDirective {
                segment_kind: kind,
                emotion,
                intensity,
                pacing: Pacing::Normal,
                free_note: None,
            },
            rhetorical_stance: None,
            arbitration: None,
            vad_ml: None,
            pause_before_ms: pause_ms,
            pause_after_ms: 100,
            needs_llm_escalation: false,
            escalation_reasons: Vec::new(),
        };

        let dag = ChapterDag {
            scenes: Vec::new(),
            paragraphs: Vec::new(),
            characters: Vec::new(),
            audio_clusters: Vec::new(),
            nodes: vec![
                mk_node(
                    0,
                    0,
                    SegmentKind::Narration,
                    "La salle demeurait silencieuse.",
                    EmotionBucket::Neutral,
                    0.40,
                    200,
                ),
                // Same paragraph, 900 ms dramatic pause, moderate 0.55 Ominous cue
                mk_node(
                    1,
                    0,
                    SegmentKind::Narration,
                    "Une ombre glissa sous la porte.",
                    EmotionBucket::Ominous,
                    0.55,
                    900,
                ),
                // Next paragraph, dialogue with 1500 ms theatrical beat and 0.62 Tense cue
                mk_node(
                    2,
                    1,
                    SegmentKind::Dialogue,
                    "Qui va là ?",
                    EmotionBucket::Tense,
                    0.62,
                    1_500,
                ),
            ],
            edges: Vec::new(),
            stats: DagCoverageStats {
                total_nodes: 3,
                narration_nodes: 2,
                dialogue_nodes: 1,
                attribution_nodes: 0,
                internal_monologue_nodes: 0,
                free_indirect_nodes: 0,
                characters_discovered: 1,
                dialogue_attributed_without_llm: 1,
                dialogue_attribution_pct: 100.0,
                total_resolved_without_llm: 3,
                total_resolved_without_llm_pct: 100.0,
                llm_escalation_count: 0,
                llm_escalation_pct: 0.0,
                audio_clusters_found: 0,
                text_audio_conflicts: 0,
            },
        };

        let neutral = build_single_narrator_blocks_with_profile(
            &dag,
            None,
            None,
            &ReadingProfile::from_style(ReadingStyle::Neutral),
        );
        let theatrical = build_single_narrator_blocks_with_profile(
            &dag,
            None,
            None,
            &ReadingProfile::from_style(ReadingStyle::Theatrical),
        );
        let faithful = build_single_narrator_blocks_with_profile(
            &dag,
            None,
            None,
            &ReadingProfile::from_style(ReadingStyle::Faithful),
        );

        // Neutral welds N0+N1 (900ms < 1150ms split threshold) and keeps dialogue neutral & tight
        assert_eq!(neutral.len(), 2);
        assert_eq!(neutral[1].emotion, EmotionBucket::Neutral);
        assert!(neutral[1].pause_before_ms <= 580);

        // Theatrical splits N0/N1 on the 900ms pause, activates Ominous & Tense, and preserves >1100ms beat
        assert_eq!(theatrical.len(), 3);
        assert_eq!(theatrical[1].emotion, EmotionBucket::Ominous);
        assert_eq!(theatrical[2].emotion, EmotionBucket::Tense);
        assert!(theatrical[2].pause_before_ms >= 1_200);

        // Faithful splits N0/N1 and preserves the 1500ms dialogue pause verbatim
        assert_eq!(faithful.len(), 3);
        assert_eq!(faithful[2].pause_before_ms, 1_500);
    }

    #[test]
    fn mastering_preset_studio_raw_preserves_high_frequency_grain() {
        let sr = 24_000u32;
        // Blend a 120 Hz vocal fundamental with subtle 10 kHz air/grain (-26 dB)
        let make_sig = || -> Vec<f32> {
            (0..sr as usize)
                .map(|i| {
                    let t = i as f32 / sr as f32;
                    0.20 * (2.0 * std::f32::consts::PI * 120.0 * t).sin()
                        + 0.015 * (2.0 * std::f32::consts::PI * 10_000.0 * t).sin()
                })
                .collect()
        };
        let hf_energy = |sig: &[f32]| -> f32 {
            // High-pass difference energy proxy (strongly sensitive to 10 kHz air band)
            let mid = &sig[sr as usize / 4..sr as usize * 3 / 4];
            let sum_sq: f64 = mid
                .windows(2)
                .map(|w| {
                    let d = (w[1] - w[0]) as f64;
                    d * d
                })
                .sum();
            (sum_sq / mid.len() as f64).sqrt() as f32
        };

        let mut defizz = make_sig();
        let mut raw = make_sig();
        apply_mastering_preset(&mut defizz, sr, MasteringPreset::DefizzClean);
        apply_mastering_preset(&mut raw, sr, MasteringPreset::StudioRaw);

        assert!(
            hf_energy(&raw) > hf_energy(&defizz) * 1.35,
            "StudioRaw must retain significantly more 10 kHz grain than DefizzClean ({} vs {})",
            hf_energy(&raw),
            hf_energy(&defizz)
        );
    }

    #[test]
    fn cast_vocal_cues_wire_distinct_local_icl_character_shifts_and_glokta_rule() {
        use crate::character_sheet::{
            CharacterSheet, CoreTemperament, DictionAttitude, PhysicalVocalAnatomy,
            TemperamentKind, VocalGrain, VocalSheet,
        };

        let bible = BookCastBible {
            book_title: "Synthetic Novel".to_string(),
            characters: vec![
                CharacterSheet {
                    character_id: "captain".to_string(),
                    canonical_name: "Capitaine".to_string(),
                    aliases: Vec::new(),
                    social_role: None,
                    social_posture: SocialPosture::Neutral,
                    anatomy: PhysicalVocalAnatomy {
                        gender: CharacterGender::Male,
                        age_band: AgeBand::Elderly,
                        ..Default::default()
                    },
                    temperament: CoreTemperament {
                        primary: TemperamentKind::BitingGruff,
                        secondary_traits: Vec::new(),
                    },
                    arc_modifiers: Vec::new(),
                    voice_design: None,
                },
                CharacterSheet {
                    character_id: "clara".to_string(),
                    canonical_name: "Clara".to_string(),
                    aliases: Vec::new(),
                    social_role: None,
                    social_posture: SocialPosture::Neutral,
                    anatomy: PhysicalVocalAnatomy {
                        gender: CharacterGender::Female,
                        age_band: AgeBand::YoungAdult,
                        ..Default::default()
                    },
                    temperament: CoreTemperament {
                        primary: TemperamentKind::Earnest,
                        secondary_traits: Vec::new(),
                    },
                    arc_modifiers: Vec::new(),
                    voice_design: None,
                },
            ],
            vocal_sheets: vec![
                VocalSheet {
                    character_id: "captain".to_string(),
                    placement: VocalPlacement::ChestDeep,
                    grain: VocalGrain::Gravelly,
                    cadence: BaseCadence::Unhurried,
                    attitude: DictionAttitude::ColloquialBlunt,
                    lora_archetype_tag: "arch_gruff".to_string(),
                    acting_cue: "gruff chest baritone".to_string(),
                    pitch_shift_override_st: None,
                    pace_scale_override: None,
                    rms_offset_override_db: None,
                    anchor_bias: None,
                    custom_anchor_wav: None,
                    custom_anchor_text: None,
                    custom_anchor_xvec_only: None,
                    custom_anchor_language: None,
                    custom_anchor_anger_wav: None,
                    custom_anchor_anger_text: None,
                    voice_design: None,
                    zh_instruct: None,
                    display_fr: None,
                    display_en: None,
                    reviewed_by: None,
                },
                VocalSheet {
                    character_id: "clara".to_string(),
                    placement: VocalPlacement::LightSoft,
                    grain: VocalGrain::Clean,
                    cadence: BaseCadence::Brisk,
                    attitude: DictionAttitude::WarmGentle,
                    lora_archetype_tag: "arch_light".to_string(),
                    acting_cue: "light brisk female voice".to_string(),
                    pitch_shift_override_st: None,
                    pace_scale_override: None,
                    rms_offset_override_db: None,
                    anchor_bias: None,
                    custom_anchor_wav: None,
                    custom_anchor_text: None,
                    custom_anchor_xvec_only: None,
                    custom_anchor_language: None,
                    custom_anchor_anger_wav: None,
                    custom_anchor_anger_text: None,
                    voice_design: None,
                    zh_instruct: None,
                    display_fr: None,
                    display_en: None,
                    reviewed_by: None,
                },
            ],
            relations: Vec::new(),
        };

        let mk_blk = |id: usize, cid: &str, is_dlg: bool| SingleNarratorBlock {
            block_id: id,
            paragraph_id: id,
            node_ids: vec![id],
            speaker_roles: vec![cid.into()],
            primary_character_id: Some(cid.into()),
            primary_addressee_id: None,
            character_vocal_cue: None,
            has_dialogue: is_dlg,
            has_attribution: false,
            parenthetical_aside: None,
            text: "Ligne de dialogue.".into(),
            emotion: EmotionBucket::Neutral,
            arousal_level: 1,
            intensity: 0.5,
            pacing: Pacing::Normal,
            acting_note: None,
            pause_before_ms: 400,
            pause_after_ms: 0,
            is_sudden_shift: false,
            insert_soft_breath: false,
            target_rms_db: -20.0,
            en_art_rate_ratio: 1.0,
            en_max_internal_pause_ms: 0,
            en_z_rms: 0.0,
            en_f0_p90_st: 0.0,
            icl_pace_multiplier: 1.0,
            character_pitch_shift_st: 0.0,
            character_pace_scale: 1.0,
            ml_micropauses: Vec::new(),
            word_emphases: Vec::new(),
        };

        let mut blocks = vec![
            mk_blk(0, "captain", true),
            mk_blk(1, "clara", true),
            mk_blk(2, "captain", false), // Internal monologue -> Glokta Rule!
        ];
        let attached = attach_cast_vocal_cues(&mut blocks, &bible, 1);
        assert_eq!(attached, 3);
        assert_eq!(blocks[0].character_pitch_shift_st, -1.5);
        assert_eq!(blocks[0].character_pace_scale, 0.94);
        assert_eq!(blocks[1].character_pitch_shift_st, 2.5);
        assert_eq!(blocks[1].character_pace_scale, 1.06);
        assert_eq!(blocks[2].character_pitch_shift_st, 0.0);
        assert_eq!(blocks[2].character_pace_scale, 1.00);

        // Deep narrator F0 floor prevents pushing already-deep voices (<100 Hz) into sub-95 Hz mud
        let clamped_deep = clamp_character_pitch_for_narrator_f0(-1.5, Some(98.0));
        assert!(
            clamped_deep > -0.65 && clamped_deep < -0.45,
            "98 Hz narrator must clamp downward shift near -0.54 st, got {clamped_deep}"
        );
        assert_eq!(
            clamp_character_pitch_for_narrator_f0(-1.5, Some(130.0)),
            -1.5
        );
        assert_eq!(clamp_character_pitch_for_narrator_f0(2.5, Some(98.0)), 2.5);
    }

    #[test]
    fn cross_lingual_cast_bible_matches_english_dag_speaker_to_french_sheet() {
        use crate::character_sheet::{
            CharacterSheet, CoreTemperament, DictionAttitude, PhysicalVocalAnatomy,
            TemperamentKind, VocalGrain, VocalSheet,
        };
        use crate::schema::{AttributionSource, DagCoverageStats};
        use audiobook_tts::DeliveryDirective;

        let bible = BookCastBible {
            book_title: "Synthetic Translation".to_string(),
            characters: vec![CharacterSheet {
                character_id: "rayon".to_string(),
                canonical_name: "Rayon".to_string(),
                aliases: vec!["Rayon".to_string()],
                social_role: None,
                social_posture: SocialPosture::Neutral,
                anatomy: PhysicalVocalAnatomy {
                    gender: CharacterGender::Female,
                    age_band: AgeBand::YoungAdult,
                    ..Default::default()
                },
                temperament: CoreTemperament {
                    primary: TemperamentKind::Earnest,
                    secondary_traits: Vec::new(),
                },
                arc_modifiers: Vec::new(),
                voice_design: None,
            }],
            vocal_sheets: vec![VocalSheet {
                character_id: "rayon".to_string(),
                placement: VocalPlacement::LightSoft,
                grain: VocalGrain::Clean,
                cadence: BaseCadence::Brisk,
                attitude: DictionAttitude::WarmGentle,
                lora_archetype_tag: "arch_light".to_string(),
                acting_cue: "light brisk female voice".to_string(),
                pitch_shift_override_st: None,
                pace_scale_override: None,
                rms_offset_override_db: None,
                anchor_bias: None,
                custom_anchor_wav: None,
                custom_anchor_text: None,
                custom_anchor_xvec_only: None,
                custom_anchor_language: None,
                custom_anchor_anger_wav: None,
                custom_anchor_anger_text: None,
                voice_design: None,
                zh_instruct: None,
                display_fr: None,
                display_en: None,
                reviewed_by: None,
            }],
            relations: Vec::new(),
        };

        let mk_node = |id: usize, kind: SegmentKind, spk: &str, en: &str, fr: &str| DeliveryNode {
            node_id: id,
            paragraph_id: 0,
            source_unit_index: id,
            fr_text: fr.to_string(),
            en_text: en.to_string(),
            segment_kind: kind,
            speaker_id: spk.to_string(),
            addressee_id: None,
            attribution_source: AttributionSource::ExplicitIncise,
            attribution_confidence: 1.0,
            speech_verb: None,
            audio_voice_cluster: None,
            narrator_voice_similarity: None,
            prosody: None,
            word_emphases: Vec::new(),
            directive: DeliveryDirective::new(EmotionBucket::Neutral).with_segment_kind(kind),
            rhetorical_stance: None,
            arbitration: None,
            vad_ml: None,
            pause_before_ms: 300,
            pause_after_ms: 0,
            needs_llm_escalation: false,
            escalation_reasons: Vec::new(),
        };

        let dag = ChapterDag {
            scenes: Vec::new(),
            paragraphs: Vec::new(),
            characters: Vec::new(),
            audio_clusters: Vec::new(),
            nodes: vec![
                mk_node(
                    0,
                    SegmentKind::Dialogue,
                    "sunshine",
                    "Let us leave now.",
                    "Partons maintenant.",
                ),
                mk_node(
                    1,
                    SegmentKind::Attribution,
                    "narrator",
                    "said Sunshine.",
                    "dit Rayon.",
                ),
            ],
            edges: Vec::new(),
            stats: DagCoverageStats {
                total_nodes: 2,
                narration_nodes: 0,
                dialogue_nodes: 1,
                attribution_nodes: 1,
                internal_monologue_nodes: 0,
                free_indirect_nodes: 0,
                characters_discovered: 1,
                dialogue_attributed_without_llm: 1,
                dialogue_attribution_pct: 100.0,
                total_resolved_without_llm: 2,
                total_resolved_without_llm_pct: 100.0,
                llm_escalation_count: 0,
                llm_escalation_pct: 0.0,
                audio_clusters_found: 0,
                text_audio_conflicts: 0,
            },
        };

        let mut blocks = build_single_narrator_blocks(&dag, None, None);
        let attached = attach_cast_vocal_cues_with_dag(&mut blocks, &dag, &bible, 1);
        assert_eq!(attached, 1);
        assert_eq!(blocks[0].character_pitch_shift_st, 2.5);
        assert_eq!(blocks[0].character_pace_scale, 1.06);
    }

    #[test]
    fn splits_high_energy_shout_from_calm_incise_and_propagates_word_emphases() {
        use crate::schema::{AttributionSource, DagCoverageStats};
        use audiobook_tts::DeliveryDirective;

        let mk_node = |id: usize,
                       kind: SegmentKind,
                       fr: &str,
                       emo: EmotionBucket,
                       intensity: f32,
                       verb: Option<&str>,
                       pause_ms: u32,
                       emph: Vec<ProjectedWordEmphasis>| DeliveryNode {
            node_id: id,
            paragraph_id: 0,
            source_unit_index: id,
            fr_text: fr.to_string(),
            en_text: fr.to_string(),
            segment_kind: kind,
            speaker_id: if kind == SegmentKind::Dialogue {
                "captain".into()
            } else {
                "narrator".into()
            },
            addressee_id: None,
            attribution_source: AttributionSource::ExplicitIncise,
            attribution_confidence: 1.0,
            speech_verb: verb.map(str::to_string),
            audio_voice_cluster: None,
            narrator_voice_similarity: None,
            prosody: None,
            word_emphases: emph,
            directive: DeliveryDirective::new(emo)
                .with_segment_kind(kind)
                .with_intensity(intensity),
            rhetorical_stance: None,
            arbitration: None,
            vad_ml: None,
            pause_before_ms: pause_ms,
            pause_after_ms: 0,
            needs_llm_escalation: false,
            escalation_reasons: Vec::new(),
        };

        let emph = ProjectedWordEmphasis {
            source_word: "VAST".into(),
            fr_word: "vaste".into(),
            fr_word_index: 3,
            fr_relative_pos: 1.0,
            source_elongation_ratio: 1.80,
            source_z_duration: 2.2,
            alignment_confidence: 0.95,
            target_vowel_stretch_ms: 58,
        };
        let dag = ChapterDag {
            scenes: Vec::new(),
            paragraphs: Vec::new(),
            characters: Vec::new(),
            audio_clusters: Vec::new(),
            nodes: vec![
                mk_node(
                    0,
                    SegmentKind::Narration,
                    "Une salle très vaste.",
                    EmotionBucket::Neutral,
                    0.45,
                    None,
                    200,
                    vec![emph],
                ),
                mk_node(
                    1,
                    SegmentKind::Dialogue,
                    "Non, arrêtez tout !",
                    EmotionBucket::Anger,
                    0.92,
                    Some("aboie"),
                    600,
                    Vec::new(),
                ),
                mk_node(
                    2,
                    SegmentKind::Attribution,
                    "aboie le capitaine.",
                    EmotionBucket::Neutral,
                    0.35,
                    Some("aboie"),
                    500,
                    Vec::new(),
                ),
            ],
            edges: Vec::new(),
            stats: DagCoverageStats {
                total_nodes: 3,
                narration_nodes: 1,
                dialogue_nodes: 1,
                attribution_nodes: 1,
                internal_monologue_nodes: 0,
                free_indirect_nodes: 0,
                characters_discovered: 1,
                dialogue_attributed_without_llm: 1,
                dialogue_attribution_pct: 100.0,
                total_resolved_without_llm: 3,
                total_resolved_without_llm_pct: 100.0,
                llm_escalation_count: 0,
                llm_escalation_pct: 0.0,
                audio_clusters_found: 0,
                text_audio_conflicts: 0,
            },
        };

        let blocks = build_single_narrator_blocks_with_profile(
            &dag,
            None,
            None,
            &ReadingProfile::from_style(ReadingStyle::Theatrical),
        );
        assert_eq!(
            blocks.len(),
            3,
            "high-energy shout followed by >=350ms pause must split from calm attribution incise"
        );
        assert_eq!(blocks[0].word_emphases.len(), 1);
        assert_eq!(blocks[0].word_emphases[0].fr_word, "vaste");
        assert_eq!(blocks[1].emotion, EmotionBucket::Anger);
        assert!(!blocks[1].has_attribution);
        assert!(
            blocks[1].target_rms_db > -16.5,
            "isolated high-energy shout must unlock >-16.5 dB loudness ceiling, got {:.2}",
            blocks[1].target_rms_db
        );
        assert_eq!(blocks[2].emotion, EmotionBucket::Neutral);
    }

    #[test]
    fn parse_qwen_language_and_cast_voice_glokta_rule() {
        use crate::character_sheet::{
            CharacterSheet, CoreTemperament, DictionAttitude, PhysicalVocalAnatomy,
            TemperamentKind, VocalGrain, VocalSheet,
        };

        assert_eq!(parse_qwen_language(None), Language::French);
        assert_eq!(parse_qwen_language(Some("Russian")), Language::Russian);
        assert_eq!(parse_qwen_language(Some("it")), Language::Italian);
        assert_eq!(parse_qwen_language(Some("unknown_lang")), Language::French);

        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let tmp_dir = std::env::temp_dir().join(format!("liseor_cast_voice_{stamp}"));
        fs::create_dir_all(&tmp_dir).unwrap();
        let narr_wav = tmp_dir.join("narrator.wav");
        let char_wav = tmp_dir.join("scout.wav");
        fs::write(&narr_wav, b"RIFF").unwrap();
        fs::write(&char_wav, b"RIFF").unwrap();

        let mk_sheet = |id: &str, gender: CharacterGender, posture: SocialPosture| CharacterSheet {
            character_id: id.into(),
            canonical_name: id.into(),
            aliases: Vec::new(),
            social_role: None,
            social_posture: posture,
            anatomy: PhysicalVocalAnatomy {
                gender,
                age_band: AgeBand::Elderly,
                ..Default::default()
            },
            temperament: CoreTemperament {
                primary: TemperamentKind::Neutral,
                secondary_traits: Vec::new(),
            },
            arc_modifiers: Vec::new(),
            voice_design: None,
        };
        let mk_vocal =
            |id: &str, wav: &Path, xvec: bool, lang: Option<&str>, txt: Option<&str>| VocalSheet {
                character_id: id.into(),
                placement: VocalPlacement::ChestDeep,
                grain: VocalGrain::Gravelly,
                cadence: BaseCadence::Measured,
                attitude: DictionAttitude::MeasuredNeutral,
                lora_archetype_tag: "arch".into(),
                acting_cue: "cue".into(),
                pitch_shift_override_st: None,
                pace_scale_override: None,
                rms_offset_override_db: None,
                anchor_bias: None,
                custom_anchor_wav: Some(wav.to_string_lossy().into_owned()),
                custom_anchor_text: txt.map(str::to_string),
                custom_anchor_xvec_only: Some(xvec),
                custom_anchor_language: lang.map(str::to_string),
                custom_anchor_anger_wav: None,
                custom_anchor_anger_text: None,
                voice_design: None,
                zh_instruct: None,
                display_fr: None,
                display_en: None,
                reviewed_by: None,
            };

        let bible = BookCastBible {
            book_title: "Synthetic".into(),
            characters: vec![
                mk_sheet("narrator", CharacterGender::Male, SocialPosture::Neutral),
                mk_sheet(
                    "scout",
                    CharacterGender::Female,
                    SocialPosture::SubmissiveWhiny,
                ),
            ],
            vocal_sheets: vec![
                mk_vocal("narrator", &narr_wav, true, None, None),
                mk_vocal(
                    "scout",
                    &char_wav,
                    false,
                    Some("Russian"),
                    Some("Reference line."),
                ),
            ],
            relations: Vec::new(),
        };
        let narrator = PersonaVoiceSpec {
            id: "base_narrator".into(),
            display_name: "Base".into(),
            voice_description: String::new(),
            custom_speaker: None,
            default_seed: 42,
            default_temperature: 0.75,
            anchors: HashMap::new(),
        };
        let mk_blk = |has_dialogue: bool| SingleNarratorBlock {
            block_id: 0,
            paragraph_id: 0,
            node_ids: vec![0],
            speaker_roles: vec!["scout".into()],
            primary_character_id: Some("scout".into()),
            primary_addressee_id: None,
            character_vocal_cue: None,
            has_dialogue,
            has_attribution: false,
            parenthetical_aside: None,
            text: "Test.".into(),
            emotion: EmotionBucket::Neutral,
            arousal_level: 1,
            intensity: 0.5,
            pacing: Pacing::Normal,
            acting_note: None,
            pause_before_ms: 0,
            pause_after_ms: 0,
            is_sudden_shift: false,
            insert_soft_breath: false,
            target_rms_db: -20.0,
            en_art_rate_ratio: 1.0,
            en_max_internal_pause_ms: 0,
            en_z_rms: 0.0,
            en_f0_p90_st: 0.0,
            icl_pace_multiplier: 1.0,
            character_pitch_shift_st: 0.0,
            character_pace_scale: 1.0,
            ml_micropauses: Vec::new(),
            word_emphases: Vec::new(),
        };

        let (_, dlg_icl, dlg_lang, dlg_custom, dlg_spk) =
            resolve_cast_block_voice(&mk_blk(true), &narrator, Some(&bible), true, None);
        assert!(dlg_custom && dlg_icl);
        assert_eq!(dlg_lang, Language::Russian);
        assert_eq!(dlg_spk, "scout");

        // Glokta Rule: internal monologue uses narrator anchor even when primary_character_id is scout
        let (_, mono_icl, mono_lang, mono_custom, mono_spk) =
            resolve_cast_block_voice(&mk_blk(false), &narrator, Some(&bible), true, None);
        assert!(mono_custom && !mono_icl);
        assert_eq!(mono_lang, Language::French);
        assert_eq!(mono_spk, "narrator");

        // Disabled flag preserves legacy narrator path
        let (_, _, _, off_custom, off_spk) =
            resolve_cast_block_voice(&mk_blk(true), &narrator, Some(&bible), false, None);
        assert!(!off_custom);
        assert_eq!(off_spk, "base_narrator");

        // ChestDeep guard: female + elderly submissive_whiny never drop to -1.5 st
        let mut scout_blocks = vec![mk_blk(true)];
        let _ = attach_cast_vocal_cues(&mut scout_blocks, &bible, 1);
        assert!(
            scout_blocks[0].character_pitch_shift_st > 0.0,
            "female submissive ChestDeep must never shift down to -1.5 st, got {}",
            scout_blocks[0].character_pitch_shift_st
        );

        // Shout anchor routing: isolated high-energy Anger switches to ICL anger anchor
        let shout_wav = tmp_dir.join("scout_anger.wav");
        fs::write(&shout_wav, b"RIFF").unwrap();
        let mut shout_bible = bible.clone();
        shout_bible.vocal_sheets[1].custom_anchor_anger_wav =
            Some(shout_wav.to_string_lossy().into_owned());
        shout_bible.vocal_sheets[1].custom_anchor_anger_text = Some("Non ! Arrêtez tout !".into());
        let mut shout_blk = mk_blk(true);
        shout_blk.emotion = EmotionBucket::Anger;
        shout_blk.intensity = 0.92;
        let (sh_persona, sh_icl, sh_lang, sh_custom, _) =
            resolve_cast_block_voice(&shout_blk, &narrator, Some(&shout_bible), true, None);
        assert!(sh_custom && sh_icl);
        assert_eq!(sh_lang, Language::French);
        assert!(sh_persona.anchors.contains_key(&EmotionBucket::Anger));

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn multi_voice_mode_splits_dialogue_from_attribution_incise() {
        use crate::schema::{AttributionSource, DagCoverageStats};
        use audiobook_tts::DeliveryDirective;

        let mk_node = |id: usize, kind: SegmentKind, spk: &str, text: &str| DeliveryNode {
            node_id: id,
            paragraph_id: 0,
            source_unit_index: id,
            fr_text: text.into(),
            en_text: text.into(),
            segment_kind: kind,
            speaker_id: spk.into(),
            addressee_id: None,
            attribution_source: AttributionSource::ExplicitIncise,
            attribution_confidence: 1.0,
            speech_verb: Some("remarque".into()),
            audio_voice_cluster: None,
            narrator_voice_similarity: None,
            prosody: None,
            word_emphases: Vec::new(),
            directive: DeliveryDirective::new(EmotionBucket::Neutral).with_segment_kind(kind),
            rhetorical_stance: None,
            arbitration: None,
            vad_ml: None,
            pause_before_ms: 200,
            pause_after_ms: 0,
            needs_llm_escalation: false,
            escalation_reasons: Vec::new(),
        };
        let dag = ChapterDag {
            scenes: Vec::new(),
            paragraphs: Vec::new(),
            characters: Vec::new(),
            audio_clusters: Vec::new(),
            nodes: vec![
                mk_node(0, SegmentKind::Dialogue, "scout", "Il fait nuit."),
                mk_node(
                    1,
                    SegmentKind::Attribution,
                    "narrator",
                    "remarque l'éclaireur.",
                ),
                mk_node(2, SegmentKind::Dialogue, "captain", "Avancez."),
            ],
            edges: Vec::new(),
            stats: DagCoverageStats {
                total_nodes: 3,
                narration_nodes: 0,
                dialogue_nodes: 2,
                attribution_nodes: 1,
                internal_monologue_nodes: 0,
                free_indirect_nodes: 0,
                characters_discovered: 2,
                dialogue_attributed_without_llm: 2,
                dialogue_attribution_pct: 100.0,
                total_resolved_without_llm: 3,
                total_resolved_without_llm_pct: 100.0,
                llm_escalation_count: 0,
                llm_escalation_pct: 0.0,
                audio_clusters_found: 0,
                text_audio_conflicts: 0,
            },
        };
        let profile = ReadingProfile::from_style(ReadingStyle::Theatrical);
        let fused = build_blocks_with_options(&dag, None, None, &profile, false);
        assert_eq!(
            fused.len(),
            1,
            "single-narrator keeps short same-paragraph dialogue+incise+dialogue fused"
        );
        let split = build_blocks_with_options(&dag, None, None, &profile, true);
        assert_eq!(
            split.len(),
            3,
            "multi-voice splits dialogue, incise, and speaker change"
        );
        assert!(split[0].has_dialogue);
        assert_eq!(split[0].primary_character_id.as_deref(), Some("scout"));
        assert!(!split[1].has_dialogue && split[1].has_attribution);
        assert_eq!(split[1].primary_character_id, None);
        assert!(split[1].pause_before_ms <= 260);
        assert_eq!(split[2].primary_character_id.as_deref(), Some("captain"));
    }

    #[test]
    fn booth_eq_match_and_active_rms_normalize_consistently() {
        let sr = 24_000u32;
        let len = sr as usize;
        let bass_ref: Vec<f32> = (0..len)
            .map(|i| {
                let t = i as f32 / sr as f32;
                0.22 * (2.0 * std::f32::consts::PI * 110.0 * t).sin()
                    + 0.03 * (2.0 * std::f32::consts::PI * 2_100.0 * t).sin()
            })
            .collect();
        let mut harsh_char: Vec<f32> = (0..len)
            .map(|i| {
                let t = i as f32 / sr as f32;
                0.05 * (2.0 * std::f32::consts::PI * 110.0 * t).sin()
                    + 0.22 * (2.0 * std::f32::consts::PI * 2_100.0 * t).sin()
            })
            .collect();
        let ref_prof = compute_booth_eq_profile(&bass_ref, sr).expect("ref profile");
        let before = compute_booth_eq_profile(&harsh_char, sr).expect("before profile");
        let (low_g, pres_g, _) = apply_booth_eq_match(&mut harsh_char, sr, &ref_prof, false);
        let after = compute_booth_eq_profile(&harsh_char, sr).expect("after profile");
        assert!(
            low_g > 2.0 && pres_g < -4.0,
            "got low={low_g} pres={pres_g}"
        );
        assert!(
            (after.pres_db - after.low_db) < (before.pres_db - before.low_db) - 10.0,
            "expected >=10 dB spectral tilt correction, before={before:?} after={after:?}"
        );

        let mut padded = bass_ref.clone();
        padded.resize(len * 2, 0.0);
        let n_short = normalize_active_rms_db(&bass_ref, sr, -20.0, -1.0);
        let n_padded = normalize_active_rms_db(&padded, sr, -20.0, -1.0);
        let rms_s = compute_rms(&n_short);
        let rms_p = compute_rms(&n_padded[..len]);
        assert!(
            (rms_s - rms_p).abs() < 0.002,
            "active RMS must ignore trailing silence pad: {rms_s} vs {rms_p}"
        );
    }

    #[test]
    fn relation_graph_modulates_dialogue_and_respects_glokta_rule() {
        use crate::character_sheet::{
            AgeBand, CharacterGender, CharacterRelation, CharacterSheet, CoreTemperament,
            DictionAttitude, PhysicalVocalAnatomy, RelationKind, SocialPosture, TemperamentKind,
            VocalGrain, VocalPlacement, VocalSheet,
        };
        let mk_char = |id: &str, name: &str| CharacterSheet {
            character_id: id.into(),
            canonical_name: name.into(),
            aliases: vec![],
            social_role: None,
            social_posture: SocialPosture::Neutral,
            anatomy: PhysicalVocalAnatomy {
                gender: CharacterGender::Male,
                age_band: AgeBand::Adult,
                ..Default::default()
            },
            temperament: CoreTemperament {
                primary: TemperamentKind::Neutral,
                secondary_traits: vec![],
            },
            arc_modifiers: vec![],
            voice_design: None,
        };
        let mk_vocal = |id: &str| VocalSheet {
            character_id: id.into(),
            placement: VocalPlacement::Neutral,
            grain: VocalGrain::Clean,
            cadence: BaseCadence::Measured,
            attitude: DictionAttitude::MeasuredNeutral,
            lora_archetype_tag: "arch_neutral".into(),
            acting_cue: "neutral voice".into(),
            pitch_shift_override_st: None,
            pace_scale_override: None,
            rms_offset_override_db: None,
            anchor_bias: None,
            custom_anchor_wav: None,
            custom_anchor_text: None,
            custom_anchor_xvec_only: None,
            custom_anchor_language: None,
            custom_anchor_anger_wav: None,
            custom_anchor_anger_text: None,
            voice_design: None,
            zh_instruct: None,
            display_fr: None,
            display_en: None,
            reviewed_by: None,
        };
        let bible = BookCastBible {
            book_title: "Synthetic".into(),
            characters: vec![
                mk_char("a", "Alice"),
                mk_char("b", "Bob"),
                mk_char("c", "Cara"),
            ],
            vocal_sheets: vec![mk_vocal("a"), mk_vocal("b"), mk_vocal("c")],
            relations: vec![
                CharacterRelation {
                    from_id: "a".into(),
                    to_id: "b".into(),
                    kind: RelationKind::Contempt,
                    intensity: 0.9,
                    note: None,
                },
                CharacterRelation {
                    from_id: "a".into(),
                    to_id: "c".into(),
                    kind: RelationKind::Intimacy,
                    intensity: 0.85,
                    note: None,
                },
            ],
        };
        let mk_blk = |id: usize, addr: &str, is_dlg: bool| SingleNarratorBlock {
            block_id: id,
            paragraph_id: id,
            node_ids: vec![id],
            speaker_roles: vec!["a".into()],
            primary_character_id: Some("a".into()),
            primary_addressee_id: Some(addr.into()),
            character_vocal_cue: None,
            has_dialogue: is_dlg,
            has_attribution: false,
            parenthetical_aside: None,
            text: "Test.".into(),
            emotion: EmotionBucket::Neutral,
            arousal_level: 1,
            intensity: 0.5,
            pacing: Pacing::Normal,
            acting_note: None,
            pause_before_ms: 0,
            pause_after_ms: 0,
            is_sudden_shift: false,
            insert_soft_breath: false,
            target_rms_db: -20.0,
            en_art_rate_ratio: 1.0,
            en_max_internal_pause_ms: 0,
            en_z_rms: 0.0,
            en_f0_p90_st: 0.0,
            icl_pace_multiplier: 1.0,
            character_pitch_shift_st: 0.0,
            character_pace_scale: 1.0,
            ml_micropauses: Vec::new(),
            word_emphases: Vec::new(),
        };
        let mut blks = vec![
            mk_blk(0, "b", true),
            mk_blk(1, "c", true),
            mk_blk(2, "b", false),
            {
                let mut dread = mk_blk(3, "c", true);
                dread.text = "Alors cette nuit, personne ne sortira vivant de la cour.".into();
                dread
            },
        ];
        attach_cast_vocal_cues(&mut blks, &bible, 1);
        assert!(blks[0].target_rms_db > blks[1].target_rms_db + 1.0);
        // Relations modulate loudness, pace, emotion, and cues — NEVER stacking DSP pitch shifts!
        assert_eq!(blks[0].character_pitch_shift_st, 0.0);
        assert_eq!(blks[1].character_pitch_shift_st, 0.0);
        assert!(blks[0].character_pace_scale > blks[1].character_pace_scale);
        assert_eq!(blks[1].emotion, EmotionBucket::Warm);
        // Dark-dread veto: Intimacy must NOT flip ominous/lethal dialogue to Warm!
        assert_eq!(blks[3].emotion, EmotionBucket::Neutral);
        assert!(blks[0]
            .character_vocal_cue
            .as_deref()
            .unwrap()
            .contains("rel(a->b)=Contempt"));
        // Glokta Rule: internal monologue ignores relational vocal shifts.
        assert_eq!(blks[2].character_pitch_shift_st, 0.0);
        assert_eq!(blks[2].character_pace_scale, 1.0);
        assert_eq!(blks[2].target_rms_db, -20.0);
    }

    #[test]
    fn normalize_active_rms_soft_limiter_preserves_shout_loudness_with_spike() {
        let sr = 24_000u32;
        // 1s steady -24 dBFS sine wave plus one isolated 0.85 plosive spike.
        let mut samples: Vec<f32> = (0..sr as usize)
            .map(|i| 0.089 * (2.0 * std::f32::consts::PI * 120.0 * i as f32 / sr as f32).sin())
            .collect();
        samples[sr as usize / 2] = 0.85;
        let out = normalize_active_rms_db(&samples, sr, -17.5, -1.0);
        let peak = out.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        let rms_db = 20.0 * (compute_rms(&out) + 1e-9).log10();
        assert!(
            peak <= 0.892,
            "soft limiter must cap peak <= -1 dBFS, got {peak}"
        );
        assert!(
            rms_db > -18.3,
            "single spike must not drag shout RMS down (got {rms_db:.2} dB)"
        );
    }

    #[test]
    fn detect_internal_dead_silence_catches_mid_turn_hole() {
        let sr = 24_000u32;
        let mut samples = Vec::new();
        // 0.6s speech + 0.62s dead silence hole + 0.6s speech
        for i in 0..(sr as usize * 6 / 10) {
            samples.push(0.15 * (2.0 * std::f32::consts::PI * 140.0 * i as f32 / sr as f32).sin());
        }
        samples.resize(samples.len() + (sr as usize * 62 / 100), 0.0);
        for i in 0..(sr as usize * 6 / 10) {
            samples.push(0.15 * (2.0 * std::f32::consts::PI * 140.0 * i as f32 / sr as f32).sin());
        }
        let hole = detect_internal_dead_silence_ms(&samples, sr, 460);
        assert!(
            hole.is_some_and(|ms| ms >= 580),
            "expected >=580ms hole, got {hole:?}"
        );
    }

    #[test]
    fn post_incise_furious_continuation_inherits_anger_and_routes_to_anger_anchor() {
        let fr = "— Dehors, incapable ! hurla Bruno. Tu as encore tout gâché !";
        let dag = crate::build_fr_only_chapter_dag(fr, None, Some(1)).unwrap();
        let blocks = build_blocks_with_options(&dag, None, None, &ReadingProfile::default(), true);
        let bruno_blks: Vec<&SingleNarratorBlock> =
            blocks.iter().filter(|b| b.has_dialogue).collect();
        assert_eq!(
            bruno_blks.len(),
            2,
            "expected 2 dialogue blocks around incise"
        );
        assert_eq!(
            bruno_blks[1].emotion,
            EmotionBucket::Anger,
            "post-incise continuation after `hurla` must inherit Anger"
        );
        assert!(bruno_blks[1].intensity >= 0.78);
    }
}
