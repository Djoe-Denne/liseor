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
use audiobook_prosody::{hz_to_semitones, segment_pitch_guard_metrics, AcousticEnergyHint};
use audiobook_tts::postprocess::{
    apply_asymmetric_cosine_fades, apply_edge_fades, apply_internal_monologue_fx,
    apply_parenthetical_aside_window, apply_soft_noise_expander, apply_split_band_deesser,
    apply_vocoder_defizz_lpf, mix_studio_room_tone, normalize_rms_db, trim_silence,
    trim_silence_asymmetric,
};
use audiobook_tts::{
    AudioBuffer, EmotionBucket, Language, Pacing, PersonaVoiceSpec, SegmentKind, SynthesisConfig,
    VoiceCloneEngine, VoiceDesignEngine, VoiceLibrary,
};
use serde::{Deserialize, Serialize};

use crate::anchor_qc::validate_anchor_bank;
use crate::character_sheet::{resolve_vocal_direction, BookCastBible};
use crate::enrich::ensure_native_french_voice_prompt;
use crate::micropause_ml::{inject_ml_micropauses, InjectedMicroPause, MicroPauseConfig};
use crate::normalize_fr::PronunciationGlossary;
use crate::reconcile::emotion_arousal_level;
use crate::schema::{ChapterDag, DagEdge, DeliveryNode, GenderHint, TransitionKind};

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
    /// Auditable list of prosodic micro-pauses injected by the classic ML ensemble (`micropause_ml`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ml_micropauses: Vec<InjectedMicroPause>,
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
                let prev_l =
                    emotion_arousal_level(prev.directive.emotion, prev.directive.intensity);
                let cur_l = emotion_arousal_level(node.directive.emotion, node.directive.intensity);

                if is_attribution_attach {
                    // Generic Rule #2: Always weld `"Ciel!"` + `"s'écria Ogilvy,"` into one breath!
                    false
                } else if same_narration_comma {
                    // Generic Rule #2: Never split a single narration sentence mid-comma!
                    false
                } else if node.paragraph_id != prev.paragraph_id
                    || trans == TransitionKind::SuddenShift
                {
                    true
                } else if prev_was_incise && prev_ends_comma && cur_chars < 220 {
                    // Keep `"Henderson! cria-t-il, avez-vous vu le météore?"` welded
                    false
                } else if (cur_l as i32 - prev_l as i32).abs() >= 2 && !prev_ends_comma {
                    // Never weld two complete sentences with a large arousal gap
                    true
                } else if !prev_ends_comma
                    && ((prev.directive.emotion == EmotionBucket::Ironic)
                        != (node.directive.emotion == EmotionBucket::Ironic))
                {
                    // Keep dubitative/skeptical sentences in their own block so ICL switches
                    // cleanly to the narrator's `ironic` anchor on the puzzled observation!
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

        let mut text = grp
            .iter()
            .map(|n| sanitize_fr_for_tts(&n.fr_text))
            .collect::<Vec<_>>()
            .join(" ");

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
        let resolved_emotion = if !has_dialogue
            && dominant.directive.emotion == EmotionBucket::Tense
            && en_art_rate_ratio <= 0.86
        {
            EmotionBucket::Ominous
        } else {
            dominant.directive.emotion
        };

        let arousal_level = emotion_arousal_level(resolved_emotion, dominant.directive.intensity);

        // Initial ICL pace multiplier (`1.00` default; refined below via intra-paragraph calm
        // tempo smoothing so isolated calm sentences never wobble while sustained shifts glide).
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

        // Single clean inter-block pause budget (no double-counting with `pause_after_ms`!):
        // - Dialogue turn exchanges stay snappy (`340..660 ms`) instead of sluggish 1.5–2.2 s gaps.
        // - Paragraph breaks sit in the natural audiobook band (`560..920 ms`).
        // - Same-paragraph sentence breaks sit in `380..780 ms`.
        let prev_had_dialogue = blocks.last().is_some_and(|p| p.has_dialogue);
        let is_dialogue_turn_switch = b_idx > 0 && (has_dialogue || prev_had_dialogue);
        let pause_before_ms = if b_idx == 0 {
            200
        } else if is_sudden_shift {
            75
        } else if is_dialogue_turn_switch {
            let floor = (340 + delta_l * 90).min(560);
            let en_real = en_pause_before_ms.clamp(280, 660);
            floor.max(en_real)
        } else if is_para_break {
            let floor = (540 + delta_l * 120).min(860);
            let en_real = en_pause_before_ms.clamp(460, 920);
            floor.max(en_real)
        } else {
            let floor = (360 + delta_l * 110).min(620);
            let en_real = en_pause_before_ms.clamp(320, 780);
            floor.max(en_real)
        };

        // Intermediate blocks carry zero extra `pause_after_ms` because `next.pause_before_ms`
        // already owns the full inter-block silence budget (plus asymmetric trim pads).
        let pause_after_ms = if b_idx + 1 == total_blocks { 420 } else { 0 };

        // Reserve synthetic breaths strictly for large sudden rising shocks (`delta_l >= 2`)
        // since neural ICL synthesis already produces natural intra-sentence breathing.
        let insert_soft_breath = b_idx > 0 && !is_sudden_shift && delta_l >= 2 && rising;

        // Continuous English-guided loudness contour (±2.2 dB around arousal baseline)
        let target_rms_db = (arousal_target_rms_db(arousal_level)
            + (en_z_rms * 1.0).clamp(-2.2, 2.2))
        .clamp(-24.5, -17.0);

        blocks.push(SingleNarratorBlock {
            block_id: b_idx,
            paragraph_id: first.paragraph_id,
            node_ids: grp.iter().map(|n| n.node_id).collect(),
            speaker_roles,
            primary_character_id,
            character_vocal_cue: None,
            has_dialogue,
            has_attribution,
            parenthetical_aside,
            text,
            emotion: resolved_emotion,
            arousal_level,
            intensity: dominant.directive.intensity,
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
            ml_micropauses: Vec::new(),
        });
    }

    smooth_calm_narration_pace(&mut blocks);

    blocks
}

/// Smooth `icl_pace_multiplier` across calm low-intensity (`Neutral`, `L <= 1`) narration blocks
/// within the same paragraph so isolated single-sentence English rate jitter stays rock-steady at
/// `1.00x`, while genuinely sustained slow/fast passages glide smoothly into `0.94x`/`1.06x` (or
/// `0.88x`/`1.12x` only on strong sustained shifts) without creating flat/erratic contrast.
fn smooth_calm_narration_pace(blocks: &mut [SingleNarratorBlock]) {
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
        blocks[i].icl_pace_multiplier = if smoothed <= 0.74 {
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
    }
}

/// Attach compiled Layer 1-3 character vocal cues (including the Glokta Rule and active chapter
/// arcs) from a whole-book [`BookCastBible`] onto dialogue/internal-monologue blocks.
pub fn attach_cast_vocal_cues(
    blocks: &mut [SingleNarratorBlock],
    cast_bible: &BookCastBible,
    chapter_index: usize,
) -> usize {
    let mut attached = 0usize;
    for blk in blocks.iter_mut() {
        let Some(ref cid) = blk.primary_character_id else {
            continue;
        };
        let Some(sheet) = cast_bible
            .characters
            .iter()
            .find(|c| c.character_id.eq_ignore_ascii_case(cid))
        else {
            continue;
        };
        let Some(vocal) = cast_bible
            .vocal_sheets
            .iter()
            .find(|v| v.character_id.eq_ignore_ascii_case(cid))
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
    }
    attached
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
    let t_total = Instant::now();
    let clips_dir = out_dir.join(clips_subdir);
    fs::create_dir_all(&clips_dir)?;

    // Generic Rule #3: Report acoustic anchor calibration status before rendering
    // and capture the narrator's baseline `neutral` F0 for per-block anti-drift pitch QC.
    let mut neutral_f0_hz: Option<f32> = None;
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

    let mut stitched_samples: Vec<f32> = Vec::new();
    let mut entries: Vec<RenderedNodeEntry> = Vec::with_capacity(blocks.len());
    let mut sample_rate = 24_000u32;
    let mut cached_reused = 0usize;
    let mut live_wall_secs = 0.0f64;
    let mut live_audio_secs = 0.0f64;

    for (idx, blk) in blocks.iter().enumerate() {
        let clip_wav = clips_dir.join(format!("block_{:04}.wav", blk.block_id));
        let (raw_audio, cached, attempts, wall_ms, rtf, used_instruct) =
            if resume && clip_wav.exists() && is_non_empty_file(&clip_wav) {
                let buf = AudioBuffer::load(&clip_wav)?;
                cached_reused += 1;
                (buf, true, 0, 0.0, 0.0, "cached".to_string())
            } else {
                let pitch_guard = neutral_f0_hz.and_then(|nf0| {
                    block_pitch_bounds_st(blk.emotion, blk.has_dialogue)
                        .map(|(lo, hi, p95_hi)| (nf0, lo, hi, p95_hi))
                });
                let synth_text = if use_lora_inline_tags {
                    format!("{} {}", lora_inline_tag_for_block(blk), blk.text)
                } else {
                    blk.text.clone()
                };
                let (clip, tries) = synthesize_clone_guarded(
                    engine,
                    &synth_text,
                    &blk.text,
                    narrator,
                    blk.emotion,
                    library_base_dir,
                    blk.pacing,
                    blk.icl_pace_multiplier,
                    pitch_guard,
                    5,
                )?;
                clip.save_wav(&clip_wav)?;
                live_wall_secs += clip.wall_ms / 1000.0;
                live_audio_secs += clip.duration_secs;
                let instr = clip.used_instruct.unwrap_or_default();
                (clip.audio, false, tries, clip.wall_ms, clip.rtf, instr)
            };

        sample_rate = raw_audio.sample_rate;
        // Compensate for the 180 ms of natural air pad (`135 ms` tail of prev + `45 ms` head of cur)
        // preserved by `trim_silence_asymmetric` so true acoustic silence matches `pause_before_ms`.
        let effective_pre_ms = if idx == 0 {
            blk.pause_before_ms
        } else {
            blk.pause_before_ms.saturating_sub(170)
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

        let trimmed = trim_silence_asymmetric(&raw_audio.samples, sample_rate, -54.0, 45, 135);
        let mut mastered = normalize_rms_db(&trimmed, blk.target_rms_db, -1.0);
        apply_vocoder_defizz_lpf(&mut mastered, sample_rate, 8_400.0);
        apply_split_band_deesser(&mut mastered, sample_rate, 3_900.0, -33.0, -7.5);
        apply_soft_noise_expander(&mut mastered, sample_rate, -44.0, 2.6, -18.0);
        if let Some(ref aside) = blk.parenthetical_aside {
            if let Some((sr_ratio, er_ratio)) = parenthetical_aside_char_ratios(&blk.text, aside) {
                mastered =
                    apply_parenthetical_aside_window(&mastered, sample_rate, sr_ratio, er_ratio);
            }
        }
        apply_asymmetric_cosine_fades(&mut mastered, sample_rate, 14, 45);
        let dur_secs = mastered.len() as f64 / sample_rate as f64;
        stitched_samples.extend_from_slice(&mastered);

        let timeline_end_ms =
            ((stitched_samples.len() as u64) * 1000) / (sample_rate as u64).max(1);
        let post_zeros = ((sample_rate as u64 * blk.pause_after_ms as u64) / 1000) as usize;
        stitched_samples.resize(stitched_samples.len() + post_zeros, 0.0);

        println!(
            "  [A {:02}/{:02}] B{:02} {:<7} p={:.2}x ({:.2}) | {:>5.2}s | {} | {}",
            idx + 1,
            blocks.len(),
            blk.block_id,
            blk.emotion.as_str(),
            blk.icl_pace_multiplier,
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
            speaker_id: narrator.id.clone(),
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

    mix_studio_room_tone(&mut stitched_samples, -74.0);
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
        EmotionBucket::Neutral => Some((-3.2, 1.2, 7.5)),
        EmotionBucket::Ominous => Some((-3.5, 2.0, 7.5)),
        EmotionBucket::Warm | EmotionBucket::Ironic | EmotionBucket::Sad | EmotionBucket::Cold => {
            Some((-3.8, 2.4, 8.0))
        }
        EmotionBucket::Tense => {
            if has_dialogue {
                Some((-2.4, 5.2, 8.2))
            } else {
                Some((-2.4, 3.0, 8.0))
            }
        }
        EmotionBucket::Fear | EmotionBucket::Anger => Some((0.5, 5.8, 11.5)),
        EmotionBucket::Whisper => Some((-4.0, 3.2, 8.0)),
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
    pitch_guard: Option<(f32, f32, f32, f32)>,
    max_retries: u64,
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
        };
        let clip = engine.synthesize_persona_paced(
            synth_text,
            persona,
            emotion,
            base_dir,
            Language::French,
            true, // ICL mode
            icl_pace_multiplier,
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
        let hf_spike = detect_hf_vocoder_spike(&clip.audio.samples, clip.audio.sample_rate);
        let in_window = clip.duration_secs >= min_secs
            && clip.duration_secs <= max_secs
            && !hit_ceiling
            && rms > 0.004
            && pitch_ok
            && orphan_gap_ms.is_none()
            && hf_spike.is_none();
        if in_window {
            return Ok((clip, attempt + 1));
        }
        let err = (clip.duration_secs - expected_secs).abs()
            + pitch_excursion * 3.0
            + if hit_ceiling { 20.0 } else { 0.0 }
            + if rms <= 0.004 { 50.0 } else { 0.0 }
            + if orphan_gap_ms.is_some() { 15.0 } else { 0.0 }
            + hf_spike.map(|s| 12.0 + s * 4.0).unwrap_or(0.0) as f64;
        tracing::warn!(
            "Clone retry {}/{} for '{}': dur={:.2}s (expected ~{:.2}s, frames={}/{}, pitch_exc={:.1}st, orphan_gap={}ms, hf_spike={:.2})",
            attempt + 1,
            attempts,
            spoken_text.chars().take(36).collect::<String>(),
            clip.duration_secs,
            expected_secs,
            clip.timing.generation_frames,
            max_frames,
            pitch_excursion,
            orphan_gap_ms.unwrap_or(0),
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
            ml_micropauses: Vec::new(),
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
}
