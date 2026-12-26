//! Local HTTP adapter (`liseor studio`) exposing Liseor's Human-in-the-Loop review ports
//! (`CastReviewPort` + `ChapterReviewPort`) to the React + TypeScript + MUI Studio UI.
//!
//! Runs 100% locally with zero cloud calls, zero VRAM, atomic JSON persistence, live
//! `SingleNarratorBlock` preview recomputation, and on-demand in-memory WAV slicing of the
//! reference audiobook so a human reviewer can verify delivery by ear in one click.

use std::collections::HashMap;
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result};
use audiobook_prosody::{ensure_rhythm_baseline, summarize_word_span, ChapterProsodyReport};
use audiobook_tts::{
    EmotionBucket, ModelSource, Pacing, PersonaVoiceSpec, QuantizeMode, SegmentKind,
    VoiceAnchorClip, VoiceCloneEngine,
};
use serde::{Deserialize, Serialize};
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

use crate::anchor_qc::validate_anchor_bank;
use crate::book::decode_audio_to_mono_f32;
use crate::character_sheet::{BookCastBible, CharacterSheet, VocalSheet};
use crate::render::{
    attach_cast_vocal_cues, attach_cast_vocal_cues_with_dag,
    build_single_narrator_blocks_with_profile, synthesize_single_audition_block, MasteringPreset,
    ReadingProfile, ReadingStyle, SingleNarratorBlock,
};
use crate::review_port::{
    apply_cast_character_update, apply_node_patch, atomic_write_json, delete_cast_character,
    merge_characters, AuditionOutput, AuditionPort, AuditionRequest, CharacterMergeRequest,
    NodeReviewPatch, ReviewPatchFile, ReviewProvenance,
};
use crate::schema::ChapterDag;

/// Optional local TTS engine configuration enabling live on-the-fly voice auditioning in Studio.
/// When `None`, Liseor Studio runs with strictly `0 VRAM`.
#[derive(Debug, Clone)]
pub struct StudioAuditionConfig {
    pub base_model_dir: PathBuf,
    pub anchors: HashMap<EmotionBucket, VoiceAnchorClip>,
    pub device: String,
    pub quantize: QuantizeMode,
    pub mastering: MasteringPreset,
    pub tonic_emphasis: bool,
}

/// Configuration for launching the local Liseor Studio HTTP server.
#[derive(Debug, Clone)]
pub struct StudioConfig {
    pub host: String,
    pub port: u16,
    pub cast_bible_path: Option<PathBuf>,
    pub dag_path: Option<PathBuf>,
    pub prosody_path: Option<PathBuf>,
    pub audio_path: Option<PathBuf>,
    pub chapter_index: usize,
    pub style: ReadingStyle,
    pub static_dir: Option<PathBuf>,
    pub audition: Option<StudioAuditionConfig>,
}

/// Lazy-loading local `Qwen3-TTS-12Hz-1.7B-Base` ICL adapter implementing [`AuditionPort`].
/// Uses `0 VRAM` until the first audition click and supports explicit on-demand VRAM release.
pub struct Qwen3AuditionAdapter {
    cfg: StudioAuditionConfig,
    narrator: PersonaVoiceSpec,
    neutral_f0_hz: Option<f32>,
    engine: Option<VoiceCloneEngine>,
}

impl Qwen3AuditionAdapter {
    pub fn new(cfg: StudioAuditionConfig) -> Self {
        let neutral_f0_hz = validate_anchor_bank(&cfg.anchors, None)
            .ok()
            .and_then(|qc| {
                qc.into_iter()
                    .find(|v| v.emotion == EmotionBucket::Neutral)
                    .and_then(|v| v.acoustics.median_f0_hz)
            });
        let narrator = PersonaVoiceSpec {
            id: "liseor_studio_narrator".to_string(),
            display_name: "Liseor Studio Narrator".to_string(),
            voice_description: String::new(),
            custom_speaker: None,
            default_seed: 101,
            default_temperature: 0.75,
            anchors: cfg.anchors.clone(),
        };
        Self {
            cfg,
            narrator,
            neutral_f0_hz,
            engine: None,
        }
    }

    fn ensure_loaded(&mut self) -> Result<&mut VoiceCloneEngine> {
        if self.engine.is_none() {
            println!(
                "  [Studio Audition] Loading Qwen3-TTS Base ICL from {} (device={}, quantize={})...",
                self.cfg.base_model_dir.display(),
                self.cfg.device,
                self.cfg.quantize.as_str()
            );
            let loaded = VoiceCloneEngine::load_quantized(
                &ModelSource::local(&self.cfg.base_model_dir),
                &self.cfg.device,
                self.cfg.quantize,
            )?;
            self.engine = Some(loaded);
        }
        Ok(self.engine.as_mut().expect("engine initialized"))
    }
}

impl AuditionPort for Qwen3AuditionAdapter {
    fn adapter_name(&self) -> &'static str {
        "qwen3_tts_local_icl"
    }

    fn is_loaded(&self) -> bool {
        self.engine.is_some()
    }

    fn audition_block(
        &mut self,
        block: &SingleNarratorBlock,
        custom_anchor: Option<(&Path, Option<&str>)>,
        profile: &ReadingProfile,
        seed_override: Option<u64>,
    ) -> Result<AuditionOutput> {
        let narrator = self.narrator.clone();
        let neutral_f0_hz = self.neutral_f0_hz;
        let mastering = self.cfg.mastering;
        let tonic_emphasis = self.cfg.tonic_emphasis;
        let engine = self.ensure_loaded()?;

        let synth = synthesize_single_audition_block(
            block,
            &narrator,
            neutral_f0_hz,
            custom_anchor,
            engine,
            profile,
            mastering,
            tonic_emphasis,
            seed_override,
        )?;
        let wav_bytes = encode_pcm16_wav_full(&synth.samples, synth.sample_rate);
        println!(
            "  [Studio Audition] spk={} emo={} st={:+.1} pace={:.2}x | {:.2}s audio in {:.0}ms (RTF={:.2}, {}x)",
            block
                .primary_character_id
                .as_deref()
                .unwrap_or("narrator"),
            synth.used_emotion.as_str(),
            synth.effective_pitch_st,
            synth.effective_pace,
            synth.duration_secs,
            synth.wall_ms,
            synth.rtf,
            synth.attempts,
        );
        Ok(AuditionOutput {
            wav_bytes,
            duration_secs: synth.duration_secs,
            wall_ms: synth.wall_ms,
            rtf: synth.rtf,
            attempts: synth.attempts,
            effective_pitch_st: synth.effective_pitch_st,
            effective_pace: synth.effective_pace,
            emotion: synth.used_emotion,
            target_rms_db: block.target_rms_db,
            speaker_id: block
                .primary_character_id
                .clone()
                .unwrap_or_else(|| "narrator".to_string()),
            text: block.text.clone(),
            used_custom_anchor: synth.used_custom_anchor,
        })
    }

    fn unload(&mut self) {
        if self.engine.take().is_some() {
            println!("  [Studio Audition] Unloaded Qwen3-TTS engine from GPU/RAM.");
        }
    }
}

struct LoadedAudio {
    samples: Vec<f32>,
    sample_rate: u32,
}

struct StudioState {
    cast_bible_path: Option<PathBuf>,
    dag_path: Option<PathBuf>,
    audio_path: Option<PathBuf>,
    chapter_index: usize,
    style: ReadingStyle,
    cast_bible: Option<BookCastBible>,
    dag: Option<ChapterDag>,
    audio: Option<LoadedAudio>,
    recorded_patch: ReviewPatchFile,
}

#[derive(Debug, Serialize)]
struct SessionMeta {
    cast_bible_path: Option<String>,
    dag_path: Option<String>,
    audio_path: Option<String>,
    chapter_index: usize,
    style: String,
    has_audio: bool,
    audio_duration_secs: Option<f64>,
    audition_available: bool,
    audition_loaded: bool,
    audition_backend: Option<String>,
}

#[derive(Debug, Serialize)]
struct SessionSnapshot<'a> {
    meta: SessionMeta,
    cast_bible: Option<&'a BookCastBible>,
    dag: Option<&'a ChapterDag>,
    blocks_preview: Vec<SingleNarratorBlock>,
}

#[derive(Debug, Deserialize)]
struct CastUpdateBody {
    character: CharacterSheet,
    #[serde(default)]
    vocal: Option<VocalSheet>,
}

#[derive(Debug, Deserialize)]
struct BatchNodesBody {
    patches: Vec<NodeReviewPatch>,
}

impl StudioState {
    fn load(cfg: &StudioConfig) -> Result<Self> {
        let cast_bible = match &cfg.cast_bible_path {
            Some(p) if p.exists() => {
                let raw = fs::read_to_string(p)
                    .with_context(|| format!("Failed to read cast bible {}", p.display()))?;
                let parsed: BookCastBible = serde_json::from_str(&raw)
                    .with_context(|| format!("Failed to parse cast bible {}", p.display()))?;
                Some(parsed)
            }
            _ => None,
        };

        let mut dag = match &cfg.dag_path {
            Some(p) if p.exists() => {
                let raw = fs::read_to_string(p)
                    .with_context(|| format!("Failed to read DAG {}", p.display()))?;
                let parsed: ChapterDag = serde_json::from_str(&raw)
                    .with_context(|| format!("Failed to parse DAG {}", p.display()))?;
                Some(parsed)
            }
            _ => None,
        };

        // Optionally refresh rhythm & word-emphasis summaries from prosody.json if provided.
        if let (Some(ref mut d), Some(ref pros_path)) = (&mut dag, &cfg.prosody_path) {
            if pros_path.exists() {
                let raw = fs::read_to_string(pros_path)?;
                let mut report: ChapterProsodyReport = serde_json::from_str(&raw)?;
                ensure_rhythm_baseline(&mut report);
                for node in &mut d.nodes {
                    if let Some(ref old_p) = node.prosody {
                        if let Some(mut new_p) =
                            summarize_word_span(&report, old_p.start_word, old_p.end_word_exclusive)
                        {
                            new_p.ser_emotion = old_p.ser_emotion;
                            node.prosody = Some(new_p);
                        }
                    }
                }
            }
        }

        let audio = match &cfg.audio_path {
            Some(p) if p.exists() => {
                let (samples, sr) = decode_audio_to_mono_f32(p, 16_000, 0, None)
                    .with_context(|| format!("Failed to decode reference audio {}", p.display()))?;
                Some(LoadedAudio {
                    samples,
                    sample_rate: sr,
                })
            }
            _ => None,
        };

        Ok(Self {
            cast_bible_path: cfg.cast_bible_path.clone(),
            dag_path: cfg.dag_path.clone(),
            audio_path: cfg.audio_path.clone(),
            chapter_index: cfg.chapter_index,
            style: cfg.style,
            cast_bible,
            dag,
            audio,
            recorded_patch: ReviewPatchFile {
                provenance: Some(ReviewProvenance::Human),
                ..Default::default()
            },
        })
    }

    fn meta(&self, audition: Option<&dyn AuditionPort>) -> SessionMeta {
        let audio_duration_secs = self
            .audio
            .as_ref()
            .map(|a| a.samples.len() as f64 / f64::from(a.sample_rate.max(1)));
        SessionMeta {
            cast_bible_path: self
                .cast_bible_path
                .as_ref()
                .map(|p| p.display().to_string()),
            dag_path: self.dag_path.as_ref().map(|p| p.display().to_string()),
            audio_path: self.audio_path.as_ref().map(|p| p.display().to_string()),
            chapter_index: self.chapter_index,
            style: style_to_str(self.style).to_string(),
            has_audio: self.audio.is_some(),
            audio_duration_secs,
            audition_available: audition.is_some(),
            audition_loaded: audition.map(|a| a.is_loaded()).unwrap_or(false),
            audition_backend: audition.map(|a| a.adapter_name().to_string()),
        }
    }

    fn compute_blocks_preview(
        &self,
        style_override: Option<ReadingStyle>,
    ) -> Vec<SingleNarratorBlock> {
        let Some(ref dag) = self.dag else {
            return Vec::new();
        };
        let profile = ReadingProfile::from_style(style_override.unwrap_or(self.style));
        let mut blocks = build_single_narrator_blocks_with_profile(dag, None, None, &profile);
        if let Some(ref bible) = self.cast_bible {
            let _ = attach_cast_vocal_cues_with_dag(&mut blocks, dag, bible, self.chapter_index);
        }
        blocks
    }

    fn save_cast_bible(&self) -> Result<()> {
        if let (Some(ref path), Some(ref bible)) = (&self.cast_bible_path, &self.cast_bible) {
            atomic_write_json(path, bible)?;
        }
        Ok(())
    }

    fn save_dag(&self) -> Result<()> {
        if let (Some(ref path), Some(ref dag)) = (&self.dag_path, &self.dag) {
            atomic_write_json(path, dag)?;
        }
        Ok(())
    }
}

/// Run the blocking local HTTP Studio server until interrupted (`Ctrl+C`).
pub fn run_studio_server(cfg: StudioConfig) -> Result<()> {
    let state = Arc::new(Mutex::new(StudioState::load(&cfg)?));
    let mut audition: Option<Box<dyn AuditionPort>> = cfg
        .audition
        .clone()
        .map(|ac| Box::new(Qwen3AuditionAdapter::new(ac)) as Box<dyn AuditionPort>);
    let bind_addr = format!("{}:{}", cfg.host, cfg.port);
    let server = Server::http(&bind_addr)
        .map_err(|e| anyhow::anyhow!("Failed to bind Liseor Studio on {bind_addr}: {e}"))?;

    let static_root = cfg
        .static_dir
        .clone()
        .and_then(|p| fs::canonicalize(p).ok());

    {
        let st = state.lock().expect("studio mutex poisoned");
        println!("Liseor Studio ready at http://{bind_addr}");
        println!(
            "  Cast Bible : {}",
            st.cast_bible
                .as_ref()
                .map(|c| format!("{} ({} chars)", c.book_title, c.characters.len()))
                .unwrap_or_else(|| "none".into())
        );
        println!(
            "  Chapter DAG: {}",
            st.dag
                .as_ref()
                .map(|d| format!("{} nodes (chapter {})", d.nodes.len(), st.chapter_index))
                .unwrap_or_else(|| "none".into())
        );
        println!(
            "  Ref Audio  : {}",
            st.audio
                .as_ref()
                .map(|a| format!(
                    "{:.1}s @ {} Hz",
                    a.samples.len() as f64 / f64::from(a.sample_rate.max(1)),
                    a.sample_rate
                ))
                .unwrap_or_else(|| "none".into())
        );
        println!(
            "  Live TTS   : {}",
            cfg.audition
                .as_ref()
                .map(|a| format!(
                    "ready (lazy GPU, {} anchors, device={}, quantize={}, mastering={})",
                    a.anchors.len(),
                    a.device,
                    a.quantize.as_str(),
                    a.mastering.as_str()
                ))
                .unwrap_or_else(
                    || "disabled (0 VRAM — pass --base-model-dir & --anchors-dir)".into()
                )
        );
        println!(
            "  Static UI  : {}",
            static_root
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "API-only (run `cd studio && npm run build`)".into())
        );
    }

    for mut req in server.incoming_requests() {
        let state_ref = Arc::clone(&state);
        let resp = match build_response(&mut req, &state_ref, &mut audition, static_root.as_deref())
        {
            Ok(resp) => resp,
            Err(err) => {
                tracing::warn!("Studio request error: {err:#}");
                let body = serde_json::json!({ "error": format!("{err:#}") }).to_string();
                json_response(StatusCode(500), body)
            }
        };
        let _ = req.respond(resp);
    }
    Ok(())
}

fn build_response(
    req: &mut Request,
    state: &Arc<Mutex<StudioState>>,
    audition: &mut Option<Box<dyn AuditionPort>>,
    static_root: Option<&Path>,
) -> Result<Response<Cursor<Vec<u8>>>> {
    let url = req.url().to_string();
    let (path, query) = url.split_once('?').unwrap_or((url.as_str(), ""));
    let method = req.method().clone();

    if method == Method::Options {
        return Ok(cors_preflight_response());
    }

    if path == "/api/health" && method == Method::Get {
        let st = state.lock().expect("studio mutex");
        let body = serde_json::json!({
            "status": "ok",
            "has_cast_bible": st.cast_bible.is_some(),
            "has_dag": st.dag.is_some(),
            "has_audio": st.audio.is_some(),
            "audition_available": audition.is_some(),
            "audition_loaded": audition.as_deref().map(|a| a.is_loaded()).unwrap_or(false),
            "chapter_index": st.chapter_index,
            "style": style_to_str(st.style),
        })
        .to_string();
        return Ok(json_response(StatusCode(200), body));
    }

    if path == "/api/session" && method == Method::Get {
        let st = state.lock().expect("studio mutex");
        let style_ov = query_param(query, "style").and_then(|s| s.parse::<ReadingStyle>().ok());
        let snap = SessionSnapshot {
            meta: st.meta(audition.as_deref()),
            cast_bible: st.cast_bible.as_ref(),
            dag: st.dag.as_ref(),
            blocks_preview: st.compute_blocks_preview(style_ov),
        };
        let body = serde_json::to_string(&snap)?;
        return Ok(json_response(StatusCode(200), body));
    }

    if path == "/api/blocks/preview" && method == Method::Get {
        let mut st = state.lock().expect("studio mutex");
        if let Some(style_s) = query_param(query, "style") {
            if let Ok(parsed) = style_s.parse::<ReadingStyle>() {
                st.style = parsed;
            }
        }
        let blocks = st.compute_blocks_preview(None);
        let body = serde_json::json!({
            "style": style_to_str(st.style),
            "blocks": blocks,
        })
        .to_string();
        return Ok(json_response(StatusCode(200), body));
    }

    if path == "/api/audio/slice" && method == Method::Get {
        let st = state.lock().expect("studio mutex");
        let Some(ref audio) = st.audio else {
            return Ok(json_response(
                StatusCode(404),
                r#"{"error":"No reference audio loaded in this Studio session"}"#.into(),
            ));
        };
        let start_ms: u64 = query_param(query, "start_ms")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let end_ms: u64 = query_param(query, "end_ms")
            .and_then(|v| v.parse().ok())
            .unwrap_or(start_ms + 3_000);
        let wav_bytes = encode_pcm16_wav_slice(
            &audio.samples,
            audio.sample_rate,
            start_ms.saturating_sub(120),
            (end_ms + 180).min(start_ms.saturating_add(30_000)),
        );
        let len = wav_bytes.len();
        let mut resp = Response::new(
            StatusCode(200),
            vec![
                Header::from_bytes("Content-Type", "audio/wav").unwrap(),
                Header::from_bytes("Access-Control-Allow-Origin", "*").unwrap(),
                Header::from_bytes("Cache-Control", "no-store").unwrap(),
            ],
            Cursor::new(wav_bytes),
            Some(len),
            None,
        );
        resp.add_header(Header::from_bytes("Accept-Ranges", "none").unwrap());
        return Ok(resp);
    }

    if path == "/api/cast/character" && method == Method::Post {
        let body_str = read_body_string(req)?;
        let payload: CastUpdateBody =
            serde_json::from_str(&body_str).context("Invalid character payload")?;
        let mut st = state.lock().expect("studio mutex");
        let Some(ref mut bible) = st.cast_bible else {
            return Ok(json_response(
                StatusCode(400),
                r#"{"error":"No CastBible loaded"}"#.into(),
            ));
        };
        apply_cast_character_update(
            bible,
            payload.character.clone(),
            payload.vocal.clone(),
            ReviewProvenance::Human,
        )?;
        st.recorded_patch
            .cast_updates
            .push(crate::review_port::CastCharacterUpdate {
                character: payload.character,
                vocal: payload.vocal,
            });
        st.save_cast_bible()?;
        let body = serde_json::json!({
            "cast_bible": st.cast_bible,
            "blocks_preview": st.compute_blocks_preview(None),
        })
        .to_string();
        return Ok(json_response(StatusCode(200), body));
    }

    if let Some(cid_raw) = path.strip_prefix("/api/cast/character/") {
        let cid = url_decode_segment(cid_raw);
        if method == Method::Put {
            let body_str = read_body_string(req)?;
            let mut payload: CastUpdateBody =
                serde_json::from_str(&body_str).context("Invalid character update payload")?;
            payload.character.character_id = cid;
            let mut st = state.lock().expect("studio mutex");
            let Some(ref mut bible) = st.cast_bible else {
                return Ok(json_response(
                    StatusCode(400),
                    r#"{"error":"No CastBible loaded"}"#.into(),
                ));
            };
            apply_cast_character_update(
                bible,
                payload.character.clone(),
                payload.vocal.clone(),
                ReviewProvenance::Human,
            )?;
            st.recorded_patch
                .cast_updates
                .push(crate::review_port::CastCharacterUpdate {
                    character: payload.character,
                    vocal: payload.vocal,
                });
            st.save_cast_bible()?;
            let body = serde_json::json!({
                "cast_bible": st.cast_bible,
                "blocks_preview": st.compute_blocks_preview(None),
            })
            .to_string();
            return Ok(json_response(StatusCode(200), body));
        } else if method == Method::Delete {
            let mut st = state.lock().expect("studio mutex");
            let Some(ref mut bible) = st.cast_bible else {
                return Ok(json_response(
                    StatusCode(400),
                    r#"{"error":"No CastBible loaded"}"#.into(),
                ));
            };
            let deleted = delete_cast_character(bible, &cid);
            if !deleted {
                return Ok(json_response(
                    StatusCode(404),
                    format!(r#"{{"error":"Character '{cid}' not found"}}"#),
                ));
            }
            st.save_cast_bible()?;
            let body = serde_json::json!({
                "cast_bible": st.cast_bible,
                "blocks_preview": st.compute_blocks_preview(None),
            })
            .to_string();
            return Ok(json_response(StatusCode(200), body));
        }
    }

    if path == "/api/cast/merge" && method == Method::Post {
        let body_str = read_body_string(req)?;
        let merge_req: CharacterMergeRequest =
            serde_json::from_str(&body_str).context("Invalid character merge request")?;
        let mut st = state.lock().expect("studio mutex");
        let summary = {
            let StudioState {
                ref mut cast_bible,
                ref mut dag,
                ..
            } = *st;
            let Some(bible) = cast_bible.as_mut() else {
                return Ok(json_response(
                    StatusCode(400),
                    r#"{"error":"No CastBible loaded"}"#.into(),
                ));
            };
            merge_characters(bible, dag.as_mut(), &merge_req, ReviewProvenance::Human)?
        };
        st.recorded_patch.character_merges.push(merge_req);
        st.save_cast_bible()?;
        st.save_dag()?;
        let body = serde_json::json!({
            "summary": summary,
            "cast_bible": st.cast_bible,
            "dag": st.dag,
            "blocks_preview": st.compute_blocks_preview(None),
        })
        .to_string();
        return Ok(json_response(StatusCode(200), body));
    }

    if let Some(id_str) = path.strip_prefix("/api/dag/node/") {
        if method == Method::Put {
            let node_id: usize = id_str
                .parse()
                .with_context(|| format!("Invalid node_id '{id_str}'"))?;
            let body_str = read_body_string(req)?;
            let mut patch: NodeReviewPatch =
                serde_json::from_str(&body_str).context("Invalid NodeReviewPatch payload")?;
            patch.node_id = node_id;

            let mut st = state.lock().expect("studio mutex");
            let updated_node = {
                let Some(ref mut dag) = st.dag else {
                    return Ok(json_response(
                        StatusCode(400),
                        r#"{"error":"No ChapterDag loaded"}"#.into(),
                    ));
                };
                apply_node_patch(dag, &patch, ReviewProvenance::Human)?.clone()
            };
            st.recorded_patch.node_patches.push(patch);
            st.save_dag()?;
            let body = serde_json::json!({
                "node": updated_node,
                "stats": st.dag.as_ref().map(|d| &d.stats),
                "blocks_preview": st.compute_blocks_preview(None),
            })
            .to_string();
            return Ok(json_response(StatusCode(200), body));
        }
    }

    if path == "/api/dag/nodes/batch" && method == Method::Post {
        let body_str = read_body_string(req)?;
        let payload: BatchNodesBody =
            serde_json::from_str(&body_str).context("Invalid batch node patch payload")?;
        let mut st = state.lock().expect("studio mutex");
        let mut updated_count = 0usize;
        {
            let Some(ref mut dag) = st.dag else {
                return Ok(json_response(
                    StatusCode(400),
                    r#"{"error":"No ChapterDag loaded"}"#.into(),
                ));
            };
            for p in &payload.patches {
                apply_node_patch(dag, p, ReviewProvenance::Human)?;
                updated_count += 1;
            }
        }
        st.recorded_patch.node_patches.extend(payload.patches);
        st.save_dag()?;
        let body = serde_json::json!({
            "updated_count": updated_count,
            "dag": st.dag,
            "blocks_preview": st.compute_blocks_preview(None),
        })
        .to_string();
        return Ok(json_response(StatusCode(200), body));
    }

    if path == "/api/export-patch" && method == Method::Get {
        let st = state.lock().expect("studio mutex");
        let body = serde_json::to_string_pretty(&st.recorded_patch)?;
        return Ok(json_response(StatusCode(200), body));
    }

    if path == "/api/audition/unload" && method == Method::Post {
        if let Some(port) = audition.as_deref_mut() {
            port.unload();
        }
        let body = serde_json::json!({ "audition_loaded": false }).to_string();
        return Ok(json_response(StatusCode(200), body));
    }

    if path == "/api/audition" && method == Method::Post {
        let Some(port) = audition.as_deref_mut() else {
            return Ok(json_response(
                StatusCode(400),
                r#"{"error":"Live TTS audition is disabled. Restart `liseor studio` with `--base-model-dir` and `--anchors-dir`."}"#.into(),
            ));
        };
        let body_str = read_body_string(req)?;
        let aud_req: AuditionRequest =
            serde_json::from_str(&body_str).context("Invalid AuditionRequest payload")?;
        let prepared = {
            let st = state.lock().expect("studio mutex");
            build_audition_block(
                st.cast_bible.as_ref(),
                st.dag.as_ref(),
                st.chapter_index,
                aud_req.style.unwrap_or(st.style),
                &aud_req,
            )?
        };
        let custom_ref = prepared
            .custom_anchor
            .as_ref()
            .map(|(p, t)| (p.as_path(), t.as_deref()));
        let out =
            port.audition_block(&prepared.block, custom_ref, &prepared.profile, aud_req.seed)?;
        let len = out.wav_bytes.len();
        let headers = vec![
            Header::from_bytes("Content-Type", "audio/wav").unwrap(),
            Header::from_bytes("Access-Control-Allow-Origin", "*").unwrap(),
            Header::from_bytes(
                "Access-Control-Expose-Headers",
                "X-Liseor-Duration-Secs, X-Liseor-Wall-Ms, X-Liseor-Rtf, X-Liseor-Attempts, X-Liseor-Pitch-St, X-Liseor-Pace, X-Liseor-Emotion, X-Liseor-Target-Rms, X-Liseor-Speaker, X-Liseor-Custom-Anchor",
            )
            .unwrap(),
            Header::from_bytes("Cache-Control", "no-store").unwrap(),
            Header::from_bytes("X-Liseor-Duration-Secs", format!("{:.2}", out.duration_secs))
                .unwrap(),
            Header::from_bytes("X-Liseor-Wall-Ms", format!("{:.0}", out.wall_ms)).unwrap(),
            Header::from_bytes("X-Liseor-Rtf", format!("{:.2}", out.rtf)).unwrap(),
            Header::from_bytes("X-Liseor-Attempts", out.attempts.to_string()).unwrap(),
            Header::from_bytes("X-Liseor-Pitch-St", format!("{:+.2}", out.effective_pitch_st))
                .unwrap(),
            Header::from_bytes("X-Liseor-Pace", format!("{:.2}", out.effective_pace)).unwrap(),
            Header::from_bytes("X-Liseor-Emotion", out.emotion.as_str()).unwrap(),
            Header::from_bytes("X-Liseor-Target-Rms", format!("{:.1}", out.target_rms_db))
                .unwrap(),
            Header::from_bytes("X-Liseor-Speaker", out.speaker_id).unwrap(),
            Header::from_bytes(
                "X-Liseor-Custom-Anchor",
                if out.used_custom_anchor { "true" } else { "false" },
            )
            .unwrap(),
        ];
        return Ok(Response::new(
            StatusCode(200),
            headers,
            Cursor::new(out.wav_bytes),
            Some(len),
            None,
        ));
    }

    // Serve compiled React/MUI SPA from `static_root` (safe path traversal protection).
    if method == Method::Get && !path.starts_with("/api/") {
        if let Some(root) = static_root {
            return build_static_response(root, path);
        }
        let html = "<!doctype html><html><body style='font-family:system-ui;background:#111317;color:#e5e7eb;padding:32px'>\
<h2>Liseor Studio API Running</h2>\
<p>Build the frontend with <code>cd studio &amp;&amp; npm install &amp;&amp; npm run build</code>, \
or start Vite dev server with <code>cd studio &amp;&amp; npm run dev</code>.</p>\
<p>API health: <a style='color:#f59e0b' href='/api/health'>/api/health</a></p>\
</body></html>";
        let bytes = html.as_bytes().to_vec();
        let len = bytes.len();
        return Ok(Response::new(
            StatusCode(200),
            vec![Header::from_bytes("Content-Type", "text/html; charset=utf-8").unwrap()],
            Cursor::new(bytes),
            Some(len),
            None,
        ));
    }

    Ok(json_response(
        StatusCode(404),
        format!(r#"{{"error":"Unknown endpoint {method:?} {path}"}}"#),
    ))
}

fn build_static_response(root: &Path, url_path: &str) -> Result<Response<Cursor<Vec<u8>>>> {
    let rel = url_path.trim_start_matches('/');
    let candidate = if rel.is_empty() {
        root.join("index.html")
    } else {
        root.join(rel)
    };
    let resolved = fs::canonicalize(&candidate)
        .ok()
        .filter(|p| p.starts_with(root) && p.is_file())
        .unwrap_or_else(|| root.join("index.html"));

    let bytes = fs::read(&resolved)
        .with_context(|| format!("Failed to read static asset {}", resolved.display()))?;
    let ctype = match resolved.extension().and_then(|e| e.to_str()).unwrap_or("") {
        "html" => "text/html; charset=utf-8",
        "js" | "mjs" => "application/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "ico" => "image/x-icon",
        "json" => "application/json; charset=utf-8",
        "woff2" => "font/woff2",
        _ => "application/octet-stream",
    };
    let len = bytes.len();
    Ok(Response::new(
        StatusCode(200),
        vec![Header::from_bytes("Content-Type", ctype).unwrap()],
        Cursor::new(bytes),
        Some(len),
        None,
    ))
}

fn read_body_string(req: &mut Request) -> Result<String> {
    let mut body = String::new();
    req.as_reader().read_to_string(&mut body)?;
    Ok(body)
}

fn json_response(status: StatusCode, body: String) -> Response<Cursor<Vec<u8>>> {
    let bytes = body.into_bytes();
    let len = bytes.len();
    Response::new(
        status,
        vec![
            Header::from_bytes("Content-Type", "application/json; charset=utf-8").unwrap(),
            Header::from_bytes("Access-Control-Allow-Origin", "*").unwrap(),
            Header::from_bytes(
                "Access-Control-Allow-Methods",
                "GET, POST, PUT, DELETE, OPTIONS",
            )
            .unwrap(),
            Header::from_bytes("Access-Control-Allow-Headers", "Content-Type").unwrap(),
        ],
        Cursor::new(bytes),
        Some(len),
        None,
    )
}

fn cors_preflight_response() -> Response<Cursor<Vec<u8>>> {
    Response::new(
        StatusCode(204),
        vec![
            Header::from_bytes("Access-Control-Allow-Origin", "*").unwrap(),
            Header::from_bytes(
                "Access-Control-Allow-Methods",
                "GET, POST, PUT, DELETE, OPTIONS",
            )
            .unwrap(),
            Header::from_bytes("Access-Control-Allow-Headers", "Content-Type").unwrap(),
        ],
        Cursor::new(Vec::new()),
        Some(0),
        None,
    )
}

fn query_param<'a>(query: &'a str, key: &str) -> Option<&'a str> {
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if k == key {
                return Some(v);
            }
        }
    }
    None
}

fn url_decode_segment(raw: &str) -> String {
    let mut out = Vec::with_capacity(raw.len());
    let bytes = raw.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                if let Ok(val) = u8::from_str_radix(hex, 16) {
                    out.push(val);
                    i += 3;
                    continue;
                }
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn style_to_str(style: ReadingStyle) -> &'static str {
    match style {
        ReadingStyle::Neutral => "neutral",
        ReadingStyle::Literary => "literary",
        ReadingStyle::Theatrical => "theatrical",
        ReadingStyle::Faithful => "faithful",
    }
}

/// Resolved audition inputs produced by [`build_audition_block`].
#[derive(Debug, Clone)]
pub struct PreparedAudition {
    pub block: SingleNarratorBlock,
    pub custom_anchor: Option<(PathBuf, Option<String>)>,
    pub profile: ReadingProfile,
}

/// Build the effective [`SingleNarratorBlock`] + optional custom anchor pair for a live audition
/// request, cleanly layering unsaved draft overrides (`character_override`, `vocal_override`,
/// `text`, `emotion`, `pacing`, `intensity`, `word_emphases`) over the active CastBible & DAG.
pub fn build_audition_block(
    cast_bible: Option<&BookCastBible>,
    dag: Option<&ChapterDag>,
    chapter_index: usize,
    style: ReadingStyle,
    req: &AuditionRequest,
) -> Result<PreparedAudition> {
    let profile = ReadingProfile::from_style(style);

    // Clone CastBible only when applying unsaved character/vocal draft overrides.
    let mut effective_bible = cast_bible.cloned();
    if let Some(ref ch_ov) = req.character_override {
        let bible = effective_bible.get_or_insert_with(|| BookCastBible {
            book_title: "Audition".to_string(),
            characters: Vec::new(),
            vocal_sheets: Vec::new(),
            relations: Vec::new(),
        });
        apply_cast_character_update(
            bible,
            ch_ov.clone(),
            req.vocal_override.clone(),
            ReviewProvenance::Human,
        )?;
    }

    // 1. Resolve base block from `block_id`, `node_id`, or custom text.
    let mut block = if let (Some(bid), Some(d)) = (req.block_id, dag) {
        let mut blocks = build_single_narrator_blocks_with_profile(d, None, None, &profile);
        if let Some(ref cb) = effective_bible {
            let _ = attach_cast_vocal_cues_with_dag(&mut blocks, d, cb, chapter_index);
        }
        blocks
            .into_iter()
            .find(|b| b.block_id == bid)
            .with_context(|| format!("Compiled block B{bid:02} not found"))?
    } else if let (Some(nid), Some(d)) = (req.node_id, dag) {
        let node = d
            .nodes
            .iter()
            .find(|n| n.node_id == nid)
            .with_context(|| format!("DAG node #{nid} not found"))?;
        let speaker = req
            .character_id
            .clone()
            .unwrap_or_else(|| node.speaker_id.clone());
        let is_dialogue = node.segment_kind == SegmentKind::Dialogue
            || (req.character_id.is_some()
                && !speaker.eq_ignore_ascii_case("narrator")
                && !speaker.eq_ignore_ascii_case("unknown"));
        let primary_char = if speaker.eq_ignore_ascii_case("narrator")
            || speaker.eq_ignore_ascii_case("unknown")
        {
            None
        } else {
            Some(speaker.clone())
        };
        let en_f0_p90_st = node
            .prosody
            .as_ref()
            .map(|p| p.f0_p90_semitones)
            .unwrap_or(0.0);
        let z_rms = node.prosody.as_ref().map(|p| p.z_rms).unwrap_or(0.0);
        let en_art_rate_ratio = node
            .prosody
            .as_ref()
            .map(|p| p.art_rate_ratio)
            .unwrap_or(1.0);
        let en_max_internal_pause_ms = node
            .prosody
            .as_ref()
            .map(|p| p.max_internal_pause_ms)
            .unwrap_or(0);
        let target_rms_db = (-20.4 + z_rms * 1.6).clamp(-24.0, -15.5);
        SingleNarratorBlock {
            block_id: node.node_id,
            paragraph_id: node.paragraph_id,
            node_ids: vec![node.node_id],
            speaker_roles: vec![speaker],
            primary_character_id: primary_char,
            primary_addressee_id: node.addressee_id.clone(),
            character_vocal_cue: None,
            has_dialogue: is_dialogue,
            has_attribution: node.segment_kind == SegmentKind::Attribution,
            text: req.text.clone().unwrap_or_else(|| node.fr_text.clone()),
            emotion: req.emotion.unwrap_or(node.directive.emotion),
            arousal_level: if node.directive.intensity >= 0.80 {
                2
            } else {
                1
            },
            intensity: req.intensity.unwrap_or(node.directive.intensity),
            pacing: req.pacing.unwrap_or(node.directive.pacing),
            acting_note: node.directive.free_note.clone(),
            pause_before_ms: 0,
            pause_after_ms: 0,
            is_sudden_shift: false,
            insert_soft_breath: false,
            ml_micropauses: Vec::new(),
            parenthetical_aside: None,
            target_rms_db,
            en_art_rate_ratio,
            en_max_internal_pause_ms,
            en_z_rms: z_rms,
            en_f0_p90_st,
            icl_pace_multiplier: 1.0,
            character_pitch_shift_st: 0.0,
            character_pace_scale: 1.0,
            word_emphases: req
                .word_emphases
                .clone()
                .unwrap_or_else(|| node.word_emphases.clone()),
        }
    } else {
        let text = req
            .text
            .clone()
            .filter(|t| !t.trim().is_empty())
            .context("Audition request requires `block_id`, `node_id`, or non-empty `text`")?;
        let speaker = req
            .character_id
            .clone()
            .or_else(|| {
                req.character_override
                    .as_ref()
                    .map(|c| c.character_id.clone())
            })
            .unwrap_or_else(|| "narrator".to_string());
        let is_named =
            !speaker.eq_ignore_ascii_case("narrator") && !speaker.eq_ignore_ascii_case("unknown");
        SingleNarratorBlock {
            block_id: 0,
            paragraph_id: 0,
            node_ids: Vec::new(),
            speaker_roles: vec![speaker.clone()],
            primary_character_id: if is_named { Some(speaker) } else { None },
            primary_addressee_id: None,
            character_vocal_cue: None,
            has_dialogue: is_named,
            has_attribution: false,
            text,
            emotion: req.emotion.unwrap_or(EmotionBucket::Neutral),
            arousal_level: 1,
            intensity: req.intensity.unwrap_or(0.65),
            pacing: req.pacing.unwrap_or(Pacing::Normal),
            acting_note: None,
            pause_before_ms: 0,
            pause_after_ms: 0,
            is_sudden_shift: false,
            insert_soft_breath: false,
            ml_micropauses: Vec::new(),
            parenthetical_aside: None,
            target_rms_db: -20.2,
            en_art_rate_ratio: 1.0,
            en_max_internal_pause_ms: 0,
            en_z_rms: 0.0,
            en_f0_p90_st: 0.0,
            icl_pace_multiplier: 1.0,
            character_pitch_shift_st: 0.0,
            character_pace_scale: 1.0,
            word_emphases: req.word_emphases.clone().unwrap_or_default(),
        }
    };

    // Apply explicit per-request overrides even when built from `block_id`.
    if let Some(ref txt) = req.text {
        if !txt.trim().is_empty() {
            block.text = txt.clone();
        }
    }
    if let Some(emo) = req.emotion {
        block.emotion = emo;
    }
    if let Some(pac) = req.pacing {
        block.pacing = pac;
    }
    if let Some(int) = req.intensity {
        block.intensity = int.clamp(0.0, 1.0);
    }
    if let Some(ref em) = req.word_emphases {
        block.word_emphases = em.clone();
    }
    if let Some(ref cid) = req.character_id {
        if cid.eq_ignore_ascii_case("narrator") || cid.eq_ignore_ascii_case("unknown") {
            block.primary_character_id = None;
            block.has_dialogue = false;
        } else {
            block.primary_character_id = Some(cid.clone());
            block.has_dialogue = true;
        }
    }

    // Re-attach Layer 1-3 character cues so unsaved CastBible overrides take effect immediately!
    if req.block_id.is_none() || req.character_override.is_some() || req.vocal_override.is_some() {
        if let Some(ref cb) = effective_bible {
            let mut single = [block];
            if let Some(d) = dag {
                let _ = attach_cast_vocal_cues_with_dag(&mut single, d, cb, chapter_index);
            } else {
                let _ = attach_cast_vocal_cues(&mut single, cb, chapter_index);
            }
            block = single.into_iter().next().unwrap();
        }
    }

    // Resolve optional per-character custom ICL anchor WAV from vocal override or CastBible.
    let custom_anchor = req
        .vocal_override
        .as_ref()
        .and_then(|v| {
            v.custom_anchor_wav
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|p| (PathBuf::from(p), v.custom_anchor_text.clone()))
        })
        .or_else(|| {
            let cid = block.primary_character_id.as_deref()?;
            let cb = effective_bible.as_ref()?;
            cb.vocal_sheets
                .iter()
                .find(|v| v.character_id.eq_ignore_ascii_case(cid))
                .and_then(|v| {
                    v.custom_anchor_wav
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(|p| (PathBuf::from(p), v.custom_anchor_text.clone()))
                })
        });

    Ok(PreparedAudition {
        block,
        custom_anchor,
        profile,
    })
}

/// Encode a full mono float clip into a standard 16-bit PCM WAV byte buffer.
pub fn encode_pcm16_wav_full(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let sr = sample_rate.max(8_000);
    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 36u32.saturating_add(data_bytes);
    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&riff_size.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&sr.to_le_bytes());
    wav.extend_from_slice(&(sr * 2).to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for &sample in samples {
        let clamped = (sample.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        wav.extend_from_slice(&clamped.to_le_bytes());
    }
    wav
}

/// Encode a `[start_ms, end_ms]` mono float slice into a standard 16-bit PCM WAV byte buffer.
pub fn encode_pcm16_wav_slice(
    samples: &[f32],
    sample_rate: u32,
    start_ms: u64,
    end_ms: u64,
) -> Vec<u8> {
    let sr = sample_rate.max(8_000);
    let s0 = ((start_ms * u64::from(sr)) / 1000) as usize;
    let s1 = ((end_ms * u64::from(sr)) / 1000) as usize;
    let lo = s0.min(samples.len());
    let hi = s1.clamp(lo, samples.len());
    let slice = &samples[lo..hi];

    let data_bytes = (slice.len() * 2) as u32;
    let riff_size = 36u32.saturating_add(data_bytes);
    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&riff_size.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes()); // PCM chunk size
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM format
    wav.extend_from_slice(&1u16.to_le_bytes()); // mono
    wav.extend_from_slice(&sr.to_le_bytes());
    wav.extend_from_slice(&(sr * 2).to_le_bytes()); // byte rate
    wav.extend_from_slice(&2u16.to_le_bytes()); // block align
    wav.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for &sample in slice {
        let clamped = (sample.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        wav.extend_from_slice(&clamped.to_le_bytes());
    }
    wav
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_valid_pcm16_wav_slice_header_and_length() {
        let sr = 16_000u32;
        let samples: Vec<f32> = (0..sr as usize)
            .map(|i| 0.25 * (2.0 * std::f32::consts::PI * 220.0 * i as f32 / sr as f32).sin())
            .collect();
        let wav = encode_pcm16_wav_slice(&samples, sr, 250, 750);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        // 500 ms at 16 kHz = 8000 samples = 16000 PCM16 bytes + 44 header bytes
        assert_eq!(wav.len(), 44 + 8_000 * 2);
    }

    #[test]
    fn decodes_percent_encoded_character_ids() {
        assert_eq!(
            url_decode_segment("le_petit_contrema%C3%AEtre"),
            "le_petit_contremaître"
        );
        assert_eq!(url_decode_segment("aldric"), "aldric");
    }

    #[test]
    fn build_audition_block_applies_unsaved_draft_vocal_overrides() {
        use crate::character_sheet::{
            AgeBand, BaseCadence, CharacterGender, CoreTemperament, DictionAttitude,
            PhysicalVocalAnatomy, SocialPosture, TemperamentKind, VocalGrain, VocalPlacement,
        };

        let ch = CharacterSheet {
            character_id: "aldric".into(),
            canonical_name: "Aldric".into(),
            aliases: vec!["Le commandant".into()],
            social_role: Some("commander".into()),
            social_posture: SocialPosture::MenacingCalm,
            anatomy: PhysicalVocalAnatomy {
                gender: CharacterGender::Male,
                age_band: AgeBand::Adult,
                accent_or_sociolect: None,
                physical_speech_traits: Vec::new(),
                evidence_quotes: Vec::new(),
                apply_to_internal_monologue: false,
            },
            temperament: CoreTemperament {
                primary: TemperamentKind::Stoic,
                secondary_traits: Vec::new(),
            },
            arc_modifiers: Vec::new(),
            voice_design: None,
        };
        let vocal = VocalSheet {
            character_id: "aldric".into(),
            placement: VocalPlacement::ChestDeep,
            grain: VocalGrain::Clean,
            cadence: BaseCadence::Measured,
            attitude: DictionAttitude::MeasuredNeutral,
            lora_archetype_tag: "stoic".into(),
            acting_cue: "Calm menace.".into(),
            pitch_shift_override_st: Some(-1.6),
            pace_scale_override: Some(0.91),
            rms_offset_override_db: Some(1.2),
            anchor_bias: Some(EmotionBucket::Ominous),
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
            reviewed_by: Some("human".into()),
        };

        let req = AuditionRequest {
            character_id: Some("aldric".into()),
            text: Some("Non, pas aujourd'hui.".into()),
            character_override: Some(ch),
            vocal_override: Some(vocal),
            ..Default::default()
        };

        let prepared = build_audition_block(None, None, 1, ReadingStyle::Theatrical, &req).unwrap();
        assert!(prepared.custom_anchor.is_none());
        let blk = prepared.block;
        assert_eq!(blk.primary_character_id.as_deref(), Some("aldric"));
        assert_eq!(blk.emotion, EmotionBucket::Ominous);
        assert!((blk.character_pitch_shift_st - (-1.6)).abs() < 1e-4);
        assert!((blk.character_pace_scale - 0.91).abs() < 1e-4);
        assert!(blk.character_vocal_cue.is_some());
    }
}
