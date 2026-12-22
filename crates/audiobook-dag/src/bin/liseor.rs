//! `liseor` — Unified Pure-Rust CLI stitching every stage of the Triple-Source
//! expressive French audiobook dubbing pipeline.
//!
//! Run either one cohesive resumable command per chapter:
//!   `liseor chapter --en ... --fr ... --audio ... --labse-dir ... --out-dir ...`
//! or execute and inspect any individual stage manually:
//!   0. `liseor force-align` — Word-level EN forced alignment via `wav2vec2-rs` (`--features forced-align`)
//!   1. `liseor align`       — Acoustic prosody + EN/FR bitext & Triple-Source alignment
//!   2. `liseor dag`         — Zero-LLM-first hierarchical narrative DAG (+ optional ECAPA/ModernBERT/Gemini)
//!   3. `liseor cast-bible`  — Whole-book 4-layer Character & Vocal Sheet compiler
//!   4. `liseor arbitrate`   — 3-Source Valence × Arousal (+ Dominance) arbitration (+ optional emotion2vec+ ONNX)
//!   5. `liseor render`      — Smoothing, Classic ML micro-pauses, Local Qwen3-TTS Base ICL / Cloud Gemini TTS

#[cfg(feature = "ser-onnx")]
use std::collections::BTreeMap;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use audiobook_align::{
    align_bitext, project_triple_source, segment_sentences, AlignConfig, MultilingualEmbedder,
    SpanEmbeddingBank, TripleAlignmentReport,
};
use audiobook_dag::character_sheet::{
    build_deterministic_character_sheets, compile_vocal_sheets, discover_book_roster_deterministic,
    mine_book_character_evidence,
};
use audiobook_dag::enrich::enrich_chapter_dag_abc;
use audiobook_dag::gemini::{load_gemini_api_key, CharacterLedger, GeminiDialogueClient};
use audiobook_dag::gemini_tts::GeminiTtsClient;
use audiobook_dag::modern_qa::ModernBookNlpQa;
use audiobook_dag::reconcile::{smooth_dag_emotions, SmoothingConfig};
use audiobook_dag::render::{
    apply_ml_micropauses_to_blocks, attach_cast_vocal_cues, build_single_narrator_blocks,
    render_single_narrator_clone,
};
use audiobook_dag::{
    arbitrate_dag_emotions, build_chapter_dag, ArbitrationConfig, BookCastBible, ChapterDag,
    DagBuildConfig, MicroPauseConfig, VoiceFingerprintEngine,
};
#[cfg(feature = "ser-onnx")]
use audiobook_prosody::Emotion2VecClassifier;
use audiobook_prosody::{
    analyze_chapter, ensure_rhythm_baseline, load_aligned_transcript, load_pcm_f32_le,
    load_wav_mono_f32, summarize_word_span, ChapterProsodyReport, ProsodyConfig,
};
use audiobook_tts::{
    EmotionBucket, ModelSource, PersonaVoiceSpec, VoiceAnchorClip, VoiceCloneEngine,
};
use clap::{Args, Parser, Subcommand, ValueEnum};

#[derive(Parser, Debug)]
#[command(
    name = "liseor",
    version,
    about = "Liseor — Local-first, Rust-first expressive French audiobook dubbing pipeline (WIP)"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Stage 0: Word-level EN CTC forced alignment via `wav2vec2-rs` (`--features forced-align`).
    ForceAlign(ForceAlignCmd),

    /// Stage 1: Extract EN acoustic prosody + align EN/FR bitext into a TripleAlignmentReport.
    Align(AlignCmd),

    /// Stage 2: Build Hierarchical Narrative DAG (+ optional ECAPA-TDNN, ModernBookNLP, Gemini).
    Dag(DagCmd),

    /// Stage 3 (Whole-Book): Mine verbatim cues and compile editable 4-layer cast_vocal_sheets.json.
    CastBible(CastBibleCmd),

    /// Stage 4: Run optional emotion2vec+ ONNX SER and 3-source Valence x Arousal (+ Dominance) arbitration.
    Arbitrate(ArbitrateCmd),

    /// Stage 5: Fuse single-narrator blocks, inject Classic ML micro-pauses, and render local/cloud audio.
    Render(Box<RenderCmd>),

    /// End-to-End Resumable Chapter Orchestrator: align -> dag -> arbitrate -> render.
    Chapter(Box<ChapterCmd>),
}

#[derive(Args, Debug)]
struct ForceAlignCmd {
    /// English chapter plain text to force-align against `--audio`.
    #[arg(long)]
    en: PathBuf,

    /// Source English chapter audio (`.wav` or raw mono f32le `.f32` PCM).
    #[arg(long)]
    audio: PathBuf,

    /// Sample rate in Hz when `--audio` is raw `.f32` PCM (ignored for `.wav`).
    #[arg(long, default_value_t = 16_000)]
    sample_rate: u32,

    /// Leading audio offset in ms to skip before alignment timestamp 0 (e.g. intro credit skip).
    #[arg(long, default_value_t = 0)]
    audio_offset_ms: u64,

    /// Local directory containing `model.safetensors`, `config.json`, and `vocab.json` (e.g. `facebook/wav2vec2-base-960h`).
    #[arg(long)]
    wav2vec2_dir: PathBuf,

    /// Execution device (`cuda` or `cpu`).
    #[arg(long, default_value = "cuda")]
    device: String,

    /// Core window duration in seconds for long-form overlap-discard alignment.
    #[arg(long, default_value_t = 20.0)]
    core_secs: f64,

    /// Left/right acoustic context seconds discarded per window.
    #[arg(long, default_value_t = 5.0)]
    context_secs: f64,

    /// Output path for the `wav2vec2-rs` word-level alignment JSON (`aligned.json`).
    #[arg(long)]
    out: PathBuf,
}

#[derive(Args, Debug)]
struct AlignCmd {
    /// English chapter plain text (exact text aligned by wav2vec2-rs).
    #[arg(long)]
    en: PathBuf,

    /// French chapter plain text (published translation).
    #[arg(long)]
    fr: PathBuf,

    /// Word-level forced alignment JSON produced by `wav2vec2-rs` (`liseor force-align`).
    #[arg(long)]
    aligned: PathBuf,

    /// Source English chapter audio (`.wav` or raw mono f32le `.f32` PCM).
    #[arg(long)]
    audio: PathBuf,

    /// Sample rate in Hz when `--audio` is raw `.f32` PCM.
    #[arg(long, default_value_t = 16_000)]
    sample_rate: u32,

    /// Leading audio offset in ms before alignment timestamp 0 (e.g. intro credit skip).
    #[arg(long, default_value_t = 0)]
    audio_offset_ms: u64,

    /// Local directory containing `LaBSE` or `multilingual-e5` safetensors + `tokenizer.json`.
    #[arg(long)]
    labse_dir: PathBuf,

    /// Execution device (`auto`, `cuda`, `cpu`).
    #[arg(long, default_value = "auto")]
    device: String,

    /// Output path for `ChapterProsodyReport` JSON.
    #[arg(long)]
    out_prosody: PathBuf,

    /// Output path for `TripleAlignmentReport` JSON.
    #[arg(long)]
    out_triple: PathBuf,
}

#[derive(Args, Debug)]
struct DagCmd {
    /// `TripleAlignmentReport` JSON produced by `liseor align`.
    #[arg(long)]
    triple: PathBuf,

    /// Chapter label recorded in enrichment reports (e.g. `ch02`).
    #[arg(long, default_value = "ch01")]
    chapter: String,

    /// Optional English chapter audio for `ECAPA-TDNN` audio voice clustering.
    #[arg(long)]
    audio: Option<PathBuf>,

    #[arg(long, default_value_t = 16_000)]
    sample_rate: u32,

    #[arg(long, default_value_t = 0)]
    audio_offset_ms: u64,

    /// Optional `Qwen3-TTS-*-Base` directory (mmaps ONLY `speaker_encoder.*`, ~45 MB) for ECAPA-TDNN.
    #[arg(long)]
    speaker_model_dir: Option<PathBuf>,

    /// Cosine similarity threshold for dialogue voice cluster merging.
    #[arg(long, default_value_t = 0.80)]
    cluster_threshold: f32,

    /// Optional English chapter text (needed if `--modern-qa-dir` is enabled).
    #[arg(long)]
    en: Option<PathBuf>,

    /// Optional local `ModernBookNLP` (`ModernBERT_T2000.safetensors`) directory for Layer-B QA.
    #[arg(long)]
    modern_qa_dir: Option<PathBuf>,

    /// Optional Gemini text model (e.g. `gemini-2.5-flash`) for surgical Layer-C dialogue enrichment.
    #[arg(long)]
    gemini_model: Option<String>,

    /// Optional `.env.local` path holding `GEMINI_API_KEY`.
    #[arg(long)]
    env_file: Option<PathBuf>,

    /// Device for ECAPA-TDNN / ModernBookNLP (`auto`, `cuda`, `cpu`).
    #[arg(long, default_value = "auto")]
    device: String,

    /// Output path for the `ChapterDag` JSON.
    #[arg(long)]
    out: PathBuf,
}

#[derive(Args, Debug)]
struct CastBibleCmd {
    /// Directory containing whole-book chapter plain-text files.
    #[arg(long)]
    chapters_dir: PathBuf,

    /// Filename suffix filter for chapter files (default `_fr.txt`).
    #[arg(long, default_value = "_fr.txt")]
    suffix: String,

    /// Book title recorded in `cast_vocal_sheets.json`.
    #[arg(long, default_value = "Untitled Novel")]
    book_title: String,

    /// Output directory for `mined_character_evidence.json` and `cast_vocal_sheets.json`.
    #[arg(long)]
    out_dir: PathBuf,

    /// Minimum whole-book mentions for a discovered character to enter the roster.
    #[arg(long, default_value_t = 4)]
    min_mentions: usize,

    /// Maximum verbatim evidence snippets retained per category per character.
    #[arg(long, default_value_t = 8)]
    max_snippets: usize,

    /// Optional Gemini text model for 1-shot grounded 4-layer profiling (omit for 100% offline mode).
    #[arg(long)]
    gemini_model: Option<String>,

    /// Optional `.env.local` path containing `GEMINI_API_KEY`.
    #[arg(long)]
    env_file: Option<PathBuf>,
}

#[derive(Args, Debug)]
struct ArbitrateCmd {
    /// Input `ChapterDag` JSON produced by `liseor dag`.
    #[arg(long)]
    dag_json: PathBuf,

    /// Optional `ChapterProsodyReport` JSON to refresh rhythm/dynamic features on every DAG node.
    #[arg(long)]
    prosody_json: Option<PathBuf>,

    /// Source English audiobook audio (required when running `emotion2vec+` ONNX SER).
    #[arg(long)]
    audio: Option<PathBuf>,

    #[arg(long, default_value_t = 16_000)]
    sample_rate: u32,

    #[arg(long, default_value_t = 0)]
    audio_offset_ms: u64,

    /// Optional path to `emotion2vec_plus_large.onnx` (falls back to `LISEOR_EMOTION2VEC_ONNX` env var; requires `--features ser-onnx`).
    #[arg(long)]
    ser_model_onnx: Option<PathBuf>,

    /// Skip ONNX SER inference even if `--ser-model-onnx` is set via environment.
    #[arg(long, default_value_t = false)]
    reconcile_only: bool,

    /// Optional whole-book `cast_vocal_sheets.json` (`BookCastBible`) for Dominance temperament priors.
    #[arg(long)]
    cast_bible: Option<PathBuf>,

    /// Optional 1-based chapter index for Layer-3 arc modifier lookup.
    #[arg(long)]
    chapter_index: Option<usize>,

    /// Cultural/narrator expressiveness gain for source-audio prosody (`1.0` default).
    #[arg(long, default_value_t = 1.0)]
    audio_arousal_weight: f32,

    /// Execution device for ONNX SER (`cuda` or `cpu`).
    #[arg(long, default_value = "cuda")]
    device: String,

    /// Output path for the arbitrated `ChapterDag` JSON.
    #[arg(long)]
    out: PathBuf,
}

#[derive(Args, Debug)]
struct RenderCmd {
    /// Input arbitrated (or raw) `ChapterDag` JSON.
    #[arg(long)]
    dag_json: PathBuf,

    /// Optional `ChapterProsodyReport` JSON to refresh rhythm features before rendering.
    #[arg(long)]
    prosody_json: Option<PathBuf>,

    /// Optional whole-book `cast_vocal_sheets.json` for Layer 1–3 vocal cues and arbitration priors.
    #[arg(long)]
    cast_bible: Option<PathBuf>,

    /// 1-based chapter index for Layer-3 arc modifier lookup.
    #[arg(long, default_value_t = 1)]
    chapter_index: usize,

    /// Optional inclusive first `node_id` (omit to render full chapter).
    #[arg(long)]
    start_node: Option<usize>,

    /// Optional inclusive last `node_id` (omit to render full chapter).
    #[arg(long)]
    end_node: Option<usize>,

    /// Output directory for `blocks.json`, cached per-block WAVs, and stitched audio.
    #[arg(long)]
    out_dir: PathBuf,

    /// Local `Qwen3-TTS-12Hz-1.7B-Base` (or merged LoRA) directory for Engine A local rendering.
    #[arg(long)]
    base_model_dir: Option<PathBuf>,

    /// Directory of calibrated narrator anchor WAVs (`neutral/ominous/tense/fear/whisper/warm/sad.wav` + optional `.txt`).
    #[arg(long)]
    anchors_dir: Option<PathBuf>,

    /// Fallback single neutral reference WAV (if `--anchors-dir` is not provided).
    #[arg(long)]
    ref_neutral_wav: Option<PathBuf>,

    /// Exact French transcript of `--ref-neutral-wav`.
    #[arg(long)]
    ref_neutral_text: Option<String>,

    /// Output filename for local Engine A stitched WAV.
    #[arg(long, default_value = "liseor_local.wav")]
    local_out_wav: String,

    /// Optional Cloud Gemini TTS model (e.g. `gemini-3.8-flash-tts`) for reference rendering or anchor bootstrapping.
    #[arg(long)]
    gemini_tts_model: Option<String>,

    /// Gemini prebuilt voice name (e.g. `Charon`, `Fenrir`, `Orus`).
    #[arg(long, default_value = "Charon")]
    gemini_voice: String,

    /// Optional `.env.local` path containing `GEMINI_API_KEY`.
    #[arg(long)]
    env_file: Option<PathBuf>,

    /// Output filename for Cloud Gemini TTS continuous chunked render.
    #[arg(long, default_value = "liseor_cloud.wav")]
    cloud_out_wav: String,

    /// Enable embedded Pure-Rust Classic ML French micro-pause predictor (`--ml-micropauses=false` to disable).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    ml_micropauses: bool,

    /// Enable synthetic inhalation breaths on large rising shocks (default `false`).
    #[arg(long, default_value_t = false)]
    breath: bool,

    /// Prefix blocks with trained LoRA inline tags (`[neutral]`, `[tense]`, `[panicked]`, etc.).
    #[arg(long, default_value_t = false)]
    lora_inline_tags: bool,

    /// Cultural/narrator expressiveness gain (`1.0` default).
    #[arg(long, default_value_t = 1.0)]
    audio_arousal_weight: f32,

    /// Execution device for local Qwen3-TTS (`cuda` or `cpu`).
    #[arg(long, default_value = "cuda")]
    device: String,

    /// Reuse cached per-block WAVs when present.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    resume: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum StopAfter {
    ForceAlign,
    Align,
    Dag,
    Arbitrate,
    Blocks,
    Render,
}

#[derive(Args, Debug)]
struct ChapterCmd {
    /// Chapter label (e.g. `ch02`).
    #[arg(long, default_value = "ch01")]
    chapter: String,

    /// 1-based chapter index (for Layer-3 arc modifier lookup inside `--cast-bible`).
    #[arg(long, default_value_t = 1)]
    chapter_index: usize,

    /// English chapter plain text (exact text fed to `wav2vec2-rs`).
    #[arg(long)]
    en: PathBuf,

    /// French chapter plain text (published translation).
    #[arg(long)]
    fr: PathBuf,

    /// Precomputed word-level forced alignment JSON from `wav2vec2-rs` (omit if `--wav2vec2-dir` is given).
    #[arg(long)]
    aligned: Option<PathBuf>,

    /// Optional local `wav2vec2` model directory (`model.safetensors`, `config.json`, `vocab.json`) to run Stage 0 in-process (`--features forced-align`).
    #[arg(long)]
    wav2vec2_dir: Option<PathBuf>,

    /// Source English chapter audio (`.wav` or raw mono f32le `.f32`).
    #[arg(long)]
    audio: PathBuf,

    #[arg(long, default_value_t = 16_000)]
    sample_rate: u32,

    #[arg(long, default_value_t = 0)]
    audio_offset_ms: u64,

    /// Local directory containing `LaBSE` or `multilingual-e5` weights.
    #[arg(long)]
    labse_dir: PathBuf,

    /// Optional `Qwen3-TTS-*-Base` dir containing `speaker_encoder.*` (~45 MB) for ECAPA-TDNN voice clustering.
    #[arg(long)]
    speaker_model_dir: Option<PathBuf>,

    /// Optional `Qwen3-TTS-12Hz-1.7B-Base` (or merged LoRA) dir for local Engine A rendering.
    #[arg(long)]
    base_model_dir: Option<PathBuf>,

    /// Optional `ModernBookNLP` (`ModernBERT_T2000`) directory for Layer-B attribution QA.
    #[arg(long)]
    modern_qa_dir: Option<PathBuf>,

    /// Optional Gemini text model for Layer-C surgical dialogue enrichment (e.g. `gemini-2.5-flash`).
    #[arg(long)]
    gemini_enrich_model: Option<String>,

    /// Optional `emotion2vec_plus_large.onnx` path (falls back to `LISEOR_EMOTION2VEC_ONNX`; requires `--features ser-onnx`).
    #[arg(long)]
    ser_model_onnx: Option<PathBuf>,

    /// Optional whole-book `cast_vocal_sheets.json` produced by `liseor cast-bible`.
    #[arg(long)]
    cast_bible: Option<PathBuf>,

    /// Directory of calibrated local narrator anchor WAVs (`neutral/tense/fear/...`).
    #[arg(long)]
    anchors_dir: Option<PathBuf>,

    /// Fallback single neutral reference WAV (if `--anchors-dir` is omitted).
    #[arg(long)]
    ref_neutral_wav: Option<PathBuf>,

    /// Exact French transcript of `--ref-neutral-wav`.
    #[arg(long)]
    ref_neutral_text: Option<String>,

    /// Optional Cloud Gemini TTS model for reference rendering.
    #[arg(long)]
    gemini_tts_model: Option<String>,

    #[arg(long, default_value = "Charon")]
    gemini_voice: String,

    /// Optional `.env.local` path holding `GEMINI_API_KEY`.
    #[arg(long)]
    env_file: Option<PathBuf>,

    /// Output workspace directory for all stage checkpoints (`prosody.json`, `triple.json`, `dag.json`, `dag_arbitrated.json`, `blocks.json`, WAVs).
    #[arg(long)]
    out_dir: PathBuf,

    /// Optional inclusive first `node_id` to render.
    #[arg(long)]
    start_node: Option<usize>,

    /// Optional inclusive last `node_id` to render.
    #[arg(long)]
    end_node: Option<usize>,

    /// Stop cleanly after a given stage so you can inspect or hand-edit JSON checkpoints before resuming.
    #[arg(long, value_enum, default_value_t = StopAfter::Render)]
    stop_after: StopAfter,

    /// Enable embedded Pure-Rust Classic ML French micro-pauses (default `true`).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    ml_micropauses: bool,

    #[arg(long, default_value_t = false)]
    breath: bool,

    #[arg(long, default_value_t = false)]
    lora_inline_tags: bool,

    #[arg(long, default_value_t = 1.0)]
    audio_arousal_weight: f32,

    /// Execution device (`cuda` or `cpu`).
    #[arg(long, default_value = "cuda")]
    device: String,

    /// Reuse existing stage checkpoints in `--out-dir` when present.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    resume: bool,

    /// Recompute every stage from scratch even if checkpoint JSONs already exist.
    #[arg(long, default_value_t = false)]
    force: bool,
}

fn load_audio_trimmed(path: &Path, sample_rate: u32, offset_ms: u64) -> Result<(Vec<f32>, u32)> {
    let (samples, sr) = if path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("wav"))
    {
        load_wav_mono_f32(path)?
    } else {
        (load_pcm_f32_le(path)?, sample_rate)
    };
    let offset_samples = ((offset_ms * sr as u64) / 1000) as usize;
    let trimmed = samples[offset_samples.min(samples.len())..].to_vec();
    Ok((trimmed, sr))
}

fn load_cast_bible(path: &Path) -> Result<BookCastBible> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("Failed to read cast bible {}", path.display()))?;
    let bible: BookCastBible = serde_json::from_str(&raw)?;
    println!(
        "Loaded cast bible '{}' ({} characters)",
        bible.book_title,
        bible.characters.len()
    );
    Ok(bible)
}

fn refresh_dag_prosody(dag: &mut ChapterDag, prosody_path: &Path) -> Result<()> {
    let raw = fs::read_to_string(prosody_path)
        .with_context(|| format!("Failed to read {}", prosody_path.display()))?;
    let mut report: ChapterProsodyReport = serde_json::from_str(&raw)?;
    ensure_rhythm_baseline(&mut report);
    let mut refreshed = 0usize;
    for node in &mut dag.nodes {
        if let Some(ref old_p) = node.prosody {
            if let Some(mut new_p) =
                summarize_word_span(&report, old_p.start_word, old_p.end_word_exclusive)
            {
                new_p.ser_emotion = old_p.ser_emotion;
                node.prosody = Some(new_p);
                refreshed += 1;
            }
        }
    }
    println!(
        "Refreshed EN rhythm prosody on {refreshed}/{} nodes (EN median_art_cps={:.2}, pause={:.1}%)",
        dag.nodes.len(),
        report.baseline.median_art_cps,
        report.baseline.global_pause_ratio * 100.0
    );
    Ok(())
}

fn load_anchor_bank(
    anchors_dir: Option<&Path>,
    ref_neutral_wav: Option<&Path>,
    ref_neutral_text: Option<&str>,
) -> Result<HashMap<EmotionBucket, VoiceAnchorClip>> {
    let mut anchors = HashMap::new();
    if let Some(dir) = anchors_dir {
        for emo in EmotionBucket::ALL {
            let wav_p = dir.join(format!("{}.wav", emo.as_str()));
            if wav_p.exists() && fs::metadata(&wav_p).map(|m| m.len() > 44).unwrap_or(false) {
                let txt_p = dir.join(format!("{}.txt", emo.as_str()));
                let ref_text = fs::read_to_string(&txt_p)
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| emo.french_anchor_sentence().to_string());
                anchors.insert(
                    emo,
                    VoiceAnchorClip {
                        wav_path: wav_p,
                        ref_text: Some(ref_text),
                    },
                );
            }
        }
    }
    if anchors.is_empty() {
        let wav = ref_neutral_wav.context(
            "Local rendering requires either --anchors-dir (with neutral.wav) or --ref-neutral-wav",
        )?;
        anchors.insert(
            EmotionBucket::Neutral,
            VoiceAnchorClip {
                wav_path: wav.to_path_buf(),
                ref_text: ref_neutral_text.map(str::to_string),
            },
        );
    }
    Ok(anchors)
}

#[cfg(feature = "forced-align")]
fn resample_linear_mono(samples: &[f32], from_sr: u32, to_sr: u32) -> Vec<f32> {
    if from_sr == to_sr || samples.is_empty() {
        return samples.to_vec();
    }
    let out_len = ((samples.len() as f64) * (to_sr as f64) / (from_sr as f64)).round() as usize;
    let ratio = from_sr as f64 / to_sr as f64;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 * ratio;
        let idx = pos.floor() as usize;
        let frac = (pos - idx as f64) as f32;
        let a = samples[idx.min(samples.len() - 1)];
        let b = samples[(idx + 1).min(samples.len() - 1)];
        out.push(a + (b - a) * frac);
    }
    out
}

#[cfg(feature = "forced-align")]
fn run_force_align(cmd: &ForceAlignCmd) -> Result<()> {
    let t0 = Instant::now();
    let transcript = fs::read_to_string(&cmd.en)
        .with_context(|| format!("Failed to read {}", cmd.en.display()))?;
    let (raw_samples, sr) = load_audio_trimmed(&cmd.audio, cmd.sample_rate, cmd.audio_offset_ms)?;
    let samples_16k = resample_linear_mono(
        &raw_samples,
        sr,
        wav2vec2_rs::Wav2Vec2Config::DEFAULT_SAMPLE_RATE_HZ,
    );

    let cfg = wav2vec2_rs::Wav2Vec2Config {
        model_path: cmd
            .wav2vec2_dir
            .join("model.safetensors")
            .to_string_lossy()
            .into_owned(),
        config_path: cmd
            .wav2vec2_dir
            .join("config.json")
            .to_string_lossy()
            .into_owned(),
        vocab_path: cmd
            .wav2vec2_dir
            .join("vocab.json")
            .to_string_lossy()
            .into_owned(),
        device: cmd.device.clone(),
        expected_sample_rate_hz: wav2vec2_rs::Wav2Vec2Config::DEFAULT_SAMPLE_RATE_HZ,
    };
    let aligner = wav2vec2_rs::ForcedAlignerBuilder::new(cfg)
        .build()
        .map_err(|e| anyhow::anyhow!("wav2vec2-rs init failed: {e}"))?;
    let input = wav2vec2_rs::AlignmentInput {
        sample_rate_hz: wav2vec2_rs::Wav2Vec2Config::DEFAULT_SAMPLE_RATE_HZ,
        samples: samples_16k,
        transcript,
        normalized: None,
    };
    let output = aligner
        .align_windowed(
            &input,
            wav2vec2_rs::WindowedAlignmentConfig {
                core_secs: cmd.core_secs,
                context_secs: cmd.context_secs,
            },
        )
        .map_err(|e| anyhow::anyhow!("wav2vec2-rs alignment failed: {e}"))?;
    drop(aligner);

    let qs = output.quality_summary(0.35);
    if let Some(parent) = cmd.out.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&cmd.out, serde_json::to_string_pretty(&output)?)?;
    println!(
        "[Stage 0/ForceAlign] DONE in {:.2}s | words={} med_conf={:.3} p10={:.3} low_ratio={:.1}% -> {}",
        t0.elapsed().as_secs_f64(),
        qs.word_count,
        qs.median_confidence.unwrap_or(0.0),
        qs.p10_confidence.unwrap_or(0.0),
        qs.low_confidence_ratio * 100.0,
        cmd.out.display()
    );
    Ok(())
}

#[cfg(not(feature = "forced-align"))]
fn run_force_align(_cmd: &ForceAlignCmd) -> Result<()> {
    bail!(
        "This binary was built without `--features forced-align` (or `forced-align-cuda`). Rebuild with:\n  \
         cargo build --release -p audiobook-dag --bin liseor --features forced-align-cuda\n\
         or provide a precomputed `--aligned <path>` JSON."
    )
}

fn run_align(cmd: &AlignCmd) -> Result<()> {
    let t0 = Instant::now();
    let en_text = fs::read_to_string(&cmd.en)
        .with_context(|| format!("Failed to read {}", cmd.en.display()))?;
    let fr_text = fs::read_to_string(&cmd.fr)
        .with_context(|| format!("Failed to read {}", cmd.fr.display()))?;
    let en_sents = segment_sentences(&en_text);
    let fr_sents = segment_sentences(&fr_text);

    let (audio_slice, sr) = load_audio_trimmed(&cmd.audio, cmd.sample_rate, cmd.audio_offset_ms)?;
    let aligned = load_aligned_transcript(&cmd.aligned)?;
    let prosody = analyze_chapter(&audio_slice, sr, &aligned.words, ProsodyConfig::default());
    if let Some(parent) = cmd.out_prosody.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&cmd.out_prosody, serde_json::to_string_pretty(&prosody)?)?;

    let embedder = MultilingualEmbedder::load(&cmd.labse_dir, &cmd.device)?;
    let en_bank = SpanEmbeddingBank::build(&en_sents, &embedder)?;
    let fr_bank = SpanEmbeddingBank::build(&fr_sents, &embedder)?;
    let beads = align_bitext(
        &en_sents,
        &fr_sents,
        &en_bank,
        &fr_bank,
        AlignConfig::default(),
    );
    drop(embedder);

    let report = project_triple_source(&en_text, &en_sents, &fr_sents, &beads, &prosody);
    if let Some(parent) = cmd.out_triple.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&cmd.out_triple, serde_json::to_string_pretty(&report)?)?;
    println!(
        "[Stage 1/Align] DONE in {:.2}s | words={} cps={} | units={} (cp_splits={}, sim_med={:.3}) -> {}",
        t0.elapsed().as_secs_f64(),
        prosody.words.len(),
        prosody.change_points.len(),
        report.unit_count,
        report.changepoint_splits,
        report.median_similarity,
        cmd.out_triple.display()
    );
    Ok(())
}

fn run_dag(cmd: &DagCmd) -> Result<()> {
    let t0 = Instant::now();
    let triple: TripleAlignmentReport = serde_json::from_str(
        &fs::read_to_string(&cmd.triple)
            .with_context(|| format!("Failed to read {}", cmd.triple.display()))?,
    )?;

    let loaded_audio = match &cmd.audio {
        Some(path) => Some(load_audio_trimmed(
            path,
            cmd.sample_rate,
            cmd.audio_offset_ms,
        )?),
        None => None,
    };
    let voice_engine = match &cmd.speaker_model_dir {
        Some(dir) => Some(VoiceFingerprintEngine::load(dir, &cmd.device)?),
        None => None,
    };
    let audio_ref = loaded_audio.as_ref().map(|(s, sr)| (s.as_slice(), *sr));
    let mut dag = build_chapter_dag(
        &triple,
        audio_ref,
        voice_engine.as_ref(),
        DagBuildConfig {
            audio_cluster_cosine_threshold: cmd.cluster_threshold,
        },
    )?;
    drop(voice_engine);

    if cmd.modern_qa_dir.is_some() || cmd.gemini_model.is_some() {
        let en_text = match &cmd.en {
            Some(p) => fs::read_to_string(p)?,
            None => String::new(),
        };
        let modern = match &cmd.modern_qa_dir {
            Some(dir) => Some(ModernBookNlpQa::load(dir, &cmd.device)?),
            None => None,
        };
        let gemini = match &cmd.gemini_model {
            Some(model) => {
                let api_key = load_gemini_api_key(cmd.env_file.as_deref())?;
                Some(GeminiDialogueClient::new(api_key, model.clone(), None))
            }
            None => None,
        };
        let mut ledger = CharacterLedger::default();
        let sum = enrich_chapter_dag_abc(
            &mut dag,
            &en_text,
            &cmd.chapter,
            modern.as_ref(),
            gemini.as_ref(),
            &mut ledger,
        )?;
        drop(modern);
        println!(
            "  Enrichment (B+C): ModernBookNLP={} quotes ({} mapped) | Gemini={} updated",
            sum.modern_qa_quotes, sum.modern_qa_hints_mapped, sum.gemini_nodes_updated
        );
    }

    if let Some(parent) = cmd.out.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&cmd.out, serde_json::to_string_pretty(&dag)?)?;
    println!(
        "[Stage 2/DAG] DONE in {:.2}s | nodes={} (dlg={}, 0-LLM={:.1}%) -> {}",
        t0.elapsed().as_secs_f64(),
        dag.nodes.len(),
        dag.stats.dialogue_nodes,
        dag.stats.dialogue_attribution_pct,
        cmd.out.display()
    );
    Ok(())
}

fn run_cast_bible(cmd: &CastBibleCmd) -> Result<()> {
    let t0 = Instant::now();
    fs::create_dir_all(&cmd.out_dir)?;

    let mut chapter_paths: Vec<PathBuf> = fs::read_dir(&cmd.chapters_dir)
        .with_context(|| format!("Failed to read {}", cmd.chapters_dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.is_file()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.ends_with(&cmd.suffix))
        })
        .collect();
    chapter_paths.sort();
    anyhow::ensure!(
        !chapter_paths.is_empty(),
        "No chapter files ending with '{}' found in {}",
        cmd.suffix,
        cmd.chapters_dir.display()
    );

    let chapter_texts: Vec<String> = chapter_paths
        .iter()
        .map(|p| fs::read_to_string(p).with_context(|| format!("Failed to read {}", p.display())))
        .collect::<Result<Vec<_>>>()?;
    let chapter_refs: Vec<&str> = chapter_texts.iter().map(String::as_str).collect();

    let roster = discover_book_roster_deterministic(&chapter_refs, cmd.min_mentions);
    let mined = mine_book_character_evidence(&chapter_refs, &roster, cmd.max_snippets);
    let mined_path = cmd.out_dir.join("mined_character_evidence.json");
    fs::write(&mined_path, serde_json::to_string_pretty(&mined)?)?;

    let characters = if let Some(ref model) = cmd.gemini_model {
        let api_key = load_gemini_api_key(cmd.env_file.as_deref())?;
        let client = GeminiDialogueClient::new(api_key, model.clone(), Some(0));
        let (sheets, usage) = client.profile_book_character_sheets(&cmd.book_title, &mined)?;
        println!(
            "  Gemini 1-shot cast profiling: {} characters (tokens={})",
            sheets.len(),
            usage.total_tokens
        );
        sheets
    } else {
        build_deterministic_character_sheets(&mined)
    };

    let vocal_sheets = compile_vocal_sheets(&characters);
    let bible = BookCastBible {
        book_title: cmd.book_title.clone(),
        characters,
        vocal_sheets,
    };
    let bible_path = cmd.out_dir.join("cast_vocal_sheets.json");
    fs::write(&bible_path, serde_json::to_string_pretty(&bible)?)?;
    println!(
        "[Stage 3/CastBible] DONE in {:.2}s | chapters={} characters={} -> {}",
        t0.elapsed().as_secs_f64(),
        chapter_refs.len(),
        bible.characters.len(),
        bible_path.display()
    );
    Ok(())
}

#[cfg(feature = "ser-onnx")]
fn run_ser_onnx_pass(
    dag: &mut ChapterDag,
    audio_path: &Path,
    sample_rate: u32,
    audio_offset_ms: u64,
    model_onnx: &Path,
    device: &str,
) -> Result<()> {
    let (samples, sr) = if audio_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("wav"))
    {
        load_wav_mono_f32(audio_path)?
    } else {
        (load_pcm_f32_le(audio_path)?, sample_rate)
    };

    let clf = Emotion2VecClassifier::load(model_onnx, device)?;
    let mut classified = 0usize;
    let mut counts = BTreeMap::<&'static str, usize>::new();
    for node in &mut dag.nodes {
        let Some(ref mut pros) = node.prosody else {
            continue;
        };
        let scores =
            clf.classify_span_ms(&samples, sr, audio_offset_ms, pros.start_ms, pros.end_ms)?;
        pros.ser_emotion = Some(scores);
        classified += 1;
        *counts.entry(scores.top_label.as_str()).or_insert(0) += 1;
    }
    println!(
        "  emotion2vec+ ONNX SER ({}) classified {} nodes: {:?}",
        clf.device(),
        classified,
        counts
    );
    Ok(())
}

#[cfg(not(feature = "ser-onnx"))]
fn run_ser_onnx_pass(
    _dag: &mut ChapterDag,
    _audio_path: &Path,
    _sample_rate: u32,
    _audio_offset_ms: u64,
    _model_onnx: &Path,
    _device: &str,
) -> Result<()> {
    bail!(
        "This binary was built without `--features ser-onnx`. Rebuild with:\n  \
         cargo build --release -p audiobook-dag --bin liseor --features ser-onnx\n\
         or pass `--reconcile-only` / omit `--ser-model-onnx` to run arbitration without ONNX SER."
    )
}

fn run_arbitrate(cmd: &ArbitrateCmd) -> Result<()> {
    let t0 = Instant::now();
    let mut dag: ChapterDag = serde_json::from_str(
        &fs::read_to_string(&cmd.dag_json)
            .with_context(|| format!("Failed to read {}", cmd.dag_json.display()))?,
    )?;

    if let Some(ref pros_path) = cmd.prosody_json {
        refresh_dag_prosody(&mut dag, pros_path)?;
    }

    let cast_bible = match &cmd.cast_bible {
        Some(p) => Some(load_cast_bible(p)?),
        None => None,
    };

    if !cmd.reconcile_only {
        let model_onnx = cmd.ser_model_onnx.clone().or_else(|| {
            std::env::var_os("LISEOR_EMOTION2VEC_ONNX")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        });
        if let Some(ref model_onnx) = model_onnx {
            let Some(ref audio_path) = cmd.audio else {
                bail!("--audio is required when --ser-model-onnx is provided");
            };
            run_ser_onnx_pass(
                &mut dag,
                audio_path,
                cmd.sample_rate,
                cmd.audio_offset_ms,
                model_onnx,
                &cmd.device,
            )?;
        }
    }

    let cfg = ArbitrationConfig {
        audio_arousal_weight: cmd.audio_arousal_weight,
        smoothing: SmoothingConfig {
            audio_arousal_weight: cmd.audio_arousal_weight,
            ..SmoothingConfig::default()
        },
        ..ArbitrationConfig::default()
    };
    let summary = arbitrate_dag_emotions(&mut dag, cast_bible.as_ref(), cmd.chapter_index, &cfg);

    if let Some(parent) = cmd.out.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&cmd.out, serde_json::to_string_pretty(&dag)?)?;
    println!(
        "[Stage 4/Arbitrate] DONE in {:.2}s | nodes={} ser_nodes={} conflicts={} -> {}",
        t0.elapsed().as_secs_f64(),
        dag.nodes.len(),
        summary.ser_available_nodes,
        summary.conflict_nodes,
        cmd.out.display()
    );
    Ok(())
}

fn run_render(cmd: &RenderCmd) -> Result<()> {
    let t0 = Instant::now();
    fs::create_dir_all(&cmd.out_dir)?;

    let mut dag: ChapterDag = serde_json::from_str(
        &fs::read_to_string(&cmd.dag_json)
            .with_context(|| format!("Failed to read {}", cmd.dag_json.display()))?,
    )?;

    if let Some(ref pros_path) = cmd.prosody_json {
        refresh_dag_prosody(&mut dag, pros_path)?;
    }

    let cast_bible = match &cmd.cast_bible {
        Some(p) => Some(load_cast_bible(p)?),
        None => None,
    };

    let has_ser = dag
        .nodes
        .iter()
        .any(|n| n.prosody.as_ref().and_then(|p| p.ser_emotion).is_some());
    if has_ser {
        let cfg = ArbitrationConfig {
            audio_arousal_weight: cmd.audio_arousal_weight,
            smoothing: SmoothingConfig {
                audio_arousal_weight: cmd.audio_arousal_weight,
                ..SmoothingConfig::default()
            },
            ..ArbitrationConfig::default()
        };
        let sum =
            arbitrate_dag_emotions(&mut dag, cast_bible.as_ref(), Some(cmd.chapter_index), &cfg);
        println!(
            "  3-Source Arbitration: {} SER nodes, {} conflicts",
            sum.ser_available_nodes, sum.conflict_nodes
        );
    } else {
        smooth_dag_emotions(
            &mut dag,
            SmoothingConfig {
                audio_arousal_weight: cmd.audio_arousal_weight,
                ..SmoothingConfig::default()
            },
        );
    }

    let mut blocks = build_single_narrator_blocks(&dag, cmd.start_node, cmd.end_node);
    if cmd.ml_micropauses {
        let injected = apply_ml_micropauses_to_blocks(&mut blocks, &MicroPauseConfig::default());
        println!(
            "  Classic ML Micro-Pause Predictor: injected {injected} prosodic breaths across {} blocks",
            blocks.len()
        );
    }
    if let Some(ref bible) = cast_bible {
        let attached = attach_cast_vocal_cues(&mut blocks, bible, cmd.chapter_index);
        println!(
            "  Cast Vocal Sheets: attached Layer 1–3 cues to {attached}/{} blocks (chapter {})",
            blocks.len(),
            cmd.chapter_index
        );
    }

    let blocks_path = cmd.out_dir.join("blocks.json");
    fs::write(&blocks_path, serde_json::to_string_pretty(&blocks)?)?;
    println!(
        "Saved {} single-narrator blocks to {}",
        blocks.len(),
        blocks_path.display()
    );

    if cmd.base_model_dir.is_none() && cmd.gemini_tts_model.is_none() {
        println!("[Stage 5/Render] Dry-run complete (0 VRAM). Pass --base-model-dir and/or --gemini-tts-model to synthesize audio.");
        return Ok(());
    }

    if let Some(ref model_dir) = cmd.base_model_dir {
        let anchors = load_anchor_bank(
            cmd.anchors_dir.as_deref(),
            cmd.ref_neutral_wav.as_deref(),
            cmd.ref_neutral_text.as_deref(),
        )?;
        let narrator = PersonaVoiceSpec {
            id: "liseor_single_narrator".to_string(),
            display_name: "Liseor Single Locked French Narrator".to_string(),
            voice_description: String::new(),
            custom_speaker: None,
            default_seed: 101,
            default_temperature: 0.75,
            anchors,
        };
        println!(
            "  Local Engine A (Qwen3-TTS Base ICL, {} anchors, device={})...",
            narrator.anchors.len(),
            cmd.device
        );
        let mut engine = VoiceCloneEngine::load(&ModelSource::local(model_dir), &cmd.device)?;
        let manifest = render_single_narrator_clone(
            &blocks,
            &narrator,
            None,
            &mut engine,
            &cmd.out_dir,
            "blocks_local",
            &cmd.local_out_wav,
            cmd.breath,
            cmd.lora_inline_tags,
            cmd.resume,
        )?;
        drop(engine);
        println!(
            "  Local Engine A DONE: {} ({:.1}s audio, {:.1}s wall, live RTF={:.2})",
            manifest.output_wav.display(),
            manifest.total_audio_secs,
            manifest.total_render_wall_secs,
            manifest.mean_live_rtf
        );
    }

    if let Some(ref model) = cmd.gemini_tts_model {
        let api_key = load_gemini_api_key(cmd.env_file.as_deref())?;
        let client = GeminiTtsClient::new(api_key, model.clone(), cmd.gemini_voice.clone());
        let cloud_wav = cmd.out_dir.join(&cmd.cloud_out_wav);
        let (dur_s, wall_ms) =
            client.synthesize_chunked_continuous_scenes(&blocks, 680, &cloud_wav)?;
        println!(
            "  Cloud Engine C (Gemini TTS {}) DONE: {} ({:.1}s audio, {:.1}s wall, RTF={:.2})",
            model,
            cloud_wav.display(),
            dur_s,
            wall_ms / 1000.0,
            (wall_ms / 1000.0) / dur_s.max(1e-6)
        );
    }

    println!(
        "[Stage 5/Render] DONE in {:.2}s",
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn run_chapter(cmd: &ChapterCmd) -> Result<()> {
    let t_all = Instant::now();
    fs::create_dir_all(&cmd.out_dir)?;

    let aligned_path = match &cmd.aligned {
        Some(p) => p.clone(),
        None => cmd.out_dir.join("aligned.json"),
    };
    let prosody_path = cmd.out_dir.join("prosody.json");
    let triple_path = cmd.out_dir.join("triple.json");
    let dag_path = cmd.out_dir.join("dag.json");
    let arb_path = cmd.out_dir.join("dag_arbitrated.json");

    let reuse = cmd.resume && !cmd.force;

    // Stage 0: Optional in-process `wav2vec2-rs` CTC Forced Alignment
    if cmd.aligned.is_none() {
        if reuse && aligned_path.exists() {
            println!(
                "[Stage 0/ForceAlign] Reusing existing checkpoint ({})",
                aligned_path.display()
            );
        } else {
            let Some(ref wav2vec2_dir) = cmd.wav2vec2_dir else {
                bail!("Provide either --aligned <aligned.json> or --wav2vec2-dir <model_dir>");
            };
            run_force_align(&ForceAlignCmd {
                en: cmd.en.clone(),
                audio: cmd.audio.clone(),
                sample_rate: cmd.sample_rate,
                audio_offset_ms: cmd.audio_offset_ms,
                wav2vec2_dir: wav2vec2_dir.clone(),
                device: cmd.device.clone(),
                core_secs: 20.0,
                context_secs: 5.0,
                out: aligned_path.clone(),
            })?;
        }
    }
    if cmd.stop_after == StopAfter::ForceAlign {
        return Ok(());
    }

    // Stage 1: Prosody + Triple-Source Bitext Alignment
    if reuse && prosody_path.exists() && triple_path.exists() {
        println!(
            "[Stage 1/Align] Reusing existing checkpoints ({}, {})",
            prosody_path.display(),
            triple_path.display()
        );
    } else {
        run_align(&AlignCmd {
            en: cmd.en.clone(),
            fr: cmd.fr.clone(),
            aligned: aligned_path.clone(),
            audio: cmd.audio.clone(),
            sample_rate: cmd.sample_rate,
            audio_offset_ms: cmd.audio_offset_ms,
            labse_dir: cmd.labse_dir.clone(),
            device: cmd.device.clone(),
            out_prosody: prosody_path.clone(),
            out_triple: triple_path.clone(),
        })?;
    }
    if cmd.stop_after == StopAfter::Align {
        return Ok(());
    }

    // Stage 2: Hierarchical Narrative DAG (+ optional ECAPA-TDNN / ModernBookNLP / Gemini)
    if reuse && dag_path.exists() {
        println!(
            "[Stage 2/DAG] Reusing existing checkpoint ({})",
            dag_path.display()
        );
    } else {
        run_dag(&DagCmd {
            triple: triple_path.clone(),
            chapter: cmd.chapter.clone(),
            audio: Some(cmd.audio.clone()),
            sample_rate: cmd.sample_rate,
            audio_offset_ms: cmd.audio_offset_ms,
            speaker_model_dir: cmd.speaker_model_dir.clone(),
            cluster_threshold: 0.80,
            en: Some(cmd.en.clone()),
            modern_qa_dir: cmd.modern_qa_dir.clone(),
            gemini_model: cmd.gemini_enrich_model.clone(),
            env_file: cmd.env_file.clone(),
            device: cmd.device.clone(),
            out: dag_path.clone(),
        })?;
    }
    if cmd.stop_after == StopAfter::Dag {
        return Ok(());
    }

    // Stage 3/4: Optional emotion2vec+ ONNX SER + 3-Source Valence x Arousal Arbitration
    let resolved_ser_onnx = cmd
        .ser_model_onnx
        .clone()
        .or_else(|| std::env::var_os("LISEOR_EMOTION2VEC_ONNX").map(PathBuf::from));
    if reuse && arb_path.exists() {
        println!(
            "[Stage 4/Arbitrate] Reusing existing checkpoint ({})",
            arb_path.display()
        );
    } else {
        run_arbitrate(&ArbitrateCmd {
            dag_json: dag_path.clone(),
            prosody_json: Some(prosody_path.clone()),
            audio: Some(cmd.audio.clone()),
            sample_rate: cmd.sample_rate,
            audio_offset_ms: cmd.audio_offset_ms,
            ser_model_onnx: resolved_ser_onnx.clone(),
            reconcile_only: resolved_ser_onnx.is_none(),
            cast_bible: cmd.cast_bible.clone(),
            chapter_index: Some(cmd.chapter_index),
            audio_arousal_weight: cmd.audio_arousal_weight,
            device: cmd.device.clone(),
            out: arb_path.clone(),
        })?;
    }
    if cmd.stop_after == StopAfter::Arbitrate {
        return Ok(());
    }

    // Stage 5: Classic ML Micro-Pauses + Cast Vocal Cues + Audio Synthesis (or dry-run if StopAfter::Blocks)
    let dry_blocks = cmd.stop_after == StopAfter::Blocks;
    run_render(&RenderCmd {
        dag_json: arb_path,
        prosody_json: Some(prosody_path),
        cast_bible: cmd.cast_bible.clone(),
        chapter_index: cmd.chapter_index,
        start_node: cmd.start_node,
        end_node: cmd.end_node,
        out_dir: cmd.out_dir.clone(),
        base_model_dir: if dry_blocks {
            None
        } else {
            cmd.base_model_dir.clone()
        },
        anchors_dir: cmd.anchors_dir.clone(),
        ref_neutral_wav: cmd.ref_neutral_wav.clone(),
        ref_neutral_text: cmd.ref_neutral_text.clone(),
        local_out_wav: format!("{}_liseor_local.wav", cmd.chapter),
        gemini_tts_model: if dry_blocks {
            None
        } else {
            cmd.gemini_tts_model.clone()
        },
        gemini_voice: cmd.gemini_voice.clone(),
        env_file: cmd.env_file.clone(),
        cloud_out_wav: format!("{}_liseor_cloud.wav", cmd.chapter),
        ml_micropauses: cmd.ml_micropauses,
        breath: cmd.breath,
        lora_inline_tags: cmd.lora_inline_tags,
        audio_arousal_weight: cmd.audio_arousal_weight,
        device: cmd.device.clone(),
        resume: cmd.resume,
    })?;

    println!(
        "\n=== Liseor chapter '{}' complete in {:.2}s -> {} ===",
        cmd.chapter,
        t_all.elapsed().as_secs_f64(),
        cmd.out_dir.display()
    );
    Ok(())
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    match cli.command {
        Commands::ForceAlign(cmd) => run_force_align(&cmd),
        Commands::Align(cmd) => run_align(&cmd),
        Commands::Dag(cmd) => run_dag(&cmd),
        Commands::CastBible(cmd) => run_cast_bible(&cmd),
        Commands::Arbitrate(cmd) => run_arbitrate(&cmd),
        Commands::Render(cmd) => run_render(&cmd),
        Commands::Chapter(cmd) => run_chapter(&cmd),
    }
}
