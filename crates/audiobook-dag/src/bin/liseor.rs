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
    align_bitext, project_triple_source_with_embedder, project_word_emphases, segment_sentences,
    AlignConfig, MultilingualEmbedder, SpanEmbeddingBank, TripleAlignmentReport,
};
use audiobook_dag::anchor_qc::{calibrate_anchor_dir, validate_anchor_dir, AnchorValidation};
use audiobook_dag::book::{
    decode_audio_to_mono_f32, discover_book_chapters, ingest_audiobook_to_chapters,
    ingest_epub_to_chapters, package_chapters_to_m4b, BookIngestionManifest, M4bPackageConfig,
};
use audiobook_dag::character_sheet::{
    build_deterministic_character_sheets, compile_vocal_sheets, discover_book_roster_deterministic,
    mine_book_character_evidence, AgeBand, CharacterGender, CharacterSheet, CoreTemperament,
    PhysicalVocalAnatomy, SocialPosture, TemperamentKind, VoiceDesignAxes,
};
use audiobook_dag::enrich::enrich_chapter_dag_abc;
use audiobook_dag::gemini::{load_gemini_api_key, CharacterLedger, GeminiDialogueClient};
use audiobook_dag::gemini_tts::GeminiTtsClient;
use audiobook_dag::modern_qa::ModernBookNlpQa;
use audiobook_dag::reconcile::{smooth_dag_emotions, SmoothingConfig};
use audiobook_dag::render::{
    apply_glossary_to_blocks, apply_ml_micropauses_to_blocks, attach_cast_vocal_cues_with_dag,
    build_blocks_with_options, parse_qwen_language, render_single_narrator_clone_with_cast,
    resolve_cross_lingual_cast_map, MasteringPreset, ReadingProfile, ReadingStyle,
};
use audiobook_dag::{
    apply_vad_ml_to_dag, arbitrate_dag_emotions, build_chapter_dag, build_fr_only_chapter_dag,
    normalize_fr_for_tts, scan_french_tts_hazards, ArbitrationConfig, BookCastBible, ChapterDag,
    DagBuildConfig, MicroPauseConfig, PronunciationGlossary, VadLinearModel,
    VoiceFingerprintEngine,
};
#[cfg(feature = "ser-onnx")]
use audiobook_prosody::Emotion2VecClassifier;
use audiobook_prosody::{
    analyze_chapter, ensure_rhythm_baseline, load_aligned_transcript, summarize_word_span,
    ChapterProsodyReport, ProsodyConfig,
};
use audiobook_tts::{
    postprocess::{apply_edge_fades, normalize_rms_db, trim_silence},
    AudioBuffer, EmotionBucket, ModelSource, PersonaVoiceSpec, QuantizeMode, SynthesisConfig,
    VoiceAnchorClip, VoiceCloneEngine, VoiceDesignEngine,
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

    /// Stage 2 (FR-Only, 0 VRAM): Build an arbitrated ChapterDag directly from French text (no EN ebook/audio needed).
    DagFr(DagFrCmd),

    /// Stage 3 (Whole-Book): Mine verbatim cues and compile editable 4-layer cast_vocal_sheets.json.
    CastBible(CastBibleCmd),

    /// Stage 3b (Synthetic Voices): Synthesize pure-Chinese VoiceDesign anchors per character + optional narrator.
    DesignCast(DesignCastCmd),

    /// Stage 4: Run optional emotion2vec+ ONNX SER and 3-source Valence x Arousal (+ Dominance) arbitration.
    Arbitrate(ArbitrateCmd),

    /// Stage 5: Fuse single-narrator blocks, inject Classic ML micro-pauses, and render local/cloud audio.
    Render(Box<RenderCmd>),

    /// End-to-End Resumable Chapter Orchestrator: align -> dag -> arbitrate -> render.
    Chapter(Box<ChapterCmd>),

    /// Utility (0 VRAM): Normalize French literary / Hard Sci-Fi text and scan for residual TTS hazards.
    Normalize(NormalizeCmd),

    /// Utility (0 VRAM): Run acoustic QC (poised pause ratio, art_cps, pitch, noise floor, clipping) on an anchor bank.
    CheckAnchors(CheckAnchorsCmd),

    /// Book Stage A (0 VRAM): Extract clean per-chapter UTF-8 text files from a DRM-free `.epub`.
    IngestEpub(IngestEpubCmd),

    /// Book Stage A2 (0 VRAM): Extract per-chapter 16 kHz mono WAVs from a chaptered `.m4b`/`.m4a` or an `.mp3` folder.
    IngestM4b(IngestM4bCmd),

    /// Book Stage B: Resumable multi-chapter orchestrator sharing a whole-book Cast Bible (+ optional `.m4b` output).
    Book(Box<BookCmd>),

    /// Book Stage C (0 VRAM): Package chapter WAVs into a chapter-marked AAC `.m4b` audiobook via `ffmpeg`.
    PackageM4b(PackageM4bCmd),

    /// Human-in-the-Loop Studio (0 VRAM): Launch local HTTP server + React/MUI editor for CastBible & ChapterDag.
    Studio(StudioCmd),

    /// Headless Review Adapter (0 VRAM): Replay a portable `ReviewPatchFile` JSON onto CastBible and/or ChapterDag.
    ApplyReview(ApplyReviewCmd),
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

    /// Optional content-addressed DAG cache directory (defaults to sibling `.liseor_cache` or `LISEOR_CACHE_DIR`).
    #[arg(long)]
    dag_cache_dir: Option<PathBuf>,

    /// Enable content-addressed DAG caching (`--cache-dag=false` to force fresh rebuild & LLM call).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    cache_dag: bool,

    /// Output path for the `ChapterDag` JSON.
    #[arg(long)]
    out: PathBuf,
}

#[derive(Args, Debug)]
struct DagFrCmd {
    /// French chapter plain text (paragraphs separated by blank lines).
    #[arg(long)]
    fr: PathBuf,

    /// Optional whole-book `cast_vocal_sheets.json` for temperament priors and arc modifiers.
    #[arg(long)]
    cast_bible: Option<PathBuf>,

    /// 1-based chapter index for Layer-3 arc modifier lookup.
    #[arg(long, default_value_t = 1)]
    chapter_index: usize,

    /// Output path for the arbitrated `ChapterDag` JSON (feeds directly into `liseor render`).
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
struct DesignCastCmd {
    /// Input whole-book `cast_vocal_sheets.json` produced by `liseor cast-bible`.
    #[arg(long)]
    cast_bible: PathBuf,

    /// Anchor synthesis engine (`local` = Qwen3-TTS VoiceDesign offline; `gemini` = Gemini TTS
    /// clean studio FR ICL anchors for local Qwen3-TTS Base runtime cloning).
    #[arg(long, default_value = "local")]
    engine: String,

    /// Local directory containing `Qwen3-TTS-12Hz-1.7B-VoiceDesign` (required when `--engine local`).
    #[arg(long)]
    voice_design_dir: Option<PathBuf>,

    /// Gemini TTS model when `--engine gemini` is used (default `gemini-3.8-flash-tts`).
    #[arg(long, default_value = "gemini-3.8-flash-tts")]
    gemini_tts_model: String,

    /// Optional `.env.local` path holding `GEMINI_API_KEY` (used when `--engine gemini`).
    #[arg(long)]
    env_file: Option<PathBuf>,

    /// Output directory for `_anchors/<id>.wav`, `CATALOG.md`, and `cast_vocal_sheets_voiced.json`.
    #[arg(long)]
    out_dir: PathBuf,

    /// Include a synthetic deep-gravelly `"narrator"` anchor when absent from `cast_vocal_sheets.json`.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    with_narrator: bool,

    /// Also synthesize a French shouted/tense `anger` ICL anchor per character (and tense carryover
    /// narrator anchor) so isolated shouts (`intensity >= 0.74`) and dramatic incises project cleanly.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    with_anger_anchors: bool,

    /// Optional pure-Chinese `instruct` override for the synthetic `"narrator"` anchor (`--engine local`).
    #[arg(long)]
    narrator_zh_instruct: Option<String>,

    /// Execution device for `VoiceDesign` (`cuda` or `cpu`).
    #[arg(long, default_value = "cuda")]
    device: String,

    /// Base deterministic seed incremented per character so anchors stay acoustically distinct.
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Optional residual RVQ `subtalker` sampling temperature override (`0.9` official default).
    #[arg(long)]
    subtalker_temp: Option<f64>,

    /// Reuse existing non-empty anchor WAVs under `<out_dir>/_anchors/`.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    resume: bool,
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

    /// Execution device for ONNX SER / optional LaBSE VAD embedder (`cuda`, `cpu`, or `auto`).
    #[arg(long, default_value = "cuda")]
    device: String,

    /// Optional local `vad_head.json` (`VadLinearModel`) for Pure-Rust `LaBSE -> VAD` text priors.
    #[arg(long)]
    vad_model: Option<PathBuf>,

    /// Optional local `LaBSE` directory (required when `--vad-model` is provided).
    #[arg(long)]
    labse_dir: Option<PathBuf>,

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

    /// Optional source audio window start time (`MM:SS`, `HH:MM:SS`, `MM:SS.mmm`, `120s`, or ms).
    /// Renders only nodes overlapping `[start_time, end_time]` while preserving full upstream DAG/SER/CastBible context.
    #[arg(long)]
    start_time: Option<String>,

    /// Optional source audio window end time (`MM:SS`, `HH:MM:SS`, `MM:SS.mmm`, `120s`, or ms).
    #[arg(long)]
    end_time: Option<String>,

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

    /// Optional per-book phonetic pronunciation glossary JSON (`{"Xylar": "Ksilare", ...}`) applied before TTS.
    #[arg(long)]
    glossary: Option<PathBuf>,

    /// Enable embedded Pure-Rust Classic ML French micro-pause predictor (`--ml-micropauses=false` to disable).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    ml_micropauses: bool,

    /// Enable surgical TD-PSOLA elongation strictly on French tonic vowel nuclei for emphasized words.
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    tonic_emphasis: bool,

    /// Enable synthetic inhalation breaths on large rising shocks (default `false`).
    #[arg(long, default_value_t = false)]
    breath: bool,

    /// Prefix blocks with trained LoRA inline tags (`[neutral]`, `[tense]`, `[panicked]`, etc.).
    #[arg(long, default_value_t = false)]
    lora_inline_tags: bool,

    /// Reading delivery profile (`neutral`, `literary`, `theatrical`, `faithful`) controlling
    /// pause budgets, block-split thresholds, per-anchor expressivity, and dynamic range.
    #[arg(long, default_value = "literary")]
    style: String,

    /// Voice mastering preset (`defizz-clean` for synthetic/noisy anchors, `studio-raw` to
    /// preserve natural 8-12 kHz grain on clean studio voices). Defaults to `studio-raw` when
    /// `--use-cast-voices` is enabled, otherwise `defizz-clean`.
    #[arg(long)]
    mastering: Option<String>,

    /// Cultural/narrator expressiveness gain (`1.0` default).
    #[arg(long, default_value_t = 1.0)]
    audio_arousal_weight: f32,

    /// Execution device for local Qwen3-TTS (`cuda` or `cpu`).
    #[arg(long, default_value = "cuda")]
    device: String,

    /// On-the-fly weight quantization for local Qwen3-TTS (`none`, `q8`, `q4`).
    #[arg(long, default_value = "none")]
    quantize: String,

    /// Use per-character (and `"narrator"`) synthetic `custom_anchor_wav` files from `--cast-bible`.
    #[arg(long, default_value_t = false)]
    use_cast_voices: bool,

    /// Optional residual RVQ `subtalker` sampling temperature override (`0.9` default; `0.95`-`1.0` adds 2-5 kHz grit).
    #[arg(long)]
    subtalker_temp: Option<f64>,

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

    /// French-only mode (no EN ebook, EN audio, or LaBSE required; runs `dag-fr -> render`).
    #[arg(long, default_value_t = false)]
    fr_only: bool,

    /// English chapter plain text (exact text fed to `wav2vec2-rs`; omitted when `--fr-only` is set).
    #[arg(long)]
    en: Option<PathBuf>,

    /// French chapter plain text (published translation).
    #[arg(long)]
    fr: PathBuf,

    /// Precomputed word-level forced alignment JSON from `wav2vec2-rs` (omit if `--wav2vec2-dir` is given).
    #[arg(long)]
    aligned: Option<PathBuf>,

    /// Optional local `wav2vec2` model directory (`model.safetensors`, `config.json`, `vocab.json`) to run Stage 0 in-process (`--features forced-align`).
    #[arg(long)]
    wav2vec2_dir: Option<PathBuf>,

    /// Source English chapter audio (`.wav`, `.mp3`, `.m4a`, `.m4b`, `.flac`, or raw `.f32`; omitted when `--fr-only` is set).
    #[arg(long)]
    audio: Option<PathBuf>,

    #[arg(long, default_value_t = 16_000)]
    sample_rate: u32,

    #[arg(long, default_value_t = 0)]
    audio_offset_ms: u64,

    /// Local directory containing `LaBSE` or `multilingual-e5` weights (omitted when `--fr-only` is set).
    #[arg(long)]
    labse_dir: Option<PathBuf>,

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

    /// Optional per-book phonetic pronunciation glossary JSON (`{"Xylar": "Ksilare", ...}`) applied before TTS.
    #[arg(long)]
    glossary: Option<PathBuf>,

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

    /// Optional source audio window start time (`MM:SS`, `HH:MM:SS`, `MM:SS.mmm`, `120s`, or ms)
    /// to render only that slice through the full pipeline.
    #[arg(long)]
    start_time: Option<String>,

    /// Optional source audio window end time (`MM:SS`, `HH:MM:SS`, `MM:SS.mmm`, `120s`, or ms).
    #[arg(long)]
    end_time: Option<String>,

    /// Optional content-addressed DAG cache directory (defaults to `<out_dir>/.liseor_cache` or `LISEOR_CACHE_DIR`).
    #[arg(long)]
    dag_cache_dir: Option<PathBuf>,

    /// Enable content-addressed DAG caching (`--cache-dag=false` to force rebuild & LLM call).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    cache_dag: bool,

    /// Stop cleanly after a given stage so you can inspect or hand-edit JSON checkpoints before resuming.
    #[arg(long, value_enum, default_value_t = StopAfter::Render)]
    stop_after: StopAfter,

    /// Enable embedded Pure-Rust Classic ML French micro-pauses (default `true`).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    ml_micropauses: bool,

    /// Enable surgical TD-PSOLA elongation on French tonic vowel nuclei for emphasized words.
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    tonic_emphasis: bool,

    #[arg(long, default_value_t = false)]
    breath: bool,

    #[arg(long, default_value_t = false)]
    lora_inline_tags: bool,

    /// Use per-character anchors (`custom_anchor_wav` / `custom_anchor_anger_wav`) from
    /// `--cast-bible` (`cast_vocal_sheets_voiced.json`), splitting speaker/incise boundaries cleanly.
    #[arg(long, default_value_t = false)]
    use_cast_voices: bool,

    /// Optional residual RVQ `subtalker` sampling temperature override (`0.85` default in cast-voices mode).
    #[arg(long)]
    subtalker_temp: Option<f64>,

    /// Optional local `vad_head.json` (`VadLinearModel`) for Pure-Rust `LaBSE -> VAD` text priors.
    #[arg(long)]
    vad_model: Option<PathBuf>,

    /// Reading delivery profile (`neutral`, `literary`, `theatrical`, `faithful`).
    #[arg(long, default_value = "literary")]
    style: String,

    /// Voice mastering preset (`defizz-clean` or `studio-raw`; defaults to `studio-raw` with `--use-cast-voices`).
    #[arg(long)]
    mastering: Option<String>,

    #[arg(long, default_value_t = 1.0)]
    audio_arousal_weight: f32,

    /// Execution device (`cuda` or `cpu`).
    #[arg(long, default_value = "cuda")]
    device: String,

    /// On-the-fly weight quantization for local Qwen3-TTS (`none`, `q8`, `q4`).
    #[arg(long, default_value = "none")]
    quantize: String,

    /// Reuse existing stage checkpoints in `--out-dir` when present.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    resume: bool,

    /// Recompute every stage from scratch even if checkpoint JSONs already exist.
    #[arg(long, default_value_t = false)]
    force: bool,
}

#[derive(Args, Debug)]
struct NormalizeCmd {
    /// Input French UTF-8 text file (chapter or full novel).
    #[arg(long)]
    input: PathBuf,

    /// Optional output path to write the normalized French prose.
    #[arg(long)]
    out: Option<PathBuf>,

    /// Optional output JSON path for the residual TTS hazard audit report.
    #[arg(long)]
    audit_json: Option<PathBuf>,

    /// Optional per-book phonetic pronunciation glossary JSON (`{"Xylar": "Ksilare", ...}`).
    #[arg(long)]
    glossary: Option<PathBuf>,

    /// Print up to N sample lines where normalization changed the text.
    #[arg(long, default_value_t = 12)]
    preview: usize,
}

#[derive(Args, Debug)]
struct CheckAnchorsCmd {
    /// Directory containing narrator anchor WAVs (`neutral.wav`, `tense.wav`, `fear.wav`, ...) + optional `.txt`.
    #[arg(long)]
    anchors_dir: PathBuf,

    /// Optional output directory to write WSOLA tempo-calibrated & anti-clipped anchors (`0 VRAM`).
    #[arg(long)]
    calibrate_out: Option<PathBuf>,

    /// Exit with non-zero status if any anchor fails QC.
    #[arg(long, default_value_t = false)]
    strict: bool,
}

#[derive(Args, Debug)]
struct IngestEpubCmd {
    /// Path to DRM-free `.epub` file.
    #[arg(long)]
    epub: PathBuf,

    /// Language tag suffix written on chapter files (`en` -> `ch01_en.txt`, `fr` -> `ch01_fr.txt`).
    #[arg(long, default_value = "fr")]
    lang: String,

    /// Output directory for `chNN_<lang>.txt` and `book_manifest_<lang>.json`.
    #[arg(long)]
    out_dir: PathBuf,

    /// Minimum characters required for a spine/chapter section to be kept (skips covers/TOC).
    #[arg(long, default_value_t = 600)]
    min_chars: usize,
}

#[derive(Args, Debug)]
struct IngestM4bCmd {
    /// Input chaptered `.m4b`/`.m4a` file OR directory of ordered `.mp3`/`.m4a`/`.flac` chapter files.
    #[arg(long)]
    input: PathBuf,

    /// Language suffix written on extracted chapter WAVs (`en` -> `ch01_en.wav`).
    #[arg(long, default_value = "en")]
    lang: String,

    /// Output directory for `chNN_<lang>.wav` (`16 kHz` mono PCM) and `audio_manifest_<lang>.json`.
    #[arg(long)]
    out_dir: PathBuf,

    /// Optional explicit path to `ffmpeg` executable (falls back to `LISEOR_FFMPEG` env var, then `PATH`).
    #[arg(long)]
    ffmpeg_bin: Option<PathBuf>,
}

#[derive(Args, Debug)]
struct BookCmd {
    /// Directory containing paired `chNN_en.txt` and `chNN_fr.txt` chapter files.
    #[arg(long)]
    chapters_dir: PathBuf,

    /// Directory containing matching English chapter audio (`chNN_en.wav` / `chNN.wav` / `.16k.f32`).
    #[arg(long)]
    audio_dir: PathBuf,

    /// Optional directory containing precomputed `chNN_aligned.json` files (omit if `--wav2vec2-dir` is given).
    #[arg(long)]
    aligned_dir: Option<PathBuf>,

    /// Optional local `wav2vec2` model dir for Stage 0 in-process forced alignment (`--features forced-align`).
    #[arg(long)]
    wav2vec2_dir: Option<PathBuf>,

    /// Book title for `cast_vocal_sheets.json` and optional `.m4b` metadata.
    #[arg(long, default_value = "Untitled Novel")]
    book_title: String,

    /// Author name recorded in optional `.m4b` metadata.
    #[arg(long, default_value = "Unknown Author")]
    author: String,

    /// Local `LaBSE` / `multilingual-e5` directory for Stage 1 bitext alignment.
    #[arg(long)]
    labse_dir: PathBuf,

    /// Optional `Qwen3-TTS-12Hz-1.7B-Base` directory for local rendering.
    #[arg(long)]
    base_model_dir: Option<PathBuf>,

    /// Optional calibrated local narrator anchor directory.
    #[arg(long)]
    anchors_dir: Option<PathBuf>,

    /// Optional per-book phonetic pronunciation glossary JSON (`{"Xylar": "Ksilare", ...}`) applied before TTS.
    #[arg(long)]
    glossary: Option<PathBuf>,

    /// Optional `emotion2vec_plus_large.onnx` path (`--features ser-onnx`).
    #[arg(long)]
    ser_model_onnx: Option<PathBuf>,

    /// Optional Gemini text model for 1-shot Cast Bible profiling & Layer-C enrichment.
    #[arg(long)]
    gemini_model: Option<String>,

    /// Optional `.env.local` path holding `GEMINI_API_KEY`.
    #[arg(long)]
    env_file: Option<PathBuf>,

    /// Output workspace directory for `cast_bible/`, per-chapter dirs, and optional `.m4b`.
    #[arg(long)]
    out_dir: PathBuf,

    /// Stop every chapter after the given stage (e.g. `blocks` for 0-TTS full-book dry-run).
    #[arg(long, value_enum, default_value_t = StopAfter::Render)]
    stop_after: StopAfter,

    /// Leading audio offset in ms applied to each chapter audio track.
    #[arg(long, default_value_t = 0)]
    audio_offset_ms: u64,

    /// Optional `.m4b` output path to package all rendered local chapter WAVs after completion.
    #[arg(long)]
    package_m4b: Option<PathBuf>,

    /// Optional cover image (`.jpg`/`.png`) embedded when `--package-m4b` is set.
    #[arg(long)]
    cover: Option<PathBuf>,

    /// Optional explicit path to `ffmpeg` executable for `.m4b` packaging (or `LISEOR_FFMPEG` env var).
    #[arg(long)]
    ffmpeg_bin: Option<PathBuf>,

    /// Optional comma-separated chapter IDs to process (e.g. `ch01,ch02,ch03`); omit for all paired chapters.
    #[arg(long)]
    chapters: Option<String>,

    /// Reading delivery profile (`neutral`, `literary`, `theatrical`, `faithful`).
    #[arg(long, default_value = "literary")]
    style: String,

    /// Voice mastering preset (`defizz-clean` or `studio-raw`; defaults to `studio-raw` with `--use-cast-voices`).
    #[arg(long)]
    mastering: Option<String>,

    /// Execution device (`cuda` or `cpu`).
    #[arg(long, default_value = "cuda")]
    device: String,

    /// On-the-fly weight quantization for local Qwen3-TTS (`none`, `q8`, `q4`).
    #[arg(long, default_value = "none")]
    quantize: String,

    /// Reuse completed checkpoints across chapters.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    resume: bool,
}

#[derive(Args, Debug)]
struct PackageM4bCmd {
    /// Directory containing rendered chapter WAV files (sorted lexicographically) or explicit `--wavs`.
    #[arg(long)]
    chapters_wav_dir: Option<PathBuf>,

    /// Explicit ordered chapter WAV files (alternative to `--chapters-wav-dir`).
    #[arg(long)]
    wavs: Vec<PathBuf>,

    /// Optional `book_manifest_fr.json` produced by `liseor ingest-epub` to supply exact chapter titles.
    #[arg(long)]
    manifest_json: Option<PathBuf>,

    /// Book title metadata.
    #[arg(long, default_value = "Untitled Audiobook")]
    title: String,

    /// Book author metadata.
    #[arg(long, default_value = "Unknown Author")]
    author: String,

    /// AAC output bitrate (default `96k`).
    #[arg(long, default_value = "96k")]
    bitrate: String,

    /// Optional cover art image (`.jpg` / `.png`).
    #[arg(long)]
    cover: Option<PathBuf>,

    /// Optional explicit path to `ffmpeg` executable (falls back to `LISEOR_FFMPEG` env var, then `PATH`).
    #[arg(long)]
    ffmpeg_bin: Option<PathBuf>,

    /// Output `.m4b` path.
    #[arg(long)]
    out_m4b: PathBuf,

    /// Generate `ffmetadata.txt` and `ffmpeg_concat.txt` without invoking `ffmpeg`.
    #[arg(long, default_value_t = false)]
    dry_run: bool,
}

#[derive(Args, Debug)]
struct StudioCmd {
    /// Whole-book `cast_vocal_sheets.json` to inspect and edit.
    #[arg(long)]
    cast_bible: Option<PathBuf>,

    /// Chapter `dag_arbitrated.json` (or `dag.json`) to inspect and edit.
    #[arg(long)]
    dag_json: Option<PathBuf>,

    /// Optional `prosody.json` to refresh rhythm features before serving.
    #[arg(long)]
    prosody_json: Option<PathBuf>,

    /// Optional source audiobook `.wav`/`.f32` to stream reference audio slices per line.
    #[arg(long)]
    audio: Option<PathBuf>,

    /// 1-based chapter index for Layer-3 arc modifier preview.
    #[arg(long, default_value_t = 1)]
    chapter_index: usize,

    /// Default reading profile for live compiled block preview (`neutral`, `literary`, `theatrical`, `faithful`).
    #[arg(long, default_value = "theatrical")]
    style: String,

    /// Directory containing the built React/MUI frontend (`studio/dist`).
    #[arg(long, default_value = "studio/dist")]
    static_dir: PathBuf,

    /// Bind host (default `127.0.0.1`).
    #[arg(long, default_value = "127.0.0.1")]
    host: String,

    /// Bind port (default `3410`).
    #[arg(long, default_value_t = 3410)]
    port: u16,

    /// Optional local `Qwen3-TTS-12Hz-1.7B-Base` directory enabling live on-the-fly voice auditioning.
    #[arg(long)]
    base_model_dir: Option<PathBuf>,

    /// Optional directory of calibrated emotion anchor WAVs (`neutral/ominous/tense/fear/whisper/warm/sad/anger.wav`).
    #[arg(long)]
    anchors_dir: Option<PathBuf>,

    /// Optional single fallback neutral reference WAV (if `--anchors-dir` is omitted).
    #[arg(long)]
    ref_neutral_wav: Option<PathBuf>,

    /// Exact French transcript of `--ref-neutral-wav`.
    #[arg(long)]
    ref_neutral_text: Option<String>,

    /// Device for live Studio TTS audition (`cuda` or `cpu`).
    #[arg(long, default_value = "cuda")]
    device: String,

    /// Weight quantization for live Studio TTS audition (`none`, `q8`, `q4`).
    #[arg(long, default_value = "none")]
    quantize: String,

    /// Mastering preset for live Studio TTS audition (`studio-raw` or `defizz-clean`).
    #[arg(long, default_value = "studio-raw")]
    mastering: String,

    /// Apply surgical TD-PSOLA French tonic-vowel elongation during live auditions.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    tonic_emphasis: bool,
}

#[derive(Args, Debug)]
struct ApplyReviewCmd {
    /// Input portable `ReviewPatchFile` JSON (exported by Studio or an external LLM adapter).
    #[arg(long)]
    patch: PathBuf,

    /// Optional `cast_vocal_sheets.json` to update in place (atomically).
    #[arg(long)]
    cast_bible: Option<PathBuf>,

    /// Optional `dag_arbitrated.json` to update in place (atomically).
    #[arg(long)]
    dag_json: Option<PathBuf>,
}

fn load_audio_trimmed(path: &Path, sample_rate: u32, offset_ms: u64) -> Result<(Vec<f32>, u32)> {
    decode_audio_to_mono_f32(path, sample_rate, offset_ms, None)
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
    let mut emph_refreshed = 0usize;
    for node in &mut dag.nodes {
        if let Some(ref old_p) = node.prosody {
            if let Some(mut new_p) =
                summarize_word_span(&report, old_p.start_word, old_p.end_word_exclusive)
            {
                new_p.ser_emotion = old_p.ser_emotion;
                if node.word_emphases.is_empty() && !new_p.emphasized_words.is_empty() {
                    node.word_emphases =
                        project_word_emphases(&node.fr_text, &new_p.emphasized_words, None);
                    if !node.word_emphases.is_empty() {
                        emph_refreshed += 1;
                    }
                }
                node.prosody = Some(new_p);
                refreshed += 1;
            }
        }
    }
    println!(
        "Refreshed EN rhythm prosody on {refreshed}/{} nodes (EN median_art_cps={:.2}, pause={:.1}%, word_emphases={emph_refreshed})",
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

    #[cfg(feature = "forced-align-cuda")]
    let wav2vec2_device = cmd.device.clone();
    #[cfg(not(feature = "forced-align-cuda"))]
    let wav2vec2_device = if cmd.device.eq_ignore_ascii_case("cpu") {
        cmd.device.clone()
    } else {
        tracing::info!(
            "Stage 0 wav2vec2-rs built without `forced-align-cuda`; falling back to CPU (0 VRAM)"
        );
        "cpu".to_string()
    };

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
        device: wav2vec2_device,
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
    let report = project_triple_source_with_embedder(
        &en_text,
        &en_sents,
        &fr_sents,
        &beads,
        &prosody,
        Some(&embedder),
    );
    drop(embedder);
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

fn fnv1a_update(hash: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    *hash ^= 0xff;
    *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
}

fn resolve_dag_cache_path(cmd: &DagCmd, triple_bytes: &[u8]) -> PathBuf {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    fnv1a_update(&mut hash, b"liseor_dag_cache_v1");
    fnv1a_update(&mut hash, triple_bytes);
    fnv1a_update(&mut hash, &cmd.cluster_threshold.to_bits().to_le_bytes());
    fnv1a_update(&mut hash, &cmd.sample_rate.to_le_bytes());
    fnv1a_update(&mut hash, &cmd.audio_offset_ms.to_le_bytes());
    if let Some(ref audio) = cmd.audio {
        fnv1a_update(&mut hash, audio.to_string_lossy().as_bytes());
        if let Ok(meta) = fs::metadata(audio) {
            fnv1a_update(&mut hash, &meta.len().to_le_bytes());
        }
    }
    if let Some(ref spk) = cmd.speaker_model_dir {
        fnv1a_update(&mut hash, spk.to_string_lossy().as_bytes());
    }
    if let Some(ref mqa) = cmd.modern_qa_dir {
        fnv1a_update(&mut hash, mqa.to_string_lossy().as_bytes());
    }
    if let Some(ref model) = cmd.gemini_model {
        fnv1a_update(&mut hash, model.as_bytes());
    }
    if let Some(ref en_path) = cmd.en {
        if let Ok(en_bytes) = fs::read(en_path) {
            fnv1a_update(&mut hash, &en_bytes);
        }
    }

    let base_dir = cmd
        .dag_cache_dir
        .clone()
        .or_else(|| {
            std::env::var_os("LISEOR_CACHE_DIR")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        })
        .unwrap_or_else(|| {
            cmd.out
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."))
                .join(".liseor_cache")
        });
    base_dir.join(format!("dag_{hash:016x}.json"))
}

/// Parse a flexible timer string (`MM:SS`, `HH:MM:SS`, `MM:SS.mmm`, `120s`, `120000ms`, or raw ms)
/// into milliseconds.
fn parse_time_to_ms(raw: &str) -> Result<u64> {
    let s = raw.trim();
    if s.is_empty() {
        bail!("Empty time value");
    }
    if let Some(ms_str) = s.strip_suffix("ms") {
        let v: f64 = ms_str
            .trim()
            .parse()
            .with_context(|| format!("Invalid millisecond timer '{raw}'"))?;
        anyhow::ensure!(
            v.is_finite() && v >= 0.0,
            "Timer must be non-negative: '{raw}'"
        );
        return Ok(v.round() as u64);
    }
    if let Some(sec_str) = s.strip_suffix('s') {
        let v: f64 = sec_str
            .trim()
            .parse()
            .with_context(|| format!("Invalid second timer '{raw}'"))?;
        anyhow::ensure!(
            v.is_finite() && v >= 0.0,
            "Timer must be non-negative: '{raw}'"
        );
        return Ok((v * 1000.0).round() as u64);
    }
    if s.contains(':') {
        let parts: Vec<&str> = s.split(':').collect();
        let secs = match parts.as_slice() {
            [mm, ss] => {
                let m: u64 = mm
                    .trim()
                    .parse()
                    .with_context(|| format!("Invalid minutes in timer '{raw}'"))?;
                let sec: f64 = ss
                    .trim()
                    .parse()
                    .with_context(|| format!("Invalid seconds in timer '{raw}'"))?;
                anyhow::ensure!(
                    sec.is_finite() && (0.0..60.0).contains(&sec),
                    "Seconds out of range in '{raw}'"
                );
                m as f64 * 60.0 + sec
            }
            [hh, mm, ss] => {
                let h: u64 = hh
                    .trim()
                    .parse()
                    .with_context(|| format!("Invalid hours in timer '{raw}'"))?;
                let m: u64 = mm
                    .trim()
                    .parse()
                    .with_context(|| format!("Invalid minutes in timer '{raw}'"))?;
                let sec: f64 = ss
                    .trim()
                    .parse()
                    .with_context(|| format!("Invalid seconds in timer '{raw}'"))?;
                anyhow::ensure!(
                    m < 60 && sec.is_finite() && (0.0..60.0).contains(&sec),
                    "Time component out of range in '{raw}'"
                );
                h as f64 * 3600.0 + m as f64 * 60.0 + sec
            }
            _ => bail!("Unsupported timer format '{raw}' (expected MM:SS, HH:MM:SS, 120s, or ms)"),
        };
        return Ok((secs * 1000.0).round() as u64);
    }
    let ms: u64 = s.parse().with_context(|| {
        format!("Invalid timer '{raw}' (expected MM:SS, HH:MM:SS, 120s, or ms)")
    })?;
    Ok(ms)
}

/// Resolve `[start_time, end_time]` audio boundaries into inclusive `(start_node, end_node)` IDs
/// over a prosody-aligned [`ChapterDag`].
fn resolve_node_range_from_time_window(
    dag: &ChapterDag,
    start_time: Option<&str>,
    end_time: Option<&str>,
) -> Result<(Option<usize>, Option<usize>)> {
    let start_ms = start_time.map(parse_time_to_ms).transpose()?;
    let end_ms = end_time.map(parse_time_to_ms).transpose()?;
    if let (Some(s), Some(e)) = (start_ms, end_ms) {
        anyhow::ensure!(
            e >= s,
            "Invalid time window: --end-time ({e} ms) must be >= --start-time ({s} ms)"
        );
    }
    let lo = start_ms.unwrap_or(0);
    let hi = end_ms.unwrap_or(u64::MAX);
    let matched: Vec<usize> = dag
        .nodes
        .iter()
        .filter_map(|n| {
            let p = n.prosody.as_ref()?;
            if p.end_ms >= lo && p.start_ms <= hi {
                Some(n.node_id)
            } else {
                None
            }
        })
        .collect();
    anyhow::ensure!(
        !matched.is_empty(),
        "No DAG nodes with prosody timestamps overlap [{lo} ms .. {hi} ms]"
    );
    Ok((Some(matched[0]), Some(*matched.last().unwrap())))
}

fn run_dag(cmd: &DagCmd) -> Result<()> {
    let t0 = Instant::now();
    let triple_raw = fs::read_to_string(&cmd.triple)
        .with_context(|| format!("Failed to read {}", cmd.triple.display()))?;
    let cache_path = resolve_dag_cache_path(cmd, triple_raw.as_bytes());
    if cmd.cache_dag && cache_path.exists() {
        let cached_raw = fs::read_to_string(&cache_path)
            .with_context(|| format!("Failed to read cached DAG {}", cache_path.display()))?;
        let cached_dag: ChapterDag = serde_json::from_str(&cached_raw)
            .with_context(|| format!("Invalid cached DAG {}", cache_path.display()))?;
        if let Some(parent) = cmd.out.parent() {
            fs::create_dir_all(parent)?;
        }
        audiobook_dag::atomic_write_json(&cmd.out, &cached_dag)?;
        println!(
            "[Stage 2/DAG] CACHE HIT ({}) -> reused {} nodes (0 LLM cost) -> {}",
            cache_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("dag"),
            cached_dag.nodes.len(),
            cmd.out.display()
        );
        return Ok(());
    }

    let triple: TripleAlignmentReport = serde_json::from_str(&triple_raw)?;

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
    audiobook_dag::atomic_write_json(&cmd.out, &dag)?;
    if cmd.cache_dag {
        if let Some(parent) = cache_path.parent() {
            fs::create_dir_all(parent)?;
        }
        audiobook_dag::atomic_write_json(&cache_path, &dag)?;
    }
    println!(
        "[Stage 2/DAG] DONE in {:.2}s | nodes={} (dlg={}, 0-LLM={:.1}%) -> {}{}",
        t0.elapsed().as_secs_f64(),
        dag.nodes.len(),
        dag.stats.dialogue_nodes,
        dag.stats.dialogue_attribution_pct,
        cmd.out.display(),
        if cmd.cache_dag {
            format!(" [cached: {}]", cache_path.display())
        } else {
            String::new()
        }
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

    let (characters, relations) = if let Some(ref model) = cmd.gemini_model {
        let api_key = load_gemini_api_key(cmd.env_file.as_deref())?;
        let client = GeminiDialogueClient::new(api_key, model.clone(), Some(0));
        let (sheets, usage) = client.profile_book_character_sheets(&cmd.book_title, &mined)?;
        println!(
            "  Gemini 1-shot cast profiling: {} characters (tokens={})",
            sheets.len(),
            usage.total_tokens
        );
        let prose_joined = chapter_refs.join("\n\n");
        let rels = match client.infer_character_relations(&cmd.book_title, &sheets, &prose_joined) {
            Ok((r, ru)) => {
                println!(
                    "  Gemini relation graph: {} edges (tokens={})",
                    r.len(),
                    ru.total_tokens
                );
                r
            }
            Err(e) => {
                println!("  Gemini relation graph fallback to deterministic ({e})");
                audiobook_dag::character_sheet::mine_character_relations_deterministic(
                    &chapter_refs,
                    &sheets,
                )
            }
        };
        (sheets, rels)
    } else {
        let sheets = build_deterministic_character_sheets(&mined);
        let rels = audiobook_dag::character_sheet::mine_character_relations_deterministic(
            &chapter_refs,
            &sheets,
        );
        (sheets, rels)
    };

    let vocal_sheets = compile_vocal_sheets(&characters);
    let bible = BookCastBible {
        book_title: cmd.book_title.clone(),
        characters,
        vocal_sheets,
        relations,
    };
    let bible_path = cmd.out_dir.join("cast_vocal_sheets.json");
    fs::write(&bible_path, serde_json::to_string_pretty(&bible)?)?;
    println!(
        "[Stage 3/CastBible] DONE in {:.2}s | chapters={} characters={} relations={} -> {}",
        t0.elapsed().as_secs_f64(),
        chapter_refs.len(),
        bible.characters.len(),
        bible.relations.len(),
        bible_path.display()
    );
    Ok(())
}

const ZH_DESIGN_ANCHOR_TEXT: &str = "夜色很深，风从旧港口的铁门外吹进来。他把杯子轻轻放在木桌上，没有说话，只是静静看着火光一点点暗下去。";
const EN_DESIGN_ANCHOR_TEXT: &str = "The cold wind swept down from the rocky highlands over the dark stone keep. Sit down by the fire, lad, and listen well to the truth of what happened.";
const FR_SHOUT_ANCHOR_TEXT: &str = "Non ! Arrêtez tout immédiatement ! Reculez, imbéciles !";
const FR_NARRATOR_TENSE_ANCHOR_TEXT: &str =
    "Il lui lança un regard noir, la voix tendue et sèche, prête à éclater !";

fn anchor_f0_gender_ok(gender: CharacterGender, age: AgeBand, med_f0: f32, is_anger: bool) -> bool {
    if med_f0 <= 0.0 {
        return true;
    }
    match gender {
        CharacterGender::Male if age != AgeBand::Child => {
            med_f0 <= if is_anger { 215.0 } else { 172.0 }
        }
        CharacterGender::Female => med_f0 >= 125.0,
        _ => true,
    }
}

fn anchor_anger_f0_continuous(base_f0: f32, anger_f0: f32) -> bool {
    if base_f0 <= 0.0 || anger_f0 <= 0.0 {
        return true;
    }
    // Allow genuine shouted vocal projection (up to +8.1 st / 1.60x above base F0) while still
    // rejecting octave-jump identity cliffs (e.g. 84 Hz -> 159 Hz) or muffled collapse.
    anger_f0 <= base_f0 * 1.60 && anger_f0 >= base_f0 * 0.80
}

fn compute_rms_f32(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f32 = samples.iter().map(|s| s * s).sum();
    (sum_sq / samples.len() as f32).sqrt()
}

const GEMINI_NARRATOR_DARK_TEXT: &str = "La nuit tombait lentement sur les remparts de pierre noire. Le vent glacé soufflait dans les coursives désertes, emportant l’odeur âcre de la cendre froide.";
const GEMINI_NARRATOR_TENSE_TEXT: &str = "Son regard s’assombrit d’un seul coup. La tension éclata dans la cour comme un coup de tonnerre, et pas un seul homme n’osa bouger.";
const GEMINI_VETERAN_BASE_TEXT: &str = "Trente hivers de fumée et de fer sur ces remparts m’ont appris une seule chose : on ne fait jamais confiance au brouillard qui monte du ravin.";
const GEMINI_FURY_TEXT: &str = "Silence dans les rangs, bande d’incapables ! Je ne tolérerai plus une seule lâcheté sur mes remparts ! Foutez le camp avant que je vous brise les os !";
const GEMINI_PANIC_TEXT: &str = "Pitié, mon capitaine, ne me frappez pas ! J’ai… j’ai couru aussi vite que j’ai pu dans le brouillard, il y avait des ombres partout !";
const GEMINI_COLD_FEMALE_TEXT: &str = "Quel spectacle pathétique, vraiment. Vous méprisez tout ce qui vous échappe, et votre orgueil nous mènera tous droit à la fosse.";
const GEMINI_WARM_LOYAL_TEXT: &str = "Vous pouvez avoir confiance en moi, capitaine. Les pointes sont trempées et affûtées, tout est prêt pour tenir jusqu’à l’aube.";

fn is_young_nervous_cast_sheet(sheet: &CharacterSheet) -> bool {
    let traits_joined = sheet
        .anatomy
        .physical_speech_traits
        .join(" ")
        .to_lowercase();
    matches!(sheet.social_posture, SocialPosture::SubmissiveWhiny)
        || (matches!(sheet.anatomy.age_band, AgeBand::Child | AgeBand::YoungAdult)
            && (traits_joined.contains("aigu")
                || traits_joined.contains("chevrot")
                || traits_joined.contains("chétif")
                || matches!(
                    sheet.temperament.primary,
                    TemperamentKind::Docile | TemperamentKind::Sly
                )))
}

fn is_gravelly_deep_cast_sheet(
    sheet: &CharacterSheet,
    vocal: &audiobook_dag::character_sheet::VocalSheet,
) -> bool {
    let traits_joined = sheet
        .anatomy
        .physical_speech_traits
        .join(" ")
        .to_lowercase();
    matches!(
        vocal.grain,
        audiobook_dag::character_sheet::VocalGrain::Gravelly
    ) || matches!(
        vocal.placement,
        audiobook_dag::character_sheet::VocalPlacement::ChestDeep
    ) || traits_joined.contains("grave")
        || traits_joined.contains("rocaille")
}

/// Build a Gemini `POST /v1beta/voices` (`type = "prompted"`) specification when a character
/// requires an explicit age/timbre beyond standard 25–45yo prebuilt voices (e.g., `Elderly` or
/// `Child`), returning `(display_name, gender_str, prompt_description)`.
fn build_gemini_prompted_voice_spec(
    sheet: &CharacterSheet,
    vocal: &audiobook_dag::character_sheet::VocalSheet,
) -> Option<(String, &'static str, String)> {
    if sheet.character_id.eq_ignore_ascii_case("narrator") {
        return None;
    }
    if !matches!(sheet.anatomy.age_band, AgeBand::Elderly | AgeBand::Child) {
        return None;
    }
    let gender_str = match sheet.anatomy.gender {
        CharacterGender::Female => "female",
        _ => "male",
    };
    let age_desc = match (sheet.anatomy.age_band, sheet.anatomy.gender) {
        (AgeBand::Elderly, CharacterGender::Female) => "A 70-year-old elderly French woman",
        (AgeBand::Elderly, _) => "A 70-year-old elderly French man",
        (AgeBand::Child, CharacterGender::Female) => "A 10-year-old French girl",
        (AgeBand::Child, _) => "A 10-year-old French boy",
        _ => return None,
    };
    let mut qualifiers: Vec<&str> = Vec::new();
    if let Some(ref vd) = sheet.voice_design {
        match vd.register {
            audiobook_dag::character_sheet::VocalRegister::Contralto => {
                qualifiers.push("deep low contralto register")
            }
            audiobook_dag::character_sheet::VocalRegister::SubBass
            | audiobook_dag::character_sheet::VocalRegister::Bass => {
                qualifiers.push("very deep weathered bass-baritone register")
            }
            audiobook_dag::character_sheet::VocalRegister::HighLight
            | audiobook_dag::character_sheet::VocalRegister::Shrill => {
                qualifiers.push("light high register")
            }
            _ => {}
        }
        for tex in [Some(vd.primary_texture), vd.secondary_texture]
            .into_iter()
            .flatten()
        {
            match tex {
                audiobook_dag::character_sheet::VocalTexture::Dry => {
                    qualifiers.push("dry crisp weathered tone")
                }
                audiobook_dag::character_sheet::VocalTexture::Cracked => {
                    qualifiers.push("slightly cracked aged vocal cords")
                }
                audiobook_dag::character_sheet::VocalTexture::Gravelly
                | audiobook_dag::character_sheet::VocalTexture::Hoarse => {
                    qualifiers.push("gravelly raspy smoker-worn throat texture")
                }
                audiobook_dag::character_sheet::VocalTexture::Breathy => {
                    qualifiers.push("soft breathy aged texture")
                }
                _ => {}
            }
        }
    }
    if qualifiers.is_empty() {
        match vocal.grain {
            audiobook_dag::character_sheet::VocalGrain::Gravelly => {
                qualifiers.push("weathered gravelly aged texture")
            }
            audiobook_dag::character_sheet::VocalGrain::DryClipped => {
                qualifiers.push("dry crisp slightly cracked aged voice")
            }
            _ => qualifiers.push("distinctive weathered aged voice"),
        }
    }
    let attitude = match sheet.temperament.primary {
        TemperamentKind::Austere | TemperamentKind::Malicious | TemperamentKind::BitingGruff => {
            "icy, sharp, poised, cynical authority"
        }
        TemperamentKind::Affable | TemperamentKind::Earnest => "warm, calm, wise tone",
        _ => "measured, natural French audiobook delivery",
    };
    let desc = format!(
        "{age_desc} with {}, speaking French with {}. Authentic aged timbre, clear studio microphone.",
        qualifiers.join(", "),
        attitude
    );
    let disp = format!("Liseor {} FR", sheet.canonical_name);
    Some((disp, gender_str, desc))
}

fn pick_gemini_cast_voice(
    sheet: &CharacterSheet,
    vocal: &audiobook_dag::character_sheet::VocalSheet,
    used_voices: &mut Vec<String>,
) -> (&'static str, &'static str, &'static str) {
    if sheet.character_id.eq_ignore_ascii_case("narrator") {
        return (
            "Charon",
            "[calm, somber, deep baritone French dark-fantasy audiobook narrator, slow measured literary cadence]",
            GEMINI_NARRATOR_DARK_TEXT,
        );
    }

    let is_gravelly_deep = is_gravelly_deep_cast_sheet(sheet, vocal);
    let is_young_nervous = is_young_nervous_cast_sheet(sheet);
    let is_elderly = sheet.anatomy.age_band == AgeBand::Elderly;

    let (pool, cue, text): (&[&'static str], &'static str, &'static str) = match sheet
        .anatomy
        .gender
    {
        CharacterGender::Female => {
            let female_pool: &[&'static str] = if is_elderly {
                &["Gacrux", "Despina", "Kore", "Aoede"]
            } else {
                &["Kore", "Gacrux", "Despina", "Aoede"]
            };
            let female_cue = if is_elderly {
                "[elderly 70-year-old French woman, dry slightly cracked low contralto voice, icy poised cynical tone, sharp cutting articulation]"
            } else if matches!(
                sheet.temperament.primary,
                TemperamentKind::Austere
                    | TemperamentKind::Malicious
                    | TemperamentKind::BitingGruff
            ) {
                "[cold, dry, sharp cutting mature female French voice, poised cynical tone, clear articulation]"
            } else {
                "[clear expressive mature female French voice, natural literary dialogue delivery]"
            };
            (female_pool, female_cue, GEMINI_COLD_FEMALE_TEXT)
        }
        CharacterGender::Male | CharacterGender::Unknown | CharacterGender::NeutralPosthuman => {
            if is_young_nervous {
                (
                    &["Puck", "Fenrir", "Orus", "Algenib"],
                    "[terrified scrawny young male scout pleading anxiously, breathless trembling quavering fast stammering, hurried panic]",
                    GEMINI_PANIC_TEXT,
                )
            } else if is_gravelly_deep {
                (
                    &["Enceladus", "Algenib", "Orus", "Fenrir"],
                    "[very deep, gravelly, raspy, hoarse mature veteran male chest voice, thick vocal fry, rough weathered throat texture, commanding tone]",
                    GEMINI_VETERAN_BASE_TEXT,
                )
            } else {
                (
                    &["Orus", "Fenrir", "Algenib", "Enceladus"],
                    "[warm, sincere, steady frank young adult male French voice, calm loyal grounded tone]",
                    GEMINI_WARM_LOYAL_TEXT,
                )
            }
        }
    };

    let chosen = pool
        .iter()
        .copied()
        .find(|v| !used_voices.iter().any(|u| u == v))
        .unwrap_or(pool[0]);
    used_voices.push(chosen.to_string());
    (chosen, cue, text)
}

fn synthesize_gemini_studio_anchor(
    client: &GeminiTtsClient,
    voice_name: &str,
    cue: &str,
    text: &str,
    target_rms_db: f32,
    sheet: &CharacterSheet,
    base_f0_for_anger: Option<f32>,
) -> Result<(AudioBuffer, f32, bool)> {
    let gender = sheet.anatomy.gender;
    let age = sheet.anatomy.age_band;
    let is_anger = base_f0_for_anger.is_some();
    let char_len = text.chars().count() as f64;
    let min_dur = (char_len * 0.032).max(2.5);
    let max_dur = (char_len * 0.095 + 1.8).max(5.5);
    // Keep best candidate prioritizing F0 validity first, then smallest duration error.
    let mut best: Option<(AudioBuffer, f32, bool, f64)> = None;

    for attempt in 0..3u32 {
        let prompt = if attempt < 2 {
            format!("{cue} {text}")
        } else {
            text.to_string()
        };
        let (buf, _) = client.synthesize_voice_clip(voice_name, &prompt)?;
        let trimmed = trim_silence(&buf.samples, buf.sample_rate, -44.0, 45);
        let dur = trimmed.len() as f64 / buf.sample_rate.max(1) as f64;
        let mut mastered = normalize_rms_db(&trimmed, target_rms_db, -1.0);
        apply_edge_fades(&mut mastered, buf.sample_rate, 8);
        let clean_buf = AudioBuffer::new(mastered, buf.sample_rate);
        let (f0_opt, _, _, _) = audiobook_prosody::segment_pitch_guard_metrics(
            &clean_buf.samples,
            clean_buf.sample_rate,
            55.0,
            420.0,
        );
        let med_f0 = f0_opt.unwrap_or(0.0);
        let dur_ok = dur >= min_dur && dur <= max_dur;
        let f0_ok = anchor_f0_gender_ok(gender, age, med_f0, is_anger)
            && base_f0_for_anger.is_none_or(|bf| anchor_anger_f0_continuous(bf, med_f0));
        if dur_ok && f0_ok {
            return Ok((clean_buf, med_f0, true));
        }
        let dur_err = if dur < min_dur {
            min_dur - dur
        } else if dur > max_dur {
            dur - max_dur
        } else {
            0.0
        };
        tracing::warn!(
            "DesignCast(gemini) retry {}/3 for voice '{voice_name}': dur={dur:.2}s [{min_dur:.1}..{max_dur:.1}s] f0={med_f0:.1}Hz (f0_ok={f0_ok})",
            attempt + 1
        );
        let replace = match &best {
            None => true,
            Some((_, _, best_f0_ok, best_err)) => {
                (f0_ok && !*best_f0_ok) || (f0_ok == *best_f0_ok && dur_err < *best_err)
            }
        };
        if replace {
            best = Some((clean_buf, med_f0, f0_ok, dur_err));
        }
    }
    let (buf, med_f0, f0_ok, _) = best.expect("at least 1 attempt");
    Ok((buf, med_f0, f0_ok))
}

fn run_design_cast_gemini(
    cmd: &DesignCastCmd,
    bible: &mut BookCastBible,
    anchors_dir: &Path,
) -> Result<()> {
    let t0 = Instant::now();
    let api_key = load_gemini_api_key(cmd.env_file.as_deref())?;
    let client = GeminiTtsClient::new(api_key, cmd.gemini_tts_model.clone(), "Charon".to_string());
    let mut used_voices = vec!["Charon".to_string()];
    let mut catalog_lines = vec![
        "# Synthetic Cast Voice Bank (Gemini Studio FR ICL Anchors)".to_string(),
        String::new(),
        "| ID | Name | Gemini Voice | Mode | Dur (s) | F0 med (Hz) | WAV |".to_string(),
        "|---|---|---|---|---:|---:|---|".to_string(),
    ];

    for sheet in &bible.characters {
        let vocal = bible
            .vocal_sheets
            .iter_mut()
            .find(|v| v.character_id.eq_ignore_ascii_case(&sheet.character_id))
            .expect("vocal sheet ensured for every character");

        let is_narrator = sheet.character_id.eq_ignore_ascii_case("narrator");
        let (fallback_voice, cue, anchor_text) =
            pick_gemini_cast_voice(sheet, vocal, &mut used_voices);
        let wav_path = anchors_dir.join(format!("{}.wav", sheet.character_id));
        let txt_path = anchors_dir.join(format!("{}.txt", sheet.character_id));
        let anger_wav_path = anchors_dir.join(format!("{}_anger.wav", sheet.character_id));
        let need_synth_base = !(cmd.resume
            && wav_path.exists()
            && fs::metadata(&wav_path)
                .map(|m| m.len() > 44)
                .unwrap_or(false));
        let need_synth_anger = cmd.with_anger_anchors
            && !(cmd.resume
                && anger_wav_path.exists()
                && fs::metadata(&anger_wav_path)
                    .map(|m| m.len() > 44)
                    .unwrap_or(false));
        let voice_name: String = if (need_synth_base || need_synth_anger)
            && build_gemini_prompted_voice_spec(sheet, vocal).is_some()
        {
            let (disp, g_str, desc) = build_gemini_prompted_voice_spec(sheet, vocal).unwrap();
            match client.create_prompted_voice(&disp, g_str, &desc, None) {
                Ok(vid) => {
                    println!(
                        "  [VOICE ] {:<20} | prompted {vid} ({disp})",
                        sheet.character_id
                    );
                    vid
                }
                Err(e) => {
                    tracing::warn!(
                        "DesignCast(gemini) prompted voice creation failed for '{}', falling back to '{fallback_voice}': {e}",
                        sheet.character_id
                    );
                    fallback_voice.to_string()
                }
            }
        } else {
            fallback_voice.to_string()
        };

        let (dur_secs, med_f0, status_tag, effective_anchor_text) = if !need_synth_base {
            let buf = AudioBuffer::load(&wav_path)?;
            let (f0, _, _, _) = audiobook_prosody::segment_pitch_guard_metrics(
                &buf.samples,
                buf.sample_rate,
                55.0,
                420.0,
            );
            let cached_txt = fs::read_to_string(&txt_path)
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| anchor_text.to_string());
            (
                buf.duration() as f64,
                f0.unwrap_or(0.0),
                "CACHED",
                cached_txt,
            )
        } else {
            let target_db = if voice_name == "Enceladus" {
                -18.5
            } else if voice_name == "Puck" {
                -20.5
            } else {
                -20.0
            };
            let (buf, med_f0, _) = synthesize_gemini_studio_anchor(
                &client,
                &voice_name,
                cue,
                anchor_text,
                target_db,
                sheet,
                None,
            )?;
            buf.save(&wav_path)?;
            fs::write(&txt_path, anchor_text)?;
            (
                buf.duration() as f64,
                med_f0,
                "SYNTH ",
                anchor_text.to_string(),
            )
        };

        let is_gravelly = is_gravelly_deep_cast_sheet(sheet, vocal);
        let abs_wav = fs::canonicalize(&wav_path).unwrap_or_else(|_| wav_path.clone());
        vocal.custom_anchor_wav = Some(abs_wav.to_string_lossy().into_owned());
        vocal.custom_anchor_text = Some(effective_anchor_text.clone());
        vocal.custom_anchor_xvec_only = Some(false);
        vocal.custom_anchor_language = Some("French".to_string());
        vocal.display_en = Some(format!("Gemini studio FR ICL ({voice_name})"));
        vocal.display_fr = Some(format!("Ancre studio FR ICL ({voice_name})"));

        if cmd.with_anger_anchors {
            let anger_txt_path = anchors_dir.join(format!("{}_anger.txt", sheet.character_id));
            let (anger_cue, anger_text, anger_db, label) = if is_narrator {
                (
                    "[tense, sharp, urgent dramatic French audiobook narrator, crisp gripping momentum, deep baritone]",
                    GEMINI_NARRATOR_TENSE_TEXT,
                    -19.5_f32,
                    "TENSE ",
                )
            } else if matches!(sheet.anatomy.gender, CharacterGender::Female) {
                (
                    "[furious angry sharp commanding female French voice, intense fierce projection, biting authority]",
                    GEMINI_FURY_TEXT,
                    -18.2_f32,
                    "ANGER ",
                )
            } else if is_young_nervous_cast_sheet(sheet) {
                (
                    "[panicked desperate young male scout pleading urgently, breathless fast quavering fear, forceful projection]",
                    GEMINI_PANIC_TEXT,
                    -19.0_f32,
                    "ANGER ",
                )
            } else if is_gravelly {
                (
                    "[furious battle-scarred veteran barking brutal angry orders, deep heavily gravelly raspy hoarse chest voice, thick vocal fry, sharp explosive projection]",
                    GEMINI_FURY_TEXT,
                    -18.0_f32,
                    "ANGER ",
                )
            } else {
                (
                    "[angry firm commanding adult male voice, forceful resonant chest projection, sharp brisk fury]",
                    GEMINI_FURY_TEXT,
                    -18.0_f32,
                    "ANGER ",
                )
            };
            let (anger_tag, anger_f0, effective_anger_wav, effective_anger_txt) =
                if !need_synth_anger {
                    let buf = AudioBuffer::load(&anger_wav_path)?;
                    let (f0, _, _, _) = audiobook_prosody::segment_pitch_guard_metrics(
                        &buf.samples,
                        buf.sample_rate,
                        55.0,
                        420.0,
                    );
                    let cached_txt = fs::read_to_string(&anger_txt_path)
                        .ok()
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                        .unwrap_or_else(|| anger_text.to_string());
                    (
                        "CACHED",
                        f0.unwrap_or(0.0),
                        anger_wav_path.clone(),
                        cached_txt,
                    )
                } else {
                    let (buf, f0, f0_ok) = synthesize_gemini_studio_anchor(
                        &client,
                        &voice_name,
                        anger_cue,
                        anger_text,
                        anger_db,
                        sheet,
                        Some(med_f0),
                    )?;
                    if f0_ok {
                        buf.save(&anger_wav_path)?;
                        fs::write(&anger_txt_path, anger_text)?;
                        ("SYNTH ", f0, anger_wav_path.clone(), anger_text.to_string())
                    } else {
                        tracing::warn!(
                            "DesignCast(gemini) '{}' anger anchor F0={f0:.1}Hz drifted too far from base {med_f0:.1}Hz; reusing base anchor for pitch continuity",
                            sheet.character_id
                        );
                        ("BASE  ", med_f0, wav_path.clone(), effective_anchor_text)
                    }
                };
            let abs_anger = fs::canonicalize(&effective_anger_wav)
                .unwrap_or_else(|_| effective_anger_wav.clone());
            vocal.custom_anchor_anger_wav = Some(abs_anger.to_string_lossy().into_owned());
            vocal.custom_anchor_anger_text = Some(effective_anger_txt);
            println!(
                "  [{anger_tag}] {:<20} | {voice_name:<10} {label}->icl:French | F0={anger_f0:>5.1}Hz -> {}",
                sheet.character_id,
                effective_anger_wav.display()
            );
        }

        println!(
            "  [{status_tag}] {:<20} | {voice_name:<10} ->icl :French   | {dur_secs:>4.1}s | F0={med_f0:>5.1}Hz",
            sheet.character_id
        );
        catalog_lines.push(format!(
            "| `{}` | {} | `{voice_name}` | `icl` | {dur_secs:.1} | {med_f0:.1} | `{}` |",
            sheet.character_id,
            sheet.canonical_name,
            wav_path.display()
        ));
    }

    let voiced_path = cmd.out_dir.join("cast_vocal_sheets_voiced.json");
    fs::write(&voiced_path, serde_json::to_string_pretty(&bible)?)?;
    catalog_lines.push(String::new());
    let catalog_path = cmd.out_dir.join("CATALOG.md");
    fs::write(&catalog_path, catalog_lines.join("\n"))?;
    println!(
        "[Stage 3b/DesignCast(gemini)] DONE in {:.2}s | voices={} -> {}",
        t0.elapsed().as_secs_f64(),
        bible.characters.len(),
        voiced_path.display()
    );
    Ok(())
}

fn run_design_cast(cmd: &DesignCastCmd) -> Result<()> {
    let t0 = Instant::now();
    let mut bible = load_cast_bible(&cmd.cast_bible)?;
    let anchors_dir = cmd.out_dir.join("_anchors");
    fs::create_dir_all(&anchors_dir)?;

    if cmd.with_narrator
        && !bible
            .characters
            .iter()
            .any(|c| c.character_id.eq_ignore_ascii_case("narrator"))
    {
        let axes = VoiceDesignAxes::narrator_deep_gravelly();
        let sheet = CharacterSheet {
            character_id: "narrator".to_string(),
            canonical_name: "Narrateur".to_string(),
            aliases: Vec::new(),
            social_role: Some("narrator".to_string()),
            social_posture: SocialPosture::Neutral,
            anatomy: PhysicalVocalAnatomy {
                gender: CharacterGender::Male,
                age_band: AgeBand::MiddleAged,
                accent_or_sociolect: None,
                physical_speech_traits: vec!["gravelly_raspy".to_string(), "deep_bass".to_string()],
                evidence_quotes: Vec::new(),
                apply_to_internal_monologue: false,
            },
            temperament: CoreTemperament {
                primary: TemperamentKind::Stoic,
                secondary_traits: Vec::new(),
            },
            arc_modifiers: Vec::new(),
            voice_design: Some(axes),
        };
        let compiled = compile_vocal_sheets(std::slice::from_ref(&sheet));
        bible.characters.insert(0, sheet);
        if let Some(v) = compiled.into_iter().next() {
            bible.vocal_sheets.insert(0, v);
        }
    }

    let missing_vocals = bible.characters.iter().any(|c| {
        !bible
            .vocal_sheets
            .iter()
            .any(|v| v.character_id == c.character_id)
    });
    if missing_vocals {
        let compiled = compile_vocal_sheets(&bible.characters);
        for v in compiled {
            if !bible
                .vocal_sheets
                .iter()
                .any(|e| e.character_id == v.character_id)
            {
                bible.vocal_sheets.push(v);
            }
        }
    }

    if cmd.engine.eq_ignore_ascii_case("gemini") {
        return run_design_cast_gemini(cmd, &mut bible, &anchors_dir);
    }
    let voice_design_dir = cmd
        .voice_design_dir
        .as_ref()
        .context("--voice-design-dir is required when --engine local")?;

    let mut pending_load = true;
    let mut engine_opt: Option<VoiceDesignEngine> = None;
    let mut catalog_lines = vec![
        "# Synthetic Cast Voice Bank".to_string(),
        String::new(),
        "| ID | Name | FR Profile | Mode | Target Lang | Dur (s) | F0 med (Hz) | WAV |".to_string(),
        "|---|---|---|---|---|---:|---:|---|".to_string(),
    ];

    for (idx, sheet) in bible.characters.iter().enumerate() {
        let vocal = bible
            .vocal_sheets
            .iter_mut()
            .find(|v| v.character_id.eq_ignore_ascii_case(&sheet.character_id))
            .expect("vocal sheet ensured for every character");

        let mut axes = vocal
            .voice_design
            .clone()
            .or_else(|| sheet.voice_design.clone())
            .unwrap_or_else(|| VoiceDesignAxes::default_from_sheet(sheet));
        let fixes = axes.validate_and_resolve(sheet.anatomy.gender);
        if !fixes.is_empty() {
            println!(
                "  [DesignCast] {} resolved conflicts: {}",
                sheet.character_id,
                fixes.join("; ")
            );
        }

        let is_narrator = sheet.character_id.eq_ignore_ascii_case("narrator");
        let zh_instruct = if is_narrator {
            cmd.narrator_zh_instruct
                .clone()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| {
                    axes.compile_zh_instruct(sheet.anatomy.gender, sheet.anatomy.age_band)
                })
        } else {
            axes.compile_zh_instruct(sheet.anatomy.gender, sheet.anatomy.age_band)
        };
        let display_fr = axes.display_fr();
        let display_en = axes.display_en();
        let target_lang = axes.target_language_override().map(str::to_string);
        let anchor_lang_str = axes.anchor_language();
        let anchor_lang = parse_qwen_language(Some(anchor_lang_str));
        let anchor_text = if anchor_lang_str == "English" {
            EN_DESIGN_ANCHOR_TEXT
        } else {
            ZH_DESIGN_ANCHOR_TEXT
        };
        let xvec_only = axes.use_xvec_only();

        let wav_path = anchors_dir.join(format!("{}.wav", sheet.character_id));
        let txt_path = anchors_dir.join(format!("{}.txt", sheet.character_id));

        let (dur_secs, med_f0, status_tag) = if cmd.resume
            && wav_path.exists()
            && fs::metadata(&wav_path)
                .map(|m| m.len() > 44)
                .unwrap_or(false)
        {
            let buf = AudioBuffer::load(&wav_path)?;
            let (f0, _, _, _) = audiobook_prosody::segment_pitch_guard_metrics(
                &buf.samples,
                buf.sample_rate,
                55.0,
                420.0,
            );
            (buf.duration() as f64, f0.unwrap_or(0.0), "CACHED")
        } else {
            if pending_load {
                println!(
                    "  Loading VoiceDesignEngine from {} (device={})...",
                    voice_design_dir.display(),
                    cmd.device
                );
                engine_opt = Some(VoiceDesignEngine::load(
                    &ModelSource::local(voice_design_dir),
                    &cmd.device,
                )?);
                pending_load = false;
            }
            let engine = engine_opt.as_ref().expect("engine loaded");
            let base_seed = cmd.seed.wrapping_add((idx as u64) * 131);
            let mut best: Option<(audiobook_tts::SynthesizedClip, f64)> = None;
            const MAX_FRAMES: usize = 220;
            const MAX_ATTEMPTS: u64 = 4;

            for attempt in 0..MAX_ATTEMPTS {
                let cfg = SynthesisConfig {
                    temperature: Some(0.75),
                    top_k: 50,
                    top_p: 0.9,
                    repetition_penalty: 1.05,
                    max_frames: MAX_FRAMES,
                    seed: Some(base_seed.wrapping_add(attempt * 97)),
                    subtalker_temperature: cmd.subtalker_temp,
                };
                let clip = engine.synthesize_raw(anchor_text, &zh_instruct, anchor_lang, cfg)?;
                let hit_ceiling = clip.timing.generation_frames + 2 >= MAX_FRAMES;
                let rms = compute_rms_f32(&clip.audio.samples);
                let (cand_f0, _, _, _) = audiobook_prosody::segment_pitch_guard_metrics(
                    &clip.audio.samples,
                    clip.audio.sample_rate,
                    55.0,
                    420.0,
                );
                let f0_val = cand_f0.unwrap_or(0.0);
                let gender_ok = anchor_f0_gender_ok(
                    sheet.anatomy.gender,
                    sheet.anatomy.age_band,
                    f0_val,
                    false,
                );
                let in_window = clip.duration_secs >= 3.0
                    && clip.duration_secs <= 17.5
                    && !hit_ceiling
                    && rms > 0.004
                    && gender_ok;
                if in_window {
                    best = Some((clip, 0.0));
                    break;
                }
                let err = (clip.duration_secs - 9.0).abs()
                    + if hit_ceiling { 20.0 } else { 0.0 }
                    + if rms <= 0.004 { 50.0 } else { 0.0 }
                    + if !gender_ok { 100.0 } else { 0.0 };
                tracing::warn!(
                    "DesignCast retry {}/{} for '{}': dur={:.2}s frames={}/{} rms={:.4} f0={:.1}Hz gender_ok={gender_ok}",
                    attempt + 1,
                    MAX_ATTEMPTS,
                    sheet.character_id,
                    clip.duration_secs,
                    clip.timing.generation_frames,
                    MAX_FRAMES,
                    rms,
                    f0_val
                );
                if best.as_ref().is_none_or(|(_, e)| err < *e) {
                    best = Some((clip, err));
                }
            }
            let (clip, _) = best.expect("MAX_ATTEMPTS >= 1");
            let trimmed = trim_silence(&clip.audio.samples, clip.audio.sample_rate, -42.0, 50);
            let mut mastered = normalize_rms_db(&trimmed, -20.0, -1.0);
            apply_edge_fades(&mut mastered, clip.audio.sample_rate, 6);
            let buf = AudioBuffer::new(mastered, clip.audio.sample_rate);
            buf.save(&wav_path)?;
            fs::write(&txt_path, anchor_text)?;
            let (f0, _, _, _) = audiobook_prosody::segment_pitch_guard_metrics(
                &buf.samples,
                buf.sample_rate,
                55.0,
                420.0,
            );
            (buf.duration() as f64, f0.unwrap_or(0.0), "SYNTH")
        };

        let abs_wav = fs::canonicalize(&wav_path).unwrap_or_else(|_| wav_path.clone());
        vocal.custom_anchor_wav = Some(abs_wav.to_string_lossy().into_owned());
        vocal.custom_anchor_text = Some(anchor_text.to_string());
        vocal.custom_anchor_xvec_only = Some(xvec_only);
        vocal.custom_anchor_language = target_lang.clone();
        vocal.voice_design = Some(axes);
        vocal.zh_instruct = Some(zh_instruct.clone());
        vocal.display_fr = Some(display_fr.clone());
        vocal.display_en = Some(display_en);

        if cmd.with_anger_anchors {
            let anger_wav_path = anchors_dir.join(format!("{}_anger.wav", sheet.character_id));
            let anger_txt_path = anchors_dir.join(format!("{}_anger.txt", sheet.character_id));
            let base_zh = zh_instruct
                .trim_end_matches('。')
                .trim_end_matches("录音棚近距干声")
                .trim_end_matches('，');
            let (anger_zh, anger_ref_text, anger_temp, anger_rms_db, label) = if is_narrator {
                (
                    format!(
                        "{base_zh}，情绪紧绷急促，语调果断有力，带着压抑的怒意与紧张感，节奏紧凑，录音棚近距干声。"
                    ),
                    FR_NARRATOR_TENSE_ANCHOR_TEXT,
                    0.78,
                    -19.0_f32,
                    "TENSE ",
                )
            } else {
                (
                    format!(
                        "{base_zh}，突然愤怒地大声怒吼喝止，爆发力极强，声嘶力竭地吼叫，情绪剧烈激动，录音棚近距干声。"
                    ),
                    FR_SHOUT_ANCHOR_TEXT,
                    0.85,
                    -17.5_f32,
                    "ANGER ",
                )
            };
            let anger_tag = if cmd.resume
                && anger_wav_path.exists()
                && fs::metadata(&anger_wav_path)
                    .map(|m| m.len() > 44)
                    .unwrap_or(false)
            {
                "CACHED"
            } else {
                if pending_load {
                    println!(
                        "  Loading VoiceDesignEngine from {} (device={})...",
                        voice_design_dir.display(),
                        cmd.device
                    );
                    engine_opt = Some(VoiceDesignEngine::load(
                        &ModelSource::local(voice_design_dir),
                        &cmd.device,
                    )?);
                    pending_load = false;
                }
                let engine = engine_opt.as_ref().expect("engine loaded");
                let anger_seed_base = cmd.seed.wrapping_add((idx as u64) * 131 + 35);
                let mut best_a: Option<(audiobook_tts::SynthesizedClip, f64)> = None;
                const ANGER_MAX_FRAMES: usize = 160;
                for attempt in 0..3u64 {
                    let cfg = SynthesisConfig {
                        temperature: Some(anger_temp),
                        top_k: 50,
                        top_p: 0.9,
                        repetition_penalty: 1.05,
                        max_frames: ANGER_MAX_FRAMES,
                        seed: Some(anger_seed_base.wrapping_add(attempt * 97)),
                        subtalker_temperature: cmd.subtalker_temp.or(Some(1.0)),
                    };
                    let clip = engine.synthesize_raw(
                        anger_ref_text,
                        &anger_zh,
                        audiobook_tts::Language::French,
                        cfg,
                    )?;
                    let hit_ceiling = clip.timing.generation_frames + 2 >= ANGER_MAX_FRAMES;
                    let rms = compute_rms_f32(&clip.audio.samples);
                    let (cand_f0, _, _, _) = audiobook_prosody::segment_pitch_guard_metrics(
                        &clip.audio.samples,
                        clip.audio.sample_rate,
                        55.0,
                        420.0,
                    );
                    let gender_ok = anchor_f0_gender_ok(
                        sheet.anatomy.gender,
                        sheet.anatomy.age_band,
                        cand_f0.unwrap_or(0.0),
                        true,
                    );
                    let ok = clip.duration_secs >= 1.8
                        && clip.duration_secs <= 9.5
                        && !hit_ceiling
                        && rms > 0.004
                        && gender_ok;
                    if ok {
                        best_a = Some((clip, 0.0));
                        break;
                    }
                    let err = (clip.duration_secs - 4.0).abs()
                        + if hit_ceiling { 20.0 } else { 0.0 }
                        + if !gender_ok { 100.0 } else { 0.0 };
                    if best_a.as_ref().is_none_or(|(_, e)| err < *e) {
                        best_a = Some((clip, err));
                    }
                }
                let (clip, _) = best_a.expect("anger attempts >= 1");
                let trimmed = trim_silence(&clip.audio.samples, clip.audio.sample_rate, -42.0, 50);
                let mut mastered = normalize_rms_db(&trimmed, anger_rms_db, -1.0);
                apply_edge_fades(&mut mastered, clip.audio.sample_rate, 6);
                let buf = AudioBuffer::new(mastered, clip.audio.sample_rate);
                buf.save(&anger_wav_path)?;
                fs::write(&anger_txt_path, anger_ref_text)?;
                "SYNTH"
            };
            let abs_anger =
                fs::canonicalize(&anger_wav_path).unwrap_or_else(|_| anger_wav_path.clone());
            vocal.custom_anchor_anger_wav = Some(abs_anger.to_string_lossy().into_owned());
            vocal.custom_anchor_anger_text = Some(anger_ref_text.to_string());
            println!(
                "  [{anger_tag}] {:<20} | {label} ->icl :French   -> {}",
                sheet.character_id,
                anger_wav_path.display()
            );
        }

        let mode_lbl = if xvec_only { "xvec" } else { "icl" };
        let tgt_lbl = target_lang.as_deref().unwrap_or("French");
        println!(
            "  [{status_tag}] {:<20} | {anchor_lang_str:<7}->{mode_lbl:<4}:{tgt_lbl:<8} | {dur_secs:>4.1}s | F0={med_f0:>5.1}Hz | {display_fr}",
            sheet.character_id
        );
        catalog_lines.push(format!(
            "| `{}` | {} | {} | `{mode_lbl}` | `{tgt_lbl}` | {dur_secs:.1} | {med_f0:.1} | `{}` |",
            sheet.character_id,
            sheet.canonical_name,
            display_fr,
            wav_path.display()
        ));
    }

    drop(engine_opt);

    let voiced_path = cmd.out_dir.join("cast_vocal_sheets_voiced.json");
    fs::write(&voiced_path, serde_json::to_string_pretty(&bible)?)?;
    catalog_lines.push(String::new());
    let catalog_path = cmd.out_dir.join("CATALOG.md");
    fs::write(&catalog_path, catalog_lines.join("\n"))?;
    println!(
        "[Stage 3b/DesignCast] DONE in {:.2}s | voices={} -> {}",
        t0.elapsed().as_secs_f64(),
        bible.characters.len(),
        voiced_path.display()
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
    let (samples, sr) = decode_audio_to_mono_f32(audio_path, sample_rate, 0, None)?;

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

    if let Some(ref vad_path) = cmd.vad_model {
        let Some(ref labse_dir) = cmd.labse_dir else {
            bail!("--labse-dir is required when --vad-model is provided");
        };
        let vad_model = VadLinearModel::from_path(vad_path)?;
        let embedder = MultilingualEmbedder::load(labse_dir, &cmd.device)?;
        let tgt_texts: Vec<String> = dag.nodes.iter().map(|n| n.fr_text.clone()).collect();
        let ctx_texts: Vec<String> = (0..dag.nodes.len())
            .map(|i| {
                let prev = i
                    .checked_sub(1)
                    .map(|p| dag.nodes[p].fr_text.as_str())
                    .unwrap_or("");
                let next = dag
                    .nodes
                    .get(i + 1)
                    .map(|n| n.fr_text.as_str())
                    .unwrap_or("");
                format!("{prev} | {} | {next}", dag.nodes[i].fr_text)
            })
            .collect();
        let emb_tgt = embedder.encode(&tgt_texts)?;
        let emb_ctx = embedder.encode(&ctx_texts)?;
        drop(embedder);
        let vad_sum = apply_vad_ml_to_dag(&mut dag, &vad_model, &emb_tgt, &emb_ctx)?;
        println!(
            "  VAD ML ({}): scored={} lifted={} adj={} cmd_like={} conf_like={}",
            vad_path.display(),
            vad_sum.scored_nodes,
            vad_sum.lifted_emotions,
            vad_sum.intensity_adjusted,
            vad_sum.command_like_nodes,
            vad_sum.confrontation_like_nodes
        );
    }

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

    let reading_style: ReadingStyle = cmd.style.parse()?;
    let mastering_preset: MasteringPreset = match cmd.mastering.as_deref() {
        Some(s) => s.parse()?,
        None if cmd.use_cast_voices => MasteringPreset::StudioRaw,
        None => MasteringPreset::DefizzClean,
    };
    let profile = ReadingProfile::from_style(reading_style);
    println!(
        "  Reading Profile: style={} | mastering={} | pause caps={}/{}/{}ms (split>={}ms, scale={:.2}x)",
        profile.style.as_str(),
        mastering_preset.as_str(),
        profile.max_dialogue_pause_ms,
        profile.max_sentence_pause_ms,
        profile.max_para_pause_ms,
        profile.split_pause_threshold_ms,
        profile.pause_scale
    );

    let (eff_start_node, eff_end_node) = if cmd.start_time.is_some() || cmd.end_time.is_some() {
        anyhow::ensure!(
            cmd.start_node.is_none() && cmd.end_node.is_none(),
            "Do not combine --start-time/--end-time with --start-node/--end-node"
        );
        let (sn, en) = resolve_node_range_from_time_window(
            &dag,
            cmd.start_time.as_deref(),
            cmd.end_time.as_deref(),
        )?;
        println!(
            "  Time Window [{} .. {}] -> nodes #{}..=#{}",
            cmd.start_time.as_deref().unwrap_or("0:00"),
            cmd.end_time.as_deref().unwrap_or("end"),
            sn.unwrap_or(0),
            en.unwrap_or(0)
        );
        (sn, en)
    } else {
        (cmd.start_node, cmd.end_node)
    };

    let mut blocks = build_blocks_with_options(
        &dag,
        eff_start_node,
        eff_end_node,
        &profile,
        cmd.use_cast_voices,
    );
    if cmd.ml_micropauses {
        let injected = apply_ml_micropauses_to_blocks(&mut blocks, &MicroPauseConfig::default());
        println!(
            "  Classic ML Micro-Pause Predictor: injected {injected} prosodic breaths across {} blocks",
            blocks.len()
        );
    }
    if let Some(ref glossary_path) = cmd.glossary {
        let glossary = PronunciationGlossary::load(glossary_path)?;
        let replaced = apply_glossary_to_blocks(&mut blocks, &glossary);
        println!(
            "  Pronunciation Glossary ({} entries): applied {replaced} phonetic overrides from {}",
            glossary.len(),
            glossary_path.display()
        );
    }
    if let Some(ref bible) = cast_bible {
        let attached = attach_cast_vocal_cues_with_dag(&mut blocks, &dag, bible, cmd.chapter_index);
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
        if cmd.use_cast_voices {
            anyhow::ensure!(
                cast_bible.is_some(),
                "--use-cast-voices requires --cast-bible <cast_vocal_sheets_voiced.json>"
            );
        }
        let has_narrator_custom_anchor = cmd.use_cast_voices
            && cast_bible.as_ref().is_some_and(|cb| {
                cb.vocal_sheets.iter().any(|v| {
                    v.character_id.eq_ignore_ascii_case("narrator")
                        && v.custom_anchor_wav
                            .as_deref()
                            .is_some_and(|p| !p.trim().is_empty() && Path::new(p).exists())
                })
            });
        let anchors = if has_narrator_custom_anchor
            && cmd.anchors_dir.is_none()
            && cmd.ref_neutral_wav.is_none()
        {
            HashMap::new()
        } else {
            load_anchor_bank(
                cmd.anchors_dir.as_deref(),
                cmd.ref_neutral_wav.as_deref(),
                cmd.ref_neutral_text.as_deref(),
            )?
        };
        let narrator = PersonaVoiceSpec {
            id: "liseor_single_narrator".to_string(),
            display_name: "Liseor Single Locked French Narrator".to_string(),
            voice_description: String::new(),
            custom_speaker: None,
            default_seed: 101,
            default_temperature: 0.75,
            anchors,
        };
        let quantize: QuantizeMode = cmd.quantize.parse()?;
        let cross_map = cast_bible
            .as_ref()
            .map(|cb| resolve_cross_lingual_cast_map(&dag, cb));
        println!(
            "  Local Engine A (Qwen3-TTS Base {}, {} narrator anchors, cast_voices={}, subtalker_temp={:?}, device={}, quantize={})...",
            if cmd.use_cast_voices { "cast-voices" } else { "ICL" },
            narrator.anchors.len(),
            cmd.use_cast_voices,
            cmd.subtalker_temp,
            cmd.device,
            quantize.as_str()
        );
        let mut engine = VoiceCloneEngine::load_quantized(
            &ModelSource::local(model_dir),
            &cmd.device,
            quantize,
        )?;
        let manifest = render_single_narrator_clone_with_cast(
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
            &profile,
            mastering_preset,
            cmd.tonic_emphasis,
            cast_bible.as_ref(),
            cmd.use_cast_voices,
            cmd.subtalker_temp,
            cross_map.as_ref(),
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

fn run_dag_fr(cmd: &DagFrCmd) -> Result<()> {
    let t0 = Instant::now();
    let fr_text = fs::read_to_string(&cmd.fr)
        .with_context(|| format!("Failed to read {}", cmd.fr.display()))?;
    let bible = match &cmd.cast_bible {
        Some(p) => Some(load_cast_bible(p)?),
        None => None,
    };
    let dag = build_fr_only_chapter_dag(&fr_text, bible.as_ref(), Some(cmd.chapter_index))?;
    if let Some(parent) = cmd.out.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&cmd.out, serde_json::to_string_pretty(&dag)?)?;
    println!(
        "[Stage 2/DagFr] DONE in {:.2}s | nodes={} (dlg={}, 0-LLM={:.1}%) -> {}",
        t0.elapsed().as_secs_f64(),
        dag.stats.total_nodes,
        dag.stats.dialogue_nodes,
        dag.stats.dialogue_attribution_pct,
        cmd.out.display()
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

    // Guarantee Stage 3 (CastBible) is never silently skipped on single-chapter runs:
    // if no whole-book `--cast-bible` was supplied, deterministically mine a chapter CastBible.
    let effective_cast_bible = match &cmd.cast_bible {
        Some(p) => Some(p.clone()),
        None => {
            let auto_bible_dir = cmd.out_dir.join("cast_bible");
            let auto_bible_path = auto_bible_dir.join("cast_vocal_sheets.json");
            if reuse && auto_bible_path.exists() {
                println!(
                    "[Stage 3/CastBible] Reusing auto-mined chapter CastBible ({})",
                    auto_bible_path.display()
                );
            } else {
                let fr_text = fs::read_to_string(&cmd.fr)
                    .with_context(|| format!("Failed to read {}", cmd.fr.display()))?;
                let chapters_slice = [fr_text.as_str()];
                let roster = discover_book_roster_deterministic(&chapters_slice, 2);
                let evidence = mine_book_character_evidence(&chapters_slice, &roster, 6);
                let sheets = build_deterministic_character_sheets(&evidence);
                let relations =
                    audiobook_dag::character_sheet::mine_character_relations_deterministic(
                        &chapters_slice,
                        &sheets,
                    );
                let vocals = compile_vocal_sheets(&sheets);
                let bible = BookCastBible {
                    book_title: format!("Chapter {}", cmd.chapter),
                    characters: sheets,
                    vocal_sheets: vocals,
                    relations,
                };
                fs::create_dir_all(&auto_bible_dir)?;
                fs::write(&auto_bible_path, serde_json::to_string_pretty(&bible)?)?;
                println!(
                    "[Stage 3/CastBible] Auto-mined {} character(s) from {} -> {}",
                    bible.characters.len(),
                    cmd.fr.display(),
                    auto_bible_path.display()
                );
            }
            Some(auto_bible_path)
        }
    };

    if cmd.fr_only {
        if reuse && arb_path.exists() {
            println!(
                "[FR-Only/DagFr] Reusing existing checkpoint ({})",
                arb_path.display()
            );
        } else {
            run_dag_fr(&DagFrCmd {
                fr: cmd.fr.clone(),
                cast_bible: effective_cast_bible.clone(),
                chapter_index: cmd.chapter_index,
                out: dag_path.clone(),
            })?;
            if let Some(ref vad_path) = cmd.vad_model {
                run_arbitrate(&ArbitrateCmd {
                    dag_json: dag_path.clone(),
                    prosody_json: None,
                    audio: None,
                    sample_rate: cmd.sample_rate,
                    audio_offset_ms: cmd.audio_offset_ms,
                    ser_model_onnx: None,
                    reconcile_only: true,
                    cast_bible: effective_cast_bible.clone(),
                    chapter_index: Some(cmd.chapter_index),
                    audio_arousal_weight: cmd.audio_arousal_weight,
                    device: cmd.device.clone(),
                    vad_model: Some(vad_path.clone()),
                    labse_dir: cmd.labse_dir.clone(),
                    out: arb_path.clone(),
                })?;
            } else {
                fs::copy(&dag_path, &arb_path)?;
            }
        }
        if matches!(
            cmd.stop_after,
            StopAfter::ForceAlign | StopAfter::Align | StopAfter::Dag | StopAfter::Arbitrate
        ) {
            return Ok(());
        }
        let dry_blocks = cmd.stop_after == StopAfter::Blocks;
        run_render(&RenderCmd {
            dag_json: arb_path,
            prosody_json: None,
            cast_bible: effective_cast_bible.clone(),
            chapter_index: cmd.chapter_index,
            start_node: cmd.start_node,
            end_node: cmd.end_node,
            start_time: cmd.start_time.clone(),
            end_time: cmd.end_time.clone(),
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
            glossary: cmd.glossary.clone(),
            ml_micropauses: cmd.ml_micropauses,
            tonic_emphasis: cmd.tonic_emphasis,
            breath: cmd.breath,
            lora_inline_tags: cmd.lora_inline_tags,
            style: cmd.style.clone(),
            mastering: cmd.mastering.clone(),
            audio_arousal_weight: cmd.audio_arousal_weight,
            device: cmd.device.clone(),
            quantize: cmd.quantize.clone(),
            use_cast_voices: cmd.use_cast_voices,
            subtalker_temp: cmd.subtalker_temp,
            resume: reuse,
        })?;
        println!(
            "\n=== Liseor chapter '{}' (FR-only) complete in {:.2}s -> {} ===",
            cmd.chapter,
            t_all.elapsed().as_secs_f64(),
            cmd.out_dir.display()
        );
        return Ok(());
    }

    let en_path = cmd
        .en
        .as_ref()
        .context("--en is required unless --fr-only is set")?;
    let audio_path = cmd
        .audio
        .as_ref()
        .context("--audio is required unless --fr-only is set")?;
    let labse_dir = cmd
        .labse_dir
        .as_ref()
        .context("--labse-dir is required unless --fr-only is set")?;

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
                en: en_path.clone(),
                audio: audio_path.clone(),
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
            en: en_path.clone(),
            fr: cmd.fr.clone(),
            aligned: aligned_path.clone(),
            audio: audio_path.clone(),
            sample_rate: cmd.sample_rate,
            audio_offset_ms: cmd.audio_offset_ms,
            labse_dir: labse_dir.clone(),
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
            audio: Some(audio_path.clone()),
            sample_rate: cmd.sample_rate,
            audio_offset_ms: cmd.audio_offset_ms,
            speaker_model_dir: cmd.speaker_model_dir.clone(),
            cluster_threshold: 0.80,
            en: Some(en_path.clone()),
            modern_qa_dir: cmd.modern_qa_dir.clone(),
            gemini_model: cmd.gemini_enrich_model.clone(),
            env_file: cmd.env_file.clone(),
            device: cmd.device.clone(),
            dag_cache_dir: cmd.dag_cache_dir.clone(),
            cache_dag: cmd.cache_dag && !cmd.force,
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
            audio: Some(audio_path.clone()),
            sample_rate: cmd.sample_rate,
            audio_offset_ms: cmd.audio_offset_ms,
            ser_model_onnx: resolved_ser_onnx.clone(),
            reconcile_only: resolved_ser_onnx.is_none(),
            cast_bible: effective_cast_bible.clone(),
            chapter_index: Some(cmd.chapter_index),
            audio_arousal_weight: cmd.audio_arousal_weight,
            device: cmd.device.clone(),
            vad_model: cmd.vad_model.clone(),
            labse_dir: cmd.labse_dir.clone(),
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
        cast_bible: effective_cast_bible,
        chapter_index: cmd.chapter_index,
        start_node: cmd.start_node,
        end_node: cmd.end_node,
        start_time: cmd.start_time.clone(),
        end_time: cmd.end_time.clone(),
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
        glossary: cmd.glossary.clone(),
        ml_micropauses: cmd.ml_micropauses,
        tonic_emphasis: cmd.tonic_emphasis,
        breath: cmd.breath,
        lora_inline_tags: cmd.lora_inline_tags,
        style: cmd.style.clone(),
        mastering: cmd.mastering.clone(),
        audio_arousal_weight: cmd.audio_arousal_weight,
        device: cmd.device.clone(),
        quantize: cmd.quantize.clone(),
        use_cast_voices: cmd.use_cast_voices,
        subtalker_temp: cmd.subtalker_temp,
        resume: reuse,
    })?;

    println!(
        "\n=== Liseor chapter '{}' complete in {:.2}s -> {} ===",
        cmd.chapter,
        t_all.elapsed().as_secs_f64(),
        cmd.out_dir.display()
    );
    Ok(())
}

fn run_normalize(cmd: &NormalizeCmd) -> Result<()> {
    let t0 = Instant::now();
    let raw = fs::read_to_string(&cmd.input)
        .with_context(|| format!("Failed to read {}", cmd.input.display()))?
        .replace("\r\n", "\n");

    let glossary = match &cmd.glossary {
        Some(p) => Some(PronunciationGlossary::load(p)?),
        None => None,
    };
    let mut glossary_replacements = 0usize;
    let mut normalized_paras = Vec::new();
    let mut changed_samples: Vec<(String, String)> = Vec::new();
    for para in raw.split("\n\n") {
        let trimmed = para.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut norm = normalize_fr_for_tts(trimmed);
        if let Some(ref g) = glossary {
            let (g_out, n) = g.apply(&norm);
            norm = g_out;
            glossary_replacements += n;
        }
        if norm != trimmed && changed_samples.len() < cmd.preview {
            changed_samples.push((
                trimmed.chars().take(110).collect(),
                norm.chars().take(130).collect(),
            ));
        }
        normalized_paras.push(norm);
    }
    let normalized = normalized_paras.join("\n\n");
    let report = scan_french_tts_hazards(&raw);
    if glossary.is_some() {
        println!("  Pronunciation Glossary: applied {glossary_replacements} phonetic override(s)");
    }

    if let Some(ref out_p) = cmd.out {
        if let Some(parent) = out_p.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(out_p, format!("{normalized}\n"))?;
    }
    if let Some(ref audit_p) = cmd.audit_json {
        if let Some(parent) = audit_p.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(audit_p, serde_json::to_string_pretty(&report)?)?;
    }

    println!(
        "[Normalize/FR] DONE in {:.1} ms | chars {} -> {} | residual_digits={} residual_symbols={} acronyms={} abbrevs={}",
        t0.elapsed().as_secs_f64() * 1000.0,
        report.input_chars,
        report.output_chars,
        report.residual_digit_tokens.len(),
        report.residual_symbol_counts.len(),
        report.acronyms_detected.len(),
        report.residual_abbrev_tokens.len()
    );
    if !changed_samples.is_empty() {
        println!("Sample normalized spans ({}):", changed_samples.len());
        for (before, after) in &changed_samples {
            println!("  IN : {before}");
            println!("  OUT: {after}");
        }
    }
    if !report.residual_digit_tokens.is_empty() {
        let top: Vec<_> = report.residual_digit_tokens.iter().take(15).collect();
        println!("Residual digit tokens: {top:?}");
    }
    if !report.residual_symbol_counts.is_empty() {
        println!("Residual symbols: {:?}", report.residual_symbol_counts);
    }
    if !report.residual_abbrev_tokens.is_empty() {
        let top: Vec<_> = report.residual_abbrev_tokens.iter().take(15).collect();
        println!("Residual short abbrevs: {top:?}");
    }
    Ok(())
}

fn print_anchor_qc_table(results: &[AnchorValidation]) -> (usize, usize) {
    let mut passed_cnt = 0usize;
    let mut failed_cnt = 0usize;
    println!(
        "  {:<9} {:<4} {:>5} {:>6} {:>7} {:>6} {:>7} {:>6} {:>7} {:>6}",
        "EMOTION", "QC", "DUR", "GROSS", "ART_CPS", "PAUSE", "F0_HZ", "dF0", "FLOOR", "PEAK"
    );
    for v in results {
        if v.passed {
            passed_cnt += 1;
        } else {
            failed_cnt += 1;
        }
        let f0 = v
            .acoustics
            .median_f0_hz
            .map(|f| format!("{f:6.1}"))
            .unwrap_or_else(|| "     -".to_string());
        let df0 = v
            .pitch_delta_st
            .map(|st| format!("{st:+5.1}"))
            .unwrap_or_else(|| "    -".to_string());
        println!(
            "  {:<9} {:<4} {:>4.1}s {:>6.1} {:>7.1} {:>5.0}% {} {} {:>6.1} {:>6.1}",
            v.emotion.as_str(),
            if v.passed { "PASS" } else { "FAIL" },
            v.acoustics.speech_duration_secs,
            v.acoustics.chars_per_sec,
            v.acoustics.art_chars_per_sec,
            v.acoustics.pause_ratio * 100.0,
            f0,
            df0,
            v.acoustics.noise_floor_p10_db,
            v.acoustics.peak_dbfs
        );
        for iss in &v.issues {
            println!("      [FAIL] {iss}");
        }
        for warn in &v.warnings {
            println!("      [WARN] {warn}");
        }
    }
    (passed_cnt, failed_cnt)
}

fn run_check_anchors(cmd: &CheckAnchorsCmd) -> Result<()> {
    let t0 = Instant::now();
    if let Some(ref out_dir) = cmd.calibrate_out {
        let entries = calibrate_anchor_dir(&cmd.anchors_dir, out_dir)?;
        println!(
            "=== Liseor WSOLA Anchor Auto-Calibration ({} anchors, {:.0} ms, 0 VRAM) -> {} ===",
            entries.len(),
            t0.elapsed().as_secs_f64() * 1000.0,
            out_dir.display()
        );
        for e in &entries {
            let tag = if (e.speed_factor - 1.0).abs() >= 0.015 {
                format!("WSOLA {:.2}x", e.speed_factor)
            } else {
                "COPIED    ".to_string()
            };
            let clip_tag = if e.peak_normalized { " +declip" } else { "" };
            println!(
                "  {:<9} {:<10}{} | ratio {:.2}x -> {:.2}x | {} -> {}",
                e.emotion.as_str(),
                tag,
                clip_tag,
                e.before.rate_ratio_vs_neutral,
                e.after.rate_ratio_vs_neutral,
                if e.before.passed { "PASS" } else { "FAIL" },
                if e.after.passed { "PASS" } else { "FAIL" },
            );
        }
        let after_vals: Vec<AnchorValidation> = entries.into_iter().map(|e| e.after).collect();
        println!("\nPost-calibration QC scorecard:");
        let (passed_cnt, failed_cnt) = print_anchor_qc_table(&after_vals);
        println!("Summary: {passed_cnt} PASS, {failed_cnt} FAIL");
        if cmd.strict && failed_cnt > 0 {
            bail!("Anchor QC failed for {failed_cnt} anchor(s) after calibration");
        }
        return Ok(());
    }

    let results = validate_anchor_dir(&cmd.anchors_dir)?;
    println!(
        "=== Liseor Anchor Acoustic QC ({} anchors, {:.0} ms, 0 VRAM) ===",
        results.len(),
        t0.elapsed().as_secs_f64() * 1000.0
    );
    let (passed_cnt, failed_cnt) = print_anchor_qc_table(&results);
    println!("Summary: {passed_cnt} PASS, {failed_cnt} FAIL");
    if cmd.strict && failed_cnt > 0 {
        bail!("Anchor QC failed for {failed_cnt} anchor(s)");
    }
    Ok(())
}

fn run_ingest_epub(cmd: &IngestEpubCmd) -> Result<()> {
    let t0 = Instant::now();
    let manifest = ingest_epub_to_chapters(&cmd.epub, &cmd.lang, &cmd.out_dir, cmd.min_chars)?;
    println!(
        "[IngestEpub] DONE in {:.2}s | '{}' by '{}' | {} chapters extracted -> {}",
        t0.elapsed().as_secs_f64(),
        manifest.title,
        manifest.author,
        manifest.chapters.len(),
        cmd.out_dir.display()
    );
    for ch in manifest.chapters.iter().take(15) {
        println!(
            "  [{:02}] {:<14} {:>6} words | {}",
            ch.index, ch.filename, ch.word_count, ch.title
        );
    }
    if manifest.chapters.len() > 15 {
        println!("  ... (+{} more chapters)", manifest.chapters.len() - 15);
    }
    Ok(())
}

fn run_book(cmd: &BookCmd) -> Result<()> {
    let t_book = Instant::now();
    fs::create_dir_all(&cmd.out_dir)?;

    let mut chapters = discover_book_chapters(
        &cmd.chapters_dir,
        Some(&cmd.audio_dir),
        cmd.aligned_dir.as_deref(),
    )?;
    if let Some(ref filter_csv) = cmd.chapters {
        let wanted: std::collections::HashSet<String> = filter_csv
            .split(',')
            .map(|s| s.trim().to_lowercase())
            .filter(|s| !s.is_empty())
            .collect();
        chapters.retain(|c| wanted.contains(&c.chapter_id.to_lowercase()));
    }
    anyhow::ensure!(
        !chapters.is_empty(),
        "No paired `chNN_en.txt` / `chNN_fr.txt` chapters found in {}",
        cmd.chapters_dir.display()
    );
    println!(
        "=== Liseor Whole-Book Orchestrator: '{}' ({} paired chapters) ===",
        cmd.book_title,
        chapters.len()
    );

    // Stage 3 once across the whole novel: Cast Bible
    let bible_dir = cmd.out_dir.join("cast_bible");
    let bible_path = bible_dir.join("cast_vocal_sheets.json");
    if cmd.resume && bible_path.exists() {
        println!("[Book/CastBible] Reusing existing {}", bible_path.display());
    } else {
        run_cast_bible(&CastBibleCmd {
            chapters_dir: cmd.chapters_dir.clone(),
            suffix: "_fr.txt".to_string(),
            book_title: cmd.book_title.clone(),
            out_dir: bible_dir,
            min_mentions: 4,
            max_snippets: 8,
            gemini_model: cmd.gemini_model.clone(),
            env_file: cmd.env_file.clone(),
        })?;
    }

    let mut rendered_wavs: Vec<(String, PathBuf)> = Vec::new();
    for ch in &chapters {
        let Some(ref audio) = ch.audio else {
            println!(
                "  [SKIP {}] No matching audio file found in {}",
                ch.chapter_id,
                cmd.audio_dir.display()
            );
            continue;
        };
        let ch_out = cmd.out_dir.join(&ch.chapter_id);
        println!(
            "\n--- Chapter {:02}/{} ({}) ---",
            ch.index,
            chapters.len(),
            ch.chapter_id
        );
        run_chapter(&ChapterCmd {
            chapter: ch.chapter_id.clone(),
            chapter_index: ch.index,
            fr_only: false,
            en: Some(ch.en_txt.clone()),
            fr: ch.fr_txt.clone(),
            aligned: ch.aligned_json.clone(),
            wav2vec2_dir: cmd.wav2vec2_dir.clone(),
            audio: Some(audio.clone()),
            sample_rate: 16_000,
            audio_offset_ms: cmd.audio_offset_ms,
            labse_dir: Some(cmd.labse_dir.clone()),
            speaker_model_dir: None,
            base_model_dir: cmd.base_model_dir.clone(),
            modern_qa_dir: None,
            gemini_enrich_model: cmd.gemini_model.clone(),
            ser_model_onnx: cmd.ser_model_onnx.clone(),
            cast_bible: Some(bible_path.clone()),
            glossary: cmd.glossary.clone(),
            anchors_dir: cmd.anchors_dir.clone(),
            ref_neutral_wav: None,
            ref_neutral_text: None,
            gemini_tts_model: None,
            gemini_voice: "Charon".to_string(),
            env_file: cmd.env_file.clone(),
            out_dir: ch_out.clone(),
            start_node: None,
            end_node: None,
            start_time: None,
            end_time: None,
            dag_cache_dir: None,
            cache_dag: true,
            stop_after: cmd.stop_after,
            ml_micropauses: true,
            tonic_emphasis: false,
            breath: false,
            lora_inline_tags: false,
            use_cast_voices: false,
            subtalker_temp: None,
            vad_model: None,
            style: cmd.style.clone(),
            mastering: cmd.mastering.clone(),
            audio_arousal_weight: 1.0,
            device: cmd.device.clone(),
            quantize: cmd.quantize.clone(),
            resume: cmd.resume,
            force: false,
        })?;

        let local_wav = ch_out.join(format!("{}_liseor_local.wav", ch.chapter_id));
        if local_wav.exists() {
            rendered_wavs.push((format!("Chapitre {}", ch.index), local_wav));
        }
    }

    if let Some(ref m4b_path) = cmd.package_m4b {
        if !rendered_wavs.is_empty() {
            let pkg = package_chapters_to_m4b(
                &rendered_wavs,
                m4b_path,
                &M4bPackageConfig {
                    title: cmd.book_title.clone(),
                    author: cmd.author.clone(),
                    bitrate: "96k".to_string(),
                    cover_image: cmd.cover.clone(),
                    ffmpeg_bin: cmd.ffmpeg_bin.clone(),
                    dry_run: false,
                },
            )?;
            println!(
                "[Book/M4B] Packaged {} chapters ({:.1} min) -> {}",
                pkg.chapter_count,
                pkg.total_duration_ms as f64 / 60_000.0,
                pkg.output_m4b.display()
            );
        }
    }

    println!(
        "\n=== Liseor book '{}' complete in {:.2}s ({} rendered chapter WAVs) ===",
        cmd.book_title,
        t_book.elapsed().as_secs_f64(),
        rendered_wavs.len()
    );
    Ok(())
}

fn run_package_m4b(cmd: &PackageM4bCmd) -> Result<()> {
    let mut wav_paths: Vec<PathBuf> = cmd.wavs.clone();
    if let Some(ref dir) = cmd.chapters_wav_dir {
        let mut found: Vec<PathBuf> = fs::read_dir(dir)
            .with_context(|| format!("Failed to read {}", dir.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("wav"))
            })
            .collect();
        found.sort();
        wav_paths.extend(found);
    }
    anyhow::ensure!(
        !wav_paths.is_empty(),
        "Provide --chapters-wav-dir or one or more --wavs"
    );

    let manifest_titles: Vec<String> = match &cmd.manifest_json {
        Some(p) => {
            let raw = fs::read_to_string(p)?;
            let m: BookIngestionManifest =
                serde_json::from_str(raw.trim_start_matches('\u{FEFF}'))?;
            m.chapters.into_iter().map(|c| c.title).collect()
        }
        None => Vec::new(),
    };

    let labeled: Vec<(String, PathBuf)> = wav_paths
        .into_iter()
        .enumerate()
        .map(|(idx, p)| {
            let title = manifest_titles
                .get(idx)
                .cloned()
                .unwrap_or_else(|| format!("Chapter {}", idx + 1));
            (title, p)
        })
        .collect();

    let res = package_chapters_to_m4b(
        &labeled,
        &cmd.out_m4b,
        &M4bPackageConfig {
            title: cmd.title.clone(),
            author: cmd.author.clone(),
            bitrate: cmd.bitrate.clone(),
            cover_image: cmd.cover.clone(),
            ffmpeg_bin: cmd.ffmpeg_bin.clone(),
            dry_run: cmd.dry_run,
        },
    )?;
    println!(
        "[PackageM4B] chapters={} total={:.1}s ffmetadata={} ffmpeg_ran={} -> {}",
        res.chapter_count,
        res.total_duration_ms as f64 / 1000.0,
        res.ffmetadata_path.display(),
        res.executed_ffmpeg,
        res.output_m4b.display()
    );
    Ok(())
}

fn run_ingest_m4b(cmd: &IngestM4bCmd) -> Result<()> {
    let t0 = Instant::now();
    let manifest = ingest_audiobook_to_chapters(
        &cmd.input,
        &cmd.lang,
        &cmd.out_dir,
        cmd.ffmpeg_bin.as_deref(),
    )?;
    let total_min: f64 = manifest
        .chapters
        .iter()
        .map(|c| c.duration_ms as f64)
        .sum::<f64>()
        / 60_000.0;
    println!(
        "[IngestM4B] DONE in {:.2}s | '{}' | {} chapter WAVs ({:.1} min total, {} Hz mono) -> {}",
        t0.elapsed().as_secs_f64(),
        manifest.source,
        manifest.chapters.len(),
        total_min,
        manifest.sample_rate,
        cmd.out_dir.display()
    );
    for ch in manifest.chapters.iter().take(15) {
        println!(
            "  [{:02}] {:<14} {:>5.1}m | {}",
            ch.index,
            ch.filename,
            ch.duration_ms as f64 / 60_000.0,
            ch.title
        );
    }
    if manifest.chapters.len() > 15 {
        println!("  ... (+{} more chapters)", manifest.chapters.len() - 15);
    }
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
        Commands::DagFr(cmd) => run_dag_fr(&cmd),
        Commands::CastBible(cmd) => run_cast_bible(&cmd),
        Commands::DesignCast(cmd) => run_design_cast(&cmd),
        Commands::Arbitrate(cmd) => run_arbitrate(&cmd),
        Commands::Render(cmd) => run_render(&cmd),
        Commands::Chapter(cmd) => run_chapter(&cmd),
        Commands::Normalize(cmd) => run_normalize(&cmd),
        Commands::CheckAnchors(cmd) => run_check_anchors(&cmd),
        Commands::IngestEpub(cmd) => run_ingest_epub(&cmd),
        Commands::IngestM4b(cmd) => run_ingest_m4b(&cmd),
        Commands::Book(cmd) => run_book(&cmd),
        Commands::PackageM4b(cmd) => run_package_m4b(&cmd),
        Commands::Studio(cmd) => run_studio(&cmd),
        Commands::ApplyReview(cmd) => run_apply_review(&cmd),
    }
}

#[cfg(feature = "studio")]
fn run_studio(cmd: &StudioCmd) -> Result<()> {
    let style: ReadingStyle = cmd.style.parse()?;
    let static_dir = if cmd.static_dir.exists() {
        Some(cmd.static_dir.clone())
    } else {
        None
    };
    let audition = if let Some(ref model_dir) = cmd.base_model_dir {
        let anchors = load_anchor_bank(
            cmd.anchors_dir.as_deref(),
            cmd.ref_neutral_wav.as_deref(),
            cmd.ref_neutral_text.as_deref(),
        )?;
        let quantize: QuantizeMode = cmd.quantize.parse()?;
        let mastering: MasteringPreset = cmd.mastering.parse()?;
        Some(audiobook_dag::studio::StudioAuditionConfig {
            base_model_dir: model_dir.clone(),
            anchors,
            device: cmd.device.clone(),
            quantize,
            mastering,
            tonic_emphasis: cmd.tonic_emphasis,
        })
    } else {
        None
    };
    audiobook_dag::studio::run_studio_server(audiobook_dag::studio::StudioConfig {
        host: cmd.host.clone(),
        port: cmd.port,
        cast_bible_path: cmd.cast_bible.clone(),
        dag_path: cmd.dag_json.clone(),
        prosody_path: cmd.prosody_json.clone(),
        audio_path: cmd.audio.clone(),
        chapter_index: cmd.chapter_index,
        style,
        static_dir,
        audition,
    })
}

#[cfg(not(feature = "studio"))]
fn run_studio(_cmd: &StudioCmd) -> Result<()> {
    bail!("This binary was built without the `studio` feature. Rebuild with `--features studio`.")
}

fn run_apply_review(cmd: &ApplyReviewCmd) -> Result<()> {
    let adapter = audiobook_dag::FileReviewPatchAdapter::load(&cmd.patch)?;
    let mut cast_bible = match &cmd.cast_bible {
        Some(p) => Some(load_cast_bible(p)?),
        None => None,
    };
    let mut dag = match &cmd.dag_json {
        Some(p) => {
            let raw = fs::read_to_string(p)
                .with_context(|| format!("Failed to read DAG {}", p.display()))?;
            let parsed: ChapterDag = serde_json::from_str(&raw)?;
            Some(parsed)
        }
        None => None,
    };

    let (merges, nodes) = adapter.apply_joint(cast_bible.as_mut(), dag.as_mut())?;
    let cast_upd = adapter.cast_update_count();
    if let (Some(ref p), Some(ref cb)) = (&cmd.cast_bible, &cast_bible) {
        audiobook_dag::atomic_write_json(p, cb)?;
    }
    if let (Some(ref p), Some(ref d)) = (&cmd.dag_json, &dag) {
        audiobook_dag::atomic_write_json(p, d)?;
    }
    println!(
        "[ReviewAdapter: {}] Applied {merges} character merge(s), {cast_upd} cast update(s), and {nodes} node patch(es) cleanly.",
        adapter.patch_path().display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_flexible_timer_formats() {
        assert_eq!(parse_time_to_ms("98:30").unwrap(), 5_910_000);
        assert_eq!(parse_time_to_ms("01:38:30.5").unwrap(), 5_910_500);
        assert_eq!(parse_time_to_ms("42s").unwrap(), 42_000);
        assert_eq!(parse_time_to_ms("1250ms").unwrap(), 1_250);
        assert_eq!(parse_time_to_ms("1250").unwrap(), 1_250);
        assert!(parse_time_to_ms("1:99").is_err());
    }

    #[test]
    fn resolves_dag_node_range_from_time_window() {
        use audiobook_dag::{AttributionSource, DagCoverageStats, DeliveryNode};
        use audiobook_prosody::{AcousticEnergyHint, AcousticPacingHint, ProsodicSpanSummary};
        use audiobook_tts::{DeliveryDirective, Pacing, SegmentKind};

        let make_node = |id: usize, s: u64, e: u64| DeliveryNode {
            node_id: id,
            paragraph_id: 0,
            source_unit_index: id,
            fr_text: "test".into(),
            en_text: "test".into(),
            segment_kind: SegmentKind::Narration,
            speaker_id: "narrator".into(),
            addressee_id: None,
            attribution_source: AttributionSource::NarratorDefault,
            attribution_confidence: 1.0,
            speech_verb: None,
            audio_voice_cluster: None,
            narrator_voice_similarity: None,
            prosody: Some(ProsodicSpanSummary {
                start_word: id,
                end_word_exclusive: id + 1,
                start_ms: s,
                end_ms: e,
                duration_ms: e - s,
                word_count: 1,
                pause_before_ms: 0,
                pause_after_ms: 0,
                rms_db: -20.0,
                z_rms: 0.0,
                f0_median_hz: None,
                f0_range_semitones: 0.0,
                z_f0: 0.0,
                voiced_ratio: 0.5,
                spectral_tilt_db: 0.0,
                z_tilt: 0.0,
                words_per_sec: 2.0,
                z_rate: 0.0,
                pacing_hint: AcousticPacingHint::Normal,
                energy_hint: AcousticEnergyHint::Normal,
                internal_change_point_words: Vec::new(),
                speech_duration_ms: e - s,
                art_chars_per_sec: 10.0,
                art_rate_ratio: 1.0,
                internal_pause_count: 0,
                internal_pause_total_ms: 0,
                max_internal_pause_ms: 0,
                pause_ratio: 0.0,
                f0_p90_semitones: 0.0,
                f0_slope_st_per_sec: 0.0,
                rms_p90_z: 0.0,
                rms_dynamic_range_db: 0.0,
                final_f0_slope_st_per_sec: 0.0,
                final_f0_delta_st: 0.0,
                rms_tail_db: 0.0,
                hnr_db: 0.0,
                f0_iqr_semitones: 0.0,
                ser_emotion: None,
                emphasized_words: Vec::new(),
            }),
            word_emphases: Vec::new(),
            directive: DeliveryDirective {
                segment_kind: SegmentKind::Narration,
                emotion: EmotionBucket::Neutral,
                intensity: 0.5,
                pacing: Pacing::Normal,
                free_note: None,
            },
            rhetorical_stance: None,
            arbitration: None,
            vad_ml: None,
            pause_before_ms: 0,
            pause_after_ms: 0,
            needs_llm_escalation: false,
            escalation_reasons: Vec::new(),
        };

        let dag = ChapterDag {
            nodes: vec![
                make_node(0, 0, 5_000),
                make_node(1, 5_200, 12_000),
                make_node(2, 12_500, 20_000),
                make_node(3, 21_000, 25_000),
            ],
            paragraphs: Vec::new(),
            scenes: Vec::new(),
            edges: Vec::new(),
            characters: Vec::new(),
            audio_clusters: Vec::new(),
            stats: DagCoverageStats {
                total_nodes: 4,
                narration_nodes: 4,
                dialogue_nodes: 0,
                attribution_nodes: 0,
                internal_monologue_nodes: 0,
                free_indirect_nodes: 0,
                characters_discovered: 0,
                dialogue_attributed_without_llm: 0,
                dialogue_attribution_pct: 100.0,
                total_resolved_without_llm: 4,
                total_resolved_without_llm_pct: 100.0,
                llm_escalation_count: 0,
                llm_escalation_pct: 0.0,
                audio_clusters_found: 0,
                text_audio_conflicts: 0,
            },
        };

        assert_eq!(
            resolve_node_range_from_time_window(&dag, Some("0:06"), Some("0:19")).unwrap(),
            (Some(1), Some(2))
        );
        assert!(resolve_node_range_from_time_window(&dag, Some("1:00"), Some("2:00")).is_err());
    }

    #[test]
    fn gemini_cast_voice_routing_and_f0_guard_respect_archetypes() {
        let make_sheet = |id: &str, name: &str| CharacterSheet {
            character_id: id.to_string(),
            canonical_name: name.to_string(),
            aliases: Vec::new(),
            social_role: None,
            social_posture: SocialPosture::Neutral,
            anatomy: audiobook_dag::character_sheet::PhysicalVocalAnatomy::default(),
            temperament: audiobook_dag::character_sheet::CoreTemperament::default(),
            arc_modifiers: Vec::new(),
            voice_design: None,
        };

        let mut tomas = make_sheet("tomas", "Tomas");
        tomas.social_posture = SocialPosture::Deferential;
        tomas.anatomy.gender = CharacterGender::Male;
        tomas.anatomy.age_band = AgeBand::YoungAdult;
        tomas.temperament.primary = TemperamentKind::Earnest;

        let mut soren = make_sheet("soren", "Soren");
        soren.social_posture = SocialPosture::SubmissiveWhiny;
        soren.anatomy.gender = CharacterGender::Male;
        soren.anatomy.age_band = AgeBand::YoungAdult;
        soren.temperament.primary = TemperamentKind::Docile;

        let mut marek = make_sheet("marek", "Marek");
        marek.social_posture = SocialPosture::Commanding;
        marek.anatomy.gender = CharacterGender::Male;
        marek.anatomy.age_band = AgeBand::MiddleAged;
        marek.anatomy.physical_speech_traits = vec!["très grave".into(), "rocailleuse".into()];

        let mut ines = make_sheet("ines", "Inès");
        ines.anatomy.gender = CharacterGender::Female;
        ines.anatomy.age_band = AgeBand::Elderly;
        ines.temperament.primary = TemperamentKind::Austere;

        let vocals =
            compile_vocal_sheets(&[marek.clone(), soren.clone(), tomas.clone(), ines.clone()]);
        let mut used = vec!["Charon".to_string()];
        let (v_marek, _, _) = pick_gemini_cast_voice(&marek, &vocals[0], &mut used);
        let (v_soren, _, _) = pick_gemini_cast_voice(&soren, &vocals[1], &mut used);
        let (v_tomas, _, _) = pick_gemini_cast_voice(&tomas, &vocals[2], &mut used);
        let (v_ines, _, _) = pick_gemini_cast_voice(&ines, &vocals[3], &mut used);

        assert_eq!(v_marek, "Enceladus");
        assert_eq!(v_soren, "Puck");
        assert_eq!(v_tomas, "Orus");
        assert_eq!(v_ines, "Gacrux");
        let prompted_ines = build_gemini_prompted_voice_spec(&ines, &vocals[3]);
        assert!(
            prompted_ines
                .as_ref()
                .is_some_and(|(_, g, d)| *g == "female" && d.contains("70-year-old")),
            "elderly female should build prompted 70-year-old voice spec"
        );
        assert!(build_gemini_prompted_voice_spec(&tomas, &vocals[2]).is_none());
        assert!(!anchor_f0_gender_ok(
            CharacterGender::Male,
            AgeBand::YoungAdult,
            228.8,
            false
        ));
        assert!(anchor_f0_gender_ok(
            CharacterGender::Male,
            AgeBand::YoungAdult,
            150.0,
            false
        ));
        assert!(!anchor_f0_gender_ok(
            CharacterGender::Female,
            AgeBand::Adult,
            95.0,
            false
        ));
        assert!(!anchor_anger_f0_continuous(84.1, 159.4));
        assert!(anchor_anger_f0_continuous(72.9, 110.0));
        assert!(anchor_anger_f0_continuous(112.5, 132.3));
    }
}
