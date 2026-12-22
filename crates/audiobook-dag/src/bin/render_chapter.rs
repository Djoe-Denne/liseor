//! Brick #5 CLI: End-to-end Chapter Enrichment (Layer A + B ModernBookNLP + C Gemini)
//! and expressive French audio rendering (`ChapterDag -> Qwen3-TTS-12Hz-1.7B-VoiceDesign`).

use std::path::PathBuf;

use anyhow::{Context, Result};
use audiobook_align::TripleAlignmentReport;
use audiobook_dag::enrich::enrich_chapter_dag_abc;
use audiobook_dag::gemini::{load_gemini_api_key, CharacterLedger, GeminiDialogueClient};
use audiobook_dag::modern_qa::ModernBookNlpQa;
use audiobook_dag::render::{build_cast_for_dag, render_chapter_dag, ChapterRenderConfig};
use audiobook_dag::{build_chapter_dag, ChapterDag, DagBuildConfig};
use audiobook_tts::{ModelSource, VoiceDesignEngine, VoiceLibrary};
use clap::Parser;

#[derive(Parser, Debug)]
#[command(
    name = "render-chapter",
    about = "Enrich a chapter DAG (A+B ModernBookNLP + C Gemini) and render expressive French audio via Qwen3-TTS VoiceDesign"
)]
struct Cli {
    /// Pre-enriched ChapterDag JSON (skips alignment/enrichment if provided).
    #[arg(long)]
    dag_json: Option<PathBuf>,

    /// TripleAlignmentReport JSON (from `audiobook-align`) to build and enrich the DAG.
    #[arg(long)]
    triple_json: Option<PathBuf>,

    /// Raw English chapter text (needed when running Layer-B ModernBookNLP).
    #[arg(long)]
    en_txt: Option<PathBuf>,

    /// Chapter label (e.g. `ch02`).
    #[arg(long, default_value = "ch02")]
    chapter: String,

    /// Optional local ModernBookNLP directory (`ModernBERT_T2000.safetensors`, `config.json`, `tokenizer.json`).
    #[arg(long)]
    modern_qa_dir: Option<PathBuf>,

    /// Optional Gemini model ID for Layer-C dialogue enrichment (e.g. `gemini-3.5-flash`).
    #[arg(long)]
    gemini_model: Option<String>,

    /// Optional `.env.local` path holding `GEMINI_API_KEY`.
    #[arg(long)]
    env_file: Option<PathBuf>,

    /// Optional path to save the enriched `ChapterDag` JSON.
    #[arg(long)]
    enriched_dag_out: Option<PathBuf>,

    /// Stop after enrichment (do not load Qwen3-TTS or render audio).
    #[arg(long, default_value_t = false)]
    enrich_only: bool,

    /// Local directory containing `Qwen3-TTS-12Hz-1.7B-VoiceDesign` weights.
    #[arg(long)]
    tts_model_dir: Option<PathBuf>,

    /// Optional curated `voices.json` library to seed/override character voices.
    #[arg(long)]
    voices_json: Option<PathBuf>,

    /// Output directory for cached per-node WAVs, stitched WAV, and `render_manifest.json`.
    #[arg(long, default_value = "demo_out/ch02_render")]
    out_dir: PathBuf,

    /// Output stitched WAV filename inside `--out-dir`.
    #[arg(long, default_value = "ch02_fr.wav")]
    out_wav_name: String,

    /// Inclusive first node_id to render (optional, useful for scene previews).
    #[arg(long)]
    start_node: Option<usize>,

    /// Inclusive last node_id to render (optional, useful for scene previews).
    #[arg(long)]
    end_node: Option<usize>,

    /// Reuse already-rendered WAVs in `<out-dir>/nodes/`.
    #[arg(long, default_value_t = true)]
    resume: bool,

    /// Device for ModernBookNLP (`cuda` or `cpu`).
    #[arg(long, default_value = "cuda")]
    modern_device: String,

    /// Device for Qwen3-TTS (`cuda` or `cpu`).
    #[arg(long, default_value = "cuda")]
    tts_device: String,
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();

    let mut dag: ChapterDag = if let Some(ref dag_path) = cli.dag_json {
        let raw = std::fs::read_to_string(dag_path)
            .with_context(|| format!("Failed to read DAG JSON {}", dag_path.display()))?;
        serde_json::from_str(&raw)?
    } else if let Some(ref triple_path) = cli.triple_json {
        let raw = std::fs::read_to_string(triple_path)
            .with_context(|| format!("Failed to read triple JSON {}", triple_path.display()))?;
        let triple: TripleAlignmentReport = serde_json::from_str(&raw)?;
        build_chapter_dag(&triple, None, None, DagBuildConfig::default())?
    } else {
        anyhow::bail!("Provide either --dag-json or --triple-json");
    };

    // Optional Layer B (ModernBookNLP) + Layer C (Gemini) enrichment
    if cli.modern_qa_dir.is_some() || cli.gemini_model.is_some() {
        let en_text = if let Some(ref en_path) = cli.en_txt {
            std::fs::read_to_string(en_path)?
        } else {
            String::new()
        };

        let modern = match cli.modern_qa_dir {
            Some(ref dir) => {
                println!(
                    "Loading ModernBookNLP (ModernBERT-large T2000) on {}...",
                    cli.modern_device
                );
                Some(ModernBookNlpQa::load(dir, &cli.modern_device)?)
            }
            None => None,
        };

        let gemini = match cli.gemini_model {
            Some(ref model) => {
                let api_key = load_gemini_api_key(cli.env_file.as_deref())?;
                Some(GeminiDialogueClient::new(api_key, model.clone(), None))
            }
            None => None,
        };

        let mut ledger = CharacterLedger::default();
        let summary = enrich_chapter_dag_abc(
            &mut dag,
            &en_text,
            &cli.chapter,
            modern.as_ref(),
            gemini.as_ref(),
            &mut ledger,
        )?;
        // Explicitly drop ModernBookNLP BEFORE loading Qwen3-TTS so VRAM never overlaps!
        drop(modern);

        println!(
            "=== Enriched {} (A+B+C) ===\n  ModernBookNLP: {} quotes ({} mapped to DAG) in {:.0} ms\n  Gemini: {} nodes updated ({} reclass narr) in {:.0} ms | tokens in={} out={} thk={}\n  Characters ({}):",
            summary.chapter,
            summary.modern_qa_quotes,
            summary.modern_qa_hints_mapped,
            summary.modern_qa_ms,
            summary.gemini_nodes_updated,
            summary.gemini_reclassified_narration,
            summary.gemini_ms,
            summary.gemini_usage.prompt_tokens,
            summary.gemini_usage.output_tokens,
            summary.gemini_usage.thoughts_tokens,
            summary.final_characters
        );
        for c in &dag.characters {
            println!(
                "    - {:<14} ({:<7}) dial={:2} | {}",
                c.id,
                format!("{:?}", c.gender_hint).to_ascii_lowercase(),
                c.dialogue_node_count,
                c.voice_design_hint.as_deref().unwrap_or("(default)")
            );
        }

        if let Some(ref out_dag) = cli.enriched_dag_out {
            if let Some(parent) = out_dag.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            std::fs::write(out_dag, serde_json::to_string_pretty(&dag)?)?;
            println!("Saved enriched DAG to {}", out_dag.display());
        }
    }

    if cli.enrich_only {
        return Ok(());
    }

    let tts_dir = cli
        .tts_model_dir
        .context("--tts-model-dir is required unless --enrich-only is set")?;
    let base_lib = match cli.voices_json {
        Some(ref path) => Some(VoiceLibrary::load(path)?),
        None => None,
    };
    let cast = build_cast_for_dag(&dag, base_lib.as_ref());

    // Save the effective cast manifest alongside the rendered chapter
    std::fs::create_dir_all(&cli.out_dir)?;
    cast.save(&cli.out_dir.join("cast_used.json"))?;

    println!(
        "\nLoading Qwen3-TTS VoiceDesign from {} on {}...",
        tts_dir.display(),
        cli.tts_device
    );
    let engine = VoiceDesignEngine::load(&ModelSource::local(tts_dir), &cli.tts_device)?;

    let render_cfg = ChapterRenderConfig {
        out_dir: cli.out_dir,
        output_wav_name: cli.out_wav_name,
        start_node: cli.start_node,
        end_node: cli.end_node,
        resume: cli.resume,
        ..ChapterRenderConfig::default()
    };

    let manifest = render_chapter_dag(&dag, &cast, &engine, &render_cfg)?;
    println!(
        "\n=== Brick #5 Chapter Render Complete ===\n  WAV: {}\n  Nodes: {} ({} cached)\n  Audio duration: {:.1}s ({:.2} min)\n  Render wall time: {:.1}s | Mean live RTF: {:.2}",
        manifest.output_wav.display(),
        manifest.total_nodes_rendered,
        manifest.cached_nodes_reused,
        manifest.total_audio_secs,
        manifest.total_audio_secs / 60.0,
        manifest.total_render_wall_secs,
        manifest.mean_live_rtf
    );

    Ok(())
}
