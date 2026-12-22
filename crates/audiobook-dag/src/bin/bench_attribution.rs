//! Head-to-head attribution benchmark CLI:
//! Compares on identical novel chapters (EN + FR):
//!   1. Fixed Deterministic Layer-A Parser (0 LLM, 0 VRAM),
//!   2. Pure-Rust `ModernBookNLP` (`ModernBERT-large` T2000, Candle GPU/CPU),
//!   3. Pure-Rust Surgical Gemini Dialogue-Only (`ureq` Structured JSON + persistent `CharacterLedger`).

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use audiobook_align::{
    align_bitext, project_bitext_only, segment_sentences, AlignConfig, MultilingualEmbedder,
    SpanEmbeddingBank,
};
use audiobook_dag::gemini::{
    load_gemini_api_key, CharacterLedger, GeminiChapterReport, GeminiDialogueClient, GeminiUsage,
};
use audiobook_dag::modern_qa::{ModernBookNlpQa, ModernQaChapterReport};
use audiobook_dag::{build_chapter_dag, AttributionSource, ChapterDag, DagBuildConfig};
use audiobook_tts::SegmentKind;
use clap::Parser;
use serde::Serialize;

#[derive(Parser, Debug)]
#[command(
    name = "bench-attribution",
    about = "Head-to-head benchmark: Deterministic #1 vs Pure-Rust ModernBookNLP (ModernBERT-large) vs Surgical Gemini"
)]
struct Cli {
    /// Directory containing `chNN_en.txt` and `chNN_fr.txt`.
    #[arg(long)]
    chapters_dir: PathBuf,

    /// Comma-separated chapter stems (e.g. `ch02,ch07,ch13,ch16,ch21,ch24`) or `all`.
    #[arg(long, default_value = "ch02,ch07,ch13,ch16,ch21,ch24")]
    chapters: String,

    /// Local directory containing `LaBSE` weights for EN-FR bitext alignment.
    #[arg(long)]
    labse_dir: PathBuf,

    /// Optional local directory containing `ModernBERT_T2000.safetensors`, `config.json`, `tokenizer.json`.
    #[arg(long)]
    modern_qa_dir: Option<PathBuf>,

    /// Optional Gemini model ID (e.g. `gemini-2.5-flash` or `gemini-2.5-flash-lite`).
    #[arg(long)]
    gemini_model: Option<String>,

    /// Optional `.env.local` path containing `GEMINI_API_KEY`.
    #[arg(long)]
    env_file: Option<PathBuf>,

    /// Optional Gemini `thinkingBudget` (e.g. 0 to disable thinking overhead on 2.5-flash).
    #[arg(long)]
    thinking_budget: Option<i32>,

    /// Device for LaBSE (`cuda` or `cpu`).
    #[arg(long, default_value = "cuda")]
    labse_device: String,

    /// Device for ModernBookNLP (`cuda` or `cpu`).
    #[arg(long, default_value = "cuda")]
    modern_device: String,

    /// Output JSON path for complete side-by-side results.
    #[arg(long)]
    out: PathBuf,
}

#[derive(Debug, Serialize)]
struct ChapterBenchEntry {
    chapter: String,
    en_sentences: usize,
    fr_sentences: usize,
    dag: ChapterDag,
    modern_qa: Option<ModernQaChapterReport>,
    gemini: Option<GeminiChapterReport>,
}

#[derive(Debug, Serialize)]
struct FullBenchReport {
    chapters_tested: Vec<String>,
    modern_qa_load_ms: Option<f64>,
    gemini_model: Option<String>,
    gemini_total_usage: GeminiUsage,
    gemini_ledger: CharacterLedger,
    entries: Vec<ChapterBenchEntry>,
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .init();

    let cli = Cli::parse();
    let pairs = discover_chapters(&cli.chapters_dir, &cli.chapters)?;
    anyhow::ensure!(!pairs.is_empty(), "No matching chapters found");

    println!(
        "=== Stage 1: LaBSE Bitext Alignment + Fixed Deterministic #1 DAG ({} chapters) ===",
        pairs.len()
    );
    let t_labse = Instant::now();
    let embedder = MultilingualEmbedder::load(&cli.labse_dir, &cli.labse_device)?;
    let mut aligned_chapters: Vec<(String, String, usize, usize, ChapterDag)> = Vec::new();

    for (chap, en_path, fr_path) in &pairs {
        let en_text = std::fs::read_to_string(en_path)?;
        let fr_text = std::fs::read_to_string(fr_path)?;
        let en_sents = segment_sentences(&en_text);
        let fr_sents = segment_sentences(&fr_text);
        let en_bank = SpanEmbeddingBank::build(&en_sents, &embedder)?;
        let fr_bank = SpanEmbeddingBank::build(&fr_sents, &embedder)?;
        let beads = align_bitext(
            &en_sents,
            &fr_sents,
            &en_bank,
            &fr_bank,
            AlignConfig::default(),
        );
        let triple = project_bitext_only(&en_sents, &fr_sents, &beads);
        let dag = build_chapter_dag(&triple, None, None, DagBuildConfig::default())?;

        let unresolved = dag
            .nodes
            .iter()
            .filter(|n| {
                n.segment_kind == SegmentKind::Dialogue
                    && n.attribution_source == AttributionSource::Unresolved
            })
            .count();
        println!(
            "  {:<6} nodes={:3} narr={:3} dial={:3} attr={:2} det_attr={:5.1}% unres={:2} chars={:2}",
            chap,
            dag.stats.total_nodes,
            dag.stats.narration_nodes,
            dag.stats.dialogue_nodes,
            dag.stats.attribution_nodes,
            dag.stats.dialogue_attribution_pct,
            unresolved,
            dag.stats.characters_discovered
        );
        aligned_chapters.push((chap.clone(), en_text, en_sents.len(), fr_sents.len(), dag));
    }
    // Explicitly drop LaBSE BEFORE loading ModernBERT-large so peak VRAM never overlaps!
    drop(embedder);
    println!(
        "Stage 1 done in {:.2}s (LaBSE dropped from VRAM).\n",
        t_labse.elapsed().as_secs_f64()
    );

    // Stage 2: Optional Pure-Rust ModernBookNLP (ModernBERT-large T2000)
    let mut modern_reports: HashMap<String, ModernQaChapterReport> = HashMap::new();
    let mut modern_load_ms: Option<f64> = None;

    if let Some(ref mq_dir) = cli.modern_qa_dir {
        println!(
            "=== Stage 2: Pure-Rust ModernBookNLP (ModernBERT-large T2000, device={}) ===",
            cli.modern_device
        );
        let t_load = Instant::now();
        let qa = ModernBookNlpQa::load(mq_dir, &cli.modern_device)?;
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        modern_load_ms = Some(load_ms);
        println!("  Loaded ModernBERT_T2000 in {:.0} ms", load_ms);

        for (chap, en_text, _, _, _) in &aligned_chapters {
            let rep = qa.attribute_chapter(en_text)?;
            let pron_hits = rep
                .predictions
                .iter()
                .filter(|p| {
                    p.raw_best_kind == Some(audiobook_dag::modern_qa::MentionKind::ThirdPronoun)
                })
                .count();
            let first_p = rep
                .predictions
                .iter()
                .filter(|p| {
                    p.raw_best_kind == Some(audiobook_dag::modern_qa::MentionKind::FirstPerson)
                })
                .count();
            let nom_prop = rep
                .predictions
                .iter()
                .filter(|p| {
                    matches!(
                        p.raw_best_kind,
                        Some(audiobook_dag::modern_qa::MentionKind::Proper)
                            | Some(audiobook_dag::modern_qa::MentionKind::Nominal)
                    )
                })
                .count();
            let avg_conf = if rep.predictions.is_empty() {
                0.0
            } else {
                rep.predictions.iter().map(|p| p.raw_best_prob).sum::<f32>()
                    / rep.predictions.len() as f32
            };
            println!(
                "  {:<6} quotes={:3} mentions={:3} win={:2} time={:6.0}ms | raw_top: prop/nom={:3} I={:2} 3p_pron={:3} avg_p={:.3}",
                chap,
                rep.quote_count,
                rep.mention_count,
                rep.window_count,
                rep.elapsed_ms,
                nom_prop,
                first_p,
                pron_hits,
                avg_conf
            );
            modern_reports.insert(chap.clone(), rep);
        }
        drop(qa);
        println!();
    }

    // Stage 3: Optional Surgical Gemini Dialogue-Only
    let mut gemini_reports: HashMap<String, GeminiChapterReport> = HashMap::new();
    let mut ledger = CharacterLedger::default();
    let mut total_usage = GeminiUsage::default();

    if let Some(ref model) = cli.gemini_model {
        println!("=== Stage 3: Pure-Rust Surgical Gemini Dialogue-Only (model={model}) ===");
        let api_key = load_gemini_api_key(cli.env_file.as_deref())?;
        let client = GeminiDialogueClient::new(api_key, model.clone(), cli.thinking_budget);

        for (chap, _, _, _, dag) in &aligned_chapters {
            let hints = modern_reports
                .get(chap)
                .map(|mq| audiobook_dag::enrich::map_modern_qa_hints(dag, mq));
            let rep = client.annotate_chapter_dialogue(chap, dag, &mut ledger, hints.as_ref())?;
            total_usage.prompt_tokens += rep.usage.prompt_tokens;
            total_usage.output_tokens += rep.usage.output_tokens;
            total_usage.thoughts_tokens += rep.usage.thoughts_tokens;
            total_usage.total_tokens += rep.usage.total_tokens;

            println!(
                "  {:<6} targets={:3}/{:3} ctx={:3} calls={} time={:6.0}ms | in={:5} out={:4} thk={:4} | attrs={:3} ledger_chars={:2}",
                chap,
                rep.target_dialogue_nodes,
                rep.total_chapter_nodes,
                rep.context_nodes_sent,
                rep.api_calls,
                rep.elapsed_ms,
                rep.usage.prompt_tokens,
                rep.usage.output_tokens,
                rep.usage.thoughts_tokens,
                rep.attributions.len(),
                ledger.characters.len()
            );
            gemini_reports.insert(chap.clone(), rep);
        }
        println!(
            "\n  Gemini TOTAL usage: prompt={} output={} thoughts={} total={} | Ledger characters: {}",
            total_usage.prompt_tokens,
            total_usage.output_tokens,
            total_usage.thoughts_tokens,
            total_usage.total_tokens,
            ledger.characters.len()
        );
        for ch in ledger.characters.values() {
            println!(
                "    - {:<18} ({:<6}) {} | Voice: {}",
                ch.id, ch.gender, ch.canonical_name, ch.voice_design_fr
            );
        }
    }

    let entries: Vec<ChapterBenchEntry> = aligned_chapters
        .into_iter()
        .map(|(chap, _, en_s, fr_s, dag)| ChapterBenchEntry {
            modern_qa: modern_reports.remove(&chap),
            gemini: gemini_reports.remove(&chap),
            chapter: chap,
            en_sentences: en_s,
            fr_sentences: fr_s,
            dag,
        })
        .collect();

    let report = FullBenchReport {
        chapters_tested: entries.iter().map(|e| e.chapter.clone()).collect(),
        modern_qa_load_ms: modern_load_ms,
        gemini_model: cli.gemini_model.clone(),
        gemini_total_usage: total_usage,
        gemini_ledger: ledger,
        entries,
    };

    if let Some(parent) = cli.out.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    std::fs::write(&cli.out, serde_json::to_string_pretty(&report)?)?;
    println!("\nWrote benchmark report to {}", cli.out.display());
    Ok(())
}

fn discover_chapters(dir: &PathBuf, spec: &str) -> Result<Vec<(String, PathBuf, PathBuf)>> {
    let want_all = spec.trim().eq_ignore_ascii_case("all");
    let wanted: Vec<String> = spec
        .split(',')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();

    let mut pairs = Vec::new();
    for entry in std::fs::read_dir(dir)
        .with_context(|| format!("Failed to read chapters dir {}", dir.display()))?
    {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().to_string();
        if let Some(stem) = name.strip_suffix("_en.txt") {
            let low = stem.to_ascii_lowercase();
            if want_all || wanted.contains(&low) {
                let fr_path = dir.join(format!("{stem}_fr.txt"));
                if fr_path.exists() {
                    pairs.push((stem.to_string(), entry.path(), fr_path));
                }
            }
        }
    }
    pairs.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(pairs)
}
