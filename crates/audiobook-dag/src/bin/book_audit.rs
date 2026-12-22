//! Full-book stress test & audit CLI: runs `LaBSE` bitext alignment + zero-LLM deterministic
//! `audiobook-dag` across every chapter in a directory (`ch01_en.txt` / `ch01_fr.txt`, ...)
//! and emits an unfiltered diagnostic report to uncover real-world failure modes.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use audiobook_align::{
    align_bitext, project_bitext_only, segment_sentences, AlignConfig, MultilingualEmbedder,
    SpanEmbeddingBank,
};
use audiobook_dag::{build_chapter_dag, AttributionSource, ChapterDag, DagBuildConfig};
use audiobook_tts::SegmentKind;
use clap::Parser;
use serde::Serialize;

#[derive(Parser, Debug)]
#[command(
    name = "book-audit",
    about = "Stress-test LaBSE bitext alignment + zero-LLM DAG across an entire novel"
)]
struct Cli {
    /// Directory containing `chNN_en.txt` and `chNN_fr.txt` chapter files.
    #[arg(long)]
    chapters_dir: PathBuf,

    /// Local directory containing `LaBSE` or `multilingual-e5` safetensors + `tokenizer.json`.
    #[arg(long)]
    model_dir: PathBuf,

    /// Device specifier: auto, cuda, cpu.
    #[arg(long, default_value = "cuda")]
    device: String,

    /// Output JSON path saving every chapter's full DAG and audit stats.
    #[arg(long)]
    out: Option<PathBuf>,
}

#[derive(Debug, Serialize)]
struct ChapterAuditEntry {
    chapter: String,
    en_sentences: usize,
    fr_sentences: usize,
    beads: usize,
    sim_median: f32,
    sim_min: f32,
    low_sim_beads: usize,
    dag: ChapterDag,
}

#[derive(Debug, Serialize)]
struct FullBookAudit {
    chapter_count: usize,
    total_en_sentences: usize,
    total_fr_sentences: usize,
    total_beads: usize,
    total_nodes: usize,
    total_narration: usize,
    total_dialogue: usize,
    total_attribution: usize,
    total_monologue: usize,
    dialogue_attributed_no_llm: usize,
    dialogue_unresolved: usize,
    total_escalated: usize,
    attribution_rule_histogram: BTreeMap<String, usize>,
    book_characters: BTreeMap<String, (usize, usize)>,
    chapters: Vec<ChapterAuditEntry>,
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .init();

    let cli = Cli::parse();
    let t_start = Instant::now();

    // Discover sorted `chNN_en.txt` pairs
    let mut pairs: Vec<(String, PathBuf, PathBuf)> = Vec::new();
    for entry in std::fs::read_dir(&cli.chapters_dir)
        .with_context(|| format!("Failed to read {}", cli.chapters_dir.display()))?
    {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().to_string();
        if let Some(stem) = name.strip_suffix("_en.txt") {
            let fr_path = cli.chapters_dir.join(format!("{stem}_fr.txt"));
            if fr_path.exists() {
                pairs.push((stem.to_string(), entry.path(), fr_path));
            }
        }
    }
    pairs.sort_by(|a, b| a.0.cmp(&b.0));
    anyhow::ensure!(
        !pairs.is_empty(),
        "No chNN_en.txt / chNN_fr.txt pairs found in {}",
        cli.chapters_dir.display()
    );

    let t_load = Instant::now();
    let embedder = MultilingualEmbedder::load(&cli.model_dir, &cli.device)?;
    println!(
        "Loaded embedder in {:.0}ms. Auditing {} chapters...",
        t_load.elapsed().as_secs_f64() * 1000.0,
        pairs.len()
    );

    let mut chapters = Vec::with_capacity(pairs.len());
    let mut total_en = 0usize;
    let mut total_fr = 0usize;
    let mut total_beads = 0usize;
    let mut total_nodes = 0usize;
    let mut total_narr = 0usize;
    let mut total_dial = 0usize;
    let mut total_attr = 0usize;
    let mut total_mono = 0usize;
    let mut dial_resolved = 0usize;
    let mut dial_unresolved = 0usize;
    let mut total_escalated = 0usize;
    let mut rule_hist: BTreeMap<String, usize> = BTreeMap::new();
    let mut book_chars: BTreeMap<String, (usize, usize)> = BTreeMap::new(); // id -> (mentions, dialogue_lines)

    println!(
        "{:<6} {:>4} {:>4} {:>4} {:>6} {:>6} {:>4} | {:>4} {:>4} {:>4} {:>6} {:>4}",
        "Chap",
        "EN",
        "FR",
        "Bead",
        "MedSim",
        "MinSim",
        "<.50",
        "Node",
        "Dial",
        "Attr",
        "DAttr%",
        "Esc"
    );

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
        let low_sim_beads = beads
            .iter()
            .filter(|b| {
                !b.en_sentence_indices.is_empty()
                    && !b.fr_sentence_indices.is_empty()
                    && b.similarity < 0.50
            })
            .count();

        let triple = project_bitext_only(&en_sents, &fr_sents, &beads);
        let dag = build_chapter_dag(&triple, None, None, DagBuildConfig::default())?;

        total_en += en_sents.len();
        total_fr += fr_sents.len();
        total_beads += beads.len();
        total_nodes += dag.stats.total_nodes;
        total_narr += dag.stats.narration_nodes;
        total_dial += dag.stats.dialogue_nodes;
        total_attr += dag.stats.attribution_nodes;
        total_mono += dag.stats.internal_monologue_nodes;
        dial_resolved += dag.stats.dialogue_attributed_without_llm;
        total_escalated += dag.stats.llm_escalation_count;

        for n in &dag.nodes {
            if n.segment_kind == SegmentKind::Dialogue {
                let key = format!("{:?}", n.attribution_source);
                *rule_hist.entry(key).or_insert(0) += 1;
                if n.attribution_source == AttributionSource::Unresolved {
                    dial_unresolved += 1;
                }
            }
        }
        for c in &dag.characters {
            if c.id == "narrator" {
                continue;
            }
            let entry = book_chars.entry(c.id.clone()).or_insert((0, 0));
            entry.0 += c.mention_count;
            entry.1 += c.dialogue_node_count;
        }

        println!(
            "{:<6} {:>4} {:>4} {:>4} {:>6.3} {:>6.3} {:>4} | {:>4} {:>4} {:>4} {:>5.1}% {:>4}",
            chap,
            en_sents.len(),
            fr_sents.len(),
            beads.len(),
            triple.median_similarity,
            triple.min_similarity,
            low_sim_beads,
            dag.stats.total_nodes,
            dag.stats.dialogue_nodes,
            dag.stats.attribution_nodes,
            dag.stats.dialogue_attribution_pct,
            dag.stats.llm_escalation_count
        );

        chapters.push(ChapterAuditEntry {
            chapter: chap.clone(),
            en_sentences: en_sents.len(),
            fr_sentences: fr_sents.len(),
            beads: beads.len(),
            sim_median: triple.median_similarity,
            sim_min: triple.min_similarity,
            low_sim_beads,
            dag,
        });
    }

    let elapsed_s = t_start.elapsed().as_secs_f64();
    println!(
        "\n=== FULL BOOK SUMMARY ({} chapters in {:.2}s) ===",
        chapters.len(),
        elapsed_s
    );
    println!(
        "Sentences: EN={} FR={} | Beads={} | Nodes={} (Narration={} Dialogue={} Attribution={} Monologue={})",
        total_en, total_fr, total_beads, total_nodes, total_narr, total_dial, total_attr, total_mono
    );
    println!(
        "Dialogue rules: {:?} | Attributed_0LLM={}/{} ({:.1}%) | Unresolved={} | Escalated={}/{} ({:.1}%)",
        rule_hist,
        dial_resolved,
        total_dial,
        if total_dial > 0 { 100.0 * dial_resolved as f32 / total_dial as f32 } else { 100.0 },
        dial_unresolved,
        total_escalated,
        total_nodes,
        if total_nodes > 0 { 100.0 * total_escalated as f32 / total_nodes as f32 } else { 0.0 }
    );

    // Top 30 discovered character IDs sorted by dialogue_lines + mentions
    let mut ranked: Vec<(&String, &(usize, usize))> = book_chars.iter().collect();
    ranked.sort_by(|a, b| (b.1 .1 * 10 + b.1 .0).cmp(&(a.1 .1 * 10 + a.1 .0)));
    println!(
        "\nDiscovered non-narrator entities ({} total, top 30):",
        ranked.len()
    );
    for (id, (mentions, dial)) in ranked.iter().take(30) {
        println!(
            "  {:<22} mentions={:4} dialogue_lines={:3}",
            id, mentions, dial
        );
    }

    if let Some(ref out_path) = cli.out {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let audit = FullBookAudit {
            chapter_count: chapters.len(),
            total_en_sentences: total_en,
            total_fr_sentences: total_fr,
            total_beads,
            total_nodes,
            total_narration: total_narr,
            total_dialogue: total_dial,
            total_attribution: total_attr,
            total_monologue: total_mono,
            dialogue_attributed_no_llm: dial_resolved,
            dialogue_unresolved: dial_unresolved,
            total_escalated,
            attribution_rule_histogram: rule_hist,
            book_characters: book_chars,
            chapters,
        };
        std::fs::write(out_path, serde_json::to_string_pretty(&audit)?)?;
        println!("\nWrote full-book audit JSON to {}", out_path.display());
    }

    Ok(())
}
