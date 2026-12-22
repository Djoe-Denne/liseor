//! CLI building a zero-LLM-first Hierarchical Narrative DAG (`audiobook-dag`) from
//! a Triple-Source alignment report (`audiobook-align`) + optional `ECAPA-TDNN` audio
//! voice clustering over the English audiobook.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use audiobook_align::TripleAlignmentReport;
use audiobook_dag::{build_chapter_dag, DagBuildConfig, VoiceFingerprintEngine};
use audiobook_prosody::{load_pcm_f32_le, load_wav_mono_f32};
use audiobook_tts::SegmentKind;
use clap::Parser;

#[derive(Parser, Debug)]
#[command(
    name = "audiobook-dag",
    about = "Zero-LLM-first hierarchical narrative DAG builder (EN+FR rules + ECAPA-TDNN voice clustering)"
)]
struct Cli {
    /// Path to `TripleAlignmentReport` JSON produced by `audiobook-align`.
    #[arg(long)]
    triple: PathBuf,

    /// Optional English audiobook audio (WAV or raw `.f32`) for `ECAPA-TDNN` voice clustering.
    #[arg(long)]
    audio: Option<PathBuf>,

    /// Sample rate in Hz when `--audio` is raw `.f32`.
    #[arg(long, default_value_t = 16_000)]
    sample_rate: u32,

    /// Leading audio offset in ms to skip before alignment timestamp `0`.
    #[arg(long, default_value_t = 0)]
    audio_offset_ms: u64,

    /// Local directory of `Qwen3-TTS-*-Base` (mmaps ONLY `speaker_encoder.*`, ~45 MB).
    #[arg(long)]
    speaker_model_dir: Option<PathBuf>,

    /// Device specifier for `ECAPA-TDNN`: auto, cuda, cpu.
    #[arg(long, default_value = "auto")]
    device: String,

    /// Cosine similarity threshold for merging dialogue audio voice clusters.
    #[arg(long, default_value_t = 0.80)]
    cluster_threshold: f32,

    /// Output JSON path for the complete `ChapterDag`.
    #[arg(long)]
    out: Option<PathBuf>,
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    let t0 = Instant::now();

    let raw = std::fs::read_to_string(&cli.triple)
        .with_context(|| format!("Failed to read {}", cli.triple.display()))?;
    let triple: TripleAlignmentReport = serde_json::from_str(&raw)
        .with_context(|| format!("Failed to parse {}", cli.triple.display()))?;

    let loaded_audio = match &cli.audio {
        Some(path) => {
            let (samples, sr) = if path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("wav"))
            {
                load_wav_mono_f32(path)?
            } else {
                (load_pcm_f32_le(path)?, cli.sample_rate)
            };
            let off = ((cli.audio_offset_ms * sr as u64) / 1000) as usize;
            let trimmed = samples[off.min(samples.len())..].to_vec();
            Some((trimmed, sr))
        }
        None => None,
    };

    let voice_engine = match &cli.speaker_model_dir {
        Some(dir) => Some(VoiceFingerprintEngine::load(dir, &cli.device)?),
        None => None,
    };

    let audio_ref = loaded_audio.as_ref().map(|(s, sr)| (s.as_slice(), *sr));
    let cfg = DagBuildConfig {
        audio_cluster_cosine_threshold: cli.cluster_threshold,
    };

    let dag = build_chapter_dag(&triple, audio_ref, voice_engine.as_ref(), cfg)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    println!(
        "Built Hierarchical Narrative DAG in {:.0}ms | paragraphs={} nodes={} edges={}",
        elapsed_ms,
        dag.paragraphs.len(),
        dag.nodes.len(),
        dag.edges.len()
    );
    println!(
        "Segment breakdown: narration={} dialogue={} attribution={} monologue={} free_indirect={}",
        dag.stats.narration_nodes,
        dag.stats.dialogue_nodes,
        dag.stats.attribution_nodes,
        dag.stats.internal_monologue_nodes,
        dag.stats.free_indirect_nodes
    );
    println!(
        "0-LLM Coverage: dialogue_attributed={}/{} ({:.1}%) | total_resolved_no_llm={}/{} ({:.1}%) | surgical_llm_queue={} ({:.1}%)",
        dag.stats.dialogue_attributed_without_llm,
        dag.stats.dialogue_nodes,
        dag.stats.dialogue_attribution_pct,
        dag.stats.total_resolved_without_llm,
        dag.stats.total_nodes,
        dag.stats.total_resolved_without_llm_pct,
        dag.stats.llm_escalation_count,
        dag.stats.llm_escalation_pct
    );

    println!("\nDiscovered Characters ({}):", dag.characters.len());
    for c in &dag.characters {
        println!(
            "  {:<12} name={:<12} gender={:<7} mentions={:2} dialogue_lines={:2} audio_clusters={:?}",
            c.id,
            c.canonical_name,
            format!("{:?}", c.gender_hint),
            c.mention_count,
            c.dialogue_node_count,
            c.audio_cluster_votes
        );
    }

    if !dag.audio_clusters.is_empty() {
        println!(
            "\nECAPA-TDNN Audio Voice Clusters ({}):",
            dag.audio_clusters.len()
        );
        for cl in &dag.audio_clusters {
            println!(
                "  cluster #{:02} nodes={:?} mean_narr_sim={:.3} dominant_text_speaker={}",
                cl.cluster_id,
                cl.node_ids,
                cl.mean_narrator_similarity,
                cl.dominant_text_speaker.as_deref().unwrap_or("-")
            );
        }
    }

    println!("\nAll Dialogue & Attribution Nodes:");
    for n in &dag.nodes {
        if matches!(
            n.segment_kind,
            SegmentKind::Dialogue | SegmentKind::Attribution | SegmentKind::InternalMonologue
        ) {
            let addr = n
                .addressee_id
                .as_deref()
                .map(|a| format!(" -> {a}"))
                .unwrap_or_default();
            let cl_str = match (n.audio_voice_cluster, n.narrator_voice_similarity) {
                (Some(c), Some(s)) => format!(" cl=#{c}(nsim={s:.2})"),
                _ => String::new(),
            };
            let esc = if n.needs_llm_escalation {
                format!(" [ESCALATE:{:?}]", n.escalation_reasons)
            } else {
                String::new()
            };
            println!(
                "  n{:03} [p{:02}] {:<11} {:<10}{:<13} ({:<21} {:.2}){cl_str} emo={:<7} pace={:<6}{esc}\n        FR: {}",
                n.node_id,
                n.paragraph_id,
                format!("{:?}", n.segment_kind),
                n.speaker_id,
                addr,
                format!("{:?}", n.attribution_source),
                n.attribution_confidence,
                n.directive.emotion.as_str(),
                format!("{:?}", n.directive.pacing),
                n.fr_text
            );
        }
    }

    let escalated: Vec<_> = dag
        .nodes
        .iter()
        .filter(|n| n.needs_llm_escalation)
        .collect();
    println!(
        "\nSurgical Layer-C LLM Escalation Queue ({} nodes):",
        escalated.len()
    );
    for n in escalated {
        println!(
            "  n{:03} [p{:02}] {:<9} spk={:<10} reasons={:?} | FR: {}",
            n.node_id,
            n.paragraph_id,
            format!("{:?}", n.segment_kind),
            n.speaker_id,
            n.escalation_reasons,
            n.fr_text
        );
    }

    if let Some(ref out_path) = cli.out {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(out_path, serde_json::to_string_pretty(&dag)?)?;
        println!("\nWrote ChapterDag JSON to {}", out_path.display());
    }

    Ok(())
}
