//! CLI running full pure-Rust Triple-Source alignment on a chapter:
//! `Ebook EN` + `Ebook FR` + `Audiobook EN` (`wav2vec2-rs` JSON + audio) -> projected French
//! `DeliveryUnit`s with exact timestamps, bitext similarity, prosodic z-scores, and mid-sentence
//! acoustic change-point splits.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use clap::Parser;

use audiobook_align::{
    align_bitext, project_triple_source, segment_sentences, AlignConfig, MultilingualEmbedder,
    SpanEmbeddingBank,
};
use audiobook_prosody::{
    analyze_chapter, load_aligned_transcript, load_pcm_f32_le, load_wav_mono_f32, ProsodyConfig,
};

#[derive(Parser, Debug)]
#[command(
    name = "audiobook-align",
    about = "Pure-Rust Triple-Source EN-FR bitext + audiobook prosody aligner"
)]
struct Cli {
    /// Path to English chapter plain text (exact file fed to `wav2vec2-rs`).
    #[arg(long)]
    en: PathBuf,

    /// Path to French chapter plain text (published translation).
    #[arg(long)]
    fr: PathBuf,

    /// Path to `wav2vec2-rs` alignment JSON for the English chapter.
    #[arg(long)]
    aligned: PathBuf,

    /// Path to English chapter audio (WAV or raw `.f32` mono little-endian PCM).
    #[arg(long)]
    audio: PathBuf,

    /// Sample rate in Hz when `--audio` is raw `.f32` PCM.
    #[arg(long, default_value_t = 16_000)]
    sample_rate: u32,

    /// Leading audio offset in ms to skip before alignment timestamp `0` (e.g. LibriVox intro).
    #[arg(long, default_value_t = 0)]
    audio_offset_ms: u64,

    /// Local directory containing `LaBSE` or `multilingual-e5` safetensors + `tokenizer.json`.
    #[arg(long)]
    model_dir: PathBuf,

    /// Device specifier: auto, cuda, cpu.
    #[arg(long, default_value = "auto")]
    device: String,

    /// Output JSON path for the `TripleAlignmentReport`.
    #[arg(long)]
    out: Option<PathBuf>,

    /// Number of sample aligned units to print for visual inspection.
    #[arg(long, default_value_t = 12)]
    preview: usize,
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    let t_total = Instant::now();

    let en_text = std::fs::read_to_string(&cli.en)
        .with_context(|| format!("Failed to read {}", cli.en.display()))?;
    let fr_text = std::fs::read_to_string(&cli.fr)
        .with_context(|| format!("Failed to read {}", cli.fr.display()))?;

    let en_sents = segment_sentences(&en_text);
    let fr_sents = segment_sentences(&fr_text);
    println!(
        "Segmented {} EN sentences, {} FR sentences",
        en_sents.len(),
        fr_sents.len()
    );

    // 1. Acoustic prosody + change-point detection (CPU, 0 VRAM)
    let t_pros = Instant::now();
    let (samples, sr) = if cli
        .audio
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("wav"))
    {
        load_wav_mono_f32(&cli.audio)?
    } else {
        (load_pcm_f32_le(&cli.audio)?, cli.sample_rate)
    };
    let offset_samples = ((cli.audio_offset_ms * sr as u64) / 1000) as usize;
    let audio_slice = &samples[offset_samples.min(samples.len())..];
    let aligned = load_aligned_transcript(&cli.aligned)?;
    let prosody = analyze_chapter(audio_slice, sr, &aligned.words, ProsodyConfig::default());
    println!(
        "Prosody analyzed {} words ({} change-points) in {:.0}ms",
        prosody.words.len(),
        prosody.change_points.len(),
        t_pros.elapsed().as_secs_f64() * 1000.0
    );

    // 2. Multilingual embeddings + DP bitext alignment
    let t_emb = Instant::now();
    let embedder = MultilingualEmbedder::load(&cli.model_dir, &cli.device)?;
    let en_bank = SpanEmbeddingBank::build(&en_sents, &embedder)?;
    let fr_bank = SpanEmbeddingBank::build(&fr_sents, &embedder)?;
    let beads = align_bitext(
        &en_sents,
        &fr_sents,
        &en_bank,
        &fr_bank,
        AlignConfig::default(),
    );
    println!(
        "Bitext aligned into {} beads in {:.0}ms",
        beads.len(),
        t_emb.elapsed().as_secs_f64() * 1000.0
    );

    // 3. Triple-Source projection + mid-sentence change-point splitting
    let report = project_triple_source(&en_text, &en_sents, &fr_sents, &beads, &prosody);
    println!(
        "Triple-Source OK in {:.0}ms | units={} (cp_splits={}) | sim median={:.3} min={:.3} | unmapped={}",
        t_total.elapsed().as_secs_f64() * 1000.0,
        report.unit_count,
        report.changepoint_splits,
        report.median_similarity,
        report.min_similarity,
        report.unmapped_audio_beads
    );

    // Bead type histogram
    let mut counts: std::collections::BTreeMap<&str, usize> = std::collections::BTreeMap::new();
    for b in &beads {
        *counts.entry(b.bead_type.as_str()).or_insert(0) += 1;
    }
    println!("Bead types: {:?}", counts);

    println!(
        "\nSample projected units (first {} + all change-point splits):",
        cli.preview
    );
    for u in &report.units {
        if u.unit_index < cli.preview || u.split_from_changepoint || u.bitext_similarity < 0.55 {
            let tag = if u.split_from_changepoint {
                " [CP-SPLIT]"
            } else {
                ""
            };
            let pros_str = match &u.prosody {
                Some(p) => format!(
                    "[{:5.1}s..{:5.1}s] {:<6} {:<8} zRMS={:+4.1} zRate={:+4.1} F0={}",
                    p.start_ms as f64 / 1000.0,
                    p.end_ms as f64 / 1000.0,
                    format!("{:?}", p.pacing_hint),
                    format!("{:?}", p.energy_hint),
                    p.z_rms,
                    p.z_rate,
                    p.f0_median_hz
                        .map(|f| format!("{f:.0}Hz"))
                        .unwrap_or_else(|| "-".into())
                ),
                None => "[no audio]".to_string(),
            };
            println!(
                "  #{:03} ({:<3} sim={:.3}){tag} {pros_str}\n       EN: {}\n       FR: {}",
                u.unit_index,
                u.bead_type,
                u.bitext_similarity,
                truncate(&u.en_text, 100),
                truncate(&u.fr_text, 100)
            );
        }
    }

    if let Some(ref out_path) = cli.out {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(out_path, serde_json::to_string_pretty(&report)?)?;
        println!("\nWrote triple-alignment report to {}", out_path.display());
    }

    Ok(())
}

fn truncate(s: &str, max_chars: usize) -> String {
    let mut chars = s.chars();
    let taken: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{taken}...")
    } else {
        taken
    }
}
