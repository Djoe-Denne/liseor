//! CLI to extract word-level acoustic prosody and mid-paragraph change-points from
//! a forced-aligned audiobook chapter (`wav2vec2-rs` JSON + WAV or raw f32le PCM).

use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use clap::Parser;

use audiobook_prosody::{
    analyze_chapter, load_aligned_transcript, load_pcm_f32_le, load_wav_mono_f32,
    ChangePointConfig, ProsodyConfig,
};

#[derive(Parser, Debug)]
#[command(
    name = "audiobook-prosody",
    about = "Pure-Rust acoustic prosody & change-point extraction over aligned audiobooks"
)]
struct Cli {
    /// Path to WAV or raw `.f32` (little-endian mono float PCM) audio file.
    #[arg(long)]
    audio: PathBuf,

    /// Sample rate in Hz (required when `--audio` is raw `.f32`, ignored for WAV).
    #[arg(long, default_value_t = 16_000)]
    sample_rate: u32,

    /// Leading audio offset in ms to skip before alignment timestamp `0` (e.g. LibriVox intro).
    #[arg(long, default_value_t = 0)]
    audio_offset_ms: u64,

    /// Path to `wav2vec2-rs` alignment JSON (`{ "words": [...] }`).
    #[arg(long)]
    aligned: PathBuf,

    /// Minimum change-point score threshold.
    #[arg(long, default_value_t = 2.85)]
    min_score: f32,

    /// Comparison window size in words on each side of a candidate split.
    #[arg(long, default_value_t = 7)]
    window_words: usize,

    /// Output JSON path for the full `ChapterProsodyReport`.
    #[arg(long)]
    out: Option<PathBuf>,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let t0 = Instant::now();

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

    let transcript = load_aligned_transcript(&cli.aligned)?;
    let cfg = ProsodyConfig {
        changepoint: ChangePointConfig {
            window_words: cli.window_words,
            min_score: cli.min_score,
            ..ChangePointConfig::default()
        },
        ..ProsodyConfig::default()
    };

    let offset_samples = ((cli.audio_offset_ms * sr as u64) / 1000) as usize;
    let audio_slice = &samples[offset_samples.min(samples.len())..];

    let report = analyze_chapter(audio_slice, sr, &transcript.words, cfg);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let audio_secs = report.baseline.total_duration_ms as f64 / 1000.0;
    let x_rt = if elapsed_ms > 0.0 {
        audio_secs / (elapsed_ms / 1000.0)
    } else {
        0.0
    };

    println!(
        "Analyzed {} words ({:.1}s audio) in {:.1}ms ({:.0}x RT)",
        report.baseline.word_count, audio_secs, elapsed_ms, x_rt
    );
    println!(
        "Baseline: RMS={:.1}dB (MAD={:.1}dB) | F0={:.1}Hz (MAD={:.1}st) | Rate={:.2} wps (MAD={:.2}) | Tilt={:.1}dB",
        report.baseline.median_rms_db,
        report.baseline.mad_rms_db,
        report.baseline.median_f0_hz,
        report.baseline.mad_f0_semitones,
        report.baseline.median_wps,
        report.baseline.mad_wps,
        report.baseline.median_spectral_tilt_db
    );
    println!(
        "Detected {} acoustic change-points:",
        report.change_points.len()
    );
    for (idx, cp) in report.change_points.iter().enumerate() {
        println!(
            "  [{:02}] t={:6.2}s w={:4} score={:.2} {:<19} pause={:4}ms dRMS={:+5.1}dB dRate={:+4.1}z dF0={:+4.1}st | {}",
            idx,
            cp.time_ms as f64 / 1000.0,
            cp.word_index,
            cp.score,
            format!("{:?}", cp.kind),
            cp.pause_before_ms,
            cp.delta_rms_db,
            cp.delta_rate_z,
            cp.delta_f0_st,
            cp.preview.as_deref().unwrap_or("")
        );
    }

    if let Some(ref out_path) = cli.out {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(out_path, serde_json::to_string_pretty(&report)?)?;
        println!("Wrote prosody report to {}", out_path.display());
    }

    Ok(())
}
