//! Pure-Rust `emotion2vec+ Large` ONNX Speech Emotion Recognition enricher & 3-Source
//! **Valence × Arousal (+ Dominance)** Arbitration CLI (`ser-enrich`).
//!
//! Runs `Voldorn/emotion2vec-plus-large-onnx` directly over every prosody-aligned node in a
//! `ChapterDag` JSON (or re-runs arbitration directly on an already-SER-enriched DAG with
//! `--reconcile-only`), reconciles `G_text ⊕ G_audio (Arousal) ⊕ emotion2vec+ (Valence)` with
//! optional `BookCastBible` temperament priors, prints an auditable rule-by-rule breakdown, and
//! writes the arbitrated `ChapterDag` JSON.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use audiobook_dag::{
    arbitrate_dag_emotions, ArbitrationConfig, BookCastBible, ChapterDag, SerValenceVote,
};
use audiobook_prosody::{load_pcm_f32_le, load_wav_mono_f32, Emotion2VecClassifier};
use audiobook_tts::SegmentKind;
use clap::Parser;

#[derive(Parser, Debug)]
#[command(
    name = "ser-enrich",
    about = "Enrich a ChapterDag JSON with emotion2vec+ Large ONNX SER and run 3-source Valence x Arousal arbitration"
)]
struct Cli {
    /// Input `ChapterDag` JSON (e.g. `demo_out/ch02_dag_enriched.json` or `ch02_dag_ser.json`).
    #[arg(long)]
    dag_json: PathBuf,

    /// Source English audiobook audio (`.wav` or raw 16 kHz mono `.f32` PCM). Optional with `--reconcile-only`.
    #[arg(long)]
    audio: Option<PathBuf>,

    /// Skip ONNX inference and re-run 3-source Valence x Arousal arbitration on existing `ser_emotion` scores.
    #[arg(long, default_value_t = false)]
    reconcile_only: bool,

    /// Optional whole-book `cast_vocal_sheets.json` (`BookCastBible`) for Layer 2/3 temperament priors.
    #[arg(long)]
    cast_bible: Option<PathBuf>,

    /// Optional 1-based chapter index used for Layer 3 arc temperament lookup in `--cast-bible`.
    #[arg(long)]
    chapter_index: Option<usize>,

    /// Sample rate when `--audio` is raw `.f32` PCM (ignored for `.wav`).
    #[arg(long, default_value_t = 16_000)]
    sample_rate: u32,

    /// Leading offset in ms applied to word/node timestamps (e.g. `19750` for WotW Ch2 LibriVox).
    #[arg(long, default_value_t = 0)]
    audio_offset_ms: u64,

    /// Path to `emotion2vec_plus_large.onnx` (falls back to `LISEOR_EMOTION2VEC_ONNX` env var).
    /// Optional when `--reconcile-only` is set.
    #[arg(long)]
    model_onnx: Option<PathBuf>,

    /// Execution device (`cuda` or `cpu`).
    #[arg(long, default_value = "cuda")]
    device: String,

    /// Output path for the arbitrated `ChapterDag` JSON.
    #[arg(long)]
    out_json: PathBuf,
}

fn fmt_ser_vote(vote: SerValenceVote) -> String {
    match vote {
        SerValenceVote::Unavailable => "none".to_string(),
        SerValenceVote::AbstainedOod { score } => format!("abst_ood({score:.2})"),
        SerValenceVote::AbstainedLowConf { score } => format!("abst_low({score:.2})"),
        SerValenceVote::RejectedByArousalGate { label, score } => {
            format!("rej_aro:{}({score:.2})", label.as_str())
        }
        SerValenceVote::NeutralVeto { score } => format!("neu_veto({score:.2})"),
        SerValenceVote::Expressive { label, score } => {
            format!("exp:{}({score:.2})", label.as_str())
        }
    }
}

fn main() -> Result<()> {
    let t_total = Instant::now();
    let cli = Cli::parse();

    let mut dag: ChapterDag = serde_json::from_str(
        &fs::read_to_string(&cli.dag_json)
            .with_context(|| format!("Failed to read {}", cli.dag_json.display()))?,
    )?;

    let cast_bible: Option<BookCastBible> = match &cli.cast_bible {
        Some(path) => {
            let b: BookCastBible = serde_json::from_str(
                &fs::read_to_string(path)
                    .with_context(|| format!("Failed to read {}", path.display()))?,
            )?;
            println!(
                "Loaded cast bible '{}' ({} characters)",
                b.book_title,
                b.characters.len()
            );
            Some(b)
        }
        None => None,
    };

    let prev_emotions: Vec<_> = dag.nodes.iter().map(|n| n.directive.emotion).collect();

    if !cli.reconcile_only {
        let Some(ref audio_path) = cli.audio else {
            bail!("--audio is required unless --reconcile-only is set");
        };
        let (samples, sr) = if audio_path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("wav"))
        {
            load_wav_mono_f32(audio_path)?
        } else {
            (load_pcm_f32_le(audio_path)?, cli.sample_rate)
        };
        let audio_secs = samples.len() as f64 / sr.max(1) as f64;
        println!(
            "Loaded source audio: {} ({:.1}s @ {} Hz)",
            audio_path.display(),
            audio_secs,
            sr
        );

        let model_onnx = cli.model_onnx.clone().or_else(|| {
            std::env::var_os("LISEOR_EMOTION2VEC_ONNX")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        });
        let Some(ref model_onnx) = model_onnx else {
            bail!("--model-onnx (or LISEOR_EMOTION2VEC_ONNX) is required unless --reconcile-only is set");
        };
        let t_load = Instant::now();
        let clf = Emotion2VecClassifier::load(model_onnx, &cli.device)?;
        println!(
            "Loaded emotion2vec+ Large ONNX on {} in {:.2}s",
            clf.device(),
            t_load.elapsed().as_secs_f64()
        );

        let t_inf = Instant::now();
        let mut classified = 0usize;
        let mut label_counts = BTreeMap::<&'static str, usize>::new();
        for node in &mut dag.nodes {
            let Some(ref mut pros) = node.prosody else {
                continue;
            };
            let scores = clf.classify_span_ms(
                &samples,
                sr,
                cli.audio_offset_ms,
                pros.start_ms,
                pros.end_ms,
            )?;
            pros.ser_emotion = Some(scores);
            classified += 1;
            *label_counts.entry(scores.top_label.as_str()).or_insert(0) += 1;
        }
        let inf_s = t_inf.elapsed().as_secs_f64();
        println!(
            "SER classified {classified}/{} nodes in {:.2}s ({:.1}x RT) | distribution={label_counts:?}",
            dag.nodes.len(),
            inf_s,
            audio_secs / inf_s.max(1e-6)
        );
    }

    let summary = arbitrate_dag_emotions(
        &mut dag,
        cast_bible.as_ref(),
        cli.chapter_index,
        &ArbitrationConfig::default(),
    );

    println!(
        "\n=== 3-Source Valence x Arousal Arbitration Audit ({} nodes, {} with SER) ===",
        summary.total_nodes, summary.ser_available_nodes
    );
    let mut non_neutral_or_changed = 0usize;
    for (node, &prev_emo) in dag.nodes.iter().zip(prev_emotions.iter()) {
        let Some(ref tr) = node.arbitration else {
            continue;
        };
        let changed = node.directive.emotion != prev_emo;
        let notable = changed
            || node.segment_kind == SegmentKind::Dialogue
            || node.directive.emotion != audiobook_tts::EmotionBucket::Neutral
            || tr.flagged_conflict
            || !matches!(
                tr.ser_vote,
                SerValenceVote::NeutralVeto { .. } | SerValenceVote::Unavailable
            );
        if notable {
            non_neutral_or_changed += 1;
            let conflict_tag = if tr.flagged_conflict {
                " [CONFLICT]"
            } else {
                ""
            };
            let delta_mark = if changed { "*" } else { " " };
            println!(
                " {delta_mark}N{:02} {:<4} {:<9} | {:<7} -> {:<7}({:.2}) | aro={:<4} | txt={:<10} | ser={:<19} | {:?}{conflict_tag} | {}",
                node.node_id,
                format!("{:?}", node.segment_kind).chars().take(4).collect::<String>().to_ascii_lowercase(),
                node.speaker_id,
                prev_emo.as_str(),
                node.directive.emotion.as_str(),
                node.directive.intensity,
                format!("{:?}", tr.arousal_band).chars().take(4).collect::<String>().to_ascii_lowercase(),
                format!("{:?}", tr.text_valence).chars().take(10).collect::<String>().to_ascii_lowercase(),
                fmt_ser_vote(tr.ser_vote),
                tr.rule,
                node.fr_text.chars().take(42).collect::<String>()
            );
        }
    }

    if let Some(parent) = cli.out_json.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&cli.out_json, serde_json::to_string_pretty(&dag)?)?;

    let mut sorted_rules: Vec<_> = summary.rule_counts.iter().collect();
    sorted_rules.sort_by(|a, b| b.1.cmp(a.1));
    println!("\n=== Arbitration Summary ===");
    println!(
        "  Notable/dialogue/changed nodes printed: {non_neutral_or_changed}/{} | Emotions changed vs input: {} | Conflicts flagged: {}",
        summary.total_nodes, summary.emotion_changed_nodes, summary.conflict_nodes
    );
    println!("  Rule breakdown:");
    for (rule, count) in sorted_rules {
        println!("    - {rule:?}: {count}");
    }
    println!(
        "  Total wall: {:.2}s -> saved {}",
        t_total.elapsed().as_secs_f64(),
        cli.out_json.display()
    );
    Ok(())
}
