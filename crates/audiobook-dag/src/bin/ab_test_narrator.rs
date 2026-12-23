//! Single-Narrator A/B/C Test Harness CLI:
//! Exports identical fused single-narrator blocks (`blocks.json`), then runs:
//! - Engine A: `Qwen3-TTS-12Hz-1.7B-Base` ICL (100% Pure Rust Candle CUDA, open-source deep male voice)
//! - Engine C: `Gemini TTS` (`gemini-3.8-flash-tts`, 100% Pure Rust `ureq`, deep male voice `Charon`)
//!
//! (Engine B `Chatterbox Multilingual` consumes the exact same exported `blocks.json`!)

use std::collections::HashMap;
use std::path::PathBuf;

use anyhow::{Context, Result};
use audiobook_dag::gemini::load_gemini_api_key;
use audiobook_dag::gemini_tts::GeminiTtsClient;
use audiobook_dag::reconcile::{smooth_dag_emotions, SmoothingConfig};
use audiobook_dag::render::{
    apply_ml_micropauses_to_blocks, attach_cast_vocal_cues, build_single_narrator_blocks,
    render_single_narrator_clone,
};
use audiobook_dag::{
    arbitrate_dag_emotions, ArbitrationConfig, BookCastBible, ChapterDag, MicroPauseConfig,
};
use audiobook_prosody::{ensure_rhythm_baseline, summarize_word_span, ChapterProsodyReport};
use audiobook_tts::{
    EmotionBucket, ModelSource, PersonaVoiceSpec, QuantizeMode, VoiceAnchorClip, VoiceCloneEngine,
};
use clap::Parser;

#[derive(Parser, Debug)]
#[command(
    name = "ab-test-narrator",
    about = "Single-narrator fused-block A/C renderer (Qwen3-TTS Base ICL + Gemini TTS) + blocks export for B (Chatterbox)"
)]
struct Cli {
    /// Enriched ChapterDag JSON (e.g. `demo_out/ch02_dag_enriched.json`).
    #[arg(long)]
    dag_json: PathBuf,

    /// Optional `ch*_prosody.json` (`ChapterProsodyReport`) to refresh rich English rhythm &
    /// dynamic features (`art_rate_ratio`, `internal_pauses`, `f0_p90`, `rms_p90`) in-place
    /// on every DAG node without re-running LLM enrichment.
    #[arg(long)]
    prosody_json: Option<PathBuf>,

    /// Inclusive first node_id (default 35 for Ch2 climax scene).
    #[arg(long, default_value_t = 35)]
    start_node: usize,

    /// Inclusive last node_id (default 67 for Ch2 climax scene).
    #[arg(long, default_value_t = 67)]
    end_node: usize,

    /// Output directory for `blocks.json`, `A_qwen3_base_icl.wav`, `C_gemini_tts.wav`.
    #[arg(long, default_value = "demo_out/ab_test")]
    out_dir: PathBuf,

    /// Run Engine A (`Qwen3-TTS-12Hz-1.7B-Base` ICL) if `--base-model-dir` is provided.
    #[arg(long)]
    base_model_dir: Option<PathBuf>,

    /// Primary neutral reference WAV of the deep French male narrator (for Engine A).
    #[arg(long)]
    ref_neutral_wav: Option<PathBuf>,

    /// Exact French transcript of `--ref-neutral-wav`.
    #[arg(long)]
    ref_neutral_text: Option<String>,

    /// Optional tense/dramatic reference WAV of the SAME narrator.
    #[arg(long)]
    ref_tense_wav: Option<PathBuf>,

    #[arg(long)]
    ref_tense_text: Option<String>,

    /// Optional fear/urgent reference WAV of the SAME narrator.
    #[arg(long)]
    ref_fear_wav: Option<PathBuf>,

    #[arg(long)]
    ref_fear_text: Option<String>,

    /// Output WAV filename for Engine A inside `--out-dir` (default `A_qwen3_base_icl.wav`).
    #[arg(long, default_value = "A_qwen3_base_icl.wav")]
    a_out_wav_name: String,

    /// Cache subdirectory for Engine A block WAVs inside `--out-dir` (default `blocks_a`).
    #[arg(long, default_value = "blocks_a")]
    a_clips_subdir: String,

    /// Load an existing local emotion anchor bank directory (`neutral/ominous/tense/fear/whisper/warm/sad.wav`)
    /// directly from disk with ZERO cloud API calls.
    #[arg(long)]
    anchors_dir: Option<PathBuf>,

    /// Bootstrap a 5-emotion acted anchor bank (`neutral/tense/fear/whisper/warm`) from Gemini TTS
    /// (`--gemini-voice`) into this directory, then automatically feed those 5 acted anchors into
    /// local Engine A (`Qwen3-TTS-12Hz-1.7B-Base` ICL) for Test A2!
    #[arg(long)]
    bootstrap_acted_anchors_dir: Option<PathBuf>,

    /// Run Engine C (`Gemini TTS`) if `--gemini-tts-model` is provided (unless `--anchors-only`).
    #[arg(long)]
    gemini_tts_model: Option<String>,

    /// Skip full Engine C scene render when `--gemini-tts-model` is only used to bootstrap anchors.
    #[arg(long, default_value_t = false)]
    skip_engine_c_render: bool,

    /// Skip Engine C per-block render and run ONLY chunked continuous ~45s scenes.
    #[arg(long, default_value_t = false)]
    skip_engine_c_per_block: bool,

    /// Output WAV filename for Engine C chunked continuous scenes inside `--out-dir`.
    #[arg(long, default_value = "C2_gemini_tts_oneshot.wav")]
    c_chunked_out_wav_name: String,

    /// Optional separate Gemini TTS model for Engine C render (e.g. `gemini-3.8-flash-lite-tts`),
    /// allowing anchors to be bootstrapped with `--gemini-tts-model` while testing another model.
    #[arg(long)]
    c_render_model: Option<String>,

    /// Gemini prebuilt deep male voice (`Charon`, `Fenrir`, `Orus`, `Enceladus`).
    #[arg(long, default_value = "Charon")]
    gemini_voice: String,

    /// `.env.local` path for `GEMINI_API_KEY`.
    #[arg(long)]
    env_file: Option<PathBuf>,

    /// Optional whole-book `cast_vocal_sheets.json` (`BookCastBible`) for Layer 1-3 character cues
    /// and Valence x Arousal Dominance temperament priors.
    #[arg(long)]
    cast_bible: Option<PathBuf>,

    /// 1-based chapter index for Layer 3 arc modifier lookup inside `--cast-bible`.
    #[arg(long, default_value_t = 2)]
    chapter_index: usize,

    /// Cultural/narrator expressiveness gain for source-audio prosody (`1.0` default).
    #[arg(long, default_value_t = 1.0)]
    audio_arousal_weight: f32,

    /// Insert subtle synthetic inhalation breaths on large rising shocks (off by default since
    /// neural TTS already breathes naturally).
    #[arg(long, default_value_t = false)]
    breath: bool,

    /// Inject conservative French prosodic micro-pauses using the embedded Pure-Rust classic ML
    /// ensemble (`L2 LogReg + Depth-3 GBDT`, 0 VRAM). Pass `--ml-micropauses=false` to disable.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    ml_micropauses: bool,

    /// Prefix each block with trained LoRA inline style tags (`[neutral]`, `[ominous]`, `[tense]`,
    /// `[panicked]`, `[casual]`, `[aside]`) when using a merged LoRA checkpoint.
    #[arg(long, default_value_t = false)]
    lora_inline_tags: bool,

    #[arg(long, default_value = "cuda")]
    device: String,

    /// On-the-fly weight quantization for local Qwen3-TTS (`none`, `q8`, `q4`).
    #[arg(long, default_value = "none")]
    quantize: String,

    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    resume: bool,
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    std::fs::create_dir_all(&cli.out_dir)?;

    let dag_raw = std::fs::read_to_string(&cli.dag_json)
        .with_context(|| format!("Failed to read {}", cli.dag_json.display()))?;
    let mut dag: ChapterDag = serde_json::from_str(&dag_raw)?;

    // Optional: Refresh rich English rhythm/dynamic prosody features from `ch*_prosody.json`
    if let Some(ref pros_path) = cli.prosody_json {
        let pros_raw = std::fs::read_to_string(pros_path)
            .with_context(|| format!("Failed to read {}", pros_path.display()))?;
        let mut report: ChapterProsodyReport = serde_json::from_str(&pros_raw)?;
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
            "Refreshed rich EN rhythm prosody on {refreshed}/{} nodes (EN median_art_cps={:.2}, pause={:.1}%)",
            dag.nodes.len(),
            report.baseline.median_art_cps,
            report.baseline.global_pause_ratio * 100.0
        );
    }

    let cast_bible: Option<BookCastBible> = match &cli.cast_bible {
        Some(path) => {
            let b: BookCastBible = serde_json::from_str(
                &std::fs::read_to_string(path)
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

    // If SER valence scores are present, run the full 3-source Valence x Arousal arbitration engine
    // (which includes smooth_dag_emotions); otherwise run smooth_dag_emotions directly.
    let has_ser = dag
        .nodes
        .iter()
        .any(|n| n.prosody.as_ref().and_then(|p| p.ser_emotion).is_some());
    if has_ser {
        let arb_cfg = ArbitrationConfig {
            audio_arousal_weight: cli.audio_arousal_weight,
            smoothing: SmoothingConfig {
                audio_arousal_weight: cli.audio_arousal_weight,
                ..SmoothingConfig::default()
            },
            ..ArbitrationConfig::default()
        };
        let sum = arbitrate_dag_emotions(
            &mut dag,
            cast_bible.as_ref(),
            Some(cli.chapter_index),
            &arb_cfg,
        );
        println!(
            "3-Source Valence x Arousal Arbitration applied ({} SER nodes, {} conflicts)",
            sum.ser_available_nodes, sum.conflict_nodes
        );
    } else {
        smooth_dag_emotions(
            &mut dag,
            SmoothingConfig {
                audio_arousal_weight: cli.audio_arousal_weight,
                ..SmoothingConfig::default()
            },
        );
    }
    if let Some(sc) = dag.scenes.first() {
        println!(
            "Scene Narratology: perspective={:?}, narrator={}, focal={:?}",
            sc.perspective, sc.narrator_id, sc.focal_character_id
        );
    }

    let mut blocks = build_single_narrator_blocks(&dag, Some(cli.start_node), Some(cli.end_node));
    if cli.ml_micropauses {
        let injected = apply_ml_micropauses_to_blocks(&mut blocks, &MicroPauseConfig::default());
        println!(
            "Classic ML Micro-Pause Predictor injected {injected} prosodic breaths across {} blocks",
            blocks.len()
        );
    }
    if let Some(ref bible) = cast_bible {
        let attached = attach_cast_vocal_cues(&mut blocks, bible, cli.chapter_index);
        println!(
            "Attached Layer 1-3 character vocal cues to {attached}/{} blocks (chapter {})",
            blocks.len(),
            cli.chapter_index
        );
    }
    let blocks_path = cli.out_dir.join("blocks.json");
    std::fs::write(&blocks_path, serde_json::to_string_pretty(&blocks)?)?;
    println!(
        "=== Fused & Rhythm-Enriched Single-Narrator Script: {} blocks (from N{}..=N{}) ===",
        blocks.len(),
        cli.start_node,
        cli.end_node
    );
    for b in &blocks {
        let mut flags = String::new();
        if b.insert_soft_breath {
            flags.push_str(" +breath");
        }
        if b.has_attribution {
            flags.push_str(" [incise]");
        }
        if b.parenthetical_aside.is_some() {
            flags.push_str(" [ASIDE]");
        }
        if let Some(ref cid) = b.primary_character_id {
            flags.push_str(&format!(" [{cid}]"));
        }
        if !b.ml_micropauses.is_empty() {
            flags.push_str(&format!(" [+ML:{}]", b.ml_micropauses.len()));
        }
        println!(
            "  B{:02} p={:02} L={} emo={:<7}({:.2}) en_art={:.2}x icl={:.2}x rms={:+.1}dB pre={:>4}ms{:<24} | {}",
            b.block_id,
            b.paragraph_id,
            b.arousal_level,
            b.emotion.as_str(),
            b.intensity,
            b.en_art_rate_ratio,
            b.icl_pace_multiplier,
            b.target_rms_db,
            b.pause_before_ms,
            flags,
            b.text
        );
    }
    println!("Saved shared blocks to {}\n", blocks_path.display());

    // Optional: Bootstrap a 5-emotion acted anchor bank via Gemini TTS (Test A2!)
    let mut bootstrapped_anchors: HashMap<EmotionBucket, VoiceAnchorClip> = HashMap::new();
    if let Some(ref anchor_dir) = cli.bootstrap_acted_anchors_dir {
        let model = cli
            .gemini_tts_model
            .clone()
            .unwrap_or_else(|| "gemini-3.8-flash-tts".to_string());
        println!(
            "=== Bootstrapping 5 Acted Emotion Anchors (model={model}, voice={}) ===",
            cli.gemini_voice
        );
        let api_key = load_gemini_api_key(cli.env_file.as_deref())?;
        let client = GeminiTtsClient::new(api_key, model, cli.gemini_voice.clone());
        let clips = client.generate_acted_anchor_bank(anchor_dir, cli.resume)?;
        for (emo, path, txt) in clips {
            bootstrapped_anchors.insert(
                emo,
                VoiceAnchorClip {
                    wav_path: path,
                    ref_text: Some(txt),
                },
            );
        }
        println!();
    }

    // Engine A: Qwen3-TTS-12Hz-1.7B-Base ICL (locked single narrator voice)
    if let Some(ref model_dir) = cli.base_model_dir {
        let mut anchors = bootstrapped_anchors;
        if anchors.is_empty() {
            if let Some(ref dir) = cli.anchors_dir {
                for emo in EmotionBucket::ALL {
                    let p = dir.join(format!("{}.wav", emo.as_str()));
                    if p.exists() && std::fs::metadata(&p).map(|m| m.len() > 44).unwrap_or(false) {
                        let txt_p = dir.join(format!("{}.txt", emo.as_str()));
                        let ref_text = std::fs::read_to_string(&txt_p)
                            .ok()
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty())
                            .unwrap_or_else(|| emo.french_anchor_sentence().to_string());
                        anchors.insert(
                            emo,
                            VoiceAnchorClip {
                                wav_path: p,
                                ref_text: Some(ref_text),
                            },
                        );
                    }
                }
            }
        }
        if anchors.is_empty() {
            let ref_wav = cli
                .ref_neutral_wav
                .clone()
                .context("--ref-neutral-wav or --bootstrap-acted-anchors-dir is required")?;
            anchors.insert(
                EmotionBucket::Neutral,
                VoiceAnchorClip {
                    wav_path: ref_wav,
                    ref_text: cli.ref_neutral_text.clone(),
                },
            );
            if let Some(ref tw) = cli.ref_tense_wav {
                anchors.insert(
                    EmotionBucket::Tense,
                    VoiceAnchorClip {
                        wav_path: tw.clone(),
                        ref_text: cli.ref_tense_text.clone(),
                    },
                );
            }
            if let Some(ref fw) = cli.ref_fear_wav {
                anchors.insert(
                    EmotionBucket::Fear,
                    VoiceAnchorClip {
                        wav_path: fw.clone(),
                        ref_text: cli.ref_fear_text.clone(),
                    },
                );
            }
        }

        let narrator = PersonaVoiceSpec {
            id: "single_narrator_icl".to_string(),
            display_name: "Single Locked French Deep Male Narrator".to_string(),
            voice_description: String::new(),
            custom_speaker: None,
            default_seed: 101,
            default_temperature: 0.75,
            anchors,
        };

        let quantize: QuantizeMode = cli.quantize.parse()?;
        println!(
            "=== Engine A: Qwen3-TTS-12Hz-1.7B-Base ICL ({} emotion anchors, device={}, quantize={}) ===",
            narrator.anchors.len(),
            cli.device,
            quantize.as_str()
        );
        let mut engine = VoiceCloneEngine::load_quantized(
            &ModelSource::local(model_dir),
            &cli.device,
            quantize,
        )?;
        let man_a = render_single_narrator_clone(
            &blocks,
            &narrator,
            None,
            &mut engine,
            &cli.out_dir,
            &cli.a_clips_subdir,
            &cli.a_out_wav_name,
            cli.breath,
            cli.lora_inline_tags,
            cli.resume,
        )?;
        println!(
            "Engine A DONE: {} ({:.1}s audio, {:.1}s wall, live RTF={:.2})\n",
            man_a.output_wav.display(),
            man_a.total_audio_secs,
            man_a.total_render_wall_secs,
            man_a.mean_live_rtf
        );
        drop(engine);
    }

    // Engine C: Gemini TTS (cloud studio reference, 100% pure Rust)
    if !cli.skip_engine_c_render {
        let render_model = cli
            .c_render_model
            .as_ref()
            .or(cli.gemini_tts_model.as_ref());
        if let Some(model) = render_model {
            println!(
                "=== Engine C: Gemini TTS (model={model}, voice={}) ===",
                cli.gemini_voice
            );
            let api_key = load_gemini_api_key(cli.env_file.as_deref())?;
            let client = GeminiTtsClient::new(api_key, model.clone(), cli.gemini_voice.clone());
            if !cli.skip_engine_c_per_block {
                let man_c =
                    client.render_blocks(&blocks, &cli.out_dir, "C_gemini_tts.wav", cli.resume)?;
                println!(
                    "Engine C (per-block) DONE: {} ({:.1}s audio, {:.1}s wall, live RTF={:.2})",
                    man_c.output_wav.display(),
                    man_c.total_audio_secs,
                    man_c.total_render_wall_secs,
                    man_c.mean_live_rtf
                );
            }

            let oneshot_wav = cli.out_dir.join(&cli.c_chunked_out_wav_name);
            let (os_dur, os_ms) =
                client.synthesize_chunked_continuous_scenes(&blocks, 680, &oneshot_wav)?;
            println!(
                "Engine C2 (chunked continuous ~45s) DONE: {} ({:.1}s audio, {:.1}s wall, RTF={:.2})\n",
                oneshot_wav.display(),
                os_dur,
                os_ms / 1000.0,
                (os_ms / 1000.0) / os_dur.max(1e-6)
            );
        }
    }

    Ok(())
}
