//! CLI for testing and operating `audiobook-tts` (`CustomVoice`, `VoiceDesign`,
//! emotional anchor-bank generation, `Base` ICL cloning, and a French *La Guerre des Mondes* demo).

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};

use audiobook_tts::{
    stitch_clauses, CustomSpeakerId, CustomVoiceEngine, DeliveryDirective, EmotionBucket, Language,
    ModelSource, Pacing, SegmentKind, StitchedClause, SynthesisConfig, VoiceCloneEngine,
    VoiceDesignEngine, VoiceLibrary, DEFAULT_CUSTOM_VOICE_MODEL_ID, DEFAULT_VOICE_CLONE_MODEL_ID,
    DEFAULT_VOICE_DESIGN_MODEL_ID,
};

#[derive(Parser, Debug)]
#[command(
    name = "audiobook-tts",
    about = "Audiobook TTS CLI over Qwen3-TTS (Rust/Candle)"
)]
struct Cli {
    /// Device specifier: auto, cuda, cuda:0, cpu
    #[arg(long, default_value = "auto", global = true)]
    device: String,

    /// Target language (default: french)
    #[arg(long, default_value = "french", global = true)]
    language: String,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum DemoMode {
    Design,
    Custom,
    Clone,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Write the starter French audiobook voice library (`voices.json`).
    InitLibrary {
        #[arg(long, default_value = "voices.json")]
        out: PathBuf,
    },

    /// Synthesize one clause with `1.7B-CustomVoice` + emotional `instruct`.
    Custom {
        #[arg(long)]
        text: String,
        #[arg(long, default_value = "ryan")]
        speaker: String,
        #[arg(long, default_value = "neutral")]
        emotion: String,
        #[arg(long, default_value = "normal")]
        pacing: String,
        #[arg(long, default_value = "narration")]
        segment_kind: String,
        #[arg(long, default_value_t = 0.6)]
        intensity: f32,
        #[arg(long)]
        note: Option<String>,
        #[arg(long)]
        raw_instruct: Option<String>,
        #[arg(long)]
        model_dir: Option<PathBuf>,
        #[arg(long, default_value = DEFAULT_CUSTOM_VOICE_MODEL_ID)]
        model_id: String,
        #[arg(long)]
        seed: Option<u64>,
        #[arg(long, default_value = "custom_out.wav")]
        out: PathBuf,
    },

    /// Synthesize one clause with `1.7B-VoiceDesign` using a persona or raw description.
    Design {
        #[arg(long)]
        text: String,
        #[arg(long)]
        library: Option<PathBuf>,
        #[arg(long, default_value = "narrator")]
        persona: String,
        #[arg(long, default_value = "neutral")]
        emotion: String,
        #[arg(long, default_value = "normal")]
        pacing: String,
        #[arg(long, default_value = "narration")]
        segment_kind: String,
        #[arg(long, default_value_t = 0.6)]
        intensity: f32,
        #[arg(long)]
        note: Option<String>,
        #[arg(long)]
        raw_instruct: Option<String>,
        #[arg(long)]
        model_dir: Option<PathBuf>,
        #[arg(long, default_value = DEFAULT_VOICE_DESIGN_MODEL_ID)]
        model_id: String,
        #[arg(long)]
        seed: Option<u64>,
        #[arg(long, default_value = "design_out.wav")]
        out: PathBuf,
    },

    /// Generate an emotional anchor bank for a persona using `VoiceDesign` and update `voices.json`.
    BuildBank {
        #[arg(long, default_value = "voices.json")]
        library: PathBuf,
        #[arg(long, default_value = "narrator")]
        persona: String,
        #[arg(long, default_value = "voices")]
        out_dir: PathBuf,
        /// Generate all 9 emotion buckets instead of the 5 core buckets.
        #[arg(long)]
        all_emotions: bool,
        #[arg(long)]
        model_dir: Option<PathBuf>,
        #[arg(long, default_value = DEFAULT_VOICE_DESIGN_MODEL_ID)]
        model_id: String,
    },

    /// Synthesize one clause with `1.7B-Base` ICL voice cloning from the persona's anchor bank.
    Clone {
        #[arg(long)]
        text: String,
        #[arg(long, default_value = "voices.json")]
        library: PathBuf,
        #[arg(long, default_value = "narrator")]
        persona: String,
        #[arg(long, default_value = "neutral")]
        emotion: String,
        #[arg(long)]
        x_vector_only: bool,
        #[arg(long)]
        model_dir: Option<PathBuf>,
        #[arg(long, default_value = DEFAULT_VOICE_CLONE_MODEL_ID)]
        model_id: String,
        #[arg(long)]
        seed: Option<u64>,
        #[arg(long, default_value = "clone_out.wav")]
        out: PathBuf,
    },

    /// Render a 4-clause dramatic French scene from *La Guerre des Mondes* (narration + dialogue
    /// + internal monologue) and stitch it into a mastered WAV.
    DemoWells {
        #[arg(long, value_enum, default_value_t = DemoMode::Design)]
        mode: DemoMode,
        #[arg(long)]
        library: Option<PathBuf>,
        #[arg(long)]
        model_dir: Option<PathBuf>,
        #[arg(long)]
        model_id: Option<String>,
        #[arg(long, default_value = "demo_wells")]
        out_dir: PathBuf,
    },
}

fn resolve_source(model_dir: Option<PathBuf>, model_id: String) -> ModelSource {
    match model_dir {
        Some(dir) => ModelSource::local(dir),
        None => ModelSource::huggingface(model_id),
    }
}

fn load_or_starter_library(path: Option<&PathBuf>) -> Result<VoiceLibrary> {
    match path {
        Some(p) if p.exists() => VoiceLibrary::load(p),
        _ => Ok(VoiceLibrary::starter_french_audiobook()),
    }
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    let language: Language = cli.language.parse()?;

    match cli.command {
        Commands::InitLibrary { out } => {
            let lib = VoiceLibrary::starter_french_audiobook();
            lib.save(&out)?;
            println!(
                "Wrote starter French audiobook voice library ({} personas) to {}",
                lib.personas.len(),
                out.display()
            );
        }

        Commands::Custom {
            text,
            speaker,
            emotion,
            pacing,
            segment_kind,
            intensity,
            note,
            raw_instruct,
            model_dir,
            model_id,
            seed,
            out,
        } => {
            let speaker_id: CustomSpeakerId = speaker.parse()?;
            let source = resolve_source(model_dir, model_id);
            let engine = CustomVoiceEngine::load(&source, &cli.device)?;
            let cfg = SynthesisConfig {
                seed,
                ..SynthesisConfig::default()
            };

            let clip = if let Some(ref raw) = raw_instruct {
                engine.synthesize_raw(&text, speaker_id, language, Some(raw), cfg)?
            } else {
                let mut directive = DeliveryDirective::new(emotion.parse()?)
                    .with_pacing(pacing.parse()?)
                    .with_segment_kind(segment_kind.parse()?)
                    .with_intensity(intensity);
                if let Some(n) = note {
                    directive = directive.with_free_note(n);
                }
                engine.synthesize(&text, speaker_id, language, Some(&directive), cfg)?
            };

            clip.save_wav(&out)?;
            println!(
                "CustomVoice OK -> {} | dur={:.2}s | wall={:.0}ms (prefill={:.0}ms gen={:.0}ms dec={:.0}ms) | RTF={:.3}",
                out.display(),
                clip.duration_secs,
                clip.wall_ms,
                clip.timing.prefill_ms,
                clip.timing.generation_ms,
                clip.timing.decode_ms,
                clip.rtf
            );
        }

        Commands::Design {
            text,
            library,
            persona,
            emotion,
            pacing,
            segment_kind,
            intensity,
            note,
            raw_instruct,
            model_dir,
            model_id,
            seed,
            out,
        } => {
            let source = resolve_source(model_dir, model_id);
            let engine = VoiceDesignEngine::load(&source, &cli.device)?;
            let cfg = SynthesisConfig {
                seed,
                ..SynthesisConfig::default()
            };

            let clip = if let Some(ref raw) = raw_instruct {
                engine.synthesize_raw(&text, raw, language, cfg)?
            } else {
                let lib = load_or_starter_library(library.as_ref())?;
                let spec = lib.get(&persona)?;
                let mut directive = DeliveryDirective::new(emotion.parse()?)
                    .with_pacing(pacing.parse()?)
                    .with_segment_kind(segment_kind.parse()?)
                    .with_intensity(intensity);
                if let Some(n) = note {
                    directive = directive.with_free_note(n);
                }
                engine.synthesize(&text, spec, &directive, language, cfg)?
            };

            clip.save_wav(&out)?;
            println!(
                "VoiceDesign OK -> {} | dur={:.2}s | wall={:.0}ms (prefill={:.0}ms gen={:.0}ms dec={:.0}ms) | RTF={:.3}",
                out.display(),
                clip.duration_secs,
                clip.wall_ms,
                clip.timing.prefill_ms,
                clip.timing.generation_ms,
                clip.timing.decode_ms,
                clip.rtf
            );
        }

        Commands::BuildBank {
            library,
            persona,
            out_dir,
            all_emotions,
            model_dir,
            model_id,
        } => {
            let mut lib = if library.exists() {
                VoiceLibrary::load(&library)?
            } else {
                VoiceLibrary::starter_french_audiobook()
            };
            let source = resolve_source(model_dir, model_id);
            let engine = VoiceDesignEngine::load(&source, &cli.device)?;
            let emotions: &[EmotionBucket] = if all_emotions {
                &EmotionBucket::ALL
            } else {
                &EmotionBucket::CORE_ANCHOR_SET
            };
            let base_dir = library.parent().filter(|p| !p.as_os_str().is_empty());
            let spec = lib.get_mut(&persona)?;
            let generated = engine.build_anchor_bank(
                spec,
                emotions,
                &out_dir,
                base_dir,
                language,
                SynthesisConfig::default(),
            )?;
            lib.save(&library)?;
            for (emo, path, rtf) in generated {
                println!(
                    "  Anchor [{:<8}] -> {} (RTF={:.3})",
                    emo.as_str(),
                    path.display(),
                    rtf
                );
            }
            println!("Updated voice library manifest at {}", library.display());
        }

        Commands::Clone {
            text,
            library,
            persona,
            emotion,
            x_vector_only,
            model_dir,
            model_id,
            seed,
            out,
        } => {
            let lib = VoiceLibrary::load(&library)?;
            let spec = lib.get(&persona)?;
            let emo: EmotionBucket = emotion.parse()?;
            let source = resolve_source(model_dir, model_id);
            let mut engine = VoiceCloneEngine::load(&source, &cli.device)?;
            let base_dir = library.parent().filter(|p| !p.as_os_str().is_empty());
            let cfg = SynthesisConfig {
                seed,
                ..SynthesisConfig::default()
            };
            let clip = engine.synthesize_persona(
                &text,
                spec,
                emo,
                base_dir,
                language,
                !x_vector_only,
                cfg,
            )?;
            clip.save_wav(&out)?;
            println!(
                "VoiceClone OK -> {} | dur={:.2}s | wall={:.0}ms | RTF={:.3} | tag={}",
                out.display(),
                clip.duration_secs,
                clip.wall_ms,
                clip.rtf,
                clip.used_instruct.as_deref().unwrap_or("-")
            );
        }

        Commands::DemoWells {
            mode,
            library,
            model_dir,
            model_id,
            out_dir,
        } => {
            std::fs::create_dir_all(&out_dir)?;
            let lib = load_or_starter_library(library.as_ref())?;
            let base_dir = library
                .as_ref()
                .and_then(|p| p.parent())
                .filter(|p| !p.as_os_str().is_empty());

            // 4 dramatic French clauses inspired by H.G. Wells' *La Guerre des Mondes* (Ch. 2/3)
            // testing narration, tense dialogue, fearful internal monologue, and calm narration.
            let scene: Vec<(&str, &str, DeliveryDirective, u32, u32)> = vec![
                (
                    "narrator",
                    "Puis vint la nuit de la première étoile filante. On la vit de bon matin, filant vers l'est au-dessus de Winchester.",
                    DeliveryDirective::new(EmotionBucket::Neutral)
                        .with_segment_kind(SegmentKind::Narration)
                        .with_pacing(Pacing::Normal),
                    150,
                    550,
                ),
                (
                    "ogilvy",
                    "Il y a des hommes là-dedans, à demi rôtis ! Ils essaient de s'échapper !",
                    DeliveryDirective::new(EmotionBucket::Fear)
                        .with_segment_kind(SegmentKind::Dialogue)
                        .with_pacing(Pacing::Urgent)
                        .with_intensity(0.85),
                    0,
                    450,
                ),
                (
                    "narrator",
                    "Non, impossible... ce cylindre n'a rien d'un météore ordinaire.",
                    DeliveryDirective::new(EmotionBucket::Whisper)
                        .with_segment_kind(SegmentKind::InternalMonologue)
                        .with_pacing(Pacing::Slow)
                        .with_intensity(0.75),
                    100,
                    650,
                ),
                (
                    "narrator",
                    "Un silence étrange retomba sur la lande de Horsell, tandis que le métal refroidissait en craquant doucement.",
                    DeliveryDirective::new(EmotionBucket::Tense)
                        .with_segment_kind(SegmentKind::Narration)
                        .with_pacing(Pacing::Slow)
                        .with_intensity(0.60),
                    0,
                    300,
                ),
            ];

            let mut stitched = Vec::with_capacity(scene.len());
            let mut total_dur = 0.0_f64;
            let mut total_wall = 0.0_f64;

            match mode {
                DemoMode::Design => {
                    let source = resolve_source(
                        model_dir,
                        model_id.unwrap_or_else(|| DEFAULT_VOICE_DESIGN_MODEL_ID.to_string()),
                    );
                    let engine = VoiceDesignEngine::load(&source, &cli.device)?;
                    for (i, (pid, text, dir, p_pre, p_post)) in scene.iter().enumerate() {
                        let spec = lib.get(pid)?;
                        let clip = engine.synthesize(
                            text,
                            spec,
                            dir,
                            language,
                            SynthesisConfig::default(),
                        )?;
                        let wav = out_dir.join(format!("design_{i:02}_{pid}.wav"));
                        clip.save_wav(&wav)?;
                        println!(
                            "  [{i:02}] {pid:<10} ({:<8}) dur={:.2}s wall={:.0}ms (pre={:.0} gen={:.0} dec={:.0}) RTF={:.3} -> {}",
                            dir.emotion.as_str(),
                            clip.duration_secs,
                            clip.wall_ms,
                            clip.timing.prefill_ms,
                            clip.timing.generation_ms,
                            clip.timing.decode_ms,
                            clip.rtf,
                            wav.display()
                        );
                        total_dur += clip.duration_secs;
                        total_wall += clip.wall_ms;
                        stitched.push(StitchedClause {
                            samples: clip.audio.samples,
                            pause_before_ms: *p_pre,
                            pause_after_ms: *p_post,
                            segment_kind: dir.segment_kind,
                        });
                    }
                }
                DemoMode::Custom => {
                    let source = resolve_source(
                        model_dir,
                        model_id.unwrap_or_else(|| DEFAULT_CUSTOM_VOICE_MODEL_ID.to_string()),
                    );
                    let engine = CustomVoiceEngine::load(&source, &cli.device)?;
                    for (i, (pid, text, dir, p_pre, p_post)) in scene.iter().enumerate() {
                        let spec = lib.get(pid)?;
                        let clip = engine.synthesize_persona(
                            text,
                            spec,
                            language,
                            Some(dir),
                            SynthesisConfig::default(),
                        )?;
                        let wav = out_dir.join(format!("custom_{i:02}_{pid}.wav"));
                        clip.save_wav(&wav)?;
                        println!(
                            "  [{i:02}] {pid:<10} ({:<8}) dur={:.2}s wall={:.0}ms (pre={:.0} gen={:.0} dec={:.0}) RTF={:.3} -> {}",
                            dir.emotion.as_str(),
                            clip.duration_secs,
                            clip.wall_ms,
                            clip.timing.prefill_ms,
                            clip.timing.generation_ms,
                            clip.timing.decode_ms,
                            clip.rtf,
                            wav.display()
                        );
                        total_dur += clip.duration_secs;
                        total_wall += clip.wall_ms;
                        stitched.push(StitchedClause {
                            samples: clip.audio.samples,
                            pause_before_ms: *p_pre,
                            pause_after_ms: *p_post,
                            segment_kind: dir.segment_kind,
                        });
                    }
                }
                DemoMode::Clone => {
                    let source = resolve_source(
                        model_dir,
                        model_id.unwrap_or_else(|| DEFAULT_VOICE_CLONE_MODEL_ID.to_string()),
                    );
                    let mut engine = VoiceCloneEngine::load(&source, &cli.device)?;
                    for (i, (pid, text, dir, p_pre, p_post)) in scene.iter().enumerate() {
                        let spec = lib.get(pid)?;
                        let clip = engine.synthesize_persona(
                            text,
                            spec,
                            dir.emotion,
                            base_dir,
                            language,
                            true,
                            SynthesisConfig::default(),
                        )?;
                        let wav = out_dir.join(format!("clone_{i:02}_{pid}.wav"));
                        clip.save_wav(&wav)?;
                        println!(
                            "  [{i:02}] {pid:<10} ({:<8}) dur={:.2}s wall={:.0}ms (pre={:.0} gen={:.0} dec={:.0}) RTF={:.3} -> {}",
                            dir.emotion.as_str(),
                            clip.duration_secs,
                            clip.wall_ms,
                            clip.timing.prefill_ms,
                            clip.timing.generation_ms,
                            clip.timing.decode_ms,
                            clip.rtf,
                            wav.display()
                        );
                        total_dur += clip.duration_secs;
                        total_wall += clip.wall_ms;
                        stitched.push(StitchedClause {
                            samples: clip.audio.samples,
                            pause_before_ms: *p_pre,
                            pause_after_ms: *p_post,
                            segment_kind: dir.segment_kind,
                        });
                    }
                }
            }

            let mastered = stitch_clauses(&stitched, qwen3_tts::audio::SAMPLE_RATE);
            let scene_wav = out_dir.join("scene_wells_fr.wav");
            mastered.save(&scene_wav)?;
            let overall_rtf = if total_dur > 1e-6 {
                (total_wall / 1000.0) / total_dur
            } else {
                0.0
            };
            println!(
                "Stitched scene -> {} | total_speech={:.2}s | total_stitched={:.2}s | overall_RTF={:.3}",
                scene_wav.display(),
                total_dur,
                mastered.duration(),
                overall_rtf
            );
        }
    }

    Ok(())
}
