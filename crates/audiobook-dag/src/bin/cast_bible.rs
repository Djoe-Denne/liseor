//! Whole-book 4-layer Character Sheet -> Vocal Sheet CLI (`cast-bible`, 0 VRAM, Pure Rust).
//!
//! Stage 1 (100% deterministic Rust, 0 API, <100ms): scans all chapter files in `--chapters-dir`,
//! discovers named + literary-role characters, and mines verbatim voice cues, role/age cues,
//! multi-chapter arc-shift cues, and sample dialogue lines into `mined_character_evidence.json`.
//!
//! Stage 2 (optional 1-shot grounded Gemini call over mined snippets ONLY, or `--no-llm` offline):
//! produces 4-layer `CharacterSheet` entries (`PhysicalVocalAnatomy` + Glokta rule,
//! `CoreTemperament`, optional `ArcModifier`).
//!
//! Stage 3 (100% deterministic Rust): compiles single-narrator `VocalSheet` profiles with the
//! Minimal Audible Contrast Rule into an editable `cast_vocal_sheets.json` (`BookCastBible`).

use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use audiobook_dag::character_sheet::{
    build_deterministic_character_sheets, compile_vocal_sheets, discover_book_roster_deterministic,
    mine_book_character_evidence, BookCastBible,
};
use audiobook_dag::gemini::{load_gemini_api_key, GeminiDialogueClient};
use clap::Parser;

#[derive(Parser, Debug)]
#[command(
    name = "cast-bible",
    about = "Build whole-book 4-layer CharacterSheet & single-narrator VocalSheet bible (0 VRAM)"
)]
struct Cli {
    /// Directory containing chapter text files (e.g. `demo_out/wotw_chapters`).
    #[arg(long)]
    chapters_dir: PathBuf,

    /// Filename suffix filter for chapter files (default `_fr.txt`).
    #[arg(long, default_value = "_fr.txt")]
    suffix: String,

    /// Book title recorded in `cast_vocal_sheets.json`.
    #[arg(long, default_value = "Untitled Novel")]
    book_title: String,

    /// Output directory for `mined_character_evidence.json` and `cast_vocal_sheets.json`.
    #[arg(long, default_value = "demo_out/cast_bible")]
    out_dir: PathBuf,

    /// Minimum whole-book mentions required for a discovered character to enter the roster.
    #[arg(long, default_value_t = 4)]
    min_mentions: usize,

    /// Maximum verbatim evidence snippets retained per category per character.
    #[arg(long, default_value_t = 8)]
    max_snippets: usize,

    /// Optional Gemini text model (e.g. `gemini-2.5-flash`) for 1-shot grounded 4-layer profiling
    /// over mined snippets ONLY. Omit for 100% offline deterministic profiling.
    #[arg(long)]
    gemini_model: Option<String>,

    /// Path to `.env.local` containing `GEMINI_API_KEY` (only used with `--gemini-model`).
    #[arg(long)]
    env_file: Option<PathBuf>,
}

fn main() -> Result<()> {
    let t0 = Instant::now();
    let cli = Cli::parse();
    fs::create_dir_all(&cli.out_dir)?;

    let mut chapter_paths: Vec<PathBuf> = fs::read_dir(&cli.chapters_dir)
        .with_context(|| format!("Failed to read {}", cli.chapters_dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.is_file()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.ends_with(&cli.suffix))
        })
        .collect();
    chapter_paths.sort();
    anyhow::ensure!(
        !chapter_paths.is_empty(),
        "No chapter files ending with '{}' found in {}",
        cli.suffix,
        cli.chapters_dir.display()
    );

    let chapter_texts: Vec<String> = chapter_paths
        .iter()
        .map(|p| fs::read_to_string(p).with_context(|| format!("Failed to read {}", p.display())))
        .collect::<Result<Vec<_>>>()?;
    let chapter_refs: Vec<&str> = chapter_texts.iter().map(String::as_str).collect();

    // Stage 1: Whole-book zero-LLM discovery & evidence mining
    let roster = discover_book_roster_deterministic(&chapter_refs, cli.min_mentions);
    let mined = mine_book_character_evidence(&chapter_refs, &roster, cli.max_snippets);

    let mined_path = cli.out_dir.join("mined_character_evidence.json");
    fs::write(&mined_path, serde_json::to_string_pretty(&mined)?)?;
    println!(
        "=== Stage 1: Zero-LLM Whole-Book Mining ({} chapters, {:.0} ms) ===",
        chapter_refs.len(),
        t0.elapsed().as_secs_f64() * 1000.0
    );
    for ev in &mined {
        println!(
            "  {:<16} | mentions={:>3} dlg={:>2} | ch={:02}..{:02} | voice_cues={} role={} arcs={} | {}",
            ev.character_id,
            ev.total_mentions,
            ev.dialogue_attribution_hits,
            ev.first_chapter,
            ev.last_chapter,
            ev.voice_cue_sentences.len(),
            ev.role_or_age_sentences.len(),
            ev.arc_shift_sentences.len(),
            ev.canonical_name
        );
    }
    println!("Saved mined evidence to {}\n", mined_path.display());

    // Stage 2: Optional 1-shot grounded Gemini profiling or 100% offline deterministic fallback
    let (characters, relations) = if let Some(ref model) = cli.gemini_model {
        let api_key = load_gemini_api_key(cli.env_file.as_deref())?;
        let client = GeminiDialogueClient::new(api_key, model.clone(), Some(0));
        println!("=== Stage 2: 1-Shot Grounded 4-Layer Profiling (model={model}) ===");
        let (sheets, usage) = client.profile_book_character_sheets(&cli.book_title, &mined)?;
        println!(
            "  Gemini 1-shot DONE: {} characters | tokens: in={} out={} tot={}",
            sheets.len(),
            usage.prompt_tokens,
            usage.output_tokens,
            usage.total_tokens
        );
        let prose_joined = chapter_refs.join("\n\n");
        let rels = match client.infer_character_relations(&cli.book_title, &sheets, &prose_joined) {
            Ok((r, ru)) => {
                println!(
                    "  Gemini Relation Graph DONE: {} edges | tokens: in={} out={} tot={}\n",
                    r.len(),
                    ru.prompt_tokens,
                    ru.output_tokens,
                    ru.total_tokens
                );
                r
            }
            Err(e) => {
                println!("  Gemini Relation Graph fallback to deterministic ({e})\n");
                audiobook_dag::character_sheet::mine_character_relations_deterministic(
                    &chapter_refs,
                    &sheets,
                )
            }
        };
        (sheets, rels)
    } else {
        println!(
            "=== Stage 2: Offline Deterministic 4-Layer Baseline (--gemini-model omitted) ===\n"
        );
        let sheets = build_deterministic_character_sheets(&mined);
        let rels = audiobook_dag::character_sheet::mine_character_relations_deterministic(
            &chapter_refs,
            &sheets,
        );
        (sheets, rels)
    };

    // Stage 3: Deterministic VocalSheet compilation with Minimal Audible Contrast Rule
    let vocal_sheets = compile_vocal_sheets(&characters);
    let bible = BookCastBible {
        book_title: cli.book_title.clone(),
        characters,
        vocal_sheets,
        relations,
    };

    let bible_path = cli.out_dir.join("cast_vocal_sheets.json");
    fs::write(&bible_path, serde_json::to_string_pretty(&bible)?)?;

    println!(
        "=== Stage 3: Compiled Single-Narrator Vocal Sheets ({}) ===",
        bible.characters.len()
    );
    for (ch, vs) in bible.characters.iter().zip(bible.vocal_sheets.iter()) {
        let traits = if ch.anatomy.physical_speech_traits.is_empty() {
            "-".to_string()
        } else {
            ch.anatomy.physical_speech_traits.join(",")
        };
        let arcs = if ch.arc_modifiers.is_empty() {
            "-".to_string()
        } else {
            ch.arc_modifiers
                .iter()
                .map(|a| format!("Ch{}:{}", a.start_chapter, a.condition))
                .collect::<Vec<_>>()
                .join("; ")
        };
        println!(
            "  {:<15} | L1={:?}/{:?} traits=[{}] | L2={:?} | L3=[{}] | Vocal={:?}/{:?}/{:?} -> [{}]",
            ch.character_id,
            ch.anatomy.gender,
            ch.anatomy.age_band,
            traits,
            ch.temperament.primary,
            arcs,
            vs.placement,
            vs.grain,
            vs.cadence,
            vs.lora_archetype_tag
        );
    }
    println!(
        "\nDONE in {:.2}s -> editable cast bible: {}",
        t0.elapsed().as_secs_f64(),
        bible_path.display()
    );

    Ok(())
}
