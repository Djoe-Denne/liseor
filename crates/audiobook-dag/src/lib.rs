//! # audiobook-dag
//!
//! Zero-LLM-first 3-level Hierarchical Narrative DAG (`Scene` -> `Paragraph` -> `DeliveryNode`),
//! deterministic EN+FR dialogue/incise parser, Temporal Character Registry, pure-Rust
//! `ECAPA-TDNN` audio voice clustering, and `G_text ⊕ G_audio` reconciler.

pub mod anchor_qc;
pub mod arbitrate;
pub mod book;
pub mod character_sheet;
pub mod characters;
pub mod enrich;
pub mod gemini;
pub mod gemini_tts;
pub mod micropause_ml;
pub mod modern_qa;
pub mod normalize_fr;
pub mod parser;
pub mod reconcile;
pub mod render;
pub mod review_port;
pub mod schema;
#[cfg(feature = "studio")]
pub mod studio;
pub mod vad_ml;
pub mod voice_cluster;

use std::collections::BTreeMap;

use anyhow::Result;
use audiobook_align::{tokenize_french_words, ProjectedWordEmphasis, TripleAlignmentReport};
use audiobook_tts::SegmentKind;

pub use crate::arbitrate::{
    arbitrate_dag_emotions, classify_arousal, classify_text_valence, evaluate_ser_vote,
    ArbitrationConfig, ArbitrationRule, ArbitrationSummary, ArousalBand, CueStrength,
    EmotionArbitrationTrace, SerValenceVote, TextValence, TextValenceSignal,
};
pub use crate::book::{
    decode_audio_to_mono_f32, discover_book_chapters, generate_ffmetadata,
    ingest_audiobook_to_chapters, ingest_epub_to_chapters, package_chapters_to_m4b,
    resolve_ffmpeg_bin, resolve_ffprobe_bin, AudioChapterEntry, AudioIngestionManifest,
    BookChapterEntry, BookIngestionManifest, ChapterAudioEntry, M4bPackageConfig, M4bPackageResult,
    PairedChapterInputs,
};
pub use crate::character_sheet::{
    compile_vocal_sheets, mine_apposition_aliases, mine_book_character_evidence,
    resolve_vocal_direction, AccentTransferMode, AgeBand, ArcModifier, BaseCadence, BookCastBible,
    CharacterGender, CharacterSheet, CoreTemperament, DictionAttitude, MinedCharacterEvidence,
    PhysicalVocalAnatomy, ResolvedVocalDirection, RhetoricalStance, SocialPosture, TemperamentKind,
    VocalAttitude, VocalGrain, VocalMelody, VocalPlacement, VocalProjection, VocalRegister,
    VocalResonance, VocalSheet, VocalTexture, VoiceDesignAxes,
};
use crate::characters::{extract_narrative_character_mentions, CharacterRegistry, NARRATOR_ID};
pub use crate::micropause_ml::{
    inject_ml_micropauses, score_text_boundaries, InjectedMicroPause, MicroPauseConfig,
};
pub use crate::normalize_fr::{
    fr_decimal_to_words, fr_int_to_words, fr_ordinal_to_words, fr_spell_initialism,
    normalize_fr_for_tts, scan_french_tts_hazards, NormalizationAuditReport, PronunciationGlossary,
};
use crate::parser::parse_unit_atoms;
use crate::reconcile::{check_audio_cluster_consistency, reconcile_node};
pub use crate::render::{
    apply_mastering_preset, build_blocks_with_options, build_single_narrator_blocks,
    build_single_narrator_blocks_with_profile, parse_qwen_language, render_single_narrator_clone,
    render_single_narrator_clone_with_cast, render_single_narrator_clone_with_options,
    render_single_narrator_clone_with_profile, resolve_cast_block_voice,
    resolve_cross_lingual_cast_map, synthesize_single_audition_block, AnchorProfileRule,
    AuditionSynthesizedAudio, MasteringPreset, ReadingProfile, ReadingStyle,
};
pub use crate::review_port::{
    apply_cast_character_update, apply_node_patch, atomic_write_json, delete_cast_character,
    merge_characters, AuditionOutput, AuditionPort, AuditionRequest, CastCharacterUpdate,
    CastReviewPort, ChapterReviewPort, CharacterMergeRequest, DeterministicReviewAdapter,
    FileReviewPatchAdapter, GeminiReviewAdapter, MergeSummary, NodeReviewPatch, ReviewPatchFile,
    ReviewProvenance,
};
pub use crate::schema::{
    AttributionSource, AudioVoiceCluster, ChapterDag, CharacterEntity, DagCoverageStats, DagEdge,
    DeliveryNode, EscalationReason, GenderHint, NarrativePerspective, ParagraphNode, SceneNode,
    TransitionKind,
};
pub use crate::vad_ml::{
    apply_vad_ml_to_dag, extract_vad_cues, VadApplySummary, VadLinearModel, VadPrediction,
    VAD_CUE_COUNT,
};
pub use crate::voice_cluster::{cluster_dialogue_voices, VoiceFingerprintEngine};

/// Configuration for building a chapter DAG without LLM calls.
#[derive(Debug, Clone, Copy)]
pub struct DagBuildConfig {
    /// Cosine similarity threshold for merging dialogue `ECAPA-TDNN` voice embeddings.
    pub audio_cluster_cosine_threshold: f32,
}

impl Default for DagBuildConfig {
    fn default() -> Self {
        Self {
            // Single-narrator audiobooks have high baseline similarity (~0.70-0.85), so
            // character voice shifts typically separate around 0.78-0.84 cosine similarity.
            audio_cluster_cosine_threshold: 0.80,
        }
    }
}

type ResolvedTurnSpeaker = (
    String,
    Option<String>,
    AttributionSource,
    f32,
    Option<String>,
);

/// Build a complete 3-level Hierarchical Narrative DAG from a `TripleAlignmentReport`
/// and optional standalone `ECAPA-TDNN` audio voice clustering.
pub fn build_chapter_dag(
    triple: &TripleAlignmentReport,
    audio_samples: Option<(&[f32], u32)>,
    voice_engine: Option<&VoiceFingerprintEngine>,
    cfg: DagBuildConfig,
) -> Result<ChapterDag> {
    build_chapter_dag_with_cast(triple, audio_samples, voice_engine, None, cfg)
}

/// Same as [`build_chapter_dag`], optionally pre-seeding known character genders and aliases
/// from a whole-book [`BookCastBible`] so pronominal incises (`murmura-t-elle`, `conclut-elle`)
/// resolve accurately by gender from the very first dialogue turn.
pub fn build_chapter_dag_with_cast(
    triple: &TripleAlignmentReport,
    audio_samples: Option<(&[f32], u32)>,
    voice_engine: Option<&VoiceFingerprintEngine>,
    cast_bible: Option<&BookCastBible>,
    cfg: DagBuildConfig,
) -> Result<ChapterDag> {
    let mut registry = CharacterRegistry::new();
    if let Some(bible) = cast_bible {
        registry.seed_from_cast_bible(bible);
    }
    let mut nodes: Vec<DeliveryNode> = Vec::new();
    let mut edges: Vec<DagEdge> = Vec::new();

    // Paragraph tracking: map source FR paragraph index -> (dag_para_id, is_dialogue_turn, active_speaker)
    let mut para_state: BTreeMap<usize, (usize, bool, Option<String>)> = BTreeMap::new();
    let mut paragraphs: Vec<ParagraphNode> = Vec::new();

    for unit in &triple.units {
        let src_para = unit.paragraph_index_fr.unwrap_or(unit.unit_index);
        let (para_id, in_dialogue_para, para_speaker) =
            if let Some(state) = para_state.get(&src_para) {
                state.clone()
            } else {
                let pid = paragraphs.len();
                paragraphs.push(ParagraphNode {
                    paragraph_id: pid,
                    source_paragraph_index: unit.paragraph_index_fr,
                    is_dialogue_turn: false,
                    macro_speaker_id: NARRATOR_ID.to_string(),
                    child_node_ids: Vec::new(),
                });
                para_state.insert(src_para, (pid, false, None));
                (pid, false, None)
            };

        let atoms = parse_unit_atoms(&unit.fr_text, &unit.en_text, in_dialogue_para);
        if atoms.is_empty() {
            continue;
        }

        // Determine if this unit resolves a dialogue speaker at the turn level.
        let unit_has_dialogue = atoms.iter().any(|a| {
            matches!(
                a.segment_kind,
                SegmentKind::Dialogue | SegmentKind::InternalMonologue
            )
        });

        let mut resolved_turn_speaker: Option<ResolvedTurnSpeaker> = None;

        // If a unit opened with closing `»` and parsed cleanly as Narration (no dialogue left),
        // close the paragraph's active dialogue turn so trailing narration stays Narration!
        if !unit_has_dialogue
            && atoms
                .iter()
                .any(|a| a.segment_kind == SegmentKind::Narration)
        {
            if let Some(st) = para_state.get_mut(&src_para) {
                st.1 = false;
            }
        }

        // Retroactively bind a standalone closing attribution (`» remarque Tecker.`) to the
        // immediately preceding dialogue node(s) in the same paragraph!
        if !unit_has_dialogue {
            if let Some(inc) = atoms
                .iter()
                .find(|a| a.segment_kind == SegmentKind::Attribution)
                .and_then(|a| a.incise.as_ref())
            {
                let (spk, _, src, conf, _) = resolve_turn_speaker(
                    &mut registry,
                    Some(inc),
                    None,
                    para_speaker.as_deref(),
                    nodes.len(),
                );
                if spk != NARRATOR_ID {
                    for prev_n in nodes.iter_mut().rev() {
                        if prev_n.paragraph_id != para_id {
                            break;
                        }
                        if prev_n.segment_kind == SegmentKind::Dialogue
                            && (prev_n.speaker_id == NARRATOR_ID
                                || prev_n.attribution_confidence < conf)
                        {
                            prev_n.speaker_id = spk.clone();
                            prev_n.attribution_source = src;
                            prev_n.attribution_confidence = conf;
                        }
                    }
                    if let Some(st) = para_state.get_mut(&src_para) {
                        st.2 = Some(spk.clone());
                    }
                    paragraphs[para_id].macro_speaker_id = spk;
                }
            }
        }

        if unit_has_dialogue {
            let incise = atoms.iter().find_map(|a| a.incise.as_ref());
            let vocative_raw = atoms.iter().find_map(|a| a.vocative_addressee.as_deref());
            // Only match vocatives against ALREADY-KNOWN characters (never invent fake characters
            // from capitalized exclamations like `--Halte!`, `--Pourquoi?`, `--Comment?`).
            let vocative_id = vocative_raw.and_then(|v| registry.lookup(v).map(|e| e.id.clone()));

            resolved_turn_speaker = Some(resolve_turn_speaker(
                &mut registry,
                incise,
                vocative_id.as_deref(),
                para_speaker.as_deref(),
                nodes.len(),
            ));

            if let Some((ref spk, _, _, _, _)) = resolved_turn_speaker {
                // Only open an active spoken dialogue turn when this unit actually contains
                // spoken `Dialogue`; an unquoted `InternalMonologue` (`..., songea-t-il.`) must
                // NOT turn subsequent narrative sentences in the same paragraph into `Dialogue`.
                let has_spoken_dialogue = atoms
                    .iter()
                    .any(|a| a.segment_kind == SegmentKind::Dialogue);
                if has_spoken_dialogue {
                    paragraphs[para_id].is_dialogue_turn = true;
                    paragraphs[para_id].macro_speaker_id = spk.clone();
                    para_state.insert(src_para, (para_id, true, Some(spk.clone())));
                }
            }
        } else {
            // Pure narration unit -> harvest character mentions & update `last_narrative_subject`!
            let mentions = extract_narrative_character_mentions(&unit.en_text, &unit.fr_text);
            for (name, gender, is_subj) in mentions {
                registry.record_mention(&name, nodes.len(), gender, false, is_subj);
            }
            registry.record_known_mentions_in_text(&unit.fr_text, nodes.len());
            if !unit.en_text.is_empty() {
                registry.record_known_mentions_in_text(&unit.en_text, nodes.len());
            }
        }

        // Emit one leaf `DeliveryNode` per atomic segment (`Dialogue` / `Attribution` / `Narration`).
        let atom_count = atoms.len();
        for (a_idx, atom) in atoms.into_iter().enumerate() {
            let node_id = nodes.len();

            // Check if trailing narration after a dialogue incise mentions a character subject
            if atom.segment_kind == SegmentKind::Narration && unit_has_dialogue {
                let mentions = extract_narrative_character_mentions(&unit.en_text, &atom.fr_text);
                for (name, gender, is_subj) in mentions {
                    registry.record_mention(&name, node_id, gender, false, is_subj);
                }
            }

            let (speaker_id, addressee_id, attr_source, attr_conf, speech_verb) = match atom
                .segment_kind
            {
                SegmentKind::Narration => {
                    registry.record_narrator(node_id);
                    (
                        NARRATOR_ID.to_string(),
                        None,
                        AttributionSource::NarratorDefault,
                        0.98,
                        None,
                    )
                }
                SegmentKind::Attribution => {
                    registry.record_narrator(node_id);
                    (
                        NARRATOR_ID.to_string(),
                        None,
                        AttributionSource::AttributionTag,
                        0.99,
                        atom.incise.as_ref().map(|i| i.verb.clone()),
                    )
                }
                SegmentKind::Dialogue
                | SegmentKind::InternalMonologue
                | SegmentKind::FreeIndirect => {
                    if let Some((ref spk, ref addr, src, conf, ref verb)) = resolved_turn_speaker {
                        (spk.clone(), addr.clone(), src, conf, verb.clone())
                    } else {
                        (
                            NARRATOR_ID.to_string(),
                            None,
                            AttributionSource::Unresolved,
                            0.30,
                            None,
                        )
                    }
                }
            };

            let (directive, escalation_reasons) = reconcile_node(
                &atom.fr_text,
                &unit.en_text,
                atom.segment_kind,
                speech_verb.as_deref(),
                attr_source,
                attr_conf,
                unit.prosody.as_ref(),
            );
            let needs_llm_escalation = !escalation_reasons.is_empty();

            let (pause_before_ms, pause_after_ms) =
                compute_pauses(unit.prosody.as_ref(), a_idx, atom_count, atom.segment_kind);

            let atom_emphases: Vec<ProjectedWordEmphasis> =
                if unit.word_emphases.is_empty() || atom.segment_kind == SegmentKind::Attribution {
                    Vec::new()
                } else {
                    let atom_words = tokenize_french_words(&atom.fr_text);
                    unit.word_emphases
                        .iter()
                        .filter_map(|we| {
                            let idx = atom_words
                                .iter()
                                .position(|w| w.eq_ignore_ascii_case(&we.fr_word))?;
                            let mut reindexed = we.clone();
                            reindexed.fr_word_index = idx;
                            reindexed.fr_relative_pos = if atom_words.len() <= 1 {
                                0.5
                            } else {
                                idx as f32 / (atom_words.len() - 1) as f32
                            };
                            Some(reindexed)
                        })
                        .collect()
                };

            nodes.push(DeliveryNode {
                node_id,
                paragraph_id: para_id,
                source_unit_index: unit.unit_index,
                fr_text: atom.fr_text,
                en_text: unit.en_text.clone(),
                segment_kind: atom.segment_kind,
                speaker_id: speaker_id.clone(),
                addressee_id: addressee_id.clone(),
                attribution_source: attr_source,
                attribution_confidence: attr_conf,
                speech_verb,
                audio_voice_cluster: None,
                narrator_voice_similarity: None,
                prosody: unit.prosody.clone(),
                word_emphases: atom_emphases,
                directive,
                rhetorical_stance: None,
                arbitration: None,
                vad_ml: None,
                pause_before_ms,
                pause_after_ms,
                needs_llm_escalation,
                escalation_reasons,
            });

            paragraphs[para_id].child_node_ids.push(node_id);
            edges.push(DagEdge::ParentParagraph {
                paragraph_id: para_id,
                node_id,
            });
            edges.push(DagEdge::SpokenBy {
                node_id,
                character_id: speaker_id,
                confidence: attr_conf,
            });
            if let Some(addr) = addressee_id {
                edges.push(DagEdge::AddressedTo {
                    node_id,
                    character_id: addr,
                });
            }
        }
    }

    // Layer B: Optional ECAPA-TDNN audio voice clustering over dialogue lines
    let audio_clusters = match (voice_engine, audio_samples) {
        (Some(eng), Some((samples, sr))) => {
            let clusters = cluster_dialogue_voices(
                eng,
                samples,
                sr,
                &mut nodes,
                cfg.audio_cluster_cosine_threshold,
            )?;
            for node in &nodes {
                if let Some(cid) = node.audio_voice_cluster {
                    registry.record_cluster_vote(&node.speaker_id, cid);
                    edges.push(DagEdge::InVoiceCluster {
                        node_id: node.node_id,
                        cluster_id: cid,
                    });
                }
            }
            clusters
        }
        _ => Vec::new(),
    };

    // Cross-check audio clusters vs text attributions
    check_audio_cluster_consistency(&mut nodes, registry.entities());

    // Build sequential `NextDelivery` DAG edges with transition classification
    for pair in nodes.windows(2) {
        let a = &pair[0];
        let b = &pair[1];
        let pause_ms = b.pause_before_ms.max(a.pause_after_ms);
        let transition = if b.source_unit_index != a.source_unit_index
            && triple
                .units
                .get(b.source_unit_index)
                .is_some_and(|u| u.split_from_changepoint)
        {
            TransitionKind::SuddenShift
        } else if b.paragraph_id != a.paragraph_id {
            TransitionKind::ParagraphBreak
        } else if b.speaker_id != a.speaker_id {
            TransitionKind::SpeakerSwitch
        } else {
            TransitionKind::SmoothContinuation
        };
        edges.push(DagEdge::NextDelivery {
            from_node: a.node_id,
            to_node: b.node_id,
            transition,
            pause_ms,
        });
    }

    let characters = registry.into_entities();
    let active_character_ids: Vec<String> = characters.iter().map(|c| c.id.clone()).collect();
    let scenes = vec![SceneNode {
        scene_id: 0,
        paragraph_ids: paragraphs.iter().map(|p| p.paragraph_id).collect(),
        active_character_ids,
        narrator_id: "narrator".to_string(),
        focal_character_id: None,
        perspective: NarrativePerspective::OmniscientThird,
    }];

    let stats = compute_stats(&nodes, &characters, &audio_clusters);

    let mut dag = ChapterDag {
        scenes,
        paragraphs,
        nodes,
        edges,
        characters,
        audio_clusters,
        stats,
    };
    arbitrate_dag_emotions(&mut dag, None, None, &ArbitrationConfig::default());
    Ok(dag)
}

/// Split a single French paragraph into literary sentences while protecting abbreviations (`M.`,
/// `MM.`, `Dr.`, `etc.`), decimal numbers, and ellipses (`...`).
pub fn split_french_sentences_for_dag(paragraph: &str) -> Vec<String> {
    let clean = paragraph.split_whitespace().collect::<Vec<_>>().join(" ");
    if clean.is_empty() {
        return Vec::new();
    }
    let tokens: Vec<&str> = clean.split(' ').collect();
    let mut sents = Vec::new();
    let mut cur: Vec<&str> = Vec::new();

    for (idx, &tok) in tokens.iter().enumerate() {
        cur.push(tok);
        let trimmed = tok.trim_end_matches(['»', '”', '"', ')', ']']);
        let ends_sent = trimmed.ends_with('.')
            || trimmed.ends_with('!')
            || trimmed.ends_with('?')
            || trimmed.ends_with('…');
        if !ends_sent {
            continue;
        }
        // Protect ellipses (`...`) when followed by a lowercase continuation
        let next_starts_lower = tokens
            .get(idx + 1)
            .and_then(|t| {
                t.trim_start_matches(['«', '“', '(', '–', '—', '-'])
                    .chars()
                    .next()
            })
            .is_some_and(|c| c.is_lowercase());
        if trimmed.ends_with("...") && next_starts_lower {
            continue;
        }
        // Protect standard French abbreviations (`M.`, `MM.`, `Mme.`, `Dr.`, `Pr.`, `etc.`, `St.`)
        let low = trimmed.to_lowercase();
        let is_abbrev = matches!(
            low.as_str(),
            "m." | "mm." | "mme." | "mlle." | "dr." | "pr." | "etc." | "st." | "ste." | "p."
        ) || (trimmed.len() == 2
            && trimmed.ends_with('.')
            && trimmed.chars().next().is_some_and(|c| c.is_uppercase()));
        if is_abbrev {
            continue;
        }
        // Keep `"Bonjour ! dit-il"` / `"Va-t'en ! » répondit"` attached to its lowercase incise!
        if next_starts_lower {
            continue;
        }
        sents.push(cur.join(" "));
        cur.clear();
    }
    if !cur.is_empty() {
        sents.push(cur.join(" "));
    }
    sents
}

fn parse_bare_chapter_number(s: &str) -> Option<u64> {
    let trimmed = s
        .trim()
        .trim_end_matches(['.', ':', '—', '–', '-', ' '])
        .trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.chars().all(|c| c.is_ascii_digit()) {
        let n = trimmed.parse::<u64>().ok()?;
        if (1..=999).contains(&n) {
            return Some(n);
        }
        return None;
    }
    let rv = crate::normalize_fr::parse_roman_numeral(trimmed)?;
    if (1..=200).contains(&rv) {
        return Some(rv);
    }
    None
}

fn is_short_chapter_title(s: &str) -> bool {
    let t = s.trim();
    let len = t.chars().count();
    if !(2..=90).contains(&len) {
        return false;
    }
    // Reject full narrative sentences (`> 45` chars ending in `.`/`!`/`?`)
    if len > 45 && t.ends_with(['.', '!', '?']) {
        return false;
    }
    !t.contains('\n')
}

/// Merge an isolated opening chapter number paragraph (`"1."`, `"IV."`, `"CHAPITRE 2"`) with its
/// adjacent short title paragraph (`"Genèse orbitale"`) into a natural spoken heading
/// (`"Chapitre un : Genèse orbitale"`) so neural TTS ICL never collapses on a bare 1-word `"un."`.
pub fn merge_bare_chapter_heading_paragraphs(mut paras: Vec<String>) -> Vec<String> {
    if paras.is_empty() {
        return paras;
    }
    if let Some(num) = parse_bare_chapter_number(&paras[0]) {
        let num_words = fr_int_to_words(num);
        if paras.len() >= 2 && is_short_chapter_title(&paras[1]) {
            let title = paras.remove(1);
            paras[0] = format!("Chapitre {num_words} : {}", title.trim());
        } else {
            paras[0] = format!("Chapitre {num_words}.");
        }
        return paras;
    }
    let first_low = paras[0].trim().to_lowercase();
    if (first_low.starts_with("chapitre ")
        || first_low.starts_with("prologue")
        || first_low.starts_with("épilogue")
        || first_low.starts_with("epilogue"))
        && paras[0].chars().count() <= 28
        && paras.len() >= 2
        && is_short_chapter_title(&paras[1])
    {
        let title = paras.remove(1);
        let head = paras[0].trim().trim_end_matches(['.', ':', '—', '–', '-']);
        paras[0] = format!("{head} : {}", title.trim());
    }
    paras
}

/// Build a full arbitrated [`ChapterDag`] directly from French chapter text (`FR-only` mode,
/// zero English ebook / zero English audio required).
///
/// Reuses the exact same deterministic French dialogue/incise parser, temporal `CharacterRegistry`,
/// optional whole-book `BookCastBible` priors, `G_text` semantic valence, and temporal narratology
/// smoothing so `liseor render` can synthesize any French novel with Classic ML micro-pauses,
/// Pure-Rust "La Boîte" aside DSP, and studio mastering even when no English audiobook exists.
pub fn build_fr_only_chapter_dag(
    fr_text: &str,
    cast_bible: Option<&BookCastBible>,
    chapter_index: Option<usize>,
) -> Result<ChapterDag> {
    let normalized = fr_text.replace("\r\n", "\n");
    let raw_paras: Vec<String> = normalized
        .split("\n\n")
        .map(|p| p.trim().to_string())
        .filter(|p| !p.is_empty())
        .collect();
    let paras = merge_bare_chapter_heading_paragraphs(raw_paras);

    let mut units = Vec::new();
    let mut unit_index = 0usize;

    for (para_idx, para) in paras.iter().enumerate() {
        for sent in split_french_sentences_for_dag(para) {
            units.push(audiobook_align::ProjectedUnit {
                unit_index,
                bead_index: unit_index,
                bead_type: "fr_only".to_string(),
                paragraph_index_fr: Some(para_idx),
                split_from_changepoint: false,
                bitext_similarity: 1.0,
                en_text: String::new(),
                fr_text: sent,
                en_span: None,
                fr_span: None,
                prosody: None,
                word_emphases: Vec::new(),
            });
            unit_index += 1;
        }
    }

    let report = TripleAlignmentReport {
        en_sentence_count: 0,
        fr_sentence_count: units.len(),
        bead_count: units.len(),
        unit_count: units.len(),
        changepoint_splits: 0,
        median_similarity: 1.0,
        min_similarity: 1.0,
        unmapped_audio_beads: 0,
        units,
    };

    let mut dag =
        build_chapter_dag_with_cast(&report, None, None, cast_bible, DagBuildConfig::default())?;
    arbitrate_dag_emotions(
        &mut dag,
        cast_bible,
        chapter_index,
        &ArbitrationConfig::default(),
    );
    Ok(dag)
}

fn resolve_turn_speaker(
    registry: &mut CharacterRegistry,
    incise: Option<&crate::parser::InciseInfo>,
    vocative_id: Option<&str>,
    para_speaker: Option<&str>,
    node_id: usize,
) -> ResolvedTurnSpeaker {
    let verb = incise.map(|i| i.verb.clone());

    // Rule 1: 1st-person incise (`dis-je`, `demandai-je`, `I said`, `said I`)
    if let Some(inc) = incise {
        if inc.is_first_person {
            let spk_id = registry.record_protagonist_speaker(node_id);
            let addr = vocative_id
                .filter(|&v| v != spk_id.as_str())
                .map(ToString::to_string)
                .or_else(|| registry.infer_addressee(&spk_id, node_id));
            return (spk_id, addr, AttributionSource::ExplicitIncise, 0.99, verb);
        }

        // Rule 1b: Explicit named speaker inside incise (`s'écria Ogilvy`, `demanda Henderson`)
        if let Some(ref raw_name) = inc.explicit_name {
            if let Some(spk_id) =
                registry.record_mention(raw_name, node_id, inc.pronoun_gender, true, false)
            {
                let addr = vocative_id
                    .filter(|&v| v != spk_id.as_str())
                    .map(ToString::to_string)
                    .or_else(|| registry.infer_addressee(&spk_id, node_id));
                return (spk_id, addr, AttributionSource::ExplicitIncise, 0.97, verb);
            }
        }

        // Rule 2: Pronominal incise (`cria-t-il`, `fit-il`, `he called`, `he said`)
        if inc.pronoun_gender != GenderHint::Unknown {
            if let Some(spk_id) =
                registry.resolve_pronoun_speaker(inc.pronoun_gender, vocative_id, node_id)
            {
                registry.update_gender(&spk_id, inc.pronoun_gender);
                registry.note_dialogue_speaker(&spk_id, node_id);
                let addr = vocative_id
                    .filter(|&v| v != spk_id.as_str())
                    .map(ToString::to_string)
                    .or_else(|| registry.infer_addressee(&spk_id, node_id));
                return (spk_id, addr, AttributionSource::PronounSubject, 0.88, verb);
            }
        }
    }

    // Rule 3: Continuation inside the same dialogue paragraph (`[p=8]`, `[p=14]`, `[p=15]`).
    // Never keep `para_speaker` when the dialogue explicitly addresses that same character as a
    // vocative (`"Tu peux aller voir, Tecker."` cannot be spoken BY Tecker!).
    if let Some(spk) = para_speaker {
        if spk != NARRATOR_ID && vocative_id != Some(spk) {
            registry.note_dialogue_speaker(spk, node_id);
            let addr = vocative_id
                .filter(|&v| v != spk)
                .map(ToString::to_string)
                .or_else(|| registry.infer_addressee(spk, node_id));
            return (
                spk.to_string(),
                addr,
                AttributionSource::ParagraphContinuation,
                0.95,
                verb,
            );
        }
    }

    // Rule 4: Unattributed dialogue turn -> 2-person conversational alternation (`A <-> B`).
    // Respect vocative exclusion: if the alternating candidate is the vocative addressee, flip
    // to the other speaker in the active exchange pair.
    if let Some((mut alt_spk, mut alt_addr)) = registry.alternate_exchange_speaker() {
        if vocative_id == Some(alt_spk.as_str()) {
            if let Some(other) = registry
                .exchange_pair
                .iter()
                .flatten()
                .find(|id| Some(id.as_str()) != vocative_id && id.as_str() != NARRATOR_ID)
                .cloned()
            {
                alt_addr = Some(alt_spk);
                alt_spk = other;
            }
        }
        registry.note_dialogue_speaker(&alt_spk, node_id);
        let addr = vocative_id
            .filter(|&v| v != alt_spk.as_str())
            .map(ToString::to_string)
            .or(alt_addr);
        return (
            alt_spk,
            addr,
            AttributionSource::DialogueAlternation,
            0.85,
            verb,
        );
    }

    // Rule 5: Unresolved -> flag for surgical Layer-C LLM arbitration
    (
        NARRATOR_ID.to_string(),
        vocative_id.map(ToString::to_string),
        AttributionSource::Unresolved,
        0.30,
        verb,
    )
}

fn compute_pauses(
    prosody: Option<&audiobook_prosody::ProsodicSpanSummary>,
    atom_idx: usize,
    atom_count: usize,
    kind: SegmentKind,
) -> (u32, u32) {
    let raw_pre = prosody
        .map(|p| p.pause_before_ms.min(1_500) as u32)
        .unwrap_or(120);
    let raw_post = prosody
        .map(|p| p.pause_after_ms.min(1_500) as u32)
        .unwrap_or(280);

    let pre = if atom_idx == 0 {
        raw_pre.clamp(60, 1_200)
    } else if kind == SegmentKind::Attribution {
        90
    } else {
        110
    };
    let post = if atom_idx + 1 == atom_count {
        raw_post.clamp(120, 1_200)
    } else if kind == SegmentKind::Attribution {
        100
    } else {
        90
    };
    (pre, post)
}

fn compute_stats(
    nodes: &[DeliveryNode],
    characters: &[CharacterEntity],
    audio_clusters: &[AudioVoiceCluster],
) -> DagCoverageStats {
    let total_nodes = nodes.len();
    let mut narration_nodes = 0;
    let mut dialogue_nodes = 0;
    let mut attribution_nodes = 0;
    let mut internal_monologue_nodes = 0;
    let mut free_indirect_nodes = 0;
    let mut dialogue_attributed_without_llm = 0;
    let mut llm_escalation_count = 0;
    let mut text_audio_conflicts = 0;

    for n in nodes {
        match n.segment_kind {
            SegmentKind::Narration => narration_nodes += 1,
            SegmentKind::Dialogue => {
                dialogue_nodes += 1;
                if n.attribution_confidence >= 0.75 && n.speaker_id != NARRATOR_ID {
                    dialogue_attributed_without_llm += 1;
                }
            }
            SegmentKind::Attribution => attribution_nodes += 1,
            SegmentKind::InternalMonologue => internal_monologue_nodes += 1,
            SegmentKind::FreeIndirect => free_indirect_nodes += 1,
        }
        if n.needs_llm_escalation {
            llm_escalation_count += 1;
        }
        if n.escalation_reasons
            .contains(&EscalationReason::TextAudioConflict)
        {
            text_audio_conflicts += 1;
        }
    }

    let total_resolved_without_llm = total_nodes.saturating_sub(llm_escalation_count);
    let pct = |num: usize, den: usize| -> f32 {
        if den == 0 {
            100.0
        } else {
            (num as f32 * 100.0) / den as f32
        }
    };

    DagCoverageStats {
        total_nodes,
        narration_nodes,
        dialogue_nodes,
        attribution_nodes,
        internal_monologue_nodes,
        free_indirect_nodes,
        characters_discovered: characters.len().saturating_sub(1), // exclude narrator
        dialogue_attributed_without_llm,
        dialogue_attribution_pct: pct(dialogue_attributed_without_llm, dialogue_nodes),
        total_resolved_without_llm,
        total_resolved_without_llm_pct: pct(total_resolved_without_llm, total_nodes),
        llm_escalation_count,
        llm_escalation_pct: pct(llm_escalation_count, total_nodes),
        audio_clusters_found: audio_clusters.len(),
        text_audio_conflicts,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use audiobook_align::ProjectedUnit;

    fn mk_unit(idx: usize, para: usize, en: &str, fr: &str) -> ProjectedUnit {
        ProjectedUnit {
            unit_index: idx,
            bead_index: idx,
            bead_type: "1:1".into(),
            paragraph_index_fr: Some(para),
            split_from_changepoint: false,
            bitext_similarity: 0.90,
            en_text: en.into(),
            fr_text: fr.into(),
            en_span: None,
            fr_span: None,
            prosody: None,
            word_emphases: Vec::new(),
        }
    }

    #[test]
    fn resolves_full_ogilvy_henderson_dialogue_exchange_with_zero_llm_calls() {
        let units =
            vec![
            mk_unit(
                0,
                10,
                "When Ogilvy saw Henderson in his garden, he called over the palings.",
                "Quand Ogilvy vit Henderson dans son jardin, il l’appela par-dessus la clôture.",
            ),
            mk_unit(
                1,
                11,
                "“Henderson,” he called, “you saw that shooting star last night?”",
                "--Henderson! cria-t-il, avez-vous vu le météore, cette nuit?",
            ),
            mk_unit(2, 12, "“Well?” said Henderson.", "--Eh bien? demanda Henderson."),
            mk_unit(
                3,
                13,
                "“It’s out on Horsell Common now.”",
                "--Il est là-bas, sur la lande, maintenant.",
            ),
            mk_unit(
                4,
                14,
                "“Good Lord!” said Henderson. “Fallen meteorite!”",
                "--Diable! fit Henderson, un météore qui est tombé.",
            ),
            mk_unit(5, 14, "“That’s good.”", "Bonne affaire."),
            mk_unit(
                6,
                15,
                "“But it’s something more than a meteorite.”",
                "--Mais c’est bien plus qu’un météorite.",
            ),
            mk_unit(
                7,
                16,
                "Henderson stood up with his spade in his hand.",
                "Henderson se redressa, la bêche à la main.",
            ),
            mk_unit(
                8,
                17,
                "“What’s that?” he said. He was deaf in one ear.",
                "--Comment? fit-il.--Il est sourd d’une oreille.",
            ),
        ];

        let report = TripleAlignmentReport {
            en_sentence_count: units.len(),
            fr_sentence_count: units.len(),
            bead_count: units.len(),
            unit_count: units.len(),
            changepoint_splits: 0,
            median_similarity: 0.9,
            min_similarity: 0.9,
            unmapped_audio_beads: 0,
            units,
        };

        let dag = build_chapter_dag(&report, None, None, DagBuildConfig::default()).unwrap();
        let dialogue_speakers: Vec<(&str, &str)> = dag
            .nodes
            .iter()
            .filter(|n| n.segment_kind == SegmentKind::Dialogue)
            .map(|n| (n.speaker_id.as_str(), n.fr_text.as_str()))
            .collect();

        assert_eq!(
            dialogue_speakers,
            vec![
                ("ogilvy", "Henderson!"),
                ("ogilvy", "avez-vous vu le météore, cette nuit?"),
                ("henderson", "Eh bien?"),
                ("ogilvy", "Il est là-bas, sur la lande, maintenant."),
                ("henderson", "Diable!"),
                ("henderson", "un météore qui est tombé."),
                ("henderson", "Bonne affaire."),
                ("ogilvy", "Mais c’est bien plus qu’un météorite."),
                ("henderson", "Comment?"),
            ]
        );
        assert_eq!(dag.stats.llm_escalation_count, 0);
        assert_eq!(dag.stats.dialogue_attribution_pct, 100.0);
    }

    #[test]
    fn builds_fr_only_dag_preserving_french_incises_and_abbreviations() {
        let fr = "Le Dr Martin observa l'horizon en silence.\n\n\
                  – C'est impossible ! s'écria Nadia en reculant.\n\n\
                  – Calmez-vous, répondit Martin avec froideur.";
        let dag = build_fr_only_chapter_dag(fr, None, Some(1)).unwrap();
        assert!(
            dag.nodes.len() >= 4,
            "expected >=4 nodes, got {}",
            dag.nodes.len()
        );
        assert!(
            dag.nodes[0].fr_text.contains("Dr Martin"),
            "Dr. must not split sentence: {}",
            dag.nodes[0].fr_text
        );
        let dlgs: Vec<(&str, &str)> = dag
            .nodes
            .iter()
            .filter(|n| n.segment_kind == SegmentKind::Dialogue)
            .map(|n| (n.speaker_id.as_str(), n.fr_text.as_str()))
            .collect();
        assert_eq!(dlgs.len(), 2, "got: {dlgs:?}");
        assert_eq!(dlgs[0].0, "nadia");
        assert_eq!(dlgs[1].0, "martin");
    }

    #[test]
    fn fr_only_dag_resolves_feminine_pronoun_with_cast_bible_gender() {
        use crate::character_sheet::{
            AgeBand, CharacterGender, CharacterSheet, CoreTemperament, PhysicalVocalAnatomy,
            SocialPosture, TemperamentKind,
        };
        let bible = BookCastBible {
            book_title: "Synthetic".into(),
            characters: vec![
                CharacterSheet {
                    character_id: "ines".into(),
                    canonical_name: "Inès".into(),
                    aliases: vec![],
                    social_role: None,
                    social_posture: SocialPosture::Neutral,
                    anatomy: PhysicalVocalAnatomy {
                        gender: CharacterGender::Female,
                        age_band: AgeBand::Elderly,
                        ..Default::default()
                    },
                    temperament: CoreTemperament {
                        primary: TemperamentKind::Austere,
                        secondary_traits: vec![],
                    },
                    arc_modifiers: vec![],
                    voice_design: None,
                },
                CharacterSheet {
                    character_id: "tomas".into(),
                    canonical_name: "Tomas".into(),
                    aliases: vec![],
                    social_role: None,
                    social_posture: SocialPosture::Neutral,
                    anatomy: PhysicalVocalAnatomy {
                        gender: CharacterGender::Male,
                        age_band: AgeBand::YoungAdult,
                        ..Default::default()
                    },
                    temperament: CoreTemperament {
                        primary: TemperamentKind::Earnest,
                        secondary_traits: vec![],
                    },
                    arc_modifiers: vec![],
                    voice_design: None,
                },
            ],
            vocal_sheets: vec![],
            relations: vec![],
        };
        let fr = "Inès serra l’épaule de Tomas et fixa la porte close.\n\n\
                  — Alors cette nuit, conclut-elle à voix basse, personne ne sortira vivant.";
        let dag = build_fr_only_chapter_dag(fr, Some(&bible), Some(1)).unwrap();
        let dlgs: Vec<&str> = dag
            .nodes
            .iter()
            .filter(|n| n.segment_kind == SegmentKind::Dialogue)
            .map(|n| n.speaker_id.as_str())
            .collect();
        assert!(!dlgs.is_empty());
        assert!(
            dlgs.iter().all(|&s| s == "ines"),
            "feminine pronoun `conclut-elle` must resolve to ines, got {dlgs:?}"
        );
    }

    #[test]
    fn merges_bare_opening_chapter_number_with_title() {
        let fr = "1.\n\nGenèse orbitale\n\nLe ciel était sombre au-dessus de la cité.";
        let dag = build_fr_only_chapter_dag(fr, None, Some(1)).unwrap();
        assert_eq!(dag.nodes[0].fr_text, "Chapitre un : Genèse orbitale");
        assert!(dag.nodes[1].fr_text.contains("Le ciel était sombre"));

        let roman = merge_bare_chapter_heading_paragraphs(vec![
            "IV.".into(),
            "Un peu d'algèbre".into(),
            "Corps du chapitre.".into(),
        ]);
        assert_eq!(roman[0], "Chapitre quatre : Un peu d'algèbre");
        assert_eq!(roman.len(), 2);

        let no_title = merge_bare_chapter_heading_paragraphs(vec![
            "2.".into(),
            "Un très long paragraphe d'ouverture qui raconte directement l'histoire sans aucun titre séparé.".into(),
        ]);
        assert_eq!(no_title[0], "Chapitre deux.");
        assert_eq!(no_title.len(), 2);
    }

    #[test]
    fn fr_only_thought_incise_does_not_turn_following_sentence_into_dialogue() {
        let fr = "Marc souffla lentement. Quelle erreur d’avoir laissé un débutant ici, songea-t-il amèrement. Ce fort tout entier tombe en ruine depuis des années.";
        let dag = build_fr_only_chapter_dag(fr, None, Some(1)).unwrap();
        let spoken_dialogue_count = dag
            .nodes
            .iter()
            .filter(|n| n.segment_kind == SegmentKind::Dialogue)
            .count();
        assert_eq!(
            spoken_dialogue_count,
            0,
            "sentence after `songea-t-il` must remain narration/monologue, got: {:?}",
            dag.nodes
                .iter()
                .map(|n| (&n.segment_kind, &n.fr_text))
                .collect::<Vec<_>>()
        );
    }
}
