//! Unified Layer A + B (`ModernBookNLP`) + C (`gemini-3.5-flash`) DAG enrichment pipeline.
//!
//! Aligns `ModernBookNLP` (`ModernBERT-large` T2000) full-context speaker predictions onto
//! Layer-A `DeliveryNode`s, passes them alongside measured `audiobook-prosody` cues to
//! surgical dialogue-only `gemini-3.5-flash`, and applies the reconciled speaker IDs,
//! canonical character profiles (`voice_design_hint`), emotions, and edges back into
//! `ChapterDag` ready for Brick #5 TTS rendering.

use std::collections::{BTreeMap, HashMap, HashSet};

use anyhow::Result;
use audiobook_tts::{EmotionBucket, SegmentKind};
use serde::{Deserialize, Serialize};

use crate::characters::NARRATOR_ID;
use crate::gemini::{
    CharacterLedger, GeminiChapterReport, GeminiDialogueClient, GeminiNodeAttribution, GeminiUsage,
};
use crate::modern_qa::{ModernBookNlpQa, ModernQaChapterReport};
use crate::reconcile::{smooth_dag_emotions, SmoothingConfig};
use crate::schema::{
    AttributionSource, ChapterDag, CharacterEntity, DagCoverageStats, DagEdge, GenderHint,
    TransitionKind,
};

/// Summary telemetry returned by [`enrich_chapter_dag_abc`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnrichmentSummary {
    pub chapter: String,
    pub modern_qa_quotes: usize,
    pub modern_qa_hints_mapped: usize,
    pub modern_qa_ms: f64,
    pub gemini_nodes_updated: usize,
    pub gemini_reclassified_narration: usize,
    pub gemini_ms: f64,
    pub gemini_usage: GeminiUsage,
    pub final_characters: usize,
}

/// Align English `ModernBookNLP` quote predictions onto Layer-A dialogue `DeliveryNode`s
/// by normalized token overlap / substring containment, returning `node_id -> "Speaker(prob)"`.
pub fn map_modern_qa_hints(
    dag: &ChapterDag,
    modern: &ModernQaChapterReport,
) -> HashMap<usize, String> {
    let mut hints = HashMap::new();
    if modern.predictions.is_empty() {
        return hints;
    }

    let q_tokens: Vec<(usize, String, HashSet<String>)> = modern
        .predictions
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let norm = normalize_alnum(&p.quote_text);
            let set: HashSet<String> = norm
                .split_whitespace()
                .filter(|w| w.len() >= 2)
                .map(ToString::to_string)
                .collect();
            (i, norm, set)
        })
        .collect();

    for node in &dag.nodes {
        if !matches!(
            node.segment_kind,
            SegmentKind::Dialogue | SegmentKind::InternalMonologue | SegmentKind::FreeIndirect
        ) {
            continue;
        }
        let en_norm = normalize_alnum(&node.en_text);
        if en_norm.is_empty() {
            continue;
        }
        let en_set: HashSet<String> = en_norm
            .split_whitespace()
            .filter(|w| w.len() >= 2)
            .map(ToString::to_string)
            .collect();

        let mut best: Option<(usize, f32)> = None;
        for (q_idx, q_norm, q_set) in &q_tokens {
            if q_norm.is_empty() {
                continue;
            }
            let score = if en_norm.contains(q_norm.as_str()) || q_norm.contains(en_norm.as_str()) {
                let ratio = (q_norm.len().min(en_norm.len()) as f32)
                    / (q_norm.len().max(en_norm.len()) as f32);
                0.70 + 0.30 * ratio
            } else if !en_set.is_empty() && !q_set.is_empty() {
                let inter = en_set.intersection(q_set).count() as f32;
                let min_sz = en_set.len().min(q_set.len()) as f32;
                inter / min_sz
            } else {
                0.0
            };

            if score >= 0.45 && best.is_none_or(|(_, s)| score > s) {
                best = Some((*q_idx, score));
            }
        }

        if let Some((q_idx, _)) = best {
            let pred = &modern.predictions[q_idx];
            if let Some(ref spk) = pred.resolved_speaker {
                hints.insert(
                    node.node_id,
                    format!(
                        "{spk}({:.2})",
                        pred.raw_best_prob.max(pred.entity_only_prob)
                    ),
                );
            }
        }
    }

    hints
}

/// Run the full **Layer A + B (`ModernBookNLP`) + C (`gemini-3.5-flash`)** enrichment pass
/// in-place on `dag`.
pub fn enrich_chapter_dag_abc(
    dag: &mut ChapterDag,
    en_chapter_text: &str,
    chapter_label: &str,
    modern_qa: Option<&ModernBookNlpQa>,
    gemini_client: Option<&GeminiDialogueClient>,
    ledger: &mut CharacterLedger,
) -> Result<EnrichmentSummary> {
    let modern_report = match modern_qa {
        Some(qa) => Some(qa.attribute_chapter(en_chapter_text)?),
        None => None,
    };
    let modern_hints = modern_report
        .as_ref()
        .map(|mr| map_modern_qa_hints(dag, mr));

    let (gemini_report, updated, reclass) = match gemini_client {
        Some(client) => {
            let rep = client.annotate_chapter_dialogue(
                chapter_label,
                dag,
                ledger,
                modern_hints.as_ref(),
            )?;
            let (u, r) = apply_gemini_enrichment(dag, &rep, ledger);
            (Some(rep), u, r)
        }
        None => {
            // Optional Layer-B-only fallback if Gemini is omitted
            if let Some(ref mr) = modern_report {
                apply_modern_only_fallback(dag, mr);
            }
            (None, 0, 0)
        }
    };

    Ok(EnrichmentSummary {
        chapter: chapter_label.to_string(),
        modern_qa_quotes: modern_report.as_ref().map_or(0, |r| r.quote_count),
        modern_qa_hints_mapped: modern_hints.as_ref().map_or(0, HashMap::len),
        modern_qa_ms: modern_report.as_ref().map_or(0.0, |r| r.elapsed_ms),
        gemini_nodes_updated: updated,
        gemini_reclassified_narration: reclass,
        gemini_ms: gemini_report.as_ref().map_or(0.0, |r| r.elapsed_ms),
        gemini_usage: gemini_report
            .as_ref()
            .map(|r| r.usage.clone())
            .unwrap_or_default(),
        final_characters: dag.characters.len(),
    })
}

/// Apply reconciled Gemini Layer-C attributions + `CharacterLedger` `voice_design_hint` profiles
/// onto `dag`, preserving measured acoustic prosody & pauses while rebuilding edges and stats.
pub fn apply_gemini_enrichment(
    dag: &mut ChapterDag,
    gemini: &GeminiChapterReport,
    ledger: &CharacterLedger,
) -> (usize, usize) {
    let attr_map: HashMap<usize, &GeminiNodeAttribution> =
        gemini.attributions.iter().map(|a| (a.node_id, a)).collect();

    let mut updated = 0usize;
    let mut reclassified_narration = 0usize;

    for node in &mut dag.nodes {
        let Some(attr) = attr_map.get(&node.node_id) else {
            continue;
        };
        updated += 1;

        let new_kind = parse_segment_kind(&attr.segment_kind);
        if new_kind == SegmentKind::Narration && node.segment_kind != SegmentKind::Narration {
            reclassified_narration += 1;
        }
        node.segment_kind = new_kind;

        let spk = attr.speaker_id.trim().to_ascii_lowercase();
        node.speaker_id = if new_kind == SegmentKind::Narration || spk.is_empty() {
            NARRATOR_ID.to_string()
        } else {
            spk
        };
        node.addressee_id = attr
            .addressee_id
            .as_deref()
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty() && s != &node.speaker_id && s != NARRATOR_ID);

        node.attribution_source = if new_kind == SegmentKind::Narration {
            AttributionSource::NarratorDefault
        } else {
            AttributionSource::LlmReconciled
        };
        node.attribution_confidence = 0.98;
        node.needs_llm_escalation = false;
        node.escalation_reasons.clear();

        // Reconcile emotion + intensity + pacing note while keeping measured acoustic pacing!
        let emo = parse_gemini_emotion(&attr.emotion);
        node.directive.segment_kind = new_kind;
        node.directive.emotion = emo;
        node.directive.intensity = attr.intensity.clamp(0.30, 0.95);
        if let Some(ref note) = attr.pacing_note {
            let trimmed = note.trim();
            if !trimmed.is_empty() {
                node.directive.free_note = Some(trimmed.to_string());
            }
        }
    }

    rebuild_characters_and_edges(dag, ledger);
    smooth_dag_emotions(dag, SmoothingConfig::default());
    (updated, reclassified_narration)
}

fn apply_modern_only_fallback(dag: &mut ChapterDag, modern: &ModernQaChapterReport) {
    let hints = map_modern_qa_hints(dag, modern);
    for node in &mut dag.nodes {
        if node.attribution_source == AttributionSource::Unresolved {
            if let Some(h) = hints.get(&node.node_id) {
                if let Some(name) = h.split('(').next() {
                    let slug = slugify(name);
                    if !slug.is_empty() {
                        node.speaker_id = slug;
                        node.attribution_source = AttributionSource::ModernBookNlp;
                        node.attribution_confidence = 0.85;
                    }
                }
            }
        }
    }
}

fn rebuild_characters_and_edges(dag: &mut ChapterDag, ledger: &CharacterLedger) {
    // 1. Rebuild clean character list from actual speakers + ledger metadata
    let mut existing_by_id: HashMap<String, CharacterEntity> = dag
        .characters
        .drain(..)
        .map(|c| (c.id.clone(), c))
        .collect();

    let mut narrator = existing_by_id
        .remove(NARRATOR_ID)
        .unwrap_or(CharacterEntity {
            id: NARRATOR_ID.to_string(),
            canonical_name: "Narrator".to_string(),
            aliases: vec!["narrator".to_string()],
            gender_hint: GenderHint::Male,
            mention_count: 0,
            dialogue_node_count: 0,
            first_seen_node: 0,
            last_seen_node: 0,
            audio_cluster_votes: BTreeMap::new(),
            voice_design_hint: None,
        });
    if narrator.voice_design_hint.is_none() {
        narrator.voice_design_hint = Some(
            "Native Metropolitan French male literary audiobook narrator from France, pure Parisian French pronunciation with zero English or foreign accent, warm resonant baritone, crisp studio diction, poised storytelling delivery"
                .to_string(),
        );
    }

    let mut char_map: BTreeMap<String, CharacterEntity> = BTreeMap::new();
    for (id, lc) in &ledger.characters {
        let prev = existing_by_id.remove(id);
        let gender = match lc.gender.to_ascii_lowercase().as_str() {
            "male" => GenderHint::Male,
            "female" => GenderHint::Female,
            _ => GenderHint::Unknown,
        };
        let voice_hint = ensure_native_french_voice_prompt(&lc.voice_design_fr);
        char_map.insert(
            id.clone(),
            CharacterEntity {
                id: id.clone(),
                canonical_name: lc.canonical_name.clone(),
                aliases: lc.aliases.clone(),
                gender_hint: gender,
                mention_count: prev.as_ref().map_or(0, |p| p.mention_count),
                dialogue_node_count: 0,
                first_seen_node: usize::MAX,
                last_seen_node: 0,
                audio_cluster_votes: prev.map_or_else(BTreeMap::new, |p| p.audio_cluster_votes),
                voice_design_hint: Some(voice_hint),
            },
        );
    }

    narrator.mention_count = 0;
    for node in &dag.nodes {
        if node.speaker_id == NARRATOR_ID {
            narrator.mention_count += 1;
            narrator.last_seen_node = node.node_id;
        } else {
            let ent = char_map
                .entry(node.speaker_id.clone())
                .or_insert_with(|| CharacterEntity {
                    id: node.speaker_id.clone(),
                    canonical_name: node.speaker_id.clone(),
                    aliases: vec![node.speaker_id.clone()],
                    gender_hint: GenderHint::Unknown,
                    mention_count: 0,
                    dialogue_node_count: 0,
                    first_seen_node: node.node_id,
                    last_seen_node: node.node_id,
                    audio_cluster_votes: BTreeMap::new(),
                    voice_design_hint: None,
                });
            ent.mention_count += 1;
            ent.dialogue_node_count += 1;
            ent.first_seen_node = ent.first_seen_node.min(node.node_id);
            ent.last_seen_node = ent.last_seen_node.max(node.node_id);
        }
    }

    let mut final_chars = vec![narrator];
    for (_, mut c) in char_map {
        if c.first_seen_node == usize::MAX {
            c.first_seen_node = 0;
        }
        // Keep characters that either speak in this chapter or are in the active ledger
        final_chars.push(c);
    }
    dag.characters = final_chars;

    // 2. Rebuild paragraph macro_speaker_id + edges cleanly
    for para in &mut dag.paragraphs {
        if let Some(first_dial) = para
            .child_node_ids
            .iter()
            .filter_map(|&nid| dag.nodes.get(nid))
            .find(|n| n.segment_kind == SegmentKind::Dialogue)
        {
            para.is_dialogue_turn = true;
            para.macro_speaker_id = first_dial.speaker_id.clone();
        } else {
            para.is_dialogue_turn = false;
            para.macro_speaker_id = NARRATOR_ID.to_string();
        }
    }

    // Preserve SuddenShift transitions from prior edges when rebuilding
    let sudden_targets: HashSet<usize> = dag
        .edges
        .iter()
        .filter_map(|e| match e {
            DagEdge::NextDelivery {
                to_node,
                transition: TransitionKind::SuddenShift,
                ..
            } => Some(*to_node),
            _ => None,
        })
        .collect();

    let mut edges = Vec::new();
    for node in &dag.nodes {
        edges.push(DagEdge::ParentParagraph {
            paragraph_id: node.paragraph_id,
            node_id: node.node_id,
        });
        edges.push(DagEdge::SpokenBy {
            node_id: node.node_id,
            character_id: node.speaker_id.clone(),
            confidence: node.attribution_confidence,
        });
        if let Some(ref addr) = node.addressee_id {
            edges.push(DagEdge::AddressedTo {
                node_id: node.node_id,
                character_id: addr.clone(),
            });
        }
        if let Some(cid) = node.audio_voice_cluster {
            edges.push(DagEdge::InVoiceCluster {
                node_id: node.node_id,
                cluster_id: cid,
            });
        }
    }
    for pair in dag.nodes.windows(2) {
        let a = &pair[0];
        let b = &pair[1];
        let pause_ms = b.pause_before_ms.max(a.pause_after_ms);
        let transition = if sudden_targets.contains(&b.node_id) {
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
    dag.edges = edges;

    if let Some(scene) = dag.scenes.first_mut() {
        scene.active_character_ids = dag.characters.iter().map(|c| c.id.clone()).collect();
    }

    // 3. Recompute stats
    dag.stats = recompute_stats(dag);
}

fn recompute_stats(dag: &ChapterDag) -> DagCoverageStats {
    let total = dag.nodes.len();
    let mut narr = 0;
    let mut dial = 0;
    let mut attr = 0;
    let mut mono = 0;
    let mut fid = 0;
    let mut dial_attr = 0;
    let mut esc = 0;

    for n in &dag.nodes {
        match n.segment_kind {
            SegmentKind::Narration => narr += 1,
            SegmentKind::Dialogue => {
                dial += 1;
                if n.attribution_confidence >= 0.75 && n.speaker_id != NARRATOR_ID {
                    dial_attr += 1;
                }
            }
            SegmentKind::Attribution => attr += 1,
            SegmentKind::InternalMonologue => mono += 1,
            SegmentKind::FreeIndirect => fid += 1,
        }
        if n.needs_llm_escalation {
            esc += 1;
        }
    }

    let pct = |num: usize, den: usize| -> f32 {
        if den == 0 {
            100.0
        } else {
            (num as f32 * 100.0) / den as f32
        }
    };
    let resolved = total.saturating_sub(esc);

    DagCoverageStats {
        total_nodes: total,
        narration_nodes: narr,
        dialogue_nodes: dial,
        attribution_nodes: attr,
        internal_monologue_nodes: mono,
        free_indirect_nodes: fid,
        characters_discovered: dag.characters.len().saturating_sub(1),
        dialogue_attributed_without_llm: dial_attr,
        dialogue_attribution_pct: pct(dial_attr, dial),
        total_resolved_without_llm: resolved,
        total_resolved_without_llm_pct: pct(resolved, total),
        llm_escalation_count: esc,
        llm_escalation_pct: pct(esc, total),
        audio_clusters_found: dag.audio_clusters.len(),
        text_audio_conflicts: 0,
    }
}

/// Ensure every `VoiceDesign` prompt explicitly locks native Metropolitan French pronunciation
/// to prevent foreign/British accents when English proper nouns appear in French literary text.
pub fn ensure_native_french_voice_prompt(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches('.');
    let lower = trimmed.to_ascii_lowercase();
    if lower.contains("zero english") || lower.contains("metropolitan french") {
        trimmed.to_string()
    } else if trimmed.is_empty() {
        "Native Metropolitan French speaker from France, pure standard French pronunciation with zero English or foreign accent, clear expressive audiobook actor".to_string()
    } else {
        format!(
            "Native Metropolitan French speaker from France with pure standard French pronunciation and zero English accent; {trimmed}"
        )
    }
}

fn parse_segment_kind(s: &str) -> SegmentKind {
    match s.trim().to_ascii_lowercase().as_str() {
        "dialogue" => SegmentKind::Dialogue,
        "internal_monologue" => SegmentKind::InternalMonologue,
        "free_indirect" => SegmentKind::FreeIndirect,
        "attribution" => SegmentKind::Attribution,
        _ => SegmentKind::Narration,
    }
}

fn parse_gemini_emotion(s: &str) -> EmotionBucket {
    match s.trim().to_ascii_lowercase().as_str() {
        "fear" => EmotionBucket::Fear,
        "tense" | "awe" => EmotionBucket::Tense,
        "anger" => EmotionBucket::Anger,
        "sadness" | "sad" => EmotionBucket::Sad,
        "joy" | "warm" => EmotionBucket::Warm,
        "whisper" => EmotionBucket::Whisper,
        "ironic" => EmotionBucket::Ironic,
        "cold" => EmotionBucket::Cold,
        _ => EmotionBucket::Neutral,
    }
}

fn normalize_alnum(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_space = true;
    for ch in s.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
            prev_space = false;
        } else if !prev_space {
            out.push(' ');
            prev_space = true;
        }
    }
    out.trim().to_string()
}

fn slugify(s: &str) -> String {
    let low = s.trim().to_ascii_lowercase();
    if low.contains("protagonist") || low == "i" {
        return "protagonist".to_string();
    }
    low.chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect::<String>()
        .trim_matches('_')
        .to_string()
}
