//! Hexagonal Ports & Adapters for Human-in-the-Loop and LLM review of Liseor's
//! 4-layer Cast Bible (`BookCastBible`) and per-chapter Narrative DAG (`ChapterDag`).
//!
//! # Architecture
//!
//! All editorial intelligence — whether deterministic (`0 LLM`), cloud/local LLM, headless JSON
//! patches, or the interactive local React/MUI Studio UI — targets the exact same domain ports
//! and validated mutation primitives:
//!
//! - [`CastReviewPort`] — reviews or refines Layers 1–3 (`CharacterSheet` + `VocalSheet` + chapter arcs).
//! - [`ChapterReviewPort`] — reviews or refines Layer 4 (`DeliveryNode` speaker, emotion, stance,
//!   pauses, and projected word emphases).
//! - Shared domain operations ([`merge_characters`], [`apply_cast_character_update`],
//!   [`apply_node_patch`], [`atomic_write_json`]) enforce invariants, normalize aliases/word indices,
//!   rewrite cross-references consistently, and stamp [`ReviewProvenance`] on every decision.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use audiobook_align::{tokenize_french_words, ProjectedWordEmphasis};
use audiobook_tts::{EmotionBucket, Pacing, SegmentKind};
use serde::{Deserialize, Serialize};

use crate::character_sheet::{
    build_deterministic_character_sheets, compile_vocal_sheets, BookCastBible, CharacterSheet,
    MinedCharacterEvidence, RhetoricalStance, VocalSheet,
};
use crate::characters::fold_diacritics_slug;
use crate::gemini::GeminiDialogueClient;
use crate::render::{ReadingProfile, ReadingStyle, SingleNarratorBlock};
use crate::schema::{AttributionSource, ChapterDag, DagEdge, DeliveryNode};

/// Provenance recorded on reviewed character sheets, vocal sheets, and node overrides.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReviewProvenance {
    Deterministic,
    Llm,
    Human,
}

impl ReviewProvenance {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Deterministic => "deterministic",
            Self::Llm => "llm",
            Self::Human => "human",
        }
    }
}

/// Port for compiling or reviewing a whole-book 4-layer [`BookCastBible`] (Layers 1–3).
pub trait CastReviewPort {
    fn adapter_name(&self) -> &'static str;
    fn provenance(&self) -> ReviewProvenance;

    fn review_cast_bible(
        &self,
        book_title: &str,
        evidence: &[MinedCharacterEvidence],
        draft: BookCastBible,
    ) -> Result<BookCastBible>;
}

/// Port for reviewing or refining a chapter [`ChapterDag`] (Layer 4 node-level direction).
pub trait ChapterReviewPort {
    fn adapter_name(&self) -> &'static str;
    fn provenance(&self) -> ReviewProvenance;

    fn review_chapter_dag(
        &self,
        dag: ChapterDag,
        cast_bible: Option<&BookCastBible>,
    ) -> Result<ChapterDag>;
}

/// Interactive single-line / single-block voice audition request targeting [`AuditionPort`].
/// Accepts optional unsaved draft overrides (`character_override`, `vocal_override`, `text`,
/// `word_emphases`) so a human director can audition vocal adjustments before saving.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AuditionRequest {
    #[serde(default)]
    pub node_id: Option<usize>,
    #[serde(default)]
    pub block_id: Option<usize>,
    #[serde(default)]
    pub character_id: Option<String>,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub emotion: Option<EmotionBucket>,
    #[serde(default)]
    pub pacing: Option<Pacing>,
    #[serde(default)]
    pub intensity: Option<f32>,
    #[serde(default)]
    pub style: Option<ReadingStyle>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub character_override: Option<CharacterSheet>,
    #[serde(default)]
    pub vocal_override: Option<VocalSheet>,
    #[serde(default)]
    pub word_emphases: Option<Vec<ProjectedWordEmphasis>>,
}

/// Mastered audio bytes and synthesis telemetry returned by an [`AuditionPort`] adapter.
#[derive(Debug, Clone)]
pub struct AuditionOutput {
    pub wav_bytes: Vec<u8>,
    pub duration_secs: f64,
    pub wall_ms: f64,
    pub rtf: f64,
    pub attempts: u64,
    pub effective_pitch_st: f32,
    pub effective_pace: f32,
    pub emotion: EmotionBucket,
    pub target_rms_db: f32,
    pub speaker_id: String,
    pub text: String,
    pub used_custom_anchor: bool,
}

/// Hexagonal port for live on-demand single-block voice auditioning (e.g. local Qwen3-TTS GPU
/// adapter, remote TTS sandbox, or deterministic test mock).
pub trait AuditionPort {
    fn adapter_name(&self) -> &'static str;
    fn is_loaded(&self) -> bool;

    fn audition_block(
        &mut self,
        block: &SingleNarratorBlock,
        custom_anchor: Option<(&Path, Option<&str>)>,
        profile: &ReadingProfile,
        seed_override: Option<u64>,
    ) -> Result<AuditionOutput>;

    /// Explicitly release GPU/accelerator memory held by the adapter.
    fn unload(&mut self);
}

/// Request to merge one or more duplicate/role character entries into a single canonical target.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CharacterMergeRequest {
    pub source_ids: Vec<String>,
    pub target_id: String,
}

/// Auditable summary returned by [`merge_characters`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MergeSummary {
    pub target_id: String,
    pub merged_source_ids: Vec<String>,
    pub aliases_added: usize,
    pub dag_nodes_rewritten: usize,
}

/// Custom serde deserializer distinguishing absent JSON fields (`None`) from explicit
/// `null` (`Some(None)`) vs present values (`Some(Some(T))`).
fn deserialize_double_option<'de, T, D>(
    deserializer: D,
) -> std::result::Result<Option<Option<T>>, D::Error>
where
    T: Deserialize<'de>,
    D: serde::Deserializer<'de>,
{
    Deserialize::deserialize(deserializer).map(Some)
}

/// Partial update applied to a single [`DeliveryNode`] by a human reviewer, LLM, or patch file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeReviewPatch {
    pub node_id: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker_id: Option<String>,
    /// `Some(None)` clears `addressee_id`; `Some(Some(id))` sets it; `None` leaves it unchanged.
    #[serde(
        default,
        deserialize_with = "deserialize_double_option",
        skip_serializing_if = "Option::is_none"
    )]
    pub addressee_id: Option<Option<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub segment_kind: Option<SegmentKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emotion: Option<EmotionBucket>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intensity: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pacing: Option<Pacing>,
    #[serde(
        default,
        deserialize_with = "deserialize_double_option",
        skip_serializing_if = "Option::is_none"
    )]
    pub rhetorical_stance: Option<Option<RhetoricalStance>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pause_before_ms: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pause_after_ms: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fr_text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub word_emphases: Option<Vec<ProjectedWordEmphasis>>,
}

/// Portable, versionable editorial patch bundle produced by a human session or external LLM
/// adapter and replayable headlessly via [`FileReviewPatchAdapter`] (`liseor apply-review`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct ReviewPatchFile {
    #[serde(default)]
    pub provenance: Option<ReviewProvenance>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub character_merges: Vec<CharacterMergeRequest>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cast_updates: Vec<CastCharacterUpdate>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub node_patches: Vec<NodeReviewPatch>,
}

/// Single character update pair (`CharacterSheet` + `VocalSheet`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CastCharacterUpdate {
    pub character: CharacterSheet,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vocal: Option<VocalSheet>,
}

/// Upsert a character's Layer 1–3 sheet and compiled/overridden [`VocalSheet`], clamping numeric
/// overrides to safe acoustic bounds and stamping provenance.
pub fn apply_cast_character_update(
    cast_bible: &mut BookCastBible,
    mut character: CharacterSheet,
    vocal_opt: Option<VocalSheet>,
    provenance: ReviewProvenance,
) -> Result<()> {
    let cid = character.character_id.trim().to_string();
    if cid.is_empty() {
        bail!("character_id cannot be empty");
    }
    character.character_id = cid.clone();
    if character.canonical_name.trim().is_empty() {
        bail!("canonical_name cannot be empty for '{cid}'");
    }

    // Deduplicate aliases case-insensitively while preserving order.
    let mut seen_alias: HashSet<String> = HashSet::new();
    character.aliases.retain(|a| {
        let trimmed = a.trim();
        !trimmed.is_empty() && seen_alias.insert(trimmed.to_lowercase())
    });
    if !character
        .aliases
        .iter()
        .any(|a| a.eq_ignore_ascii_case(&character.canonical_name))
    {
        character
            .aliases
            .insert(0, character.canonical_name.clone());
    }

    // Validate chapter arc ranges.
    for arc in &mut character.arc_modifiers {
        if arc.start_chapter == 0 {
            arc.start_chapter = 1;
        }
        if let Some(end) = arc.end_chapter {
            if end < arc.start_chapter {
                arc.end_chapter = Some(arc.start_chapter);
            }
        }
    }

    let mut vocal = match vocal_opt {
        Some(v) => v,
        None => {
            let compiled = compile_vocal_sheets(std::slice::from_ref(&character));
            compiled
                .into_iter()
                .next()
                .context("compile_vocal_sheets returned empty result")?
        }
    };
    vocal.character_id = cid.clone();
    vocal.pitch_shift_override_st = vocal.pitch_shift_override_st.map(|v| v.clamp(-3.0, 3.0));
    vocal.pace_scale_override = vocal.pace_scale_override.map(|v| v.clamp(0.84, 1.18));
    vocal.rms_offset_override_db = vocal.rms_offset_override_db.map(|v| v.clamp(-3.0, 3.0));
    vocal.reviewed_by = Some(provenance.as_str().to_string());

    if let Some(slot) = cast_bible
        .characters
        .iter_mut()
        .find(|c| c.character_id.eq_ignore_ascii_case(&cid))
    {
        *slot = character;
    } else {
        cast_bible.characters.push(character);
    }

    if let Some(slot) = cast_bible
        .vocal_sheets
        .iter_mut()
        .find(|v| v.character_id.eq_ignore_ascii_case(&cid))
    {
        *slot = vocal;
    } else {
        cast_bible.vocal_sheets.push(vocal);
    }

    Ok(())
}

/// Remove a character entry and its vocal sheet from `cast_bible`.
pub fn delete_cast_character(cast_bible: &mut BookCastBible, character_id: &str) -> bool {
    let before = cast_bible.characters.len();
    cast_bible
        .characters
        .retain(|c| !c.character_id.eq_ignore_ascii_case(character_id));
    cast_bible
        .vocal_sheets
        .retain(|v| !v.character_id.eq_ignore_ascii_case(character_id));
    cast_bible.characters.len() < before
}

/// Merge one or more duplicate character/role rows into `req.target_id`, consolidating aliases,
/// evidence quotes, and arc modifiers, and rewriting every reference in `dag_opt` if provided.
pub fn merge_characters(
    cast_bible: &mut BookCastBible,
    mut dag_opt: Option<&mut ChapterDag>,
    req: &CharacterMergeRequest,
    provenance: ReviewProvenance,
) -> Result<MergeSummary> {
    let target_idx = cast_bible
        .characters
        .iter()
        .position(|c| c.character_id.eq_ignore_ascii_case(&req.target_id))
        .with_context(|| format!("Merge target character '{}' not found", req.target_id))?;

    let target_id = cast_bible.characters[target_idx].character_id.clone();
    let source_ids: Vec<String> = req
        .source_ids
        .iter()
        .filter(|s| !s.eq_ignore_ascii_case(&target_id))
        .cloned()
        .collect();
    if source_ids.is_empty() {
        bail!("Merge requires at least one source_id distinct from target_id '{target_id}'");
    }

    let mut merged_sources = Vec::new();
    let mut new_aliases = Vec::new();
    let mut new_quotes = Vec::new();
    let mut new_arcs = Vec::new();

    for sid in &source_ids {
        if let Some(src) = cast_bible
            .characters
            .iter()
            .find(|c| c.character_id.eq_ignore_ascii_case(sid))
        {
            merged_sources.push(src.character_id.clone());
            new_aliases.push(src.canonical_name.clone());
            new_aliases.extend(src.aliases.iter().cloned());
            new_quotes.extend(src.anatomy.evidence_quotes.iter().cloned());
            new_arcs.extend(src.arc_modifiers.iter().cloned());
        }
    }
    if merged_sources.is_empty() {
        bail!("None of the requested source_ids existed in cast_bible");
    }

    let target = &mut cast_bible.characters[target_idx];
    let aliases_before = target.aliases.len();
    for al in new_aliases {
        if !al.trim().is_empty() && !target.aliases.iter().any(|a| a.eq_ignore_ascii_case(&al)) {
            target.aliases.push(al);
        }
    }
    for q in new_quotes {
        if !target.anatomy.evidence_quotes.contains(&q) && target.anatomy.evidence_quotes.len() < 8
        {
            target.anatomy.evidence_quotes.push(q);
        }
    }
    for arc in new_arcs {
        if !target.arc_modifiers.contains(&arc) {
            target.arc_modifiers.push(arc);
        }
    }
    let aliases_added = target.aliases.len().saturating_sub(aliases_before);

    // Stamp target vocal sheet provenance
    if let Some(vocal) = cast_bible
        .vocal_sheets
        .iter_mut()
        .find(|v| v.character_id.eq_ignore_ascii_case(&target_id))
    {
        vocal.reviewed_by = Some(provenance.as_str().to_string());
    }

    // Remove merged sources from CastBible
    let merged_lower: HashSet<String> = merged_sources.iter().map(|s| s.to_lowercase()).collect();
    cast_bible
        .characters
        .retain(|c| !merged_lower.contains(&c.character_id.to_lowercase()));
    cast_bible
        .vocal_sheets
        .retain(|v| !merged_lower.contains(&v.character_id.to_lowercase()));

    // Also rewrite references in the active ChapterDag so script attribution stays 100% consistent.
    let mut dag_nodes_rewritten = 0usize;
    if let Some(ref mut dag) = dag_opt {
        let mut match_keys: HashSet<String> = merged_lower.clone();
        for sid in &merged_sources {
            match_keys.insert(fold_diacritics_slug(sid));
        }

        for node in &mut dag.nodes {
            let mut touched = false;
            if match_keys.contains(&node.speaker_id.to_lowercase())
                || match_keys.contains(&fold_diacritics_slug(&node.speaker_id))
            {
                node.speaker_id = target_id.clone();
                touched = true;
            }
            if let Some(ref addr) = node.addressee_id {
                if match_keys.contains(&addr.to_lowercase())
                    || match_keys.contains(&fold_diacritics_slug(addr))
                {
                    node.addressee_id = Some(target_id.clone());
                    touched = true;
                }
            }
            if touched {
                dag_nodes_rewritten += 1;
            }
        }
        for para in &mut dag.paragraphs {
            if match_keys.contains(&para.macro_speaker_id.to_lowercase()) {
                para.macro_speaker_id = target_id.clone();
            }
        }
        for scene in &mut dag.scenes {
            for cid in &mut scene.active_character_ids {
                if match_keys.contains(&cid.to_lowercase()) {
                    *cid = target_id.clone();
                }
            }
            let mut dedup = HashSet::new();
            scene
                .active_character_ids
                .retain(|id| dedup.insert(id.clone()));
        }
        for edge in &mut dag.edges {
            match edge {
                DagEdge::SpokenBy { character_id, .. }
                | DagEdge::AddressedTo { character_id, .. } => {
                    if match_keys.contains(&character_id.to_lowercase()) {
                        *character_id = target_id.clone();
                    }
                }
                _ => {}
            }
        }
        dag.characters
            .retain(|c| !match_keys.contains(&c.id.to_lowercase()));
        recompute_dag_stats(dag);
    }

    Ok(MergeSummary {
        target_id,
        merged_source_ids: merged_sources,
        aliases_added,
        dag_nodes_rewritten,
    })
}

/// Apply one validated [`NodeReviewPatch`] onto `dag`, re-indexing `word_emphases` cleanly and
/// updating coverage statistics.
pub fn apply_node_patch<'a>(
    dag: &'a mut ChapterDag,
    patch: &NodeReviewPatch,
    provenance: ReviewProvenance,
) -> Result<&'a DeliveryNode> {
    let idx = dag
        .nodes
        .iter()
        .position(|n| n.node_id == patch.node_id)
        .with_context(|| format!("DeliveryNode node_id={} not found in DAG", patch.node_id))?;

    {
        let node = &mut dag.nodes[idx];
        if let Some(ref spk) = patch.speaker_id {
            let trimmed = spk.trim();
            if !trimmed.is_empty() {
                node.speaker_id = trimmed.to_string();
                node.attribution_confidence = 1.0;
                node.attribution_source = match provenance {
                    ReviewProvenance::Human => AttributionSource::HumanReviewed,
                    ReviewProvenance::Llm => AttributionSource::LlmReconciled,
                    ReviewProvenance::Deterministic => node.attribution_source,
                };
            }
        }
        if let Some(ref addr_opt) = patch.addressee_id {
            node.addressee_id = addr_opt
                .as_ref()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());
        }
        if let Some(kind) = patch.segment_kind {
            node.segment_kind = kind;
            node.directive.segment_kind = kind;
        }
        if let Some(emo) = patch.emotion {
            node.directive.emotion = emo;
        }
        if let Some(intensity) = patch.intensity {
            node.directive.intensity = intensity.clamp(0.0, 1.0);
        }
        if let Some(pacing) = patch.pacing {
            node.directive.pacing = pacing;
        }
        if let Some(stance_opt) = patch.rhetorical_stance {
            node.rhetorical_stance = stance_opt;
        }
        if let Some(pb) = patch.pause_before_ms {
            node.pause_before_ms = pb.min(5_000);
            if let Some(ref mut pr) = node.prosody {
                pr.pause_before_ms = u64::from(node.pause_before_ms);
            }
        }
        if let Some(pa) = patch.pause_after_ms {
            node.pause_after_ms = pa.min(5_000);
            if let Some(ref mut pr) = node.prosody {
                pr.pause_after_ms = u64::from(node.pause_after_ms);
            }
        }
        if let Some(ref txt) = patch.fr_text {
            let trimmed = txt.trim();
            if !trimmed.is_empty() {
                node.fr_text = trimmed.to_string();
            }
        }
        if let Some(ref emphs) = patch.word_emphases {
            let tokens = tokenize_french_words(&node.fr_text);
            let total_w = tokens.len().max(1);
            let mut normalized = Vec::with_capacity(emphs.len());
            for we in emphs {
                let resolved_idx = tokens
                    .get(we.fr_word_index)
                    .filter(|w| w.eq_ignore_ascii_case(&we.fr_word))
                    .map(|_| we.fr_word_index)
                    .or_else(|| {
                        tokens
                            .iter()
                            .position(|w| w.eq_ignore_ascii_case(&we.fr_word))
                    });
                if let Some(wi) = resolved_idx {
                    let mut clean = we.clone();
                    clean.fr_word = tokens[wi].clone();
                    clean.fr_word_index = wi;
                    clean.fr_relative_pos = if total_w <= 1 {
                        0.5
                    } else {
                        wi as f32 / (total_w - 1) as f32
                    };
                    clean.target_vowel_stretch_ms = clean.target_vowel_stretch_ms.clamp(25, 95);
                    normalized.push(clean);
                }
            }
            normalized.sort_by_key(|e| e.fr_word_index);
            node.word_emphases = normalized;
        }

        if provenance == ReviewProvenance::Human {
            node.needs_llm_escalation = false;
            node.escalation_reasons.clear();
        }
    }

    recompute_dag_stats(dag);
    Ok(&dag.nodes[idx])
}

/// Recompute `ChapterDag.stats` consistently after edits or character merges.
pub fn recompute_dag_stats(dag: &mut ChapterDag) {
    let total = dag.nodes.len();
    let mut narration = 0usize;
    let mut dialogue = 0usize;
    let mut attribution = 0usize;
    let mut monologue = 0usize;
    let mut fis = 0usize;
    let mut dlg_auto = 0usize;
    let mut escalations = 0usize;

    for n in &dag.nodes {
        match n.segment_kind {
            SegmentKind::Narration => narration += 1,
            SegmentKind::Dialogue => {
                dialogue += 1;
                if n.attribution_confidence >= 0.75 && n.speaker_id != "narrator" {
                    dlg_auto += 1;
                }
            }
            SegmentKind::Attribution => attribution += 1,
            SegmentKind::InternalMonologue => monologue += 1,
            SegmentKind::FreeIndirect => fis += 1,
        }
        if n.needs_llm_escalation {
            escalations += 1;
        }
    }

    let pct = |num: usize, den: usize| -> f32 {
        if den == 0 {
            100.0
        } else {
            (num as f32 * 100.0) / den as f32
        }
    };
    let resolved = total.saturating_sub(escalations);
    dag.stats.total_nodes = total;
    dag.stats.narration_nodes = narration;
    dag.stats.dialogue_nodes = dialogue;
    dag.stats.attribution_nodes = attribution;
    dag.stats.internal_monologue_nodes = monologue;
    dag.stats.free_indirect_nodes = fis;
    dag.stats.dialogue_attributed_without_llm = dlg_auto;
    dag.stats.dialogue_attribution_pct = pct(dlg_auto, dialogue);
    dag.stats.total_resolved_without_llm = resolved;
    dag.stats.total_resolved_without_llm_pct = pct(resolved, total);
    dag.stats.llm_escalation_count = escalations;
    dag.stats.llm_escalation_pct = pct(escalations, total);
}

/// Atomically serialize JSON to `path` via a sibling `.tmp` file + rename so crashes never
/// leave truncated `cast_vocal_sheets.json` or `dag_arbitrated.json` checkpoints.
pub fn atomic_write_json<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let payload = serde_json::to_string_pretty(value)?;
    let tmp_path = path.with_extension("json.tmp");
    fs::write(&tmp_path, payload)
        .with_context(|| format!("Failed to write temporary JSON {}", tmp_path.display()))?;
    if path.exists() {
        // Windows `fs::rename` fails if destination exists; remove cleanly before rename.
        fs::remove_file(path)
            .with_context(|| format!("Failed to replace existing JSON {}", path.display()))?;
    }
    fs::rename(&tmp_path, path)
        .with_context(|| format!("Failed to commit atomic JSON {}", path.display()))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Built-in Concrete Adapters implementing `CastReviewPort` / `ChapterReviewPort`
// ---------------------------------------------------------------------------

/// Adapter #1: Zero-LLM deterministic baseline (`0 VRAM`, instant offline fallback).
pub struct DeterministicReviewAdapter;

impl CastReviewPort for DeterministicReviewAdapter {
    fn adapter_name(&self) -> &'static str {
        "deterministic"
    }

    fn provenance(&self) -> ReviewProvenance {
        ReviewProvenance::Deterministic
    }

    fn review_cast_bible(
        &self,
        book_title: &str,
        evidence: &[MinedCharacterEvidence],
        _draft: BookCastBible,
    ) -> Result<BookCastBible> {
        let characters = build_deterministic_character_sheets(evidence);
        let mut vocal_sheets = compile_vocal_sheets(&characters);
        for v in &mut vocal_sheets {
            v.reviewed_by = Some(self.provenance().as_str().to_string());
        }
        Ok(BookCastBible {
            book_title: book_title.to_string(),
            characters,
            vocal_sheets,
            relations: Vec::new(),
        })
    }
}

/// Adapter #2: Cloud Gemini LLM reviewer delegating to [`GeminiDialogueClient`].
pub struct GeminiReviewAdapter<'a> {
    client: &'a GeminiDialogueClient,
}

impl<'a> GeminiReviewAdapter<'a> {
    pub fn new(client: &'a GeminiDialogueClient) -> Self {
        Self { client }
    }
}

impl CastReviewPort for GeminiReviewAdapter<'_> {
    fn adapter_name(&self) -> &'static str {
        "gemini_llm"
    }

    fn provenance(&self) -> ReviewProvenance {
        ReviewProvenance::Llm
    }

    fn review_cast_bible(
        &self,
        book_title: &str,
        evidence: &[MinedCharacterEvidence],
        _draft: BookCastBible,
    ) -> Result<BookCastBible> {
        let (characters, _usage) = self
            .client
            .profile_book_character_sheets(book_title, evidence)?;
        let mut vocal_sheets = compile_vocal_sheets(&characters);
        for v in &mut vocal_sheets {
            v.reviewed_by = Some(self.provenance().as_str().to_string());
        }
        Ok(BookCastBible {
            book_title: book_title.to_string(),
            characters,
            vocal_sheets,
            relations: Vec::new(),
        })
    }
}

/// Adapter #3: Portable JSON patch replay adapter (for saved human sessions, local LLM scripts,
/// or deterministic CI fixtures).
pub struct FileReviewPatchAdapter {
    patch_path: PathBuf,
    patch: ReviewPatchFile,
}

impl FileReviewPatchAdapter {
    pub fn load(patch_path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(patch_path)
            .with_context(|| format!("Failed to read review patch {}", patch_path.display()))?;
        let patch: ReviewPatchFile = serde_json::from_str(&raw)
            .with_context(|| format!("Failed to parse review patch {}", patch_path.display()))?;
        Ok(Self {
            patch_path: patch_path.to_path_buf(),
            patch,
        })
    }

    pub fn from_patch(patch: ReviewPatchFile) -> Self {
        Self {
            patch_path: PathBuf::new(),
            patch,
        }
    }

    pub fn patch_path(&self) -> &Path {
        &self.patch_path
    }

    pub fn effective_provenance(&self) -> ReviewProvenance {
        self.patch.provenance.unwrap_or(ReviewProvenance::Human)
    }

    pub fn cast_update_count(&self) -> usize {
        self.patch.cast_updates.len()
    }

    /// Apply both CastBible and ChapterDag edits atomically in-memory so merges rewrite the DAG
    /// consistently in a single pass.
    pub fn apply_joint(
        &self,
        cast_bible: Option<&mut BookCastBible>,
        mut dag: Option<&mut ChapterDag>,
    ) -> Result<(usize, usize)> {
        let prov = self.effective_provenance();
        let mut merges_applied = 0usize;
        if let Some(cb) = cast_bible {
            for m in &self.patch.character_merges {
                let dag_ref = dag.as_deref_mut();
                merge_characters(cb, dag_ref, m, prov)?;
                merges_applied += 1;
            }
            for upd in &self.patch.cast_updates {
                apply_cast_character_update(cb, upd.character.clone(), upd.vocal.clone(), prov)?;
            }
        }
        let mut nodes_patched = 0usize;
        if let Some(d) = dag {
            for np in &self.patch.node_patches {
                apply_node_patch(d, np, prov)?;
                nodes_patched += 1;
            }
        }
        Ok((merges_applied, nodes_patched))
    }
}

impl CastReviewPort for FileReviewPatchAdapter {
    fn adapter_name(&self) -> &'static str {
        "json_patch_file"
    }

    fn provenance(&self) -> ReviewProvenance {
        self.effective_provenance()
    }

    fn review_cast_bible(
        &self,
        _book_title: &str,
        _evidence: &[MinedCharacterEvidence],
        mut draft: BookCastBible,
    ) -> Result<BookCastBible> {
        let prov = self.effective_provenance();
        for m in &self.patch.character_merges {
            merge_characters(&mut draft, None, m, prov)?;
        }
        for upd in &self.patch.cast_updates {
            apply_cast_character_update(
                &mut draft,
                upd.character.clone(),
                upd.vocal.clone(),
                prov,
            )?;
        }
        Ok(draft)
    }
}

impl ChapterReviewPort for FileReviewPatchAdapter {
    fn adapter_name(&self) -> &'static str {
        "json_patch_file"
    }

    fn provenance(&self) -> ReviewProvenance {
        self.effective_provenance()
    }

    fn review_chapter_dag(
        &self,
        mut dag: ChapterDag,
        _cast_bible: Option<&BookCastBible>,
    ) -> Result<ChapterDag> {
        let prov = self.effective_provenance();
        for np in &self.patch.node_patches {
            apply_node_patch(&mut dag, np, prov)?;
        }
        Ok(dag)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::character_sheet::{
        AgeBand, CharacterGender, CoreTemperament, PhysicalVocalAnatomy, SocialPosture,
        TemperamentKind,
    };
    use crate::schema::{DagCoverageStats, ParagraphNode, SceneNode};
    use audiobook_tts::DeliveryDirective;

    fn sample_cast() -> BookCastBible {
        let chars = vec![
            CharacterSheet {
                character_id: "aldric".into(),
                canonical_name: "Aldric".into(),
                aliases: vec!["Aldric".into()],
                social_role: Some("Commander".into()),
                social_posture: SocialPosture::Commanding,
                anatomy: PhysicalVocalAnatomy {
                    gender: CharacterGender::Male,
                    age_band: AgeBand::MiddleAged,
                    ..Default::default()
                },
                temperament: CoreTemperament {
                    primary: TemperamentKind::BitingGruff,
                    secondary_traits: Vec::new(),
                },
                arc_modifiers: Vec::new(),
                voice_design: None,
            },
            CharacterSheet {
                character_id: "le_commandant".into(),
                canonical_name: "Le commandant".into(),
                aliases: vec!["Le commandant".into(), "commandant".into()],
                social_role: None,
                social_posture: SocialPosture::Neutral,
                anatomy: PhysicalVocalAnatomy::default(),
                temperament: CoreTemperament::default(),
                arc_modifiers: Vec::new(),
                voice_design: None,
            },
        ];
        let vocal_sheets = compile_vocal_sheets(&chars);
        BookCastBible {
            book_title: "Synthetic Novel".into(),
            characters: chars,
            vocal_sheets,
            relations: Vec::new(),
        }
    }

    fn sample_dag() -> ChapterDag {
        ChapterDag {
            scenes: vec![SceneNode {
                scene_id: 0,
                paragraph_ids: vec![0],
                active_character_ids: vec!["le_commandant".into(), "narrator".into()],
                narrator_id: "narrator".into(),
                focal_character_id: None,
                perspective: Default::default(),
            }],
            paragraphs: vec![ParagraphNode {
                paragraph_id: 0,
                source_paragraph_index: Some(0),
                is_dialogue_turn: true,
                macro_speaker_id: "le_commandant".into(),
                child_node_ids: vec![0],
            }],
            nodes: vec![DeliveryNode {
                node_id: 0,
                paragraph_id: 0,
                source_unit_index: 0,
                fr_text: "Une salle particulièrement vaste.".into(),
                en_text: "A remarkably vast hall.".into(),
                segment_kind: SegmentKind::Dialogue,
                speaker_id: "le_commandant".into(),
                addressee_id: None,
                attribution_source: AttributionSource::ExplicitIncise,
                attribution_confidence: 0.9,
                speech_verb: Some("aboie".into()),
                audio_voice_cluster: None,
                narrator_voice_similarity: None,
                prosody: None,
                word_emphases: Vec::new(),
                directive: DeliveryDirective::new(EmotionBucket::Neutral)
                    .with_segment_kind(SegmentKind::Dialogue),
                rhetorical_stance: None,
                arbitration: None,
                vad_ml: None,
                pause_before_ms: 350,
                pause_after_ms: 0,
                needs_llm_escalation: true,
                escalation_reasons: Vec::new(),
            }],
            edges: vec![DagEdge::SpokenBy {
                node_id: 0,
                character_id: "le_commandant".into(),
                confidence: 0.9,
            }],
            characters: Vec::new(),
            audio_clusters: Vec::new(),
            stats: DagCoverageStats {
                total_nodes: 1,
                narration_nodes: 0,
                dialogue_nodes: 1,
                attribution_nodes: 0,
                internal_monologue_nodes: 0,
                free_indirect_nodes: 0,
                characters_discovered: 1,
                dialogue_attributed_without_llm: 1,
                dialogue_attribution_pct: 100.0,
                total_resolved_without_llm: 0,
                total_resolved_without_llm_pct: 0.0,
                llm_escalation_count: 1,
                llm_escalation_pct: 100.0,
                audio_clusters_found: 0,
                text_audio_conflicts: 0,
            },
        }
    }

    #[test]
    fn merge_characters_consolidates_aliases_and_rewrites_dag_references() {
        let mut bible = sample_cast();
        let mut dag = sample_dag();
        let summary = merge_characters(
            &mut bible,
            Some(&mut dag),
            &CharacterMergeRequest {
                source_ids: vec!["le_commandant".into()],
                target_id: "aldric".into(),
            },
            ReviewProvenance::Human,
        )
        .unwrap();

        assert_eq!(summary.target_id, "aldric");
        assert_eq!(summary.dag_nodes_rewritten, 1);
        assert_eq!(bible.characters.len(), 1);
        assert!(bible.characters[0]
            .aliases
            .iter()
            .any(|a| a.eq_ignore_ascii_case("Le commandant")));
        assert_eq!(bible.vocal_sheets[0].reviewed_by.as_deref(), Some("human"));
        assert_eq!(dag.nodes[0].speaker_id, "aldric");
        assert_eq!(dag.paragraphs[0].macro_speaker_id, "aldric");
    }

    #[test]
    fn file_patch_adapter_applies_joint_cast_and_node_overrides_cleanly() {
        let mut bible = sample_cast();
        let mut dag = sample_dag();
        let mut vocal = bible.vocal_sheets[0].clone();
        vocal.pitch_shift_override_st = Some(5.0); // clamped to +3.0!
        vocal.anchor_bias = Some(EmotionBucket::Ominous);

        let patch = ReviewPatchFile {
            provenance: Some(ReviewProvenance::Human),
            character_merges: vec![CharacterMergeRequest {
                source_ids: vec!["le_commandant".into()],
                target_id: "aldric".into(),
            }],
            cast_updates: vec![CastCharacterUpdate {
                character: bible.characters[0].clone(),
                vocal: Some(vocal),
            }],
            node_patches: vec![NodeReviewPatch {
                node_id: 0,
                speaker_id: Some("aldric".into()),
                addressee_id: None,
                segment_kind: None,
                emotion: Some(EmotionBucket::Anger),
                intensity: Some(0.92),
                pacing: None,
                rhetorical_stance: Some(Some(RhetoricalStance::Commanding)),
                pause_before_ms: Some(500),
                pause_after_ms: None,
                fr_text: None,
                word_emphases: Some(vec![ProjectedWordEmphasis {
                    source_word: "vaste".into(),
                    fr_word: "vaste".into(),
                    fr_word_index: 99, // auto-reindexed to 3!
                    fr_relative_pos: 0.0,
                    source_elongation_ratio: 1.8,
                    source_z_duration: 2.0,
                    alignment_confidence: 1.0,
                    target_vowel_stretch_ms: 65,
                }]),
            }],
        };

        let adapter = FileReviewPatchAdapter::from_patch(patch);
        let (merges, nodes) = adapter
            .apply_joint(Some(&mut bible), Some(&mut dag))
            .unwrap();
        assert_eq!((merges, nodes), (1, 1));
        assert_eq!(bible.vocal_sheets[0].pitch_shift_override_st, Some(3.0));
        assert_eq!(dag.nodes[0].directive.emotion, EmotionBucket::Anger);
        assert_eq!(
            dag.nodes[0].attribution_source,
            AttributionSource::HumanReviewed
        );
        assert!(!dag.nodes[0].needs_llm_escalation);
        assert_eq!(dag.nodes[0].word_emphases.len(), 1);
        assert_eq!(dag.nodes[0].word_emphases[0].fr_word_index, 3);
    }

    #[test]
    fn node_patch_json_explicit_null_clears_rhetorical_stance() {
        let mut dag = sample_dag();
        dag.nodes[0].rhetorical_stance = Some(RhetoricalStance::Commanding);
        dag.nodes[0].addressee_id = Some("aldric".into());

        // Absent fields remain untouched; explicit `null` clears the target field.
        let patch: NodeReviewPatch =
            serde_json::from_str(r#"{"node_id": 0, "rhetorical_stance": null}"#).unwrap();
        assert_eq!(patch.rhetorical_stance, Some(None));
        assert_eq!(patch.addressee_id, None);

        apply_node_patch(&mut dag, &patch, ReviewProvenance::Human).unwrap();
        assert_eq!(dag.nodes[0].rhetorical_stance, None);
        assert_eq!(dag.nodes[0].addressee_id.as_deref(), Some("aldric"));
    }
}
