//! 3-level Hierarchical Narrative DAG schema (`Scene` -> `Paragraph` -> `DeliveryNode`),
//! Character Knowledge Graph ledger, audio voice clusters, explicit DAG edges, and
//! surgical LLM escalation flags.

use std::collections::BTreeMap;

use audiobook_align::ProjectedWordEmphasis;
use audiobook_prosody::ProsodicSpanSummary;
use audiobook_tts::{DeliveryDirective, SegmentKind};
use serde::{Deserialize, Serialize};

use crate::arbitrate::EmotionArbitrationTrace;
use crate::character_sheet::RhetoricalStance;
use crate::vad_ml::VadPrediction;

/// How a leaf node's speaker was attributed (tracks zero-LLM provenance cleanly).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttributionSource {
    NarratorDefault,
    AttributionTag,
    ExplicitIncise,
    PronounSubject,
    ParagraphContinuation,
    DialogueAlternation,
    AudioVoiceCluster,
    ModernBookNlp,
    LlmReconciled,
    HumanReviewed,
    Unresolved,
}

/// Grammatical/lexical gender hint accumulated from pronouns and honorifics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GenderHint {
    #[default]
    Unknown,
    Male,
    Female,
    Neutral,
}

/// Explicit reason a node is queued for optional surgical Layer-C LLM review.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EscalationReason {
    AmbiguousSpeaker,
    TextAudioConflict,
    SuspectedFreeIndirect,
    AudioClusterDisagreement,
}

/// Transition class along a sequential `NextUnit` DAG edge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransitionKind {
    SmoothContinuation,
    SpeakerSwitch,
    ParagraphBreak,
    SuddenShift,
}

/// Persistent character node in the Temporal Character Knowledge Graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CharacterEntity {
    pub id: String,
    pub canonical_name: String,
    pub aliases: Vec<String>,
    pub gender_hint: GenderHint,
    pub mention_count: usize,
    pub dialogue_node_count: usize,
    pub first_seen_node: usize,
    pub last_seen_node: usize,
    /// Histogram of `ECAPA-TDNN` audio voice cluster IDs observed on this character's lines.
    pub audio_cluster_votes: BTreeMap<usize, usize>,
    /// Optional suggested `VoiceDesign` prompt seed (ready for 1-shot LLM character profiling).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voice_design_hint: Option<String>,
}

/// One audio voice cluster discovered by `ECAPA-TDNN` over English audiobook dialogue lines.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioVoiceCluster {
    pub cluster_id: usize,
    pub node_ids: Vec<usize>,
    pub mean_narrator_similarity: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dominant_text_speaker: Option<String>,
}

/// Literary narratology perspective governing how narrator tempo and emotion interact
/// with character dialogue (supports single-narrator, close 3rd-person, 1st-person past/present,
/// and multi-narrator / multi-POV novels like *Cryptonomicon* or *Diaspora*).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NarrativePerspective {
    /// External objective narrator: strong neutral baseline, strict emotional reset after dialogue.
    #[default]
    OmniscientThird,
    /// Close 3rd-person / free indirect focalization: narrator inherits focal character's tempo
    /// during action/tension (never breath/timbre), resetting on scene/paragraph exit.
    CloseThird,
    /// 1st-person living the action in real time: narrator IS the focal character (full continuity).
    FirstPersonPresent,
    /// 1st-person recounting from the future/past (e.g. *The War of the Worlds*): reflective
    /// distance in narration with subtle tempo/gravity carryover.
    FirstPersonRetrospective,
}

fn default_narrator_id() -> String {
    "narrator".to_string()
}

/// Level-1 Scene node (macro dramatic & narratological context for a chapter/scene).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneNode {
    pub scene_id: usize,
    pub paragraph_ids: Vec<usize>,
    pub active_character_ids: Vec<String>,
    /// Active narrator persona ID for this scene (enables multi-narrator / multi-POV books).
    #[serde(default = "default_narrator_id")]
    pub narrator_id: String,
    /// Dominant focal character in this scene (for `CloseThird` / `FirstPerson*` continuity).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focal_character_id: Option<String>,
    /// Narratological perspective governing narrator-vs-character emotional coupling.
    #[serde(default)]
    pub perspective: NarrativePerspective,
}

/// Level-2 Paragraph / Turn container node locking macro speaker continuity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParagraphNode {
    pub paragraph_id: usize,
    pub source_paragraph_index: Option<usize>,
    pub is_dialogue_turn: bool,
    pub macro_speaker_id: String,
    pub child_node_ids: Vec<usize>,
}

/// Level-3 Leaf `DeliveryNode` directly consumable by `audiobook-tts`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeliveryNode {
    pub node_id: usize,
    pub paragraph_id: usize,
    pub source_unit_index: usize,
    pub fr_text: String,
    pub en_text: String,
    pub segment_kind: SegmentKind,
    pub speaker_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub addressee_id: Option<String>,
    pub attribution_source: AttributionSource,
    pub attribution_confidence: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speech_verb: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_voice_cluster: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub narrator_voice_similarity: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prosody: Option<ProsodicSpanSummary>,
    /// Source-language word elongations projected onto this node's French words.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub word_emphases: Vec<ProjectedWordEmphasis>,
    pub directive: DeliveryDirective,
    /// Optional Layer 4 local rhetorical stance (analytical, ironic, sarcastic, hesitant, etc.).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rhetorical_stance: Option<RhetoricalStance>,
    /// Optional auditable provenance from the 3-source Valence × Arousal Arbitration Engine.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arbitration: Option<EmotionArbitrationTrace>,
    /// Optional Pure-Rust `LaBSE -> VAD` text-only prediction (`--vad-model` on `liseor arbitrate`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vad_ml: Option<VadPrediction>,
    pub pause_before_ms: u32,
    pub pause_after_ms: u32,
    pub needs_llm_escalation: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub escalation_reasons: Vec<EscalationReason>,
}

/// Directed typed edge in the hierarchical narrative DAG.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "edge_type", rename_all = "snake_case")]
pub enum DagEdge {
    ParentParagraph {
        paragraph_id: usize,
        node_id: usize,
    },
    NextDelivery {
        from_node: usize,
        to_node: usize,
        transition: TransitionKind,
        pause_ms: u32,
    },
    SpokenBy {
        node_id: usize,
        character_id: String,
        confidence: f32,
    },
    AddressedTo {
        node_id: usize,
        character_id: String,
    },
    InVoiceCluster {
        node_id: usize,
        cluster_id: usize,
    },
}

/// Exact coverage metrics quantifying how much of the chapter was resolved with 0 LLM calls.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DagCoverageStats {
    pub total_nodes: usize,
    pub narration_nodes: usize,
    pub dialogue_nodes: usize,
    pub attribution_nodes: usize,
    pub internal_monologue_nodes: usize,
    pub free_indirect_nodes: usize,
    pub characters_discovered: usize,
    pub dialogue_attributed_without_llm: usize,
    pub dialogue_attribution_pct: f32,
    pub total_resolved_without_llm: usize,
    pub total_resolved_without_llm_pct: f32,
    pub llm_escalation_count: usize,
    pub llm_escalation_pct: f32,
    pub audio_clusters_found: usize,
    pub text_audio_conflicts: usize,
}

/// Complete serializable hierarchical Narrative DAG for one chapter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChapterDag {
    pub scenes: Vec<SceneNode>,
    pub paragraphs: Vec<ParagraphNode>,
    pub nodes: Vec<DeliveryNode>,
    pub edges: Vec<DagEdge>,
    pub characters: Vec<CharacterEntity>,
    pub audio_clusters: Vec<AudioVoiceCluster>,
    pub stats: DagCoverageStats,
}
