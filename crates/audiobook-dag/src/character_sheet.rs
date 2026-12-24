//! Whole-book 4-layer Character Sheet & Vocal Sheet architecture for single-narrator expressive
//! audiobook dubbing (inspired by master French audiobook actors such as Nicolas Justamon and
//! Jean-Christophe Lebert).
//!
//! Strictly separates four orthogonal layers so organic vocal anatomy never gets conflated with
//! durable temperament, multi-chapter character arcs, or instantaneous rhetorical states:
//!
//! 1. [`PhysicalVocalAnatomy`] — Invariant organic vocal identity (gender, age band, accent or
//!    sociolect, physical speech defects such as Glokta's toothless lisp, gravelly throat, or
//!    partial deafness). Applies to spoken `Dialogue` and, by default, is **suppressed** during
//!    `InternalMonologue` (the "Glokta Rule": internal thought stays crisp and unimpaired).
//! 2. [`CoreTemperament`] — Durable character disposition across the novel (choleric, gruff,
//!    malicious, affable, phlegmatic, stoic, jovial, austere, sly, earnest).
//! 3. [`ArcModifier`] — Optional multi-chapter shift in *how* the character speaks (e.g.
//!    gradual exhaustion/madness, injury, ageing across timelines, or a temperament shift such as
//!    `choleric -> docile`) without overwriting Layer 1 physical anatomy.
//! 4. Local mental & rhetorical state ([`RhetoricalStance`] + `DeliveryDirective` + per-character
//!    arousal/exertion in `reconcile.rs`) — Instantaneous node-level emotion and rhetorical stance
//!    (nervous, ironic, analytical, sarcastic, hesitant, urgent, reassuring).
//!
//! Compilation into [`VocalSheet`] maps each character onto four concrete single-narrator acting
//! levers (`placement`, `grain`, `cadence`, `attitude`), guarantees minimal audible contrast
//! between co-occurring characters that share the same gender/age band without explicit voice cues,
//! and emits both a compact LoRA archetype tag and an explicit voice-direction prompt.

use std::collections::{BTreeMap, HashMap, HashSet};

use audiobook_tts::{EmotionBucket, SegmentKind};
use serde::{Deserialize, Serialize};

use crate::characters::{extract_narrative_character_mentions, fold_diacritics_slug};
use crate::parser::extract_incise_nominal_speakers;
use crate::schema::GenderHint;

/// Layer 1 gender / vocal anatomy class (explicitly supports post-human / AI entities in hard SF).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CharacterGender {
    #[default]
    Unknown,
    Male,
    Female,
    NeutralPosthuman,
}

impl From<GenderHint> for CharacterGender {
    fn from(g: GenderHint) -> Self {
        match g {
            GenderHint::Male => Self::Male,
            GenderHint::Female => Self::Female,
            GenderHint::Neutral => Self::NeutralPosthuman,
            GenderHint::Unknown => Self::Unknown,
        }
    }
}

/// Layer 1 broad age band governing baseline vocal placement and weight.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgeBand {
    Child,
    YoungAdult,
    #[default]
    Adult,
    MiddleAged,
    Elderly,
    Ageless,
    Unknown,
}

/// Layer 1: Invariant organic vocal anatomy & speech quirks grounded verbatim in the book.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct PhysicalVocalAnatomy {
    pub gender: CharacterGender,
    pub age_band: AgeBand,
    /// Detected regional/foreign accent or sociolect (`None` unless explicitly evidenced in text).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub accent_or_sociolect: Option<String>,
    /// Organic speech defects or vocal anatomy cues directly evidenced by the author
    /// (e.g. `"toothless_lisp"`, `"gravelly_raspy"`, `"stammer"`, `"deaf_one_ear"`, `"metallic"`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub physical_speech_traits: Vec<String>,
    /// Verbatim short quotes from the book grounding Layer 1 traits (anti-hallucination ledger).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub evidence_quotes: Vec<String>,
    /// "Glokta Rule": physical speech impairments apply to spoken `Dialogue`, NOT `InternalMonologue`
    /// unless explicitly forced to `true`.
    #[serde(default)]
    pub apply_to_internal_monologue: bool,
}

/// Layer 2: Durable character temperament across time (distinct from transient local stances).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TemperamentKind {
    #[default]
    Neutral,
    Choleric,
    BitingGruff,
    Malicious,
    Affable,
    Phlegmatic,
    Stoic,
    Jovial,
    Austere,
    Sly,
    Earnest,
    Docile,
}

/// Layer 2 container for durable personality disposition.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct CoreTemperament {
    pub primary: TemperamentKind,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub secondary_traits: Vec<String>,
}

/// Layer 3: Optional multi-chapter arc modifier affecting *delivery* without replacing Layer 1.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArcModifier {
    /// Inclusive first chapter index (`1`-based) where this arc state applies.
    pub start_chapter: usize,
    /// Optional inclusive last chapter index (`None` = until end of book).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_chapter: Option<usize>,
    /// Optional long-term temperament shift (e.g. `Choleric -> Docile` or `Affable -> Malicious`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperament_override: Option<TemperamentKind>,
    /// Concise state label (e.g. `"exhausted_madness"`, `"injured_weak"`, `"elderly_1999"`).
    pub condition: String,
    /// Delivery adjustment description (cadence, breath, vocal weight).
    pub delivery_shift: String,
}

/// Layer 4: Instantaneous rhetorical posture at a single delivery node (`DeliveryNode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RhetoricalStance {
    Analytical,
    Ironic,
    Sarcastic,
    Nervous,
    Hesitant,
    Urgent,
    Reassuring,
    Commanding,
}

/// Social / interpersonal posture governing vocal authority, submission, or menace across dialogue
/// (editable directly by human-in-the-loop review or an LLM CastBible adapter).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SocialPosture {
    #[default]
    Neutral,
    Commanding,
    MenacingCalm,
    SubmissiveWhiny,
    Deferential,
    Mocking,
    Weary,
}

/// Complete whole-book character sheet persisted in editable `cast_vocal_sheets.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CharacterSheet {
    pub character_id: String,
    pub canonical_name: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aliases: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub social_role: Option<String>,
    /// Power/hierarchy vocal posture (`commanding`, `menacing_calm`, `submissive_whiny`, etc.).
    #[serde(default)]
    pub social_posture: SocialPosture,
    pub anatomy: PhysicalVocalAnatomy,
    pub temperament: CoreTemperament,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub arc_modifiers: Vec<ArcModifier>,
}

/// Lever 1: Relative pitch placement inside the single locked narrator's natural vocal range.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VocalPlacement {
    ChestDeep,
    Neutral,
    LightSoft,
}

/// Lever 2: Subtle single-narrator vocal texture / grain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VocalGrain {
    Clean,
    Gravelly,
    DryClipped,
    SoftBreathy,
    ImpairedArticulation,
}

/// Lever 3: Character's baseline speaking cadence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BaseCadence {
    Unhurried,
    Measured,
    Brisk,
}

/// Lever 4: Diction & rhetorical colour baseline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DictionAttitude {
    AcademicPrecise,
    ColloquialBlunt,
    WarmGentle,
    DeadpanIronic,
    SharpBiting,
    MeasuredNeutral,
}

/// Compiled single-narrator Vocal Sheet derived deterministically from a [`CharacterSheet`],
/// with explicit optional overrides for Human-in-the-Loop or LLM CastBible adapters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VocalSheet {
    pub character_id: String,
    pub placement: VocalPlacement,
    pub grain: VocalGrain,
    pub cadence: BaseCadence,
    pub attitude: DictionAttitude,
    /// Compact reusable LoRA archetype control tag (e.g. `arch_phlegmatic_low`, `arch_gruff_raspy`).
    pub lora_archetype_tag: String,
    /// Human-readable acting prompt for Gemini TTS or VoiceDesign bootstrapping.
    pub acting_cue: String,
    /// Optional explicit pitch-shift override in semitones (`[-3.0..=+3.0]`) for ICL conditioning.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pitch_shift_override_st: Option<f32>,
    /// Optional explicit speaking cadence scale override (`[0.84..=1.18]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pace_scale_override: Option<f32>,
    /// Optional explicit loudness offset override in dB (`[-3.0..=+3.0]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rms_offset_override_db: Option<f32>,
    /// Optional default emotional anchor bias applied on unmarked `Neutral` dialogue lines
    /// (e.g. `Sad`/`Fear` for `SubmissiveWhiny`, `Ominous` for `MenacingCalm`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchor_bias: Option<EmotionBucket>,
    /// Optional character-specific reference WAV path for distinct accent/timbre cloning.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub custom_anchor_wav: Option<String>,
    /// Optional transcript for `custom_anchor_wav`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub custom_anchor_text: Option<String>,
    /// Provenance tag (`"deterministic"`, `"human"`, `"llm"`) for HITL/adapter auditing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reviewed_by: Option<String>,
}

/// Editable whole-book manifest persisted once per novel (`cast_vocal_sheets.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BookCastBible {
    pub book_title: String,
    pub characters: Vec<CharacterSheet>,
    pub vocal_sheets: Vec<VocalSheet>,
}

/// Zero-LLM evidence bundle mined across all chapters of a novel for one character.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MinedCharacterEvidence {
    pub character_id: String,
    pub canonical_name: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aliases: Vec<String>,
    pub total_mentions: usize,
    #[serde(default)]
    pub dialogue_attribution_hits: usize,
    #[serde(default)]
    pub first_chapter: usize,
    #[serde(default)]
    pub last_chapter: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub chapters_present: Vec<usize>,
    pub voice_cue_sentences: Vec<String>,
    pub role_or_age_sentences: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub arc_shift_sentences: Vec<String>,
    pub sample_dialogue_lines: Vec<String>,
}

/// Resolved per-node vocal direction combining Layers 1 + 2 + active Layer 3 + Layer 4.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedVocalDirection {
    pub lora_archetype_tag: String,
    pub effective_temperament: TemperamentKind,
    pub apply_physical_traits: bool,
    pub active_arc_condition: Option<String>,
    pub combined_acting_prompt: String,
}

fn has_any_keyword(traits: &[String], needles: &[&str]) -> bool {
    traits.iter().any(|t| {
        let low = t.to_lowercase();
        needles.iter().any(|n| low.contains(n))
    })
}

fn pick_archetype_tag(
    placement: VocalPlacement,
    grain: VocalGrain,
    cadence: BaseCadence,
    attitude: DictionAttitude,
) -> String {
    match (placement, grain, cadence, attitude) {
        (_, VocalGrain::ImpairedArticulation, _, _) => "arch_impaired_gritty".to_string(),
        (_, VocalGrain::Gravelly, _, _) => "arch_gruff_raspy".to_string(),
        (VocalPlacement::LightSoft, _, _, _) => "arch_soft_gentle".to_string(),
        (VocalPlacement::ChestDeep, _, BaseCadence::Unhurried, _) => {
            "arch_phlegmatic_low".to_string()
        }
        (VocalPlacement::ChestDeep, _, _, _) => "arch_gravitas_deep".to_string(),
        (_, VocalGrain::DryClipped, _, DictionAttitude::AcademicPrecise) => {
            "arch_cold_precise".to_string()
        }
        (_, _, BaseCadence::Brisk, DictionAttitude::SharpBiting) => "arch_sharp_biting".to_string(),
        (_, _, BaseCadence::Brisk, _) => "arch_earnest_brisk".to_string(),
        _ => "arch_measured_neutral".to_string(),
    }
}

fn build_acting_cue(
    sheet: &CharacterSheet,
    placement: VocalPlacement,
    grain: VocalGrain,
    cadence: BaseCadence,
    attitude: DictionAttitude,
    include_physical_traits: bool,
) -> String {
    let mut parts: Vec<String> = vec!["single locked narrator performing character".to_string()];

    parts.push(
        match placement {
            VocalPlacement::ChestDeep => "deeper chest-resonant placement",
            VocalPlacement::Neutral => "mid-baritone neutral placement",
            VocalPlacement::LightSoft => "lighter softer vocal placement without falsetto",
        }
        .to_string(),
    );

    parts.push(
        match grain {
            VocalGrain::Clean => "clean timbre",
            VocalGrain::Gravelly => "slightly gravelly weathered texture",
            VocalGrain::DryClipped => "dry clipped articulation",
            VocalGrain::SoftBreathy => "soft warm breathy texture",
            VocalGrain::ImpairedArticulation => "marked impaired articulation",
        }
        .to_string(),
    );

    parts.push(
        match cadence {
            BaseCadence::Unhurried => "unhurried unbothered tempo",
            BaseCadence::Measured => "steady measured tempo",
            BaseCadence::Brisk => "brisk energetic tempo",
        }
        .to_string(),
    );

    parts.push(
        match attitude {
            DictionAttitude::AcademicPrecise => "crisp precise diction",
            DictionAttitude::ColloquialBlunt => "blunt colloquial phrasing",
            DictionAttitude::WarmGentle => "warm affable tone",
            DictionAttitude::DeadpanIronic => "dry deadpan understatement",
            DictionAttitude::SharpBiting => "sharp acerbic edge",
            DictionAttitude::MeasuredNeutral => "natural literary phrasing",
        }
        .to_string(),
    );

    if let Some(ref acc) = sheet.anatomy.accent_or_sociolect {
        parts.push(format!("subtle {acc} inflection"));
    }
    if include_physical_traits && !sheet.anatomy.physical_speech_traits.is_empty() {
        parts.push(format!(
            "physical traits: {}",
            sheet.anatomy.physical_speech_traits.join(", ")
        ));
    }

    parts.join(", ")
}

/// Deterministically compile whole-book [`CharacterSheet`] entries into single-narrator
/// [`VocalSheet`] profiles, guaranteeing minimal audible contrast between co-occurring
/// characters that lack explicit physical voice cues.
pub fn compile_vocal_sheets(sheets: &[CharacterSheet]) -> Vec<VocalSheet> {
    let mut out: Vec<VocalSheet> = Vec::with_capacity(sheets.len());
    let mut used_signatures: HashSet<(VocalPlacement, VocalGrain, BaseCadence)> = HashSet::new();

    for sheet in sheets {
        let traits = &sheet.anatomy.physical_speech_traits;

        // 1. Placement from gender + age + durable temperament
        let mut placement = match sheet.anatomy.gender {
            CharacterGender::Female => VocalPlacement::LightSoft,
            CharacterGender::Male => match sheet.anatomy.age_band {
                AgeBand::Child => VocalPlacement::LightSoft,
                AgeBand::MiddleAged | AgeBand::Elderly => VocalPlacement::ChestDeep,
                _ => match sheet.temperament.primary {
                    TemperamentKind::Phlegmatic
                    | TemperamentKind::Stoic
                    | TemperamentKind::Austere
                    | TemperamentKind::BitingGruff => VocalPlacement::ChestDeep,
                    _ => VocalPlacement::Neutral,
                },
            },
            CharacterGender::NeutralPosthuman | CharacterGender::Unknown => VocalPlacement::Neutral,
        };

        // 2. Grain strictly grounded in Layer 1 physical cues first, then Layer 2 temperament
        let mut grain = if has_any_keyword(
            traits,
            &[
                "toothless",
                "lisp",
                "sans dents",
                "bouche cass",
                "stammer",
                "bégay",
            ],
        ) {
            VocalGrain::ImpairedArticulation
        } else if has_any_keyword(
            traits,
            &[
                "gravelly",
                "raspy",
                "rocailleu",
                "rauque",
                "éraill",
                "cassée",
            ],
        ) {
            VocalGrain::Gravelly
        } else if has_any_keyword(traits, &["metallic", "métallique", "clipped", "sec"]) {
            VocalGrain::DryClipped
        } else if has_any_keyword(traits, &["soft", "douce", "fluette", "breathy"]) {
            VocalGrain::SoftBreathy
        } else {
            match sheet.temperament.primary {
                TemperamentKind::BitingGruff | TemperamentKind::Choleric => VocalGrain::Gravelly,
                TemperamentKind::Malicious | TemperamentKind::Sly | TemperamentKind::Austere => {
                    VocalGrain::DryClipped
                }
                TemperamentKind::Affable | TemperamentKind::Docile => VocalGrain::SoftBreathy,
                _ => VocalGrain::Clean,
            }
        };

        // 3. Base cadence from durable temperament + age
        let mut cadence = match sheet.temperament.primary {
            TemperamentKind::Phlegmatic | TemperamentKind::Stoic | TemperamentKind::Austere => {
                BaseCadence::Unhurried
            }
            TemperamentKind::Choleric
            | TemperamentKind::Earnest
            | TemperamentKind::BitingGruff
            | TemperamentKind::Sly => BaseCadence::Brisk,
            _ => match sheet.anatomy.age_band {
                AgeBand::Elderly => BaseCadence::Unhurried,
                AgeBand::YoungAdult | AgeBand::Child => BaseCadence::Brisk,
                _ => BaseCadence::Measured,
            },
        };

        // 4. Diction attitude from temperament + social role
        let role_low = sheet.social_role.as_deref().unwrap_or("").to_lowercase();
        let attitude = match sheet.temperament.primary {
            TemperamentKind::Choleric | TemperamentKind::Malicious | TemperamentKind::Sly => {
                DictionAttitude::SharpBiting
            }
            TemperamentKind::BitingGruff => DictionAttitude::ColloquialBlunt,
            TemperamentKind::Affable | TemperamentKind::Jovial | TemperamentKind::Docile => {
                DictionAttitude::WarmGentle
            }
            TemperamentKind::Phlegmatic => DictionAttitude::DeadpanIronic,
            TemperamentKind::Austere | TemperamentKind::Stoic => DictionAttitude::AcademicPrecise,
            TemperamentKind::Earnest | TemperamentKind::Neutral => {
                if role_low.contains("astronom")
                    || role_low.contains("scientif")
                    || role_low.contains("professeur")
                    || role_low.contains("doctor")
                {
                    DictionAttitude::AcademicPrecise
                } else {
                    DictionAttitude::MeasuredNeutral
                }
            }
        };

        // Minimal Audible Contrast Rule: if another non-narrator character already occupies this
        // exact `(placement, grain, cadence)` tuple and this character has no hard physical defect,
        // nudge cadence or grain subtly so the listener can tell them apart without incises.
        let is_narrator = sheet.character_id == "narrator";
        if !is_narrator
            && traits.is_empty()
            && used_signatures.contains(&(placement, grain, cadence))
        {
            let candidates = [
                (placement, grain, BaseCadence::Brisk),
                (placement, grain, BaseCadence::Unhurried),
                (placement, VocalGrain::DryClipped, cadence),
                (VocalPlacement::ChestDeep, grain, BaseCadence::Unhurried),
                (
                    VocalPlacement::Neutral,
                    VocalGrain::Gravelly,
                    BaseCadence::Brisk,
                ),
            ];
            for (p, g, c) in candidates {
                if !used_signatures.contains(&(p, g, c)) {
                    placement = p;
                    grain = g;
                    cadence = c;
                    break;
                }
            }
        }
        if !is_narrator {
            used_signatures.insert((placement, grain, cadence));
        }

        let lora_archetype_tag = pick_archetype_tag(placement, grain, cadence, attitude);
        let mut acting_cue = build_acting_cue(sheet, placement, grain, cadence, attitude, true);
        if sheet.social_posture != SocialPosture::Neutral {
            let posture_desc = match sheet.social_posture {
                SocialPosture::Neutral => "",
                SocialPosture::Commanding => "commanding authoritative presence",
                SocialPosture::MenacingCalm => "calm low-key menacing warrior authority",
                SocialPosture::SubmissiveWhiny => "submissive anxious whiny subservient tone",
                SocialPosture::Deferential => "deferential cautious hesitant politeness",
                SocialPosture::Mocking => "dry mocking taunting edge",
                SocialPosture::Weary => "weary drained resignation",
            };
            if !posture_desc.is_empty() {
                acting_cue.push_str(", ");
                acting_cue.push_str(posture_desc);
            }
        }
        let anchor_bias = match sheet.social_posture {
            SocialPosture::SubmissiveWhiny => Some(EmotionBucket::Sad),
            SocialPosture::MenacingCalm => Some(EmotionBucket::Ominous),
            SocialPosture::Mocking => Some(EmotionBucket::Ironic),
            _ => None,
        };

        out.push(VocalSheet {
            character_id: sheet.character_id.clone(),
            placement,
            grain,
            cadence,
            attitude,
            lora_archetype_tag,
            acting_cue,
            pitch_shift_override_st: None,
            pace_scale_override: None,
            rms_offset_override_db: None,
            anchor_bias,
            custom_anchor_wav: None,
            custom_anchor_text: None,
            reviewed_by: Some("deterministic".to_string()),
        });
    }

    out
}

/// Resolve the final node-level vocal direction combining all 4 layers:
/// - Applies the **Glokta Rule**: physical speech impairments (`physical_speech_traits`) are
///   applied to spoken `Dialogue`, and suppressed during `InternalMonologue` unless explicitly enabled.
/// - Applies any active [`ArcModifier`] for `chapter_index` (`1`-based).
/// - Appends Layer 4 instantaneous emotion and optional [`RhetoricalStance`].
pub fn resolve_vocal_direction(
    sheet: &CharacterSheet,
    vocal: &VocalSheet,
    chapter_index: usize,
    segment_kind: SegmentKind,
    local_emotion: EmotionBucket,
    local_stance: Option<RhetoricalStance>,
) -> ResolvedVocalDirection {
    let apply_physical_traits = match segment_kind {
        SegmentKind::InternalMonologue => sheet.anatomy.apply_to_internal_monologue,
        _ => !sheet.anatomy.physical_speech_traits.is_empty(),
    };

    let active_arc = sheet.arc_modifiers.iter().rev().find(|arc| {
        chapter_index >= arc.start_chapter && arc.end_chapter.is_none_or(|end| chapter_index <= end)
    });

    let effective_temperament = active_arc
        .and_then(|a| a.temperament_override)
        .unwrap_or(sheet.temperament.primary);

    let effective_grain =
        if !apply_physical_traits && vocal.grain == VocalGrain::ImpairedArticulation {
            VocalGrain::DryClipped
        } else {
            vocal.grain
        };

    let mut prompt = build_acting_cue(
        sheet,
        vocal.placement,
        effective_grain,
        vocal.cadence,
        vocal.attitude,
        apply_physical_traits,
    );

    if segment_kind == SegmentKind::InternalMonologue {
        prompt.push_str(", intimate interior monologue");
    }
    if let Some(arc) = active_arc {
        prompt.push_str(&format!(
            ", arc state ({}): {}",
            arc.condition, arc.delivery_shift
        ));
    }
    prompt.push_str(&format!(", local emotion: {}", local_emotion.as_str()));
    if let Some(stance) = local_stance {
        prompt.push_str(&format!(", rhetorical stance: {:?}", stance).to_lowercase());
    }

    let tag = if !apply_physical_traits && vocal.lora_archetype_tag == "arch_impaired_gritty" {
        "arch_sharp_biting".to_string()
    } else {
        vocal.lora_archetype_tag.clone()
    };

    ResolvedVocalDirection {
        lora_archetype_tag: tag,
        effective_temperament,
        apply_physical_traits,
        active_arc_condition: active_arc.map(|a| a.condition.clone()),
        combined_acting_prompt: prompt,
    }
}

/// Whole-book deterministic zero-LLM evidence miner across chapter texts.
///
/// Scans all chapter strings for mentions of each `(character_id, aliases)` entry and collects
/// bounded verbatim sentences carrying explicit voice/speech cues, age/social-role descriptors,
/// and representative dialogue lines — ready to feed into a single compact LLM profiling pass.
pub fn mine_book_character_evidence(
    chapters: &[&str],
    roster: &[(String, String, Vec<String>)],
    max_snippets_per_bucket: usize,
) -> Vec<MinedCharacterEvidence> {
    const VOICE_CUE_PATTERNS: &[&str] = &[
        "voix ",
        "rocailleu",
        "rauque",
        "fluette",
        "éraill",
        "chevrot",
        "nasillard",
        "métallique",
        "bégay",
        "zézai",
        "sourd d'une oreille",
        "sourd d’une oreille",
        "est sourd",
        "était sourd",
        "sans dents",
        "bouche cass",
        "accent",
        "grommel",
        "glapit",
        "tonna",
        "ronchonn",
        "chuchot",
        "raspy",
        "gravelly",
        "shrill",
        "stammer",
        "deaf",
        "lisp",
        "booming",
        "hoarse",
    ];
    const ROLE_AGE_PATTERNS: &[&str] = &[
        "vieil",
        "vieux",
        "jeune",
        "enfant",
        "gamin",
        "femme",
        "fille",
        "astronome",
        "journaliste",
        "vicaire",
        "artilleur",
        "soldat",
        "médecin",
        "docteur",
        "professeur",
        "capitaine",
        "inquisiteur",
        "old man",
        "young",
        "astronomer",
        "journalist",
        "curate",
        "artilleryman",
    ];

    const ARC_SHIFT_PATTERNS: &[&str] = &[
        "fou",
        "folie",
        "délir",
        "épuis",
        "bless",
        "brisé",
        "sanglot",
        "ivre",
        "vieill",
        "hallucin",
        "hystér",
        "calma",
        "effondr",
        "madness",
        "exhausted",
        "injured",
        "deliri",
        "broken",
    ];

    let mut out: Vec<MinedCharacterEvidence> = roster
        .iter()
        .map(|(id, name, aliases)| MinedCharacterEvidence {
            character_id: id.clone(),
            canonical_name: name.clone(),
            aliases: aliases.clone(),
            total_mentions: 0,
            dialogue_attribution_hits: 0,
            first_chapter: 0,
            last_chapter: 0,
            chapters_present: Vec::new(),
            voice_cue_sentences: Vec::new(),
            role_or_age_sentences: Vec::new(),
            arc_shift_sentences: Vec::new(),
            sample_dialogue_lines: Vec::new(),
        })
        .collect();

    for (chap_idx_zero, chap) in chapters.iter().enumerate() {
        let chap_num = chap_idx_zero + 1;
        // Track the most recently mentioned character across up to 2 adjacent lines/paragraphs
        // so pronoun-only voice cues (e.g. "Henderson se redressa... — Comment? fit-il. Il est
        // sourd d'une oreille.") still attach cleanly to the active speaker!
        let mut last_active_char: Option<(usize, usize)> = None; // (roster_idx, line_idx)
        let mut prev_line_snippet = String::new();

        for (line_idx, raw_line) in chap.lines().enumerate() {
            let trimmed = raw_line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let sents = split_sentences_fast(trimmed);
            for (s_pos, sent) in sents.iter().enumerate() {
                let s_low = sent.to_lowercase();
                let is_dlg = sent.starts_with('—')
                    || sent.starts_with('-')
                    || sent.contains('«')
                    || sent.contains('“')
                    || sent.contains('"');

                let mut matched_indices: Vec<usize> = Vec::new();
                for (idx, (_, _, aliases)) in roster.iter().enumerate() {
                    let mentioned = aliases.iter().any(|a| {
                        let al = a.to_lowercase();
                        !al.is_empty() && contains_whole_phrase(&s_low, &al)
                    });
                    if mentioned {
                        matched_indices.push(idx);
                    }
                }

                // Pronoun-continuation fallback: if NO alias is named in this sentence, check
                // whether it contains an explicit voice/speech defect cue within 2 lines of the
                // last uniquely mentioned character.
                let is_voice_cue = VOICE_CUE_PATTERNS.iter().any(|p| s_low.contains(p));
                if matched_indices.is_empty() && is_voice_cue {
                    if let Some((active_idx, active_line)) = last_active_char {
                        if line_idx.saturating_sub(active_line) <= 2 {
                            let ev = &mut out[active_idx];
                            if ev.voice_cue_sentences.len() < max_snippets_per_bucket {
                                let ctx = if s_pos > 0 {
                                    sents[s_pos - 1]
                                } else {
                                    prev_line_snippet.as_str()
                                };
                                ev.voice_cue_sentences
                                    .push(format!("[Ch{chap_num:02}] {ctx} | {sent}"));
                            }
                        }
                    }
                    continue;
                }

                if matched_indices.len() == 1 {
                    last_active_char = Some((matched_indices[0], line_idx));
                }

                for idx in matched_indices {
                    let ev = &mut out[idx];
                    ev.total_mentions += 1;
                    if ev.first_chapter == 0 {
                        ev.first_chapter = chap_num;
                    }
                    ev.last_chapter = chap_num;
                    if ev.chapters_present.last().copied() != Some(chap_num) {
                        ev.chapters_present.push(chap_num);
                    }

                    // Check both current sentence and immediate neighbour sentence
                    let next_low = sents
                        .get(s_pos + 1)
                        .map(|n| n.to_lowercase())
                        .unwrap_or_default();

                    if is_voice_cue && ev.voice_cue_sentences.len() < max_snippets_per_bucket {
                        ev.voice_cue_sentences
                            .push(format!("[Ch{chap_num:02}] {sent}"));
                    } else if !next_low.is_empty()
                        && VOICE_CUE_PATTERNS.iter().any(|p| next_low.contains(p))
                        && ev.voice_cue_sentences.len() < max_snippets_per_bucket
                    {
                        ev.voice_cue_sentences
                            .push(format!("[Ch{chap_num:02}] {sent} {}", sents[s_pos + 1]));
                    }

                    if ROLE_AGE_PATTERNS.iter().any(|p| s_low.contains(p))
                        && ev.role_or_age_sentences.len() < max_snippets_per_bucket
                    {
                        ev.role_or_age_sentences
                            .push(format!("[Ch{chap_num:02}] {sent}"));
                    }
                    if ARC_SHIFT_PATTERNS.iter().any(|p| s_low.contains(p))
                        && ev.arc_shift_sentences.len() < max_snippets_per_bucket
                    {
                        ev.arc_shift_sentences
                            .push(format!("[Ch{chap_num:02}] {sent}"));
                    }
                    if is_dlg {
                        ev.dialogue_attribution_hits += 1;
                        if ev.sample_dialogue_lines.len() < max_snippets_per_bucket {
                            ev.sample_dialogue_lines
                                .push(format!("[Ch{chap_num:02}] {sent}"));
                        }
                    }
                }
            }
            prev_line_snippet = trimmed.chars().take(120).collect();
        }
    }

    out
}

fn contains_whole_phrase(haystack: &str, needle: &str) -> bool {
    let mut start = 0usize;
    while let Some(rel) = haystack[start..].find(needle) {
        let pos = start + rel;
        let end = pos + needle.len();
        let left_ok = pos == 0
            || !haystack[..pos]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_alphanumeric());
        let right_ok = end >= haystack.len()
            || !haystack[end..]
                .chars()
                .next()
                .is_some_and(|c| c.is_alphanumeric());
        if left_ok && right_ok {
            return true;
        }
        start = pos + needle.len().max(1);
    }
    false
}

/// Whole-book deterministic speaker roster discovery (0 LLM, 0 VRAM).
///
/// Combines proper-noun speaker detection (filtered strictly to entities that actually appear
/// with speech/action verbs, eliminating cities/planets/rivers) with unnamed literary role
/// characters (`mon frère`, `ma femme`, `le vicaire`, `l'artilleur`, `le soldat`, etc.).
pub fn discover_book_roster_deterministic(
    chapters: &[&str],
    min_mentions: usize,
) -> Vec<(String, String, Vec<String>)> {
    const SPEECH_ACTION_CUES: &[&str] = &[
        "dit",
        "fit",
        "cria",
        "crie",
        "écria",
        "écrie",
        "demanda",
        "demande",
        "répondit",
        "répond",
        "murmura",
        "murmure",
        "chuchota",
        "chuchote",
        "reprit",
        "reprend",
        "ajouta",
        "ajoute",
        "grommela",
        "grommelle",
        "grogna",
        "grogne",
        "hurla",
        "hurle",
        "aboie",
        "aboya",
        "remarque",
        "remarqua",
        "observe",
        "observa",
        "risque",
        "risqua",
        "marmonne",
        "marmotte",
        "maugrée",
        "opine",
        "confirme",
        "soupire",
        "ricane",
        "parla",
        "parle",
        "raconta",
        "regarda",
        "regarde",
        "souri",
        "pleur",
        "said",
        "cried",
        "asked",
        "replied",
        "whispered",
        "shouted",
        "spoke",
    ];
    const PLACE_OR_NOISE_STOPWORDS: &[&str] = &[
        "londres",
        "london",
        "mars",
        "terre",
        "woking",
        "horsell",
        "ottershaw",
        "weybridge",
        "surrey",
        "middlesex",
        "berkshire",
        "tamise",
        "thames",
        "angleterre",
        "england",
        "winchester",
        "leatherhead",
        "chertsey",
        "shepperton",
        "kingston",
        "richmond",
        "putney",
        "sheen",
        "kew",
        "barnes",
        "mortlake",
        "staines",
        "walton",
        "sunbury",
        "maybury",
        "chobham",
        "addlestone",
        "byfleet",
        "pyrfords",
        "pyrford",
        "knaphill",
        "esher",
        "epsom",
        "fleet",
        "street",
        "waterloo",
        "martiens",
        "martien",
        "marsiens",
        "marsien",
        "dieu",
        "seigneur",
        "chose",
        "rayon",
        "ardent",
        "fumée",
        "noire",
        "herbe",
        "rouge",
        "paris",
        "france",
        "europe",
        "orient",
        "nord",
        "sud",
        "est",
        "ouest",
        "dimanche",
        "lundi",
        "mardi",
        "mercredi",
        "jeudi",
        "vendredi",
        "samedi",
        "juin",
        "juillet",
        "août",
        "daily",
        "chronicle",
        "punch",
        "thunder",
        "child",
        // French sentence-initial pronouns, demonstratives & interrogative contractions
        "qu'est-ce",
        "qu’est-ce",
        "c'est",
        "c’est",
        "j'ai",
        "j’ai",
        "ceux",
        "celles",
        "celui",
        "celle",
        "quelqu'un",
        "quelqu’un",
        "quelques",
        "personne",
        "chacun",
        "chacune",
        "tous",
        "toutes",
        "tout",
        "rien",
        "voici",
        "voilà",
        "peut-être",
        "peut",
        "alors",
        "ensuite",
        "pendant",
        "quand",
        "comme",
        "mais",
        "pourtant",
        "cependant",
        "jamais",
        "toujours",
        "encore",
    ];

    let mut named_mentions: HashMap<String, (String, usize, usize)> = HashMap::new();
    let mut nominal_incise_counts: BTreeMap<String, (String, usize)> = BTreeMap::new();

    for chap in chapters {
        // Grammar-driven discovery of nominal speaking roles across any literary genre
        // (`grommelle le thane`, `risque le petit contremaître`, `said the foreman` — zero
        // hardcoded role list!).
        for nom in extract_incise_nominal_speakers(chap) {
            let slug = fold_diacritics_slug(&nom);
            if slug.len() >= 4 {
                let entry = nominal_incise_counts.entry(slug).or_insert((nom, 0));
                entry.1 += 1;
            }
        }

        for raw_line in chap.lines() {
            let trimmed = raw_line.trim();
            if trimmed.is_empty() {
                continue;
            }
            for sent in split_sentences_fast(trimmed) {
                let s_low = sent.to_lowercase();
                let has_speech_or_action = SPEECH_ACTION_CUES.iter().any(|c| s_low.contains(c))
                    || sent.starts_with('—')
                    || sent.contains('«');

                for (name, _, _) in extract_narrative_character_mentions("", sent) {
                    let norm = name.trim().to_lowercase();
                    if norm.len() < 3
                        || norm
                            .split_whitespace()
                            .any(|w| PLACE_OR_NOISE_STOPWORDS.contains(&w))
                    {
                        continue;
                    }
                    let key = fold_diacritics_slug(&name);
                    if key.len() < 3 {
                        continue;
                    }
                    let entry = named_mentions
                        .entry(key)
                        .or_insert_with(|| (name.clone(), 0, 0));
                    entry.1 += 1;
                    if has_speech_or_action {
                        entry.2 += 1;
                    }
                }
            }
        }
    }

    // Add named proper-noun characters that have real mentions + at least 1 speech/action context
    let mut named_sorted: Vec<(String, String, usize, usize)> = named_mentions
        .into_iter()
        .filter(|(_, (_, tot, act))| *tot >= min_mentions && *act >= 1)
        .map(|(k, (disp, tot, act))| (k, disp, tot, act))
        .collect();
    named_sorted.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));

    let mut roster: Vec<(String, String, Vec<String>)> = Vec::new();
    for (key, disp, _, _) in named_sorted.into_iter().take(18) {
        let mut aliases = vec![disp.clone()];
        if let Some(last_tok) = disp.split_whitespace().last() {
            if last_tok.len() >= 4 && !aliases.iter().any(|a| a.eq_ignore_ascii_case(last_tok)) {
                aliases.push(last_tok.to_string());
            }
        }
        roster.push((key, disp, aliases));
    }

    // Automatically link nominal titles/epithets to proper-noun characters via generic EN/FR
    // syntactic apposition (`<Name>, le <role>`, `le <role> <Name>`, `<Name> le <role>`),
    // restricted strictly to nominal roles that actually spoke in a speech incise (`>= 1` hit)
    // so inanimate objects (`le casque`, `la galerie`, `le charnier`) never pollute aliases!
    let speaking_nominal_slugs: HashSet<String> = nominal_incise_counts.keys().cloned().collect();
    let apposition_map =
        mine_apposition_aliases_filtered(chapters, &roster, Some(&speaking_nominal_slugs));
    let mut linked_nominal_slugs: HashSet<String> = HashSet::new();
    for (cid, _, aliases) in &mut roster {
        if let Some(extra_roles) = apposition_map.get(cid) {
            for role in extra_roles {
                linked_nominal_slugs.insert(fold_diacritics_slug(role));
                if !aliases.iter().any(|a| a.eq_ignore_ascii_case(role)) {
                    aliases.push(role.clone());
                }
                // Also record bare head noun (`Le thane` -> `thane`) when length >= 4
                if let Some(head) = role.split_whitespace().last() {
                    if head.chars().count() >= 4
                        && !aliases.iter().any(|a| a.eq_ignore_ascii_case(head))
                    {
                        aliases.push(head.to_string());
                    }
                }
            }
        }
    }

    // Keep unlinked nominal speaking roles (e.g. `Le petit contremaître`, `Le vicaire`,
    // `L’artilleur`) that actually spoke in >= 2 explicit speech incises (or >= min_mentions)
    // as standalone roles in the CastBible!
    let mut nom_sorted: Vec<(String, String, usize)> = nominal_incise_counts
        .into_iter()
        .filter(|(slug, (_, cnt))| {
            *cnt >= 2.min(min_mentions) && !linked_nominal_slugs.contains(slug)
        })
        .map(|(slug, (disp, cnt))| (slug, disp, cnt))
        .collect();
    nom_sorted.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));

    for (slug, disp, _) in nom_sorted.into_iter().take(10) {
        let mut aliases = vec![disp.clone()];
        let stripped = disp
            .trim_start_matches("Le ")
            .trim_start_matches("La ")
            .trim_start_matches("L’")
            .trim_start_matches("L'")
            .trim_start_matches("The ")
            .trim();
        if stripped.chars().count() >= 4
            && !aliases.iter().any(|a| a.eq_ignore_ascii_case(stripped))
        {
            aliases.push(stripped.to_string());
        }
        roster.push((slug, disp, aliases));
    }

    roster
}

/// Mine generic EN/FR apposition aliases linking named characters to titles or epithets
/// (`<Name>, le <role>`, `<Name> le <role>`, `le <role> <Name>`, `<Name>, the <role>`)
/// across whole-book chapters without any hardcoded title dictionary.
pub fn mine_apposition_aliases(
    chapters: &[&str],
    named_roster: &[(String, String, Vec<String>)],
) -> HashMap<String, Vec<String>> {
    mine_apposition_aliases_filtered(chapters, named_roster, None)
}

fn mine_apposition_aliases_filtered(
    chapters: &[&str],
    named_roster: &[(String, String, Vec<String>)],
    allowed_role_slugs: Option<&HashSet<String>>,
) -> HashMap<String, Vec<String>> {
    let mut votes: HashMap<String, HashMap<String, (String, usize)>> = HashMap::new();
    let name_lookup: Vec<(String, String)> = named_roster
        .iter()
        .flat_map(|(cid, _, aliases)| {
            aliases
                .iter()
                .filter(|a| a.chars().count() >= 3)
                .map(move |a| (a.to_lowercase(), cid.clone()))
        })
        .collect();
    let role_allowed =
        |slug: &str| -> bool { allowed_role_slugs.is_none_or(|set| set.contains(slug)) };

    for chap in chapters {
        for line in chap.lines() {
            let words: Vec<&str> = line.split_whitespace().collect();
            for i in 0..words.len() {
                let raw_tok = words[i];
                let clean = raw_tok
                    .trim_matches(|c: char| !c.is_alphabetic() && c != '-' && c != '\'' && c != '’')
                    .to_lowercase();
                let Some((_, cid)) = name_lookup.iter().find(|(n, _)| n == &clean) else {
                    continue;
                };

                // Pattern 1: `<Name>,? (le|la|l'|the) [adj]? <role>`
                if i + 1 < words.len() {
                    if let Some((role, _)) =
                        crate::parser::extract_fr_nominal_subject(&words[i + 1..])
                    {
                        let slug = fold_diacritics_slug(&role);
                        if role_allowed(&slug) {
                            let entry = votes
                                .entry(cid.clone())
                                .or_default()
                                .entry(slug)
                                .or_insert((role, 0));
                            entry.1 += if raw_tok.ends_with(',') { 2 } else { 1 };
                        }
                    } else if let Some(role) =
                        crate::parser::extract_en_nominal_subject(&words[i + 1..])
                    {
                        let slug = fold_diacritics_slug(&role);
                        if role_allowed(&slug) {
                            let entry = votes
                                .entry(cid.clone())
                                .or_default()
                                .entry(slug)
                                .or_insert((role, 0));
                            entry.1 += if raw_tok.ends_with(',') { 2 } else { 1 };
                        }
                    }
                }

                // Pattern 2: `(le|la|l'|the) [adj]? <role> <Name>` (look 2..=3 words back)
                for back in [2usize, 3usize] {
                    if i >= back {
                        let slice = &words[i - back..i];
                        if let Some((role, _)) = crate::parser::extract_fr_nominal_subject(slice) {
                            if role.split_whitespace().count() >= back.saturating_sub(1) {
                                let slug = fold_diacritics_slug(&role);
                                if role_allowed(&slug) {
                                    let entry = votes
                                        .entry(cid.clone())
                                        .or_default()
                                        .entry(slug)
                                        .or_insert((role, 0));
                                    entry.1 += 2;
                                    break;
                                }
                            }
                        } else if let Some(role) = crate::parser::extract_en_nominal_subject(slice)
                        {
                            if role.split_whitespace().count() >= back.saturating_sub(1) {
                                let slug = fold_diacritics_slug(&role);
                                if role_allowed(&slug) {
                                    let entry = votes
                                        .entry(cid.clone())
                                        .or_default()
                                        .entry(slug)
                                        .or_insert((role, 0));
                                    entry.1 += 2;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Assign each role slug only to the single character with the highest vote count
    let mut role_owner: HashMap<String, (String, String, usize)> = HashMap::new();
    for (cid, map) in votes {
        for (slug, (disp, cnt)) in map {
            let replace = match role_owner.get(&slug) {
                None => true,
                Some((_, _, prev_cnt)) => cnt > *prev_cnt,
            };
            if replace {
                role_owner.insert(slug, (cid.clone(), disp, cnt));
            }
        }
    }

    let mut out: HashMap<String, Vec<String>> = HashMap::new();
    for (_, (cid, disp, _)) in role_owner {
        out.entry(cid).or_default().push(disp);
    }
    for roles in out.values_mut() {
        roles.sort();
    }
    out
}

/// Pure-Rust zero-LLM fallback builder turning mined evidence into baseline 4-layer
/// [`CharacterSheet`] entries when running completely offline (`--no-llm`).
pub fn build_deterministic_character_sheets(
    evidence: &[MinedCharacterEvidence],
) -> Vec<CharacterSheet> {
    let mut sheets = Vec::with_capacity(evidence.len());
    for ev in evidence {
        let combined_low = ev
            .voice_cue_sentences
            .iter()
            .chain(ev.role_or_age_sentences.iter())
            .chain(ev.sample_dialogue_lines.iter())
            .cloned()
            .collect::<Vec<_>>()
            .join(" ")
            .to_lowercase();
        let name_low = ev.canonical_name.to_lowercase();

        let gender = if name_low.contains("femme")
            || name_low.contains("mme")
            || name_low.contains("madame")
            || name_low.contains("mlle")
            || combined_low.contains("dit-elle")
            || combined_low.contains("fit-elle")
        {
            CharacterGender::Female
        } else {
            CharacterGender::Male
        };

        let age_band = if combined_low.contains("vieil") || combined_low.contains("vieux") {
            AgeBand::Elderly
        } else if combined_low.contains("jeune") || combined_low.contains("gamin") {
            AgeBand::YoungAdult
        } else {
            AgeBand::Adult
        };

        let mut physical_speech_traits = Vec::new();
        if combined_low.contains("sourd d'une oreille")
            || combined_low.contains("sourd d’une oreille")
            || combined_low.contains("est sourd")
            || combined_low.contains("était sourd")
        {
            physical_speech_traits.push("deaf_one_ear".to_string());
        }
        if combined_low.contains("rocailleu") || combined_low.contains("rauque") {
            physical_speech_traits.push("gravelly_raspy".to_string());
        }
        if combined_low.contains("bégay") || combined_low.contains("stammer") {
            physical_speech_traits.push("stammer".to_string());
        }
        if combined_low.contains("sans dents") || combined_low.contains("bouche cass") {
            physical_speech_traits.push("toothless_lisp".to_string());
        }

        let primary =
            if combined_low.contains("bonne affaire") || combined_low.contains("journaliste") {
                TemperamentKind::Phlegmatic
            } else if combined_low.contains("astronome") || combined_low.contains("observa") {
                TemperamentKind::Earnest
            } else if combined_low.contains("artilleur") || combined_low.contains("soldat") {
                TemperamentKind::BitingGruff
            } else if combined_low.contains("calme-toi") || gender == CharacterGender::Female {
                TemperamentKind::Affable
            } else if combined_low.contains("vicaire") {
                TemperamentKind::Austere
            } else {
                TemperamentKind::Neutral
            };

        let mut arc_modifiers = Vec::new();
        if ev.arc_shift_sentences.len() >= 2 && ev.last_chapter > ev.first_chapter + 1 {
            arc_modifiers.push(ArcModifier {
                start_chapter: ev.first_chapter.saturating_add(1),
                end_chapter: Some(ev.last_chapter),
                temperament_override: None,
                condition: "multi_chapter_strain_detected".to_string(),
                delivery_shift: "more strained cadence and heavier breath in later chapters"
                    .to_string(),
            });
        }

        sheets.push(CharacterSheet {
            character_id: ev.character_id.clone(),
            canonical_name: ev.canonical_name.clone(),
            aliases: ev.aliases.clone(),
            social_role: ev.role_or_age_sentences.first().cloned(),
            social_posture: SocialPosture::Neutral,
            anatomy: PhysicalVocalAnatomy {
                gender,
                age_band,
                accent_or_sociolect: None,
                physical_speech_traits,
                evidence_quotes: ev.voice_cue_sentences.iter().take(3).cloned().collect(),
                apply_to_internal_monologue: false,
            },
            temperament: CoreTemperament {
                primary,
                secondary_traits: Vec::new(),
            },
            arc_modifiers,
        });
    }
    sheets
}

fn split_sentences_fast(paragraph: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    for (idx, ch) in paragraph.char_indices() {
        if matches!(ch, '.' | '!' | '?') {
            let end = idx + ch.len_utf8();
            // Do not split dialogue exclamation/question before a lowercase French/English incise
            // (e.g. `"— Comment? fit Henderson."`, `"— Ciel! s'écria Ogilvy."`).
            let next_non_ws = paragraph[end..].chars().find(|c| !c.is_whitespace());
            if matches!(ch, '!' | '?') && next_non_ws.is_some_and(|c| c.is_lowercase()) {
                continue;
            }
            let piece = paragraph[start..end].trim();
            if !piece.is_empty() {
                out.push(piece);
            }
            start = end;
        }
    }
    let tail = paragraph[start..].trim();
    if !tail.is_empty() {
        out.push(tail);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glokta_rule_applies_physical_defect_in_dialogue_but_not_internal_monologue() {
        let glokta = CharacterSheet {
            character_id: "glokta".into(),
            canonical_name: "Sand dan Glokta".into(),
            aliases: vec!["Glokta".into()],
            social_role: Some("Inquisitor".into()),
            social_posture: SocialPosture::Mocking,
            anatomy: PhysicalVocalAnatomy {
                gender: CharacterGender::Male,
                age_band: AgeBand::MiddleAged,
                accent_or_sociolect: Some("aristocratic Union".into()),
                physical_speech_traits: vec!["toothless_lisp".into()],
                evidence_quotes: vec!["half his teeth missing, wet lisp".into()],
                apply_to_internal_monologue: false,
            },
            temperament: CoreTemperament {
                primary: TemperamentKind::Sly,
                secondary_traits: vec!["bitter".into()],
            },
            arc_modifiers: vec![ArcModifier {
                start_chapter: 12,
                end_chapter: Some(15),
                temperament_override: Some(TemperamentKind::BitingGruff),
                condition: "exhausted_pain_flare".into(),
                delivery_shift: "tighter clipped breath, slower cadence".into(),
            }],
        };

        let vocals = compile_vocal_sheets(std::slice::from_ref(&glokta));
        assert_eq!(vocals[0].grain, VocalGrain::ImpairedArticulation);
        assert_eq!(vocals[0].lora_archetype_tag, "arch_impaired_gritty");

        let dlg = resolve_vocal_direction(
            &glokta,
            &vocals[0],
            13,
            SegmentKind::Dialogue,
            EmotionBucket::Neutral,
            Some(RhetoricalStance::Sarcastic),
        );
        assert!(dlg.apply_physical_traits);
        assert_eq!(dlg.effective_temperament, TemperamentKind::BitingGruff);
        assert!(dlg.combined_acting_prompt.contains("toothless_lisp"));
        assert!(dlg.combined_acting_prompt.contains("exhausted_pain_flare"));
        assert!(dlg.combined_acting_prompt.contains("sarcastic"));

        let mono = resolve_vocal_direction(
            &glokta,
            &vocals[0],
            13,
            SegmentKind::InternalMonologue,
            EmotionBucket::Neutral,
            Some(RhetoricalStance::Ironic),
        );
        assert!(!mono.apply_physical_traits);
        assert!(!mono.combined_acting_prompt.contains("toothless_lisp"));
        assert_eq!(mono.lora_archetype_tag, "arch_sharp_biting");
        assert!(mono.combined_acting_prompt.contains("interior monologue"));
    }

    #[test]
    fn guarantees_minimal_audible_contrast_between_plain_cooccurring_characters() {
        let char_a = CharacterSheet {
            character_id: "char_a".into(),
            canonical_name: "Alpha".into(),
            aliases: vec![],
            social_role: None,
            social_posture: SocialPosture::Neutral,
            anatomy: PhysicalVocalAnatomy {
                gender: CharacterGender::Male,
                age_band: AgeBand::Adult,
                ..Default::default()
            },
            temperament: CoreTemperament {
                primary: TemperamentKind::Neutral,
                secondary_traits: vec![],
            },
            arc_modifiers: vec![],
        };
        let char_b = CharacterSheet {
            character_id: "char_b".into(),
            canonical_name: "Beta".into(),
            ..char_a.clone()
        };

        let vocals = compile_vocal_sheets(&[char_a, char_b]);
        assert_ne!(
            (vocals[0].placement, vocals[0].grain, vocals[0].cadence),
            (vocals[1].placement, vocals[1].grain, vocals[1].cadence),
            "two unannotated adult males must still receive minimal audible vocal contrast"
        );
    }

    #[test]
    fn mines_explicit_voice_cues_across_chapters_deterministically() {
        let ch2 = "Henderson, le journaliste de Londres, était dans son jardin. — Comment? fit Henderson. Il est sourd d'une oreille.";
        let ch5 = "Le vieil homme parla d'une voix rocailleuse et brisée.";
        let roster = vec![
            (
                "henderson".into(),
                "Henderson".into(),
                vec!["Henderson".into()],
            ),
            (
                "old_man".into(),
                "Vieil homme".into(),
                vec!["vieil homme".into()],
            ),
        ];

        let mined = mine_book_character_evidence(&[ch2, ch5], &roster, 5);
        assert_eq!(mined[0].total_mentions, 2);
        assert_eq!(mined[0].role_or_age_sentences.len(), 1);
        assert_eq!(mined[0].sample_dialogue_lines.len(), 1);
        assert_eq!(mined[1].voice_cue_sentences.len(), 1);
        assert!(mined[1].voice_cue_sentences[0].contains("rocailleuse"));

        // Pronoun-only voice cue on the next line ("Henderson se redressa... — Comment? fit-il. Il est sourd d'une oreille.")
        let ch2_pronoun = "Henderson se redressa, la bêche à la main.\n— Comment? fit-il. Il est sourd d’une oreille.";
        let mined_p = mine_book_character_evidence(&[ch2_pronoun], &roster[..1], 5);
        assert_eq!(mined_p[0].voice_cue_sentences.len(), 1);
        assert!(mined_p[0].voice_cue_sentences[0].contains("sourd"));
    }

    #[test]
    fn discovers_nominal_incise_roles_and_merges_apposition_aliases_without_hardcoding() {
        let ch = "\
Aldric, le commandant, observa la vallée en silence.\n\
— Avancez ! aboie le commandant.\n\
— Peut-être devrions-nous attendre, risque le petit apprenti.\n\
Le commandant Aldric fronça les sourcils.\n\
— Silence ! grommelle le commandant.\n\
— Pardon, murmure le petit apprenti.\n\
Aldric reprit sa marche.";
        let roster = discover_book_roster_deterministic(&[ch], 2);
        let aldric = roster
            .iter()
            .find(|(id, _, _)| id == "aldric")
            .expect("named character Aldric discovered");
        assert!(
            aldric
                .2
                .iter()
                .any(|a| a.eq_ignore_ascii_case("Le commandant")
                    || a.eq_ignore_ascii_case("commandant")),
            "apposition must automatically merge 'le commandant' into Aldric's aliases: {:?}",
            aldric.2
        );
        assert!(
            !roster.iter().any(|(id, _, _)| id == "le_commandant"),
            "merged apposition role must not duplicate standalone entry: {roster:?}"
        );
        assert!(
            roster.iter().any(|(id, _, _)| id == "le_petit_apprenti"),
            "unlinked nominal speaker 'le petit apprenti' must be discovered generically: {roster:?}"
        );
    }
}
