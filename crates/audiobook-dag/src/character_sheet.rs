//! Whole-book 4-layer Character Sheet & Vocal Sheet architecture for single-narrator expressive
//! audiobook dubbing (inspired by master French audiobook actors such as Nicolas Justamon and
//! Jean-Christophe Lebert).
//!
//! Strictly separates four orthogonal layers so organic vocal anatomy never gets conflated with
//! durable temperament, multi-chapter character arcs, or instantaneous rhetorical states:
//!
//! 1. [`PhysicalVocalAnatomy`] — Invariant organic vocal identity (gender, age band, accent or
//!    sociolect, physical speech defects such as a toothless lisp, gravelly throat, or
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
    /// Optional mutually-exclusive VoiceDesign axes selected deterministically or by an LLM.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voice_design: Option<VoiceDesignAxes>,
}

// ---------------------------------------------------------------------------
// Deterministic Mutually-Exclusive VoiceDesign Axes (ZH <-> EN <-> FR)
// ---------------------------------------------------------------------------

/// Axis 2: Mutually exclusive pitch / register class.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VocalRegister {
    SubBass,
    Bass,
    Baritone,
    #[default]
    Midrange,
    Contralto,
    HighLight,
    Shrill,
}

/// Axis 3: Glottal phonation / surface texture (1 primary + max 1 compatible secondary).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VocalTexture {
    #[default]
    CleanSmooth,
    Smoky,
    Gravelly,
    Hoarse,
    Cracked,
    VocalFry,
    Breathy,
    Dry,
    Guttural,
    Impaired,
}

/// Axis 4: Dominant vocal-tract resonance cavity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VocalResonance {
    Chest,
    Cavernous,
    WarmWoody,
    Nasal,
    ThroatBack,
    Metallic,
    Muffled,
    Crystalline,
    #[default]
    Balanced,
}

/// Axis 5: Baseline vocal projection / volume class.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VocalProjection {
    Booming,
    #[default]
    NormalStudio,
    Subdued,
    Hushed,
}

/// Axis 6: Intonation melody & glottal stability.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VocalMelody {
    Monotone,
    #[default]
    Steady,
    Melodic,
    Quavering,
    SharpAngular,
}

/// Axis 8: Durable vocal attitude / intent baseline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VocalAttitude {
    #[default]
    Stoic,
    Sardonic,
    Cynical,
    Icy,
    Warm,
    Submissive,
    Commanding,
    Eerie,
}

/// Axis 9: Explicit cross-lingual / accent transfer mode for `Qwen3-TTS`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum AccentTransferMode {
    /// Pure native French: ZH `VoiceDesign` anchor -> `Base x_vector_only=True` + `Language::French`.
    #[default]
    NativeFrench,
    /// Strong foreign accent (1-hop, preserves gravel): `x_vector_only=True` + target `Language`.
    StrongOverride { language: String },
    /// Regional accent encoded in Chinese `VoiceDesign` `instruct` (e.g. Scottish brogue + rolled R),
    /// rendered via `Base ICL` in French.
    RegionalZh { zh_tag: String },
    /// Exotic fantasy hybrid accent: anchor generated in `anchor_language`, rendered with
    /// `Base ICL` using `target_language` phonology (e.g. `Scottish x Russian`, `ZH x Russian`).
    Hybrid {
        anchor_language: String,
        target_language: String,
    },
}

/// Mutually-exclusive VoiceDesign descriptor bundle eliminating conflicting prompt terms
/// (e.g. `sub_bass` + `shrill`, `clean_smooth` + `gravelly`, `booming` + `hushed`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiceDesignAxes {
    pub register: VocalRegister,
    pub primary_texture: VocalTexture,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub secondary_texture: Option<VocalTexture>,
    pub resonance: VocalResonance,
    pub projection: VocalProjection,
    pub melody: VocalMelody,
    pub cadence: BaseCadence,
    pub attitude: VocalAttitude,
    #[serde(default)]
    pub accent: AccentTransferMode,
}

impl Default for VoiceDesignAxes {
    fn default() -> Self {
        Self {
            register: VocalRegister::Baritone,
            primary_texture: VocalTexture::CleanSmooth,
            secondary_texture: None,
            resonance: VocalResonance::Balanced,
            projection: VocalProjection::NormalStudio,
            melody: VocalMelody::Steady,
            cadence: BaseCadence::Measured,
            attitude: VocalAttitude::Stoic,
            accent: AccentTransferMode::NativeFrench,
        }
    }
}

impl VoiceDesignAxes {
    /// Canonical deep gravelly literary narrator template validated via controlled A/B tests.
    pub fn narrator_deep_gravelly() -> Self {
        Self {
            register: VocalRegister::SubBass,
            primary_texture: VocalTexture::Smoky,
            secondary_texture: Some(VocalTexture::Gravelly),
            resonance: VocalResonance::Chest,
            projection: VocalProjection::NormalStudio,
            melody: VocalMelody::Steady,
            cadence: BaseCadence::Unhurried,
            attitude: VocalAttitude::Stoic,
            accent: AccentTransferMode::NativeFrench,
        }
    }

    /// Deterministically validate and resolve contradictory combinations before compiling prompts.
    /// Returns human-readable descriptions of any conflicts automatically resolved.
    pub fn validate_and_resolve(&mut self, gender: CharacterGender) -> Vec<String> {
        let mut fixes = Vec::new();

        // Enforce female register sanity unless explicitly posthuman/unknown.
        if gender == CharacterGender::Female
            && matches!(self.register, VocalRegister::SubBass | VocalRegister::Bass)
        {
            self.register = VocalRegister::Contralto;
            fixes.push("female sub_bass/bass mapped to contralto".to_string());
        }

        // Prevent `CleanSmooth` contradicting any rough/gravelly secondary texture.
        if let Some(sec) = self.secondary_texture {
            let rough = |t: VocalTexture| {
                matches!(
                    t,
                    VocalTexture::Smoky
                        | VocalTexture::Gravelly
                        | VocalTexture::Hoarse
                        | VocalTexture::Cracked
                        | VocalTexture::VocalFry
                        | VocalTexture::Guttural
                )
            };
            if sec == self.primary_texture
                || (self.primary_texture == VocalTexture::CleanSmooth && rough(sec))
                || (rough(self.primary_texture) && sec == VocalTexture::CleanSmooth)
            {
                self.secondary_texture = None;
                fixes.push("removed redundant/conflicting secondary_texture".to_string());
            }
        }

        // Prevent bright/crystalline resonance contradicting muffled/cavernous register combinations.
        if matches!(self.register, VocalRegister::SubBass | VocalRegister::Bass)
            && self.resonance == VocalResonance::Crystalline
        {
            self.resonance = VocalResonance::Chest;
            fixes.push("bass + crystalline conflict resolved to chest resonance".to_string());
        }
        if matches!(
            self.register,
            VocalRegister::HighLight | VocalRegister::Shrill
        ) && self.resonance == VocalResonance::Cavernous
        {
            self.resonance = VocalResonance::Nasal;
            fixes.push("high/shrill + cavernous conflict resolved to nasal".to_string());
        }

        // Projection vs attitude sanity.
        if self.projection == VocalProjection::Booming && self.attitude == VocalAttitude::Submissive
        {
            self.projection = VocalProjection::Subdued;
            fixes.push("booming + submissive conflict resolved to subdued".to_string());
        }

        // Normalize secondary texture if primary is clean and secondary is breathy? Allowed!
        // Keep `cracked` paired only with compatible aged/rough traits (already handled by `rough`).
        fixes
    }

    /// Derive conflict-free [`VoiceDesignAxes`] deterministically from a 4-layer [`CharacterSheet`].
    pub fn default_from_sheet(sheet: &CharacterSheet) -> Self {
        let traits = &sheet.anatomy.physical_speech_traits;
        let traits_low = traits.join(" ").to_lowercase();
        let is_criarde = has_any_keyword(
            traits,
            &[
                "criard", "perçant", "strident", "aigu", "shrill", "piercing", "fluett", "piping",
            ],
        );
        let is_nasal = has_any_keyword(traits, &["nasillard", "nasal"]);
        let is_gravel = has_any_keyword(
            traits,
            &[
                "rocailleu",
                "rauque",
                "éraill",
                "cassée",
                "gravelly",
                "raspy",
                "hoarse",
                "smoky",
                "fumeur",
            ],
        );
        let is_cracked =
            has_any_keyword(traits, &["cassée", "chevrot", "cracked", "creak", "quaver"]);
        let is_metallic = has_any_keyword(traits, &["métallique", "metallic", "robot"]);
        let is_husky_soft = has_any_keyword(
            traits,
            &["douce", "fluette", "souffl", "breathy", "whisper", "soft"],
        );
        let is_deep = has_any_keyword(
            traits,
            &[
                "grave",
                "basse",
                "caverneu",
                "stentor",
                "deep",
                "bass",
                "cavernous",
                "booming",
            ],
        );

        let register = match sheet.anatomy.gender {
            CharacterGender::Female => {
                if is_criarde || sheet.anatomy.age_band == AgeBand::Child {
                    VocalRegister::Shrill
                } else if is_deep || is_gravel {
                    VocalRegister::Contralto
                } else if sheet.anatomy.age_band == AgeBand::YoungAdult {
                    VocalRegister::HighLight
                } else {
                    VocalRegister::Midrange
                }
            }
            CharacterGender::NeutralPosthuman => VocalRegister::Midrange,
            CharacterGender::Male | CharacterGender::Unknown => {
                if sheet.anatomy.age_band == AgeBand::Child
                    || is_criarde
                    || (sheet.social_posture == SocialPosture::SubmissiveWhiny && !is_deep)
                {
                    VocalRegister::HighLight
                } else if is_deep || sheet.social_posture == SocialPosture::Commanding {
                    VocalRegister::SubBass
                } else if sheet.social_posture == SocialPosture::MenacingCalm
                    || matches!(
                        sheet.temperament.primary,
                        TemperamentKind::BitingGruff | TemperamentKind::Austere
                    )
                {
                    VocalRegister::Bass
                } else if matches!(
                    sheet.anatomy.age_band,
                    AgeBand::MiddleAged | AgeBand::Elderly
                ) {
                    VocalRegister::Baritone
                } else {
                    VocalRegister::Midrange
                }
            }
        };

        let (primary_texture, secondary_texture) = if has_any_keyword(
            traits,
            &["toothless", "lisp", "sans dents", "stammer", "bégay"],
        ) {
            (VocalTexture::Impaired, Some(VocalTexture::Dry))
        } else if is_cracked && sheet.anatomy.age_band == AgeBand::Elderly {
            (VocalTexture::Cracked, Some(VocalTexture::Hoarse))
        } else if is_gravel {
            (VocalTexture::Smoky, Some(VocalTexture::Gravelly))
        } else if is_criarde || is_nasal {
            (VocalTexture::Dry, None)
        } else if is_husky_soft || sheet.social_posture == SocialPosture::SubmissiveWhiny {
            (VocalTexture::Breathy, None)
        } else if matches!(
            sheet.temperament.primary,
            TemperamentKind::BitingGruff | TemperamentKind::Choleric
        ) {
            (VocalTexture::Hoarse, Some(VocalTexture::Gravelly))
        } else if matches!(
            sheet.temperament.primary,
            TemperamentKind::Malicious | TemperamentKind::Sly
        ) {
            (VocalTexture::Dry, Some(VocalTexture::VocalFry))
        } else {
            (VocalTexture::CleanSmooth, None)
        };

        let resonance = if is_metallic {
            VocalResonance::Metallic
        } else if is_nasal || sheet.social_posture == SocialPosture::SubmissiveWhiny {
            VocalResonance::Nasal
        } else if traits_low.contains("caverneu") || traits_low.contains("cavernous") {
            VocalResonance::Cavernous
        } else if matches!(register, VocalRegister::SubBass | VocalRegister::Bass) {
            VocalResonance::Chest
        } else if matches!(register, VocalRegister::HighLight | VocalRegister::Shrill) {
            VocalResonance::ThroatBack
        } else {
            VocalResonance::WarmWoody
        };

        let projection = if has_any_keyword(traits, &["stentor", "tonitruant", "booming", "fort"])
            || sheet.social_posture == SocialPosture::Commanding
        {
            VocalProjection::Booming
        } else if matches!(
            sheet.social_posture,
            SocialPosture::SubmissiveWhiny | SocialPosture::Deferential
        ) {
            VocalProjection::Subdued
        } else if is_husky_soft {
            VocalProjection::Hushed
        } else {
            VocalProjection::NormalStudio
        };

        let melody = if is_cracked || sheet.anatomy.age_band == AgeBand::Elderly {
            VocalMelody::Quavering
        } else if matches!(
            sheet.social_posture,
            SocialPosture::Mocking | SocialPosture::Commanding
        ) || matches!(
            sheet.temperament.primary,
            TemperamentKind::Choleric | TemperamentKind::BitingGruff
        ) {
            VocalMelody::SharpAngular
        } else if sheet.temperament.primary == TemperamentKind::Stoic {
            VocalMelody::Monotone
        } else {
            VocalMelody::Steady
        };

        let cadence = match sheet.social_posture {
            SocialPosture::MenacingCalm | SocialPosture::Weary => BaseCadence::Unhurried,
            SocialPosture::SubmissiveWhiny => BaseCadence::Brisk,
            _ => match sheet.temperament.primary {
                TemperamentKind::Phlegmatic | TemperamentKind::Stoic | TemperamentKind::Austere => {
                    BaseCadence::Unhurried
                }
                TemperamentKind::Choleric
                | TemperamentKind::BitingGruff
                | TemperamentKind::Sly
                | TemperamentKind::Earnest => BaseCadence::Brisk,
                _ => BaseCadence::Measured,
            },
        };

        let attitude = match sheet.social_posture {
            SocialPosture::Commanding => VocalAttitude::Commanding,
            SocialPosture::MenacingCalm => VocalAttitude::Icy,
            SocialPosture::SubmissiveWhiny | SocialPosture::Deferential => {
                VocalAttitude::Submissive
            }
            SocialPosture::Mocking => VocalAttitude::Sardonic,
            SocialPosture::Weary => VocalAttitude::Cynical,
            SocialPosture::Neutral => match sheet.temperament.primary {
                TemperamentKind::Affable | TemperamentKind::Jovial | TemperamentKind::Docile => {
                    VocalAttitude::Warm
                }
                TemperamentKind::Malicious | TemperamentKind::Sly => VocalAttitude::Icy,
                TemperamentKind::BitingGruff | TemperamentKind::Phlegmatic => {
                    VocalAttitude::Cynical
                }
                _ => VocalAttitude::Stoic,
            },
        };

        let accent = if let Some(ref acc) = sheet.anatomy.accent_or_sociolect {
            let low = acc.to_lowercase();
            if low.contains("écoss") || low.contains("ecoss") || low.contains("scott") {
                AccentTransferMode::RegionalZh {
                    zh_tag: "苏格兰高地口音和强烈大舌颤音R".to_string(),
                }
            } else if low.contains("irland") || low.contains("irish") {
                AccentTransferMode::RegionalZh {
                    zh_tag: "爱尔兰英语口音".to_string(),
                }
            } else if low.contains("russ") || low.contains("slav") {
                AccentTransferMode::StrongOverride {
                    language: "Russian".to_string(),
                }
            } else if low.contains("ital") {
                AccentTransferMode::StrongOverride {
                    language: "Italian".to_string(),
                }
            } else if low.contains("allem") || low.contains("german") {
                AccentTransferMode::StrongOverride {
                    language: "German".to_string(),
                }
            } else if low.contains("espagn") || low.contains("span") {
                AccentTransferMode::StrongOverride {
                    language: "Spanish".to_string(),
                }
            } else if low.contains("portug") {
                AccentTransferMode::StrongOverride {
                    language: "Portuguese".to_string(),
                }
            } else if low.contains("japon") || low.contains("japan") {
                AccentTransferMode::StrongOverride {
                    language: "Japanese".to_string(),
                }
            } else if low.contains("coré") || low.contains("core") || low.contains("korean") {
                AccentTransferMode::StrongOverride {
                    language: "Korean".to_string(),
                }
            } else if low.contains("chinois") || low.contains("chinese") {
                AccentTransferMode::RegionalZh {
                    zh_tag: String::new(),
                }
            } else {
                AccentTransferMode::NativeFrench
            }
        } else {
            AccentTransferMode::NativeFrench
        };

        let mut axes = Self {
            register,
            primary_texture,
            secondary_texture,
            resonance,
            projection,
            melody,
            cadence,
            attitude,
            accent,
        };
        axes.validate_and_resolve(sheet.anatomy.gender);
        axes
    }

    /// Anchor synthesis language for `VoiceDesign` (`"English"` for regional English brogues
    /// like Scottish/Irish so `ICL` carries the brogue, `"Chinese"` otherwise for richest priors).
    pub fn anchor_language(&self) -> &'static str {
        match &self.accent {
            AccentTransferMode::RegionalZh { zh_tag } if !zh_tag.is_empty() => "English",
            AccentTransferMode::Hybrid {
                anchor_language, ..
            } if anchor_language.eq_ignore_ascii_case("english") => "English",
            _ => "Chinese",
        }
    }

    /// Whether `Base` voice cloning should run in `x_vector_only_mode=True` (strips source
    /// phonetics completely for pure French or clean 1-hop `language=` overrides).
    pub fn use_xvec_only(&self) -> bool {
        matches!(
            self.accent,
            AccentTransferMode::NativeFrench | AccentTransferMode::StrongOverride { .. }
        )
    }

    /// Target `Language` token passed to `VoiceCloneEngine` when rendering French text.
    pub fn target_language_override(&self) -> Option<&str> {
        match &self.accent {
            AccentTransferMode::StrongOverride { language } => Some(language.as_str()),
            AccentTransferMode::Hybrid {
                target_language, ..
            } => Some(target_language.as_str()),
            _ => None,
        }
    }

    /// Compile a pure, concise, conflict-free Chinese `instruct` string matching
    /// `docs/ZH_VOICE_DESIGN_LEXICON.md` (`[Age+Gender] + [Accent] + [Register] + [Resonance] +
    /// [Texture] + [Projection] + [Melody] + [Cadence] + [Attitude] + close dry studio cue`).
    pub fn compile_zh_instruct(&self, gender: CharacterGender, age: AgeBand) -> String {
        let age_zh = match age {
            AgeBand::Child => "儿童",
            AgeBand::YoungAdult => "二十五岁青年",
            AgeBand::Adult | AgeBand::Unknown => "四十岁成年",
            AgeBand::MiddleAged => "五十岁中年",
            AgeBand::Elderly => "六十八岁老年",
            AgeBand::Ageless => "沉稳成熟",
        };
        let gender_zh = match gender {
            CharacterGender::Female => "女性",
            CharacterGender::Male | CharacterGender::Unknown => "男性",
            CharacterGender::NeutralPosthuman => "中性声音",
        };
        let reg_zh = match self.register {
            VocalRegister::SubBass => "极低沉厚实的低音炮嗓音",
            VocalRegister::Bass => "低沉稳重的男低音",
            VocalRegister::Baritone => "中低音浑厚嗓音",
            VocalRegister::Midrange => "自然中音音域",
            VocalRegister::Contralto => "极低沉的成熟女低音御姐嗓音",
            VocalRegister::HighLight => "偏高清亮单薄的音色",
            VocalRegister::Shrill => "尖细高亢略刺耳的高音",
        };
        let tex_zh = |t: VocalTexture| match t {
            VocalTexture::CleanSmooth => "干净圆润无杂音",
            VocalTexture::Smoky => "明显沙哑烟嗓",
            VocalTexture::Gravelly => "粗粝沧桑颗粒感",
            VocalTexture::Hoarse => "沙哑摩擦音丰富",
            VocalTexture::Cracked => "苍老破锣嗓破裂感",
            VocalTexture::VocalFry => "自然低频气泡音",
            VocalTexture::Breathy => "轻柔气声呼吸感明显",
            VocalTexture::Dry => "干涩紧绷缺乏润泽",
            VocalTexture::Guttural => "粗糙喉音厚重",
            VocalTexture::Impaired => "咬字含混口齿不全",
        };
        let res_zh = match self.resonance {
            VocalResonance::Chest => "胸腔共鸣极强",
            VocalResonance::Cavernous => "深沉空洞的低频共振",
            VocalResonance::WarmWoody => "温润醇厚的共鸣",
            VocalResonance::Nasal => "明显鼻音偏尖窄",
            VocalResonance::ThroatBack => "口腔靠后紧绷发声",
            VocalResonance::Metallic => "冷硬金属感共鸣",
            VocalResonance::Muffled => "闷沉内收",
            VocalResonance::Crystalline => "清脆通透",
            VocalResonance::Balanced => "自然均衡共鸣",
        };
        let proj_zh = match self.projection {
            VocalProjection::Booming => "音量洪亮威严不喊不吼",
            VocalProjection::NormalStudio => "音量适中稳定",
            VocalProjection::Subdued => "音量偏低克制拘谨",
            VocalProjection::Hushed => "轻声低语贴近耳边",
        };
        let mel_zh = match self.melody {
            VocalMelody::Monotone => "语调平直克制",
            VocalMelody::Steady => "语调沉稳自然",
            VocalMelody::Melodic => "语调抑扬顿挫富有音乐感",
            VocalMelody::Quavering => "声音微微颤抖显出苍老或紧张",
            VocalMelody::SharpAngular => "咬字干脆犀利节奏棱角分明",
        };
        let cad_zh = match self.cadence {
            BaseCadence::Unhurried => "语速沉稳偏慢",
            BaseCadence::Measured => "语速平稳适中",
            BaseCadence::Brisk => "语速偏快干脆利落",
        };
        let att_zh = match self.attitude {
            VocalAttitude::Stoic => "冷静克制充满故事感",
            VocalAttitude::Sardonic => "带一丝戏谑讽刺",
            VocalAttitude::Cynical => "疲惫冷漠又透着沧桑",
            VocalAttitude::Icy => "阴冷沉静有压迫感",
            VocalAttitude::Warm => "温和亲切",
            VocalAttitude::Submissive => "卑微讨好畏缩谨慎",
            VocalAttitude::Commanding => "威严果断充满压迫感",
            VocalAttitude::Eerie => "诡秘阴沉富有宿命感",
        };

        let mut parts = vec![format!("{age_zh}{gender_zh}")];
        if let AccentTransferMode::RegionalZh { zh_tag } = &self.accent {
            if !zh_tag.trim().is_empty() {
                parts.push(format!("说话带有浓重{}", zh_tag.trim()));
            }
        }
        parts.push(reg_zh.to_string());
        parts.push(res_zh.to_string());
        if let Some(sec) = self.secondary_texture {
            parts.push(format!(
                "带有{}与{}",
                tex_zh(self.primary_texture),
                tex_zh(sec)
            ));
        } else {
            parts.push(format!("带有{}", tex_zh(self.primary_texture)));
        }
        parts.push(proj_zh.to_string());
        parts.push(mel_zh.to_string());
        parts.push(cad_zh.to_string());
        parts.push(att_zh.to_string());
        parts.push("录音棚近距干声。".to_string());
        parts.join("，")
    }

    pub fn display_en(&self) -> String {
        let tex = match self.secondary_texture {
            Some(s) => format!("{:?}+{:?}", self.primary_texture, s),
            None => format!("{:?}", self.primary_texture),
        };
        format!(
            "{:?} | {} | {:?} | {:?} | {:?} | {:?} | {:?} | {:?}",
            self.register,
            tex,
            self.resonance,
            self.projection,
            self.melody,
            self.cadence,
            self.attitude,
            self.accent
        )
    }

    pub fn display_fr(&self) -> String {
        let reg = match self.register {
            VocalRegister::SubBass => "basse profonde",
            VocalRegister::Bass => "basse",
            VocalRegister::Baritone => "baryton",
            VocalRegister::Midrange => "médium",
            VocalRegister::Contralto => "contralto",
            VocalRegister::HighLight => "aigu léger",
            VocalRegister::Shrill => "criarde/perçante",
        };
        let tex_fr = |t: VocalTexture| match t {
            VocalTexture::CleanSmooth => "lisse/propre",
            VocalTexture::Smoky => "fumée",
            VocalTexture::Gravelly => "rocailleuse",
            VocalTexture::Hoarse => "rauque",
            VocalTexture::Cracked => "cassée",
            VocalTexture::VocalFry => "vocal fry",
            VocalTexture::Breathy => "soufflée",
            VocalTexture::Dry => "sèche",
            VocalTexture::Guttural => "gutturale",
            VocalTexture::Impaired => "élocution altérée",
        };
        let tex = match self.secondary_texture {
            Some(s) => format!("{}+{}", tex_fr(self.primary_texture), tex_fr(s)),
            None => tex_fr(self.primary_texture).to_string(),
        };
        let res = match self.resonance {
            VocalResonance::Chest => "poitrine",
            VocalResonance::Cavernous => "caverneuse",
            VocalResonance::WarmWoody => "boisée",
            VocalResonance::Nasal => "nasillarde",
            VocalResonance::ThroatBack => "gorge serrée",
            VocalResonance::Metallic => "métallique",
            VocalResonance::Muffled => "étouffée",
            VocalResonance::Crystalline => "cristalline",
            VocalResonance::Balanced => "équilibrée",
        };
        let acc = match &self.accent {
            AccentTransferMode::NativeFrench => "FR pur".to_string(),
            AccentTransferMode::StrongOverride { language } => format!("accent {language} fort"),
            AccentTransferMode::RegionalZh { zh_tag } => {
                if zh_tag.is_empty() {
                    "accent ZH".to_string()
                } else {
                    format!("régional ({zh_tag})")
                }
            }
            AccentTransferMode::Hybrid {
                anchor_language,
                target_language,
            } => format!("hybride {anchor_language}×{target_language}"),
        };
        format!("{reg} | {tex} | {res} | {acc}")
    }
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
    /// When `Some(true)`, clone `custom_anchor_wav` in `x_vector_only` mode (strips source phonetics).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub custom_anchor_xvec_only: Option<bool>,
    /// Optional Qwen3-TTS `Language` override when synthesizing French text with `custom_anchor_wav`
    /// (e.g. `"Russian"`, `"Italian"`, `"German"` for authentic accents / fantasy hybrids).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub custom_anchor_language: Option<String>,
    /// Optional French shouted/high-arousal reference WAV used in `Base ICL` mode strictly for
    /// isolated shouted dialogue (`EmotionBucket::Anger`, high intensity / F0 peak).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub custom_anchor_anger_wav: Option<String>,
    /// Exact French transcript matching `custom_anchor_anger_wav`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub custom_anchor_anger_text: Option<String>,
    /// Mutually-exclusive VoiceDesign axes driving deterministic Chinese `instruct` compilation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voice_design: Option<VoiceDesignAxes>,
    /// Compiled pure Chinese `VoiceDesign` prompt (`docs/ZH_VOICE_DESIGN_LEXICON.md`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zh_instruct: Option<String>,
    /// Human-readable French summary of `voice_design`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_fr: Option<String>,
    /// Human-readable English summary of `voice_design`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_en: Option<String>,
    /// Provenance tag (`"deterministic"`, `"human"`, `"llm"`) for HITL/adapter auditing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reviewed_by: Option<String>,
}

/// Directed interpersonal relationship edge (`from_id` speaking to `to_id`) persisted in
/// `BookCastBible` so spoken dialogue adapts automatically to who the speaker addresses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RelationKind {
    /// Warm, supportive, or friendly stance toward the addressee.
    Affinity,
    /// Competitive friction, hostility, or guarded antagonism.
    Rivalry,
    /// Directed deference (`from_id` is subordinate to superior `to_id`).
    Hierarchy,
    /// Close, tender, or confiding delivery reserved for a trusted addressee.
    Intimacy,
    /// Open disdain, disgust, or verbal contempt toward the addressee.
    Contempt,
    /// Protective, guiding, or instructive authority toward a younger/junior addressee.
    Mentor,
}

/// Directed weighted edge in the whole-book Character Relationship Graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CharacterRelation {
    pub from_id: String,
    pub to_id: String,
    pub kind: RelationKind,
    /// Relationship strength in `[0.0, 1.0]`.
    #[serde(default = "default_relation_intensity")]
    pub intensity: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

fn default_relation_intensity() -> f32 {
    0.6
}

/// Editable whole-book manifest persisted once per novel (`cast_vocal_sheets.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BookCastBible {
    pub book_title: String,
    pub characters: Vec<CharacterSheet>,
    pub vocal_sheets: Vec<VocalSheet>,
    /// Directed interpersonal edges (`from_id -> to_id`) modulating spoken `Dialogue` delivery.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub relations: Vec<CharacterRelation>,
}

impl BookCastBible {
    /// Look up the strongest directed relationship edge from `from_id` speaking to `to_id`.
    /// Matches canonical `character_id` or aliases case-insensitively.
    pub fn relation_between(&self, from_id: &str, to_id: &str) -> Option<&CharacterRelation> {
        let resolve = |candidate: &str| -> Option<&str> {
            self.characters
                .iter()
                .find(|c| {
                    c.character_id.eq_ignore_ascii_case(candidate)
                        || c.canonical_name.eq_ignore_ascii_case(candidate)
                        || c.aliases.iter().any(|a| a.eq_ignore_ascii_case(candidate))
                })
                .map(|c| c.character_id.as_str())
        };
        let from_canon = resolve(from_id).unwrap_or(from_id);
        let to_canon = resolve(to_id).unwrap_or(to_id);
        if from_canon.eq_ignore_ascii_case(to_canon) {
            return None;
        }
        self.relations
            .iter()
            .filter(|r| {
                r.from_id.eq_ignore_ascii_case(from_canon) && r.to_id.eq_ignore_ascii_case(to_canon)
            })
            .max_by(|a, b| {
                a.intensity
                    .partial_cmp(&b.intensity)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    }
}

/// Zero-LLM deterministic miner extracting directed [`CharacterRelation`] edges from chapter prose
/// where two roster characters co-occur in the same paragraph.
pub fn mine_character_relations_deterministic(
    chapter_texts: &[&str],
    characters: &[CharacterSheet],
) -> Vec<CharacterRelation> {
    if characters.len() < 2 {
        return Vec::new();
    }
    const CONTEMPT_CUES: &[&str] = &[
        "ordure",
        "charogne",
        "lâche",
        "vermine",
        "imbécile",
        "crétin",
        "mépris",
        "déteste",
        "cracha",
        "insult",
        "peste",
        "idiot",
        "salaud",
        "traitre",
        "traître",
        "fous-moi",
    ];
    const RIVALRY_CUES: &[&str] = &[
        "hurla", "brailla", "rugit", "aboya", "gronda", "rétorqu", "ricana", "coupa", "menaç",
        "défi", "colère", "rage", "rival", "ennemi", "ferme-la", "tais-toi", "dégage",
    ];
    const INTIMACY_CUES: &[&str] = &[
        "doucement",
        "tendre",
        "chuchot",
        "murmur",
        "caress",
        "confia",
        "mon ami",
        "ma chère",
        "chérie",
        "mon cœur",
        "pardon",
        "s'il te plaît",
    ];
    const AFFINITY_CUES: &[&str] = &[
        "sourit",
        "chaleureux",
        "bienveill",
        "remerci",
        "rassur",
        "soutint",
        "confiance",
        "aide",
        "protèg",
        "loyal",
    ];
    const MENTOR_CUES: &[&str] = &[
        "enseign",
        "conseill",
        "expliqua patiemment",
        "rappelle-toi",
        "apprends",
        "élève",
        "apprenti",
        "écoute-moi bien",
        "jeune homme",
        "petite",
    ];
    const HIERARCHY_CUES: &[&str] = &[
        "capitaine",
        "seigneur",
        "commandant",
        "maître",
        "général",
        "ordre",
        "à vos ordres",
        "pardonnez-moi",
        "mon lieutenant",
        "madame",
        "messire",
        "chef",
    ];

    let match_name = |hay_low: &str, ch: &CharacterSheet| -> bool {
        let mut names: Vec<&str> = Vec::with_capacity(2 + ch.aliases.len());
        names.push(ch.canonical_name.as_str());
        for a in &ch.aliases {
            if a.len() >= 3 {
                names.push(a.as_str());
            }
        }
        names.into_iter().any(|n| {
            let nl = n.to_lowercase();
            nl.len() >= 3 && hay_low.contains(&nl)
        })
    };

    let mut scores: HashMap<(String, String, RelationKind), (usize, String)> = HashMap::new();
    for text in chapter_texts {
        for para in text.split("\n\n") {
            let low = para.to_lowercase();
            let present: Vec<&CharacterSheet> =
                characters.iter().filter(|c| match_name(&low, c)).collect();
            if present.len() < 2 {
                continue;
            }
            let hits = [
                (
                    RelationKind::Contempt,
                    CONTEMPT_CUES.iter().filter(|k| low.contains(**k)).count(),
                    "contempt/insult lexical cue",
                ),
                (
                    RelationKind::Rivalry,
                    RIVALRY_CUES.iter().filter(|k| low.contains(**k)).count(),
                    "conflict/shout lexical cue",
                ),
                (
                    RelationKind::Intimacy,
                    INTIMACY_CUES.iter().filter(|k| low.contains(**k)).count(),
                    "intimate/soft lexical cue",
                ),
                (
                    RelationKind::Affinity,
                    AFFINITY_CUES.iter().filter(|k| low.contains(**k)).count(),
                    "affinity/warm lexical cue",
                ),
                (
                    RelationKind::Mentor,
                    MENTOR_CUES.iter().filter(|k| low.contains(**k)).count(),
                    "mentor/guidance lexical cue",
                ),
                (
                    RelationKind::Hierarchy,
                    HIERARCHY_CUES.iter().filter(|k| low.contains(**k)).count(),
                    "hierarchy/deference lexical cue",
                ),
            ];
            for (kind, count, label) in hits {
                if count == 0 {
                    continue;
                }
                for a in &present {
                    for b in &present {
                        if a.character_id == b.character_id {
                            continue;
                        }
                        let entry = scores
                            .entry((a.character_id.clone(), b.character_id.clone(), kind))
                            .or_insert_with(|| (0, label.to_string()));
                        entry.0 += count;
                    }
                }
            }
        }
    }

    let mut best_by_pair: BTreeMap<(String, String), CharacterRelation> = BTreeMap::new();
    for ((from_id, to_id, kind), (hits, label)) in scores {
        let intensity = (0.45 + 0.12 * (hits as f32).min(4.0)).clamp(0.45, 0.92);
        let replace = best_by_pair
            .get(&(from_id.clone(), to_id.clone()))
            .is_none_or(|cur| intensity > cur.intensity);
        if replace {
            best_by_pair.insert(
                (from_id.clone(), to_id.clone()),
                CharacterRelation {
                    from_id,
                    to_id,
                    kind,
                    intensity,
                    note: Some(format!("offline deterministic ({hits}x {label})")),
                },
            );
        }
    }
    best_by_pair.into_values().collect()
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
    #[serde(default)]
    pub female_votes: usize,
    #[serde(default)]
    pub male_votes: usize,
    #[serde(default)]
    pub elderly_votes: usize,
    #[serde(default)]
    pub young_votes: usize,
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

    if include_physical_traits {
        if let Some(ref acc) = sheet.anatomy.accent_or_sociolect {
            parts.push(format!("subtle {acc} inflection"));
        }
        if !sheet.anatomy.physical_speech_traits.is_empty() {
            parts.push(format!(
                "physical traits: {}",
                sheet.anatomy.physical_speech_traits.join(", ")
            ));
        }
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

        // 1. Placement from gender + age + explicit cues + social posture + durable temperament
        let is_high_or_whiny = has_any_keyword(
            traits,
            &[
                "criard",
                "perçant",
                "strident",
                "aigu",
                "shrill",
                "piercing",
                "fluett",
                "piping",
                "nasillard",
            ],
        ) || sheet.social_posture == SocialPosture::SubmissiveWhiny;
        let mut placement = match sheet.anatomy.gender {
            CharacterGender::Female => VocalPlacement::LightSoft,
            CharacterGender::Male => {
                if is_high_or_whiny || sheet.anatomy.age_band == AgeBand::Child {
                    VocalPlacement::LightSoft
                } else {
                    match sheet.anatomy.age_band {
                        AgeBand::MiddleAged | AgeBand::Elderly => VocalPlacement::ChestDeep,
                        _ => match sheet.temperament.primary {
                            TemperamentKind::Phlegmatic
                            | TemperamentKind::Stoic
                            | TemperamentKind::Austere
                            | TemperamentKind::BitingGruff => VocalPlacement::ChestDeep,
                            _ => VocalPlacement::Neutral,
                        },
                    }
                }
            }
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

        let mut axes = sheet
            .voice_design
            .clone()
            .unwrap_or_else(|| VoiceDesignAxes::default_from_sheet(sheet));
        axes.validate_and_resolve(sheet.anatomy.gender);
        let zh_instruct = axes.compile_zh_instruct(sheet.anatomy.gender, sheet.anatomy.age_band);
        let display_fr = axes.display_fr();
        let display_en = axes.display_en();
        let custom_anchor_xvec_only = Some(axes.use_xvec_only());
        let custom_anchor_language = axes.target_language_override().map(str::to_string);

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
            custom_anchor_xvec_only,
            custom_anchor_language,
            custom_anchor_anger_wav: None,
            custom_anchor_anger_text: None,
            voice_design: Some(axes),
            zh_instruct: Some(zh_instruct),
            display_fr: Some(display_fr),
            display_en: Some(display_en),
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
    let has_phys_or_accent = !sheet.anatomy.physical_speech_traits.is_empty()
        || sheet.anatomy.accent_or_sociolect.is_some();
    let suppress_for_monologue = segment_kind == SegmentKind::InternalMonologue
        && !sheet.anatomy.apply_to_internal_monologue;
    let apply_physical_traits = !suppress_for_monologue && has_phys_or_accent;

    let active_arc = sheet.arc_modifiers.iter().rev().find(|arc| {
        chapter_index >= arc.start_chapter && arc.end_chapter.is_none_or(|end| chapter_index <= end)
    });

    let effective_temperament = active_arc
        .and_then(|a| a.temperament_override)
        .unwrap_or(sheet.temperament.primary);

    let effective_grain = if suppress_for_monologue {
        match vocal.grain {
            VocalGrain::ImpairedArticulation => VocalGrain::DryClipped,
            VocalGrain::Gravelly => VocalGrain::Clean,
            other => other,
        }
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

    let tag = if suppress_for_monologue {
        match vocal.lora_archetype_tag.as_str() {
            "arch_impaired_gritty" => "arch_sharp_biting".to_string(),
            "arch_gruff_raspy" if segment_kind == SegmentKind::InternalMonologue => {
                "arch_neutral_clean".to_string()
            }
            _ => vocal.lora_archetype_tag.clone(),
        }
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

    const ELDERLY_PERSON_PATTERNS: &[&str] = &[
        "vieillard",
        "vieil homme",
        "vieille femme",
        "vieux mage",
        "vieux soldat",
        "vieux guerrier",
        "vieux maître",
        "vieux père",
        "vieille mère",
        "vieux compagnon",
        "vieux bâtard",
        "âgé",
        "âgée",
        "cheveux blancs",
        "cheveux gris",
        "barbe blanche",
        "barbe grise",
        "old man",
        "old woman",
        "elderly",
    ];
    const YOUNG_PERSON_PATTERNS: &[&str] = &[
        "jeune homme",
        "jeune femme",
        "jeune fille",
        "jeune officier",
        "jeune noble",
        "jeune soldat",
        "adolescent",
        "gamin",
        "gamine",
        "garçon",
        "enfant",
        "young man",
        "young woman",
        "boy",
        "girl",
    ];
    const FEMALE_PERSON_CUES: &[&str] = &[
        "femme",
        "fille",
        "dame",
        "madame",
        "mademoiselle",
        "reine",
        "princesse",
        "guerrière",
        "sœur",
        "mère",
        "épouse",
        "veuve",
        "garce",
        "maîtresse",
    ];
    const MALE_PERSON_CUES: &[&str] = &[
        "homme", "garçon", "seigneur", "monsieur", "roi", "prince", "guerrier", "frère", "père",
        "mari", "bâtard",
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
            female_votes: 0,
            male_votes: 0,
            elderly_votes: 0,
            young_votes: 0,
        })
        .collect();

    for (chap_idx_zero, chap) in chapters.iter().enumerate() {
        let chap_num = chap_idx_zero + 1;
        // Track the most recently mentioned character across up to 2 adjacent lines/paragraphs
        // so pronoun-only voice cues (e.g. "Henderson se redressa... — Comment? fit-il. Il est
        // sourd d'une oreille.") still attach cleanly to the active speaker!
        let mut last_active_char: Option<(usize, usize)> = None; // (roster_idx, line_idx)
        let mut prev_line_snippet = String::new();

        for (line_idx, raw_line_in) in chap.lines().enumerate() {
            let cleaned_line = crate::parser::strip_italic_tags(raw_line_in);
            let trimmed = cleaned_line.trim();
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
                // (a) explicit voice/speech defect cues within 2 lines, and
                // (b) subject pronoun (`Elle ...` / `Il ...` / `-elle` / `-il`) on the very next
                //     sentence/line after a solo-mentioned character for clean gender voting!
                let is_voice_cue = VOICE_CUE_PATTERNS.iter().any(|p| s_low.contains(p));
                if matched_indices.is_empty() {
                    if let Some((active_idx, active_line)) = last_active_char {
                        if line_idx.saturating_sub(active_line) <= 1 {
                            let ev = &mut out[active_idx];
                            tally_pronoun_gender_votes(&s_low, ev, true);
                        }
                        if is_voice_cue && line_idx.saturating_sub(active_line) <= 2 {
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
                    let solo_idx = matched_indices[0];
                    last_active_char = Some((solo_idx, line_idx));

                    // Character-scoped gender & person-referential age votes (only when uniquely
                    // mentioned in the sentence so co-occurring characters never cross-contaminate).
                    // Only inspect pronouns appearing AFTER the character mention (e.g. `Lyra ...
                    // devant elle`, `— ... dit Lyra ... -elle`) so `"Il fixa Lyra"` does not cast
                    // a false male vote onto `Lyra`!
                    let ev = &mut out[solo_idx];
                    let after_mention = roster[solo_idx]
                        .2
                        .iter()
                        .filter_map(|a| {
                            let al = a.to_lowercase();
                            if al.is_empty() {
                                return None;
                            }
                            let mut scan = 0usize;
                            while let Some(rel) = s_low[scan..].find(&al) {
                                let abs = scan + rel;
                                let end = abs + al.len();
                                let left_ok = abs == 0
                                    || !s_low[..abs]
                                        .chars()
                                        .next_back()
                                        .is_some_and(char::is_alphabetic);
                                let right_ok = end == s_low.len()
                                    || !s_low[end..]
                                        .chars()
                                        .next()
                                        .is_some_and(char::is_alphabetic);
                                if left_ok && right_ok {
                                    return Some(&s_low[end..]);
                                }
                                scan = end;
                            }
                            None
                        })
                        .next()
                        .unwrap_or(&s_low);
                    tally_pronoun_gender_votes(after_mention, ev, false);
                    if FEMALE_PERSON_CUES
                        .iter()
                        .any(|c| contains_whole_phrase(&s_low, c))
                    {
                        ev.female_votes += 2;
                    }
                    if MALE_PERSON_CUES
                        .iter()
                        .any(|c| contains_whole_phrase(&s_low, c))
                    {
                        ev.male_votes += 1;
                    }
                    if ELDERLY_PERSON_PATTERNS.iter().any(|p| s_low.contains(p)) {
                        ev.elderly_votes += 1;
                    }
                    if YOUNG_PERSON_PATTERNS.iter().any(|p| s_low.contains(p)) {
                        ev.young_votes += 1;
                    }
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

/// Tally personal pronoun gender votes on a clause while filtering out impersonal French dummy
/// `il` constructions (`il y a`, `il faut`, `il fallait`, `il fait`, `il faisait`, `il semble`,
/// `il s'agit`, `il n'y`, `il était temps`).
fn tally_pronoun_gender_votes(
    clause_low: &str,
    ev: &mut MinedCharacterEvidence,
    follow_up_sentence: bool,
) {
    let words: Vec<&str> = clause_low.split_whitespace().collect();
    let mut fem_incise = false;
    let mut masc_incise = false;
    let mut fem_pron = false;
    let mut masc_pron = false;

    for (i, w) in words.iter().enumerate() {
        let cw = w.trim_matches(|c: char| !c.is_alphabetic() && c != '-' && c != '\'' && c != '’');
        if cw.ends_with("-elle") {
            fem_incise = true;
        } else if cw.ends_with("-il") {
            masc_incise = true;
        } else if cw == "elle" || cw == "she" {
            // In a follow-up sentence, only count sentence-initial subject `Elle`/`She`
            if !follow_up_sentence || i <= 2 {
                fem_pron = true;
            }
        } else if cw == "il" || cw == "he" {
            if follow_up_sentence && i > 2 {
                continue;
            }
            let nxt = words
                .get(i + 1)
                .map(|t| t.trim_matches(|c: char| !c.is_alphabetic() && c != '\'' && c != '’'))
                .unwrap_or("");
            let is_impersonal_il = cw == "il"
                && matches!(
                    nxt,
                    "y" | "faut"
                        | "fallait"
                        | "fallut"
                        | "faudra"
                        | "faudrait"
                        | "fait"
                        | "faisait"
                        | "semble"
                        | "semblait"
                        | "paraît"
                        | "paraissait"
                        | "s'agit"
                        | "s’agit"
                        | "s'agissait"
                        | "s’agissait"
                        | "n'y"
                        | "n’y"
                        | "est"
                        | "était"
                        | "fut"
                        | "reste"
                        | "restait"
                        | "vaut"
                        | "valait"
                        | "suffit"
                        | "suffisait"
                );
            if !is_impersonal_il {
                masc_pron = true;
            }
        }
    }

    if fem_incise {
        ev.female_votes += 3;
    }
    if masc_incise {
        ev.male_votes += 3;
    }
    if fem_pron {
        ev.female_votes += 1;
    }
    if masc_pron {
        ev.male_votes += 1;
    }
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
        "bafouill",
        "balbuti",
        "couin",
        "halet",
        "rétorqu",
        "ripost",
        "tonna",
        "persifl",
        "susurr",
        "chantonn",
        "renchéri",
        "héla",
        "vocifér",
        "bougonn",
        "ronchonn",
        "glapi",
        "braill",
        "grond",
        "lâcha",
        "lâche",
        "coupa",
        "confia",
        "assura",
        "conclut",
        "rugi",
        "souffl",
        "pesta",
        "cracha",
        "lança",
        "beugl",
        "gueul",
        "croass",
        "hoquet",
        "siffl",
        "sanglot",
        "clama",
        "clame",
        "intervint",
        "interven",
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
        "qui",
        "que",
        "quoi",
        "dont",
        "où",
        "quel",
        "quelle",
        "quels",
        "quelles",
        "aucun",
        "aucune",
        "autre",
        "autres",
        "votre",
        "notre",
        "leur",
        "leurs",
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

        for raw_line_in in chap.lines() {
            let cleaned_line = crate::parser::strip_italic_tags(raw_line_in);
            let trimmed = cleaned_line.trim();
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
    for (key, disp, _, _) in named_sorted.into_iter().take(28) {
        let mut aliases = vec![disp.clone()];
        if let Some(last_tok) = disp.split_whitespace().last() {
            if last_tok.len() >= 4 && !aliases.iter().any(|a| a.eq_ignore_ascii_case(last_tok)) {
                aliases.push(last_tok.to_string());
            }
        }
        roster.push((key, disp, aliases));
    }

    // Automatically merge multi-part proper names (`First Last` or `First dan/de/von Last`
    // appearing >= 2 times across the book, e.g. `Valen dan Corvis`, `Aldric Main-de-Fer`)
    // into a single canonical character entry with all name parts preserved as aliases.
    merge_compound_name_aliases(chapters, &mut roster);
    roster.truncate(18);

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
                // Also record bare head noun (`Le thane` -> `thane`) when length >= 4 and NOT a
                // generic adjective/ordinal/common word (`premier`, `petit`, `homme`, `femme`, `maître`)
                if let Some(head) = role.split_whitespace().last() {
                    let h_low = head.to_lowercase();
                    let generic_head = matches!(
                        h_low.as_str(),
                        "premier"
                            | "première"
                            | "second"
                            | "dernier"
                            | "petit"
                            | "grand"
                            | "vieux"
                            | "jeune"
                            | "homme"
                            | "femme"
                            | "autre"
                            | "maître"
                    );
                    if head.chars().count() >= 4
                        && !generic_head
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
    let all_char_slugs: HashSet<String> = named_roster
        .iter()
        .flat_map(|(cid, _, aliases)| {
            std::iter::once(cid.clone()).chain(aliases.iter().map(|a| fold_diacritics_slug(a)))
        })
        .collect();
    let role_allowed = |slug: &str, role_disp: &str, owner_cid: &str| -> bool {
        if !allowed_role_slugs.is_none_or(|set| set.contains(slug)) {
            return false;
        }
        // Reject cross-character leaks like `Le général morvan` attaching onto another character
        for tok in role_disp.split_whitespace() {
            let ts = fold_diacritics_slug(tok);
            if ts.len() >= 4 && ts != owner_cid && all_char_slugs.contains(&ts) {
                return false;
            }
        }
        true
    };
    let is_definite_apposition_det = |w: &str| -> bool {
        let low = w
            .trim_matches(|c: char| !c.is_alphabetic() && c != '\'' && c != '’')
            .to_lowercase();
        matches!(low.as_str(), "le" | "la" | "the")
            || low.starts_with("l'")
            || low.starts_with("l’")
    };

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

                // Pattern 1: `<Name>,? (le|la|l'|the) [adj]? <role>` — strictly definite articles
                // (never possessive `son maître` / `sa mère`, which refers to ANOTHER person!).
                if i + 1 < words.len() && is_definite_apposition_det(words[i + 1]) {
                    if let Some((role, _)) =
                        crate::parser::extract_fr_nominal_subject(&words[i + 1..])
                    {
                        let slug = fold_diacritics_slug(&role);
                        if role_allowed(&slug, &role, cid) {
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
                        if role_allowed(&slug, &role, cid) {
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
                    if i >= back && is_definite_apposition_det(words[i - back]) {
                        let slice = &words[i - back..i];
                        if let Some((role, _)) = crate::parser::extract_fr_nominal_subject(slice) {
                            if role.split_whitespace().count() >= back.saturating_sub(1) {
                                let slug = fold_diacritics_slug(&role);
                                if role_allowed(&slug, &role, cid) {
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
                                if role_allowed(&slug, &role, cid) {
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

    // Assign each role slug only to the single character with the highest vote count (>= 2)
    let mut role_owner: HashMap<String, (String, String, usize)> = HashMap::new();
    for (cid, map) in votes {
        for (slug, (disp, cnt)) in map {
            if cnt < 2 {
                continue;
            }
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

/// Merge distinct proper-noun entries (`First`, `Last`) when they co-occur directly adjacent as a
/// compound name (`First Last` or `First <particle> Last`) at least twice across the novel.
fn merge_compound_name_aliases(chapters: &[&str], roster: &mut Vec<(String, String, Vec<String>)>) {
    if roster.len() < 2 {
        return;
    }
    const PARTICLES: &[&str] = &[
        "dan", "de", "du", "des", "la", "le", "von", "van", "al", "ben",
    ];
    let slug_to_idx: HashMap<String, usize> = roster
        .iter()
        .enumerate()
        .map(|(i, (cid, _, _))| (cid.clone(), i))
        .collect();

    let mut pair_counts: HashMap<(usize, usize), (usize, String)> = HashMap::new();
    for chap in chapters {
        for raw_line in chap.lines() {
            let cleaned = crate::parser::strip_italic_tags(raw_line);
            let words: Vec<&str> = cleaned.split_whitespace().collect();
            for i in 0..words.len() {
                let w1 = words[i].trim_matches(|c: char| !c.is_alphabetic() && c != '-');
                if !w1.chars().next().is_some_and(char::is_uppercase)
                    || words[i].ends_with([',', '.', ';', ':', '!', '?'])
                {
                    continue;
                }
                let s1 = fold_diacritics_slug(w1);
                let Some(&idx1) = slug_to_idx.get(&s1) else {
                    continue;
                };
                // Check direct bigram `A B` or particle trigram `A <particle> B`
                let next_candidates: [(usize, Option<&str>); 2] =
                    [(i + 1, None), (i + 2, words.get(i + 1).copied())];
                for (j, mid_opt) in next_candidates {
                    let Some(&raw2) = words.get(j) else {
                        continue;
                    };
                    if let Some(mid) = mid_opt {
                        let mid_low = mid
                            .trim_matches(|c: char| !c.is_alphabetic())
                            .to_ascii_lowercase();
                        if !PARTICLES.contains(&mid_low.as_str()) {
                            continue;
                        }
                    }
                    let w2 = raw2.trim_matches(|c: char| !c.is_alphabetic() && c != '-');
                    if !w2.chars().next().is_some_and(char::is_uppercase) {
                        continue;
                    }
                    let s2 = fold_diacritics_slug(w2);
                    let Some(&idx2) = slug_to_idx.get(&s2) else {
                        continue;
                    };
                    if idx1 == idx2 {
                        continue;
                    }
                    // Lower index in `roster` has higher mention count (canonical target)
                    let (keep, drop) = if idx1 < idx2 {
                        (idx1, idx2)
                    } else {
                        (idx2, idx1)
                    };
                    let full_form = match mid_opt {
                        Some(m) => format!("{w1} {m} {w2}"),
                        None => format!("{w1} {w2}"),
                    };
                    let entry = pair_counts
                        .entry((keep, drop))
                        .or_insert_with(|| (0, full_form));
                    entry.0 += 1;
                    break;
                }
            }
        }
    }

    let mut merges: Vec<(usize, usize, String)> = pair_counts
        .into_iter()
        .filter(|(_, (cnt, _))| *cnt >= 2)
        .map(|((keep, drop), (_, full))| (keep, drop, full))
        .collect();
    merges.sort_by_key(|&(keep, drop, _)| (keep, drop));

    let mut parent: Vec<usize> = (0..roster.len()).collect();
    let find_root = |parent: &mut [usize], mut x: usize| -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    };

    let mut dropped: HashSet<usize> = HashSet::new();
    for (keep_raw, drop_raw, full_form) in merges {
        let r_keep = find_root(&mut parent, keep_raw);
        let r_drop = find_root(&mut parent, drop_raw);
        if r_keep == r_drop {
            let keep_aliases = &mut roster[r_keep].2;
            if !keep_aliases
                .iter()
                .any(|k| k.eq_ignore_ascii_case(&full_form))
            {
                keep_aliases.push(full_form);
            }
            continue;
        }
        let (keep, drop) = if r_keep < r_drop {
            (r_keep, r_drop)
        } else {
            (r_drop, r_keep)
        };
        let drop_aliases = std::mem::take(&mut roster[drop].2);
        let drop_name = std::mem::take(&mut roster[drop].1);
        let keep_aliases = &mut roster[keep].2;
        for a in std::iter::once(drop_name)
            .chain(drop_aliases)
            .chain(std::iter::once(full_form))
        {
            if !a.is_empty() && !keep_aliases.iter().any(|k| k.eq_ignore_ascii_case(&a)) {
                keep_aliases.push(a);
            }
        }
        parent[drop] = keep;
        dropped.insert(drop);
    }

    if !dropped.is_empty() {
        let mut idx = 0usize;
        roster.retain(|_| {
            let keep = !dropped.contains(&idx);
            idx += 1;
            keep
        });
    }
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

        let explicit_fem_name = name_low.contains("femme")
            || name_low.contains("mme")
            || name_low.contains("madame")
            || name_low.contains("mlle")
            || name_low.contains("dame")
            || name_low.contains("fille")
            || name_low.contains("reine")
            || name_low.contains("princesse")
            || name_low.contains("sœur")
            || name_low.contains("mère")
            || name_low.starts_with("la ");

        let is_female = explicit_fem_name
            || ev.female_votes > ev.male_votes
            || (ev.male_votes == 0
                && combined_low.contains("-elle")
                && !combined_low.contains("-il"));
        let gender = if is_female {
            CharacterGender::Female
        } else {
            CharacterGender::Male
        };

        let age_band = if ev.elderly_votes > 0 || ev.young_votes > 0 {
            let min_hits = if ev.total_mentions <= 5 { 1 } else { 2 };
            if ev.elderly_votes >= min_hits && ev.elderly_votes > ev.young_votes {
                AgeBand::Elderly
            } else if ev.young_votes >= min_hits && ev.young_votes >= ev.elderly_votes {
                AgeBand::YoungAdult
            } else {
                AgeBand::Adult
            }
        } else if combined_low.contains("vieillard")
            || combined_low.contains("vieil homme")
            || combined_low.contains("vieille femme")
        {
            AgeBand::Elderly
        } else if combined_low.contains("jeune homme")
            || combined_low.contains("jeune femme")
            || combined_low.contains("gamin")
        {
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
            voice_design: None,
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
        let inspector = CharacterSheet {
            character_id: "inspector_alden".into(),
            canonical_name: "Alden Varek".into(),
            aliases: vec!["Alden".into()],
            social_role: Some("Inspector".into()),
            social_posture: SocialPosture::Mocking,
            anatomy: PhysicalVocalAnatomy {
                gender: CharacterGender::Male,
                age_band: AgeBand::MiddleAged,
                accent_or_sociolect: Some("formal courtly".into()),
                physical_speech_traits: vec!["toothless_lisp".into()],
                evidence_quotes: vec!["broken jaw and dry lisp".into()],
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
            voice_design: None,
        };

        let vocals = compile_vocal_sheets(std::slice::from_ref(&inspector));
        assert_eq!(vocals[0].grain, VocalGrain::ImpairedArticulation);
        assert_eq!(vocals[0].lora_archetype_tag, "arch_impaired_gritty");

        let dlg = resolve_vocal_direction(
            &inspector,
            &vocals[0],
            13,
            SegmentKind::Dialogue,
            EmotionBucket::Neutral,
            Some(RhetoricalStance::Sarcastic),
        );
        assert!(dlg.apply_physical_traits);
        assert_eq!(dlg.effective_temperament, TemperamentKind::BitingGruff);
        assert!(dlg.combined_acting_prompt.contains("toothless_lisp"));
        assert!(dlg.combined_acting_prompt.contains("formal courtly"));
        assert!(dlg.combined_acting_prompt.contains("exhausted_pain_flare"));
        assert!(dlg.combined_acting_prompt.contains("sarcastic"));

        let mono = resolve_vocal_direction(
            &inspector,
            &vocals[0],
            13,
            SegmentKind::InternalMonologue,
            EmotionBucket::Neutral,
            Some(RhetoricalStance::Ironic),
        );
        assert!(!mono.apply_physical_traits);
        assert!(!mono.combined_acting_prompt.contains("toothless_lisp"));
        assert!(!mono.combined_acting_prompt.contains("formal courtly"));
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
            voice_design: None,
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

    #[test]
    fn voice_design_axes_resolves_conflicts_and_compiles_pure_zh() {
        let mut axes = VoiceDesignAxes {
            register: VocalRegister::SubBass,
            primary_texture: VocalTexture::CleanSmooth,
            secondary_texture: Some(VocalTexture::Gravelly),
            resonance: VocalResonance::Crystalline,
            projection: VocalProjection::Booming,
            melody: VocalMelody::Steady,
            cadence: BaseCadence::Unhurried,
            attitude: VocalAttitude::Submissive,
            accent: AccentTransferMode::NativeFrench,
        };
        let fixes = axes.validate_and_resolve(CharacterGender::Female);
        assert!(fixes.len() >= 3, "expected multiple fixes, got {fixes:?}");
        assert_eq!(axes.register, VocalRegister::Contralto);
        assert_eq!(axes.secondary_texture, None);
        assert_eq!(axes.projection, VocalProjection::Subdued);

        let mut male_axes = VoiceDesignAxes {
            register: VocalRegister::SubBass,
            primary_texture: VocalTexture::CleanSmooth,
            secondary_texture: Some(VocalTexture::Gravelly),
            resonance: VocalResonance::Crystalline,
            ..Default::default()
        };
        let male_fixes = male_axes.validate_and_resolve(CharacterGender::Male);
        assert!(male_fixes.iter().any(|f| f.contains("crystalline")));
        assert_eq!(male_axes.resonance, VocalResonance::Chest);

        let zh = VoiceDesignAxes::narrator_deep_gravelly()
            .compile_zh_instruct(CharacterGender::Male, AgeBand::MiddleAged);
        assert!(
            !zh.chars().any(|c| c.is_ascii_alphabetic()),
            "native ZH narrator prompt must contain zero ASCII letters: {zh}"
        );
        assert!(zh.contains("低音炮") && zh.contains("烟嗓") && zh.contains("胸腔共鸣"));

        let scot = VoiceDesignAxes {
            accent: AccentTransferMode::RegionalZh {
                zh_tag: "苏格兰高地口音和强烈大舌颤音R".to_string(),
            },
            ..VoiceDesignAxes::narrator_deep_gravelly()
        };
        assert_eq!(scot.anchor_language(), "English");
        assert!(!scot.use_xvec_only());
        assert!(scot
            .compile_zh_instruct(CharacterGender::Male, AgeBand::MiddleAged)
            .contains("苏格兰高地"));
    }

    #[test]
    fn elderly_submissive_whiny_maps_to_light_soft_not_chest_deep() {
        let sheet = CharacterSheet {
            character_id: "clerk".into(),
            canonical_name: "Commis".into(),
            aliases: Vec::new(),
            social_role: Some("scribe".into()),
            social_posture: SocialPosture::SubmissiveWhiny,
            anatomy: PhysicalVocalAnatomy {
                gender: CharacterGender::Male,
                age_band: AgeBand::Elderly,
                physical_speech_traits: vec!["voix criarde".into()],
                ..Default::default()
            },
            temperament: CoreTemperament {
                primary: TemperamentKind::Docile,
                secondary_traits: Vec::new(),
            },
            arc_modifiers: Vec::new(),
            voice_design: None,
        };
        let vocals = compile_vocal_sheets(&[sheet]);
        assert_eq!(vocals[0].placement, VocalPlacement::LightSoft);
        let axes = vocals[0].voice_design.as_ref().expect("axes compiled");
        assert_eq!(axes.register, VocalRegister::HighLight);
        assert_eq!(axes.projection, VocalProjection::Subdued);
        assert_eq!(axes.attitude, VocalAttitude::Submissive);
    }

    #[test]
    fn relation_graph_backwards_compat_and_deterministic_mining() {
        let legacy = r#"{"book_title":"Legacy","characters":[],"vocal_sheets":[]}"#;
        let parsed: BookCastBible = serde_json::from_str(legacy).expect("legacy json");
        assert!(parsed.relations.is_empty());

        let mk = |id: &str, name: &str| CharacterSheet {
            character_id: id.into(),
            canonical_name: name.into(),
            aliases: Vec::new(),
            social_role: None,
            social_posture: SocialPosture::Neutral,
            anatomy: PhysicalVocalAnatomy::default(),
            temperament: CoreTemperament::default(),
            arc_modifiers: Vec::new(),
            voice_design: None,
        };
        let chars = vec![mk("bram", "Bram"), mk("lyra", "Lyra")];
        let text = "« Espèce d'ordure, lâche ! » hurla Bram à Lyra avec mépris.";
        let rels = mine_character_relations_deterministic(&[text], &chars);
        let bible = BookCastBible {
            book_title: "Synthetic".into(),
            characters: chars,
            vocal_sheets: Vec::new(),
            relations: rels,
        };
        let edge = bible
            .relation_between("Bram", "Lyra")
            .expect("directed edge mined");
        assert_eq!(edge.kind, RelationKind::Contempt);
        assert!(edge.intensity >= 0.65);
    }

    #[test]
    fn merges_compound_names_detects_female_votes_and_rejects_narration_noise() {
        let ch = "\
Valen dan Corvis observa la cour en silence. Ses yeux firent la navette entre les deux grilles.\n\
Valen dan Corvis fronça les sourcils et fit un signe. Qui aurait pu prévoir cela ?\n\
— Silence ! riposta Corvis.\n\
— Jamais ! hurla Lyra.\n\
Lyra était une jeune femme farouche. Elle serra les dents.\n\
— Tu mens ! grommela-t-elle en reculant.\n\
— De vieux comptes à régler, grogna Valen en crachant au sol.\n\
— Exactement, dit-elle avec froideur.\n\
Lyra fit la moue puis reprit sa marche.";
        let roster = discover_book_roster_deterministic(&[ch], 2);
        let ids: Vec<&str> = roster.iter().map(|(id, _, _)| id.as_str()).collect();
        assert!(
            !ids.contains(&"qui")
                && !ids.contains(&"le_signe")
                && !ids.contains(&"la_moue")
                && !ids.contains(&"la_navette_entre"),
            "narration noise must not pollute roster: {ids:?}"
        );
        let valen = roster
            .iter()
            .find(|(id, _, _)| id == "valen" || id == "corvis")
            .expect("Valen/Corvis discovered");
        assert!(
            valen.2.iter().any(|a| a.eq_ignore_ascii_case("Corvis"))
                && valen.2.iter().any(|a| a.eq_ignore_ascii_case("Valen")),
            "compound name `Valen dan Corvis` must merge into one character with both aliases: {:?}",
            valen.2
        );
        assert_eq!(
            roster
                .iter()
                .filter(|(id, _, _)| id == "valen" || id == "corvis")
                .count(),
            1,
            "Valen and Corvis must not stay duplicated: {roster:?}"
        );

        let mined = mine_book_character_evidence(&[ch], &roster, 5);
        let sheets = build_deterministic_character_sheets(&mined);
        let lyra = sheets
            .iter()
            .find(|s| s.character_id == "lyra")
            .expect("Lyra sheet");
        assert_eq!(
            lyra.anatomy.gender,
            CharacterGender::Female,
            "female character with `-elle` / `femme` cues must be Female"
        );
        let valen_sheet = sheets
            .iter()
            .find(|s| s.character_id == valen.0)
            .expect("Valen sheet");
        assert_ne!(
            valen_sheet.anatomy.age_band,
            AgeBand::Elderly,
            "idiom `de vieux comptes` must not mark an adult as Elderly"
        );
    }

    #[test]
    fn glokta_rule_suppresses_gravel_and_accent_on_internal_monologue_and_honors_arc_bounds() {
        let sheet = CharacterSheet {
            character_id: "garrick".into(),
            canonical_name: "Garrick".into(),
            aliases: Vec::new(),
            social_role: None,
            social_posture: SocialPosture::Commanding,
            anatomy: PhysicalVocalAnatomy {
                gender: CharacterGender::Male,
                age_band: AgeBand::MiddleAged,
                accent_or_sociolect: Some("accent nordique marqué".into()),
                physical_speech_traits: vec!["gravelly_raspy".into()],
                evidence_quotes: Vec::new(),
                apply_to_internal_monologue: false,
            },
            temperament: CoreTemperament {
                primary: TemperamentKind::BitingGruff,
                secondary_traits: Vec::new(),
            },
            arc_modifiers: vec![ArcModifier {
                start_chapter: 12,
                end_chapter: Some(15),
                temperament_override: Some(TemperamentKind::Docile),
                condition: "injured".into(),
                delivery_shift: "weakened breath".into(),
            }],
            voice_design: None,
        };
        let vocals = compile_vocal_sheets(std::slice::from_ref(&sheet));
        let dlg = resolve_vocal_direction(
            &sheet,
            &vocals[0],
            12,
            SegmentKind::Dialogue,
            EmotionBucket::Neutral,
            None,
        );
        let mono = resolve_vocal_direction(
            &sheet,
            &vocals[0],
            12,
            SegmentKind::InternalMonologue,
            EmotionBucket::Neutral,
            None,
        );
        assert!(dlg.apply_physical_traits);
        assert!(dlg.combined_acting_prompt.contains("gravelly"));
        assert!(dlg.combined_acting_prompt.contains("accent nordique"));
        assert!(
            !mono.apply_physical_traits,
            "MED-06: Glokta Rule must suppress physical/accent traits on InternalMonologue"
        );
        assert_ne!(mono.lora_archetype_tag, "arch_gruff_raspy");
        assert!(
            !mono.combined_acting_prompt.contains("gravelly")
                && !mono.combined_acting_prompt.contains("accent nordique"),
            "MED-06: Glokta Rule must suppress Gravelly and accent on InternalMonologue: {}",
            mono.combined_acting_prompt
        );

        // Inclusive ArcModifier bounds: active on ch 12 and 15, inactive on ch 11 and 16
        let ch11 = resolve_vocal_direction(
            &sheet,
            &vocals[0],
            11,
            SegmentKind::Dialogue,
            EmotionBucket::Neutral,
            None,
        );
        let ch15 = resolve_vocal_direction(
            &sheet,
            &vocals[0],
            15,
            SegmentKind::Dialogue,
            EmotionBucket::Neutral,
            None,
        );
        let ch16 = resolve_vocal_direction(
            &sheet,
            &vocals[0],
            16,
            SegmentKind::Dialogue,
            EmotionBucket::Neutral,
            None,
        );
        assert!(ch11.active_arc_condition.is_none());
        assert_eq!(dlg.active_arc_condition.as_deref(), Some("injured"));
        assert_eq!(ch15.active_arc_condition.as_deref(), Some("injured"));
        assert!(ch16.active_arc_condition.is_none());

        // Regression (rust-perf-reviewer #10): `apply_to_internal_monologue: true` keeps Gravelly
        let mut opt_in = sheet.clone();
        opt_in.anatomy.physical_speech_traits.clear();
        opt_in.anatomy.accent_or_sociolect = None;
        opt_in.anatomy.apply_to_internal_monologue = true;
        let v_opt = compile_vocal_sheets(std::slice::from_ref(&opt_in));
        let mono_opt = resolve_vocal_direction(
            &opt_in,
            &v_opt[0],
            1,
            SegmentKind::InternalMonologue,
            EmotionBucket::Neutral,
            None,
        );
        assert!(
            mono_opt.combined_acting_prompt.contains("gravelly"),
            "apply_to_internal_monologue=true must preserve Gravelly: {}",
            mono_opt.combined_acting_prompt
        );

        // Regression (rust-perf-reviewer #1 CRITICAL): empty alias in roster must NOT hang!
        let roster_empty = vec![(
            "clara".to_string(),
            "Clara".to_string(),
            vec!["".to_string(), "Clara".to_string()],
        )];
        let mined = mine_book_character_evidence(
            &["Clara observa la salle. Elle sourit."],
            &roster_empty,
            3,
        );
        assert_eq!(mined.len(), 1);
        assert!(mined[0].female_votes >= 1);
    }
}
