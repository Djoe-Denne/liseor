//! Serializable schemas for word-level acoustic prosody, chapter baselines,
//! acoustic change-points (mid-paragraph dramatic shifts), and span summaries.

use serde::{Deserialize, Serialize};

/// UTF-8 byte span in the source text (matches `wav2vec2-rs::TextSpan`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextSpan {
    pub start_byte: usize,
    pub end_byte: usize,
}

/// Minimal word-timing view matching `wav2vec2-rs::WordTiming` JSON.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AlignedWord {
    pub word: String,
    pub start_ms: u64,
    pub end_ms: u64,
    #[serde(default)]
    pub confidence: f32,
    #[serde(default)]
    pub source_span: Option<TextSpan>,
}

/// Top-level JSON container produced by `wav2vec2-rs::AlignmentOutput`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AlignedTranscript {
    pub words: Vec<AlignedWord>,
}

/// Robust chapter-level baseline statistics for a single narrator/recording.
///
/// All relative z-scores (`z_rms`, `z_f0`, `z_rate`) are computed against these
/// median/MAD baselines so microphone gain or speaker pitch never skew downstream thresholds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChapterBaseline {
    pub sample_rate: u32,
    pub total_duration_ms: u64,
    pub word_count: usize,
    pub median_rms_db: f32,
    pub mad_rms_db: f32,
    pub median_f0_hz: f32,
    pub mad_f0_semitones: f32,
    pub median_wps: f32,
    pub mad_wps: f32,
    pub median_spectral_tilt_db: f32,
    pub mad_spectral_tilt_db: f32,
    /// Chapter median speech-only articulation rate in alnum chars/sec (excluding silences).
    #[serde(default)]
    pub median_art_cps: f32,
    /// Scaled MAD of speech-only articulation rate (alnum chars/sec).
    #[serde(default)]
    pub mad_art_cps: f32,
    /// Fraction of chapter duration spent in silences/pauses `[0.0..1.0]`.
    #[serde(default)]
    pub global_pause_ratio: f32,
}

/// Acoustic features extracted for a single forced-aligned word.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WordProsody {
    pub word_index: usize,
    pub word: String,
    pub start_ms: u64,
    pub end_ms: u64,
    pub duration_ms: u64,
    pub pause_before_ms: u64,
    pub pause_after_ms: u64,
    pub confidence: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_span: Option<TextSpan>,
    /// Energy in dBFS over the word's audio slice.
    pub rms_db: f32,
    /// Median voiced fundamental frequency in Hz (`None` if unvoiced/whispered).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub f0_median_hz: Option<f32>,
    /// Pitch offset in semitones relative to chapter median F0.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub f0_semitones: Option<f32>,
    /// Fraction of analysis frames inside the word that were clearly voiced `[0, 1]`.
    pub voiced_ratio: f32,
    /// High-band (>1 kHz) minus low-band (<=1 kHz) energy in dB (higher = breathier/whispered).
    pub spectral_tilt_db: f32,
    /// Local speaking rate in words/second over a sliding word window.
    pub local_wps: f32,
    /// Robust z-score of energy vs chapter baseline.
    pub z_rms: f32,
    /// Robust z-score of F0 (in semitones) vs chapter baseline (`0.0` if unvoiced).
    pub z_f0: f32,
    /// Robust z-score of local speaking rate vs chapter baseline.
    pub z_rate: f32,
    /// Robust z-score of spectral tilt vs chapter baseline.
    pub z_tilt: f32,
    /// Median Harmonics-to-Noise Ratio (dB) over voiced frames (lower = dry/creaky/skeptical phonation).
    #[serde(default)]
    pub hnr_db: f32,
    /// Active acoustic speech duration (ms) after stripping leading/trailing silence bleed.
    #[serde(default)]
    pub active_duration_ms: u64,
    /// Expected word duration (ms) from phonological weight, chapter articulation rate, and pre-pausal baseline.
    #[serde(default)]
    pub expected_duration_ms: u64,
    /// Expressive elongation ratio (`active_duration_ms / expected_duration_ms`).
    #[serde(default)]
    pub elongation_ratio: f32,
    /// Robust chapter-normalized log-duration z-score for content-word elongation detection.
    #[serde(default)]
    pub z_duration: f32,
    /// Longest internal low-energy hesitation dip (ms) detected inside an abnormally stretched
    /// short function word (`<= 3` chars, `>= 600 ms`) where the aligner swallowed a mid-clause pause.
    #[serde(default)]
    pub internal_hesitation_ms: u64,
}

/// Source-language content word detected as expressively elongated beyond its phonological
/// and phrase-final expectation (ready for cross-lingual projection onto the French target word).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmphasizedWord {
    pub word_index: usize,
    pub word: String,
    /// Relative position of this word inside its enclosing span `[0.0..=1.0]`.
    pub relative_pos: f32,
    pub active_duration_ms: u64,
    pub expected_duration_ms: u64,
    pub elongation_ratio: f32,
    pub z_duration: f32,
    pub z_rms: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub f0_semitones: Option<f32>,
}

/// Dominant type of prosodic shift detected at an acoustic change-point.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AcousticShiftKind {
    SuddenAcceleration,
    SuddenDeceleration,
    VolumeSurge,
    WhisperDrop,
    PitchSpike,
    DramaticPause,
    MixedShift,
}

/// Acoustic regime shift detected inside a chapter (e.g. calm narration abruptly turning
/// into fast, loud urgency mid-paragraph).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChangePoint {
    /// Word index where the new acoustic regime begins (split BEFORE `word_index`).
    pub word_index: usize,
    pub time_ms: u64,
    pub pause_before_ms: u64,
    pub delta_rms_db: f32,
    pub delta_rms_z: f32,
    pub delta_rate_z: f32,
    pub delta_f0_st: f32,
    pub delta_f0_z: f32,
    pub delta_tilt_z: f32,
    /// Combined regime-shift magnitude (dimensionless z-score norm + pause bonus).
    pub score: f32,
    pub kind: AcousticShiftKind,
    /// Optional short text snippet around the pivot (`"...before | after..."`) for inspection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preview: Option<String>,
}

/// Coarse pacing hint inferred purely from acoustic rate & pauses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AcousticPacingHint {
    Slow,
    Normal,
    Fast,
    Urgent,
}

/// 9-class categorical Speech Emotion Recognition label matching `emotion2vec_plus_{base,large}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SerEmotionLabel {
    Angry,
    Disgusted,
    Fearful,
    Happy,
    Neutral,
    Other,
    Sad,
    Surprised,
    Unknown,
}

impl SerEmotionLabel {
    pub const ALL: [Self; 9] = [
        Self::Angry,
        Self::Disgusted,
        Self::Fearful,
        Self::Happy,
        Self::Neutral,
        Self::Other,
        Self::Sad,
        Self::Surprised,
        Self::Unknown,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Angry => "angry",
            Self::Disgusted => "disgusted",
            Self::Fearful => "fearful",
            Self::Happy => "happy",
            Self::Neutral => "neutral",
            Self::Other => "other",
            Self::Sad => "sad",
            Self::Surprised => "surprised",
            Self::Unknown => "unknown",
        }
    }
}

/// Utterance-level 9-class probability distribution produced by `emotion2vec+` ONNX.
/// Captures acoustic emotional **valence** (angry vs fearful vs happy vs sad vs disgusted) that
/// pure pitch/RMS arousal metrics cannot disambiguate alone.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SerEmotionScores {
    pub top_label: SerEmotionLabel,
    pub top_score: f32,
    pub angry: f32,
    pub disgusted: f32,
    pub fearful: f32,
    pub happy: f32,
    pub neutral: f32,
    pub other: f32,
    pub sad: f32,
    pub surprised: f32,
    pub unknown: f32,
}

impl SerEmotionScores {
    /// Construct from the 9-element softmax probability vector emitted by `emotion2vec_plus`.
    pub fn from_probs(probs: &[f32; 9]) -> Self {
        let mut top_idx = 4usize; // neutral fallback
        let mut top_val = -1.0f32;
        for (i, &p) in probs.iter().enumerate() {
            if p > top_val {
                top_val = p;
                top_idx = i;
            }
        }
        Self {
            top_label: SerEmotionLabel::ALL[top_idx],
            top_score: top_val.clamp(0.0, 1.0),
            angry: probs[0],
            disgusted: probs[1],
            fearful: probs[2],
            happy: probs[3],
            neutral: probs[4],
            other: probs[5],
            sad: probs[6],
            surprised: probs[7],
            unknown: probs[8],
        }
    }

    /// Strongest expressive non-neutral/non-other/non-unknown emotion `(label, prob)` for
    /// audiobook passages where `neutral` often retains ~0.50 background mass.
    pub fn strongest_expressive(&self) -> (SerEmotionLabel, f32) {
        let pairs = [
            (SerEmotionLabel::Angry, self.angry),
            (SerEmotionLabel::Disgusted, self.disgusted),
            (SerEmotionLabel::Fearful, self.fearful),
            (SerEmotionLabel::Happy, self.happy),
            (SerEmotionLabel::Sad, self.sad),
            (SerEmotionLabel::Surprised, self.surprised),
        ];
        pairs
            .into_iter()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap_or((SerEmotionLabel::Neutral, self.neutral))
    }
}

/// Coarse energy/voice-quality hint inferred purely from RMS, voicing, and spectral tilt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AcousticEnergyHint {
    Whisper,
    Quiet,
    Normal,
    Elevated,
    Loud,
}

fn default_one_f32() -> f32 {
    1.0
}

/// Aggregated prosodic profile for any contiguous span of words (sentence, clause, or DeliveryUnit).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProsodicSpanSummary {
    pub start_word: usize,
    pub end_word_exclusive: usize,
    pub start_ms: u64,
    pub end_ms: u64,
    pub duration_ms: u64,
    pub word_count: usize,
    pub pause_before_ms: u64,
    pub pause_after_ms: u64,
    pub rms_db: f32,
    pub z_rms: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub f0_median_hz: Option<f32>,
    pub f0_range_semitones: f32,
    pub z_f0: f32,
    pub voiced_ratio: f32,
    pub spectral_tilt_db: f32,
    pub z_tilt: f32,
    pub words_per_sec: f32,
    pub z_rate: f32,
    pub pacing_hint: AcousticPacingHint,
    pub energy_hint: AcousticEnergyHint,
    /// Indices into `ChapterProsodyReport::change_points` falling strictly inside this span.
    pub internal_change_point_words: Vec<usize>,
    /// Sum of spoken word durations inside the span (excluding internal inter-word silences).
    #[serde(default)]
    pub speech_duration_ms: u64,
    /// True vocal articulation rate (`alnum_chars / speech_duration_secs`), excluding pauses.
    #[serde(default)]
    pub art_chars_per_sec: f32,
    /// Relative articulation rate vs chapter baseline (`1.0` = narrator baseline, `<1.0` = deliberate/slow).
    #[serde(default = "default_one_f32")]
    pub art_rate_ratio: f32,
    /// Count of intra-span dramatic pauses (`>= 150 ms`).
    #[serde(default)]
    pub internal_pause_count: usize,
    /// Total milliseconds of intra-span dramatic pauses (`>= 150 ms`).
    #[serde(default)]
    pub internal_pause_total_ms: u64,
    /// Longest single intra-span pause (ms).
    #[serde(default)]
    pub max_internal_pause_ms: u64,
    /// Fraction of span duration spent in internal silence `[0.0..1.0]`.
    #[serde(default)]
    pub pause_ratio: f32,
    /// 90th-percentile peak pitch offset (semitones vs chapter median F0).
    #[serde(default)]
    pub f0_p90_semitones: f32,
    /// Linear pitch trend over the span (semitones per second; positive = rising tension).
    #[serde(default)]
    pub f0_slope_st_per_sec: f32,
    /// 90th-percentile energy z-score (captures vocal punches/exclamations).
    #[serde(default)]
    pub rms_p90_z: f32,
    /// Expressive energy spread (`p90 - p10` dB) inside the span.
    #[serde(default)]
    pub rms_dynamic_range_db: f32,
    /// Linear F0 slope over the final ~35% of voiced words (semitones/sec; `>= -3.5` on declarative `.` = suspended/dubitative tail).
    #[serde(default)]
    pub final_f0_slope_st_per_sec: f32,
    /// Median F0 of final ~30% minus first ~65% of voiced words (semitones; `>= -1.2` = suspended/rising tail).
    #[serde(default)]
    pub final_f0_delta_st: f32,
    /// Median RMS (dB) of final ~30% minus first ~35% of words (`>= -1.2` = sustained energy vs declarative fade).
    #[serde(default)]
    pub rms_tail_db: f32,
    /// Median Harmonics-to-Noise Ratio (dB) across voiced words (lower = dry/creaky/skeptical phonation).
    #[serde(default)]
    pub hnr_db: f32,
    /// Interquartile pitch spread (`p75 - p25` semitones) for register/range compression analysis.
    #[serde(default)]
    pub f0_iqr_semitones: f32,
    /// Optional 9-class Speech Emotion Recognition scores from `emotion2vec+` ONNX.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ser_emotion: Option<SerEmotionScores>,
    /// Source-language content words expressively elongated inside this span (`z_duration >= 1.45`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub emphasized_words: Vec<EmphasizedWord>,
}

/// Complete acoustic analysis output for one chapter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChapterProsodyReport {
    pub baseline: ChapterBaseline,
    pub words: Vec<WordProsody>,
    pub change_points: Vec<ChangePoint>,
}
