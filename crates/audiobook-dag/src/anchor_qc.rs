//! Generic Rule #3: Engine-agnostic acoustic calibration & QC for narrator voice anchor banks.
//!
//! Uses `audiobook-prosody`'s pure-Rust YIN pitch tracker and RMS DSP (0 VRAM) to measure every
//! reference anchor's true speaking rate (`chars/s`), median pitch (`F0` in Hz / semitones vs
//! `neutral`), voiced ratio, and loudness — enforcing an acoustic consistency envelope so switching
//! emotion anchors in ICL never causes abrupt tempo drops or register cliffs, whether anchors are
//! auto-bootstrapped or supplied from pro human voice recordings.

use std::collections::HashMap;
use std::path::Path;

use anyhow::Result;
use audiobook_prosody::{hz_to_semitones, load_wav_mono_f32, rms_db, segment_pitch_stats};
use audiobook_tts::postprocess::trim_silence;
use audiobook_tts::{EmotionBucket, VoiceAnchorClip, VoiceLibrary};
use serde::{Deserialize, Serialize};

/// Measured acoustic profile of a single voice reference clip.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct AnchorAcoustics {
    pub raw_duration_secs: f32,
    pub speech_duration_secs: f32,
    /// Active voiced/speech duration excluding internal pauses (`<= -36 dBFS`).
    pub active_speech_secs: f32,
    pub alnum_chars: usize,
    /// Gross characters per second across the trimmed clip (including internal pauses).
    pub chars_per_sec: f32,
    /// Speech-only articulation rate (`alnum_chars / active_speech_secs`), invariant to dramatic pauses.
    pub art_chars_per_sec: f32,
    /// Fraction of trimmed clip spent in internal dramatic pauses `[0.0..1.0]`.
    pub pause_ratio: f32,
    pub median_f0_hz: Option<f32>,
    pub voiced_ratio: f32,
    pub rms_db: f32,
    /// Peak sample amplitude in dBFS (detects clipping when `> -0.3 dBFS`).
    pub peak_dbfs: f32,
    /// 10th-percentile 20 ms frame RMS in dBFS (detects noisy room/hiss when `> -46 dBFS`).
    pub noise_floor_p10_db: f32,
}

/// Validation result comparing an emotional anchor against the voice's `neutral` baseline.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnchorValidation {
    pub emotion: EmotionBucket,
    pub acoustics: AnchorAcoustics,
    /// Articulation-rate ratio (`cand.art_chars_per_sec / neutral.art_chars_per_sec`).
    pub rate_ratio_vs_neutral: f32,
    pub pitch_delta_st: Option<f32>,
    pub passed: bool,
    pub issues: Vec<String>,
    /// Non-blocking quality advisories (e.g., neutral anchor pause ratio below the poised 25% target).
    #[serde(default)]
    pub warnings: Vec<String>,
}

/// Acoustic consistency envelope enforced across a single narrator's emotion anchor bank.
#[derive(Debug, Clone, Copy)]
pub struct AnchorEnvelope {
    /// Minimum speech-only articulation rate (`art_cps`) for `neutral` literary narration.
    pub neutral_min_art_cps: f32,
    /// Maximum speech-only articulation rate (`art_cps`) for `neutral` literary narration.
    pub neutral_max_art_cps: f32,
    /// Minimum internal pause ratio required on `neutral` (`0.15` hard floor).
    pub neutral_min_pause_ratio: f32,
    /// Recommended poised literary pause ratio (`0.25` advisory from A10 forensics).
    pub neutral_poised_pause_ratio: f32,
    /// Maximum allowed background noise floor `p10` (`-46.0 dBFS`).
    pub max_noise_floor_db: f32,
    /// Maximum allowed peak amplitude before flagging clipping (`-0.25 dBFS`).
    pub max_peak_dbfs: f32,
}

impl Default for AnchorEnvelope {
    fn default() -> Self {
        Self {
            // Classic literary French audiobook narration sits around 15.8..19.5 active art_cps
            // (~13.5..16.2 gross car/s) with >= 25% natural phrasing pauses (poised anchor rule).
            neutral_min_art_cps: 15.5,
            neutral_max_art_cps: 19.6,
            neutral_min_pause_ratio: 0.15,
            neutral_poised_pause_ratio: 0.25,
            max_noise_floor_db: -46.0,
            max_peak_dbfs: -0.25,
        }
    }
}

/// Measure acoustic metrics on in-memory mono `f32` samples + exact transcript, separating
/// true speech articulation rate (`art_chars_per_sec`) from dramatic internal pauses (`pause_ratio`).
pub fn measure_anchor_acoustics(
    samples: &[f32],
    sample_rate: u32,
    transcript: &str,
) -> AnchorAcoustics {
    let raw_duration_secs = if sample_rate > 0 {
        samples.len() as f32 / sample_rate as f32
    } else {
        0.0
    };
    let trimmed = trim_silence(samples, sample_rate, -42.0, 20);
    let speech_duration_secs = if sample_rate > 0 {
        trimmed.len() as f32 / sample_rate as f32
    } else {
        0.0
    };

    // Compute active speech duration via 20 ms RMS frames (> -36 dBFS) so dramatic gasps/pauses
    // are measured separately from vocal articulation speed.
    let mut frame_dbs: Vec<f32> = Vec::new();
    let active_speech_secs = if sample_rate > 0 && !trimmed.is_empty() {
        let hop = ((sample_rate as f32 * 0.020).round() as usize).max(16);
        let mut active_frames = 0usize;
        let mut total_frames = 0usize;
        let mut pos = 0usize;
        while pos + hop <= trimmed.len() {
            total_frames += 1;
            let fdb = rms_db(&trimmed[pos..pos + hop]);
            frame_dbs.push(fdb);
            if fdb > -36.0 {
                active_frames += 1;
            }
            pos += hop;
        }
        if total_frames > 0 {
            (active_frames as f32 * hop as f32) / sample_rate as f32
        } else {
            speech_duration_secs
        }
    } else {
        0.0
    };
    let noise_floor_p10_db = if frame_dbs.is_empty() {
        -90.0
    } else {
        frame_dbs.sort_by(|a, b| a.total_cmp(b));
        let idx = ((frame_dbs.len() - 1) as f32 * 0.10).round() as usize;
        frame_dbs[idx]
    };
    let peak_amp = samples.iter().map(|s| s.abs()).fold(0.0_f32, f32::max);
    let peak_dbfs = if peak_amp > 1e-6 {
        20.0 * peak_amp.log10()
    } else {
        -120.0
    };

    let alnum_chars = transcript.chars().filter(|c| c.is_alphanumeric()).count();
    let chars_per_sec = if speech_duration_secs > 0.1 {
        alnum_chars as f32 / speech_duration_secs
    } else {
        0.0
    };
    let art_chars_per_sec = if active_speech_secs > 0.1 {
        alnum_chars as f32 / active_speech_secs
    } else {
        chars_per_sec
    };
    let pause_ratio = if speech_duration_secs > 0.1 {
        (1.0 - (active_speech_secs / speech_duration_secs)).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let (median_f0_hz, voiced_ratio) = segment_pitch_stats(&trimmed, sample_rate, 60.0, 420.0);
    let db = rms_db(&trimmed);

    AnchorAcoustics {
        raw_duration_secs,
        speech_duration_secs,
        active_speech_secs,
        alnum_chars,
        chars_per_sec,
        art_chars_per_sec,
        pause_ratio,
        median_f0_hz,
        voiced_ratio,
        rms_db: db,
        peak_dbfs,
        noise_floor_p10_db,
    }
}

/// Load a WAV file and measure its acoustic profile.
pub fn measure_anchor_wav(path: &Path, transcript: &str) -> Result<AnchorAcoustics> {
    let (samples, sr) = load_wav_mono_f32(path)?;
    Ok(measure_anchor_acoustics(&samples, sr, transcript))
}

/// Validate the baseline `neutral` anchor's articulation rate, poised phrasing pauses & signal quality.
pub fn validate_neutral_anchor(neutral: &AnchorAcoustics, env: AnchorEnvelope) -> AnchorValidation {
    let mut issues = Vec::new();
    let mut warnings = Vec::new();
    if neutral.speech_duration_secs < 2.5 || neutral.speech_duration_secs > 15.0 {
        issues.push(format!(
            "neutral duration {:.2}s outside [2.5..15.0]s",
            neutral.speech_duration_secs
        ));
    }
    if neutral.alnum_chars > 0
        && (neutral.art_chars_per_sec < env.neutral_min_art_cps
            || neutral.art_chars_per_sec > env.neutral_max_art_cps)
    {
        issues.push(format!(
            "neutral art_cps {:.1} outside [{:.1}..{:.1}]",
            neutral.art_chars_per_sec, env.neutral_min_art_cps, env.neutral_max_art_cps
        ));
    }
    if neutral.pause_ratio < env.neutral_min_pause_ratio {
        issues.push(format!(
            "neutral pause_ratio {:.0}% < {:.0}% minimum (rushed wall-of-text hurts micro-pauses & comma intonation)",
            neutral.pause_ratio * 100.0,
            env.neutral_min_pause_ratio * 100.0
        ));
    } else if neutral.pause_ratio < env.neutral_poised_pause_ratio {
        warnings.push(format!(
            "neutral pause_ratio {:.0}% < {:.0}% poised literary target (prefer a multi-comma literary anchor)",
            neutral.pause_ratio * 100.0,
            env.neutral_poised_pause_ratio * 100.0
        ));
    }
    if neutral.rms_db < -38.0 {
        issues.push(format!("neutral too quiet ({:.1} dBFS)", neutral.rms_db));
    }
    if neutral.peak_dbfs > env.max_peak_dbfs {
        issues.push(format!(
            "neutral clipping detected (peak {:.2} dBFS > {:.2} dBFS)",
            neutral.peak_dbfs, env.max_peak_dbfs
        ));
    }
    if neutral.noise_floor_p10_db > env.max_noise_floor_db {
        warnings.push(format!(
            "elevated background noise floor (p10={:.1} dBFS > {:.1} dBFS)",
            neutral.noise_floor_p10_db, env.max_noise_floor_db
        ));
    }
    AnchorValidation {
        emotion: EmotionBucket::Neutral,
        acoustics: *neutral,
        rate_ratio_vs_neutral: 1.0,
        pitch_delta_st: Some(0.0),
        passed: issues.is_empty(),
        issues,
        warnings,
    }
}

/// Validate an emotional anchor against the same narrator's `neutral` baseline using speech-only
/// articulation rate (`art_chars_per_sec`) and pitch shift — preserving dramatic gasps/pauses
/// for `Ominous` and visceral `Fear` while keeping vocal cadence aligned.
pub fn validate_anchor_against_neutral(
    emotion: EmotionBucket,
    cand: &AnchorAcoustics,
    neutral: &AnchorAcoustics,
) -> AnchorValidation {
    if emotion == EmotionBucket::Neutral {
        return validate_neutral_anchor(cand, AnchorEnvelope::default());
    }

    let rate_ratio = if neutral.art_chars_per_sec > 1.0 && cand.art_chars_per_sec > 1.0 {
        cand.art_chars_per_sec / neutral.art_chars_per_sec
    } else {
        1.0
    };
    let pitch_delta_st = match (cand.median_f0_hz, neutral.median_f0_hz) {
        (Some(cf), Some(nf)) if nf > 10.0 && cf > 10.0 => Some(hz_to_semitones(cf, nf)),
        _ => None,
    };

    // Allowed articulation-rate ratio and pitch delta (semitones vs neutral) per emotion register.
    let (min_rate, max_rate, min_st, max_st) = match emotion {
        EmotionBucket::Ominous => (0.74, 0.98, -2.5, 1.2),
        EmotionBucket::Tense => (0.95, 1.22, 0.3, 3.0),
        EmotionBucket::Warm | EmotionBucket::Ironic => (0.90, 1.18, -0.6, 2.8),
        // Visceral Peak fear/anger: require real vocal urgency & heightened pitch, while capping
        // at +5.2 st so ICL stays inside the same narrator's baritone timbre (never +7.4 st shrillness!)
        EmotionBucket::Fear | EmotionBucket::Anger => (1.06, 1.52, 1.5, 5.2),
        EmotionBucket::Whisper | EmotionBucket::Cold => (0.78, 1.26, -3.5, 2.2),
        EmotionBucket::Sad => (0.70, 1.15, -4.8, 1.5),
        EmotionBucket::Neutral => (0.95, 1.05, -0.5, 0.5),
    };

    let env = AnchorEnvelope::default();
    let mut issues = Vec::new();
    let mut warnings = Vec::new();
    if cand.alnum_chars > 0 && (rate_ratio < min_rate || rate_ratio > max_rate) {
        issues.push(format!(
            "art_cps ratio {:.2}x ({:.1} vs {:.1} art_cps) outside [{:.2}..{:.2}]x",
            rate_ratio, cand.art_chars_per_sec, neutral.art_chars_per_sec, min_rate, max_rate
        ));
    }
    if let Some(st) = pitch_delta_st {
        // Whispers often have unvoiced/creaky F0 tracking subharmonics; skip strict pitch check
        let skip_pitch = emotion == EmotionBucket::Whisper && cand.voiced_ratio < 0.55;
        if !skip_pitch && (st < min_st || st > max_st) {
            issues.push(format!(
                "pitch shift {:+.1} st outside [{:+.1}..{:+.1}] st",
                st, min_st, max_st
            ));
        }
    }
    if cand.peak_dbfs > env.max_peak_dbfs {
        issues.push(format!(
            "clipping detected (peak {:.2} dBFS > {:.2} dBFS)",
            cand.peak_dbfs, env.max_peak_dbfs
        ));
    }
    if cand.noise_floor_p10_db > env.max_noise_floor_db {
        warnings.push(format!(
            "elevated noise floor (p10={:.1} dBFS > {:.1} dBFS)",
            cand.noise_floor_p10_db, env.max_noise_floor_db
        ));
    }

    AnchorValidation {
        emotion,
        acoustics: *cand,
        rate_ratio_vs_neutral: rate_ratio,
        pitch_delta_st,
        passed: issues.is_empty(),
        issues,
        warnings,
    }
}

/// Scalar deviation score (`0.0` = inside envelope; smaller = closer to ideal acoustic envelope),
/// used to pick the cleanest candidate when auto-calibrating anchors across retries.
pub fn envelope_penalty(v: &AnchorValidation) -> f32 {
    if v.passed {
        return 0.0;
    }
    let mut pen = v.issues.len() as f32 * 2.0;
    if v.emotion == EmotionBucket::Neutral {
        pen += (v.acoustics.art_chars_per_sec - 17.6).abs();
    } else {
        let target_rate = match v.emotion {
            EmotionBucket::Ominous => 0.86,
            EmotionBucket::Fear | EmotionBucket::Anger => 1.24,
            EmotionBucket::Tense => 1.08,
            _ => 1.00,
        };
        pen += (v.rate_ratio_vs_neutral - target_rate).abs() * 5.0;
    }
    if let Some(st) = v.pitch_delta_st {
        let target_st = match v.emotion {
            EmotionBucket::Neutral => 0.0,
            EmotionBucket::Ominous => -0.4,
            EmotionBucket::Tense | EmotionBucket::Warm => 1.4,
            EmotionBucket::Fear | EmotionBucket::Anger => 3.8,
            EmotionBucket::Whisper | EmotionBucket::Sad => -0.5,
            _ => 0.0,
        };
        pen += (st - target_st).abs() * 0.6;
    }
    pen
}

/// Run acoustic QC across all anchors registered on a persona and return per-anchor reports.
pub fn validate_anchor_bank(
    anchors: &HashMap<EmotionBucket, VoiceAnchorClip>,
    base_dir: Option<&Path>,
) -> Result<Vec<AnchorValidation>> {
    let Some(neutral_clip) = anchors.get(&EmotionBucket::Neutral) else {
        return Ok(Vec::new());
    };
    let neutral_path = VoiceLibrary::resolve_wav_path(base_dir, &neutral_clip.wav_path);
    let neutral_txt = neutral_clip.ref_text.as_deref().unwrap_or("");
    let neutral_ac = measure_anchor_wav(&neutral_path, neutral_txt)?;

    let mut out = vec![validate_neutral_anchor(
        &neutral_ac,
        AnchorEnvelope::default(),
    )];
    let mut ordered: Vec<EmotionBucket> = anchors
        .keys()
        .copied()
        .filter(|&e| e != EmotionBucket::Neutral)
        .collect();
    ordered.sort_by_key(|e| e.as_str());

    for emo in ordered {
        let clip = &anchors[&emo];
        let path = VoiceLibrary::resolve_wav_path(base_dir, &clip.wav_path);
        let txt = clip.ref_text.as_deref().unwrap_or("");
        let ac = measure_anchor_wav(&path, txt)?;
        out.push(validate_anchor_against_neutral(emo, &ac, &neutral_ac));
    }
    Ok(out)
}

/// Discover `<emotion>.wav` (+ optional `<emotion>.txt`) clips in a local anchors directory and
/// run the full acoustic QC envelope against `neutral.wav` (`0 VRAM`, `< 100 ms`).
pub fn validate_anchor_dir(dir: &Path) -> Result<Vec<AnchorValidation>> {
    let mut anchors = HashMap::new();
    for emo in EmotionBucket::ALL {
        let wav_p = dir.join(format!("{}.wav", emo.as_str()));
        if wav_p.exists()
            && std::fs::metadata(&wav_p)
                .map(|m| m.len() > 44)
                .unwrap_or(false)
        {
            let txt_p = dir.join(format!("{}.txt", emo.as_str()));
            let ref_text = std::fs::read_to_string(&txt_p)
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| emo.french_anchor_sentence().to_string());
            anchors.insert(
                emo,
                VoiceAnchorClip {
                    wav_path: wav_p,
                    ref_text: Some(ref_text),
                },
            );
        }
    }
    anyhow::ensure!(
        anchors.contains_key(&EmotionBucket::Neutral),
        "No valid `neutral.wav` found in {}",
        dir.display()
    );
    validate_anchor_bank(&anchors, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_large_tempo_mismatch_and_preserves_gasping_visceral_fear() {
        let neutral = AnchorAcoustics {
            raw_duration_secs: 6.8,
            speech_duration_secs: 6.5,
            active_speech_secs: 5.2,
            alnum_chars: 91,
            chars_per_sec: 14.0,
            art_chars_per_sec: 17.5,
            pause_ratio: 0.20,
            median_f0_hz: Some(115.0),
            voiced_ratio: 0.70,
            rms_db: -20.0,
            peak_dbfs: -2.5,
            noise_floor_p10_db: -68.0,
        };
        let v_neu = validate_neutral_anchor(&neutral, AnchorEnvelope::default());
        assert!(v_neu.passed);
        assert!(
            !v_neu.warnings.is_empty(),
            "20% pause ratio should emit poised <25% advisory warning"
        );

        // Rushed wall-of-text neutral (<15% pause ratio) or clipped audio -> FAIL
        let rushed_clipped = AnchorAcoustics {
            pause_ratio: 0.08,
            peak_dbfs: -0.05,
            ..neutral
        };
        let v_rushed = validate_neutral_anchor(&rushed_clipped, AnchorEnvelope::default());
        assert!(!v_rushed.passed);
        assert_eq!(v_rushed.issues.len(), 2);

        // Slow heavy ominous anchor (0.86x art_cps, -0.5 st) -> PASS
        let good_ominous = AnchorAcoustics {
            art_chars_per_sec: 15.0,
            median_f0_hz: Some(111.7),
            ..neutral
        };
        assert!(
            validate_anchor_against_neutral(EmotionBucket::Ominous, &good_ominous, &neutral).passed
        );

        // Well-calibrated tense anchor (+1.5 st, 1.10x art_cps) -> PASS
        let good_tense = AnchorAcoustics {
            art_chars_per_sec: 19.3,
            median_f0_hz: Some(125.5),
            ..neutral
        };
        let v_good = validate_anchor_against_neutral(EmotionBucket::Tense, &good_tense, &neutral);
        assert!(v_good.passed, "issues: {:?}", v_good.issues);

        // Visceral gasping fear (48% dramatic pauses -> low gross 12.5, HIGH art_cps 24.0 + +3.5 st) -> PASS
        let visceral_fear = AnchorAcoustics {
            chars_per_sec: 12.5,
            art_chars_per_sec: 24.0,
            pause_ratio: 0.48,
            median_f0_hz: Some(140.8),
            ..neutral
        };
        let v_fear = validate_anchor_against_neutral(EmotionBucket::Fear, &visceral_fear, &neutral);
        assert!(
            v_fear.passed,
            "visceral fear should pass: {:?}",
            v_fear.issues
        );

        // Sterilized flat fear (+1.0 st, slow art_cps) -> FAIL
        let flat_fear = AnchorAcoustics {
            art_chars_per_sec: 16.0,
            median_f0_hz: Some(121.8),
            ..neutral
        };
        let v_flat = validate_anchor_against_neutral(EmotionBucket::Fear, &flat_fear, &neutral);
        assert!(!v_flat.passed);
        assert_eq!(v_flat.issues.len(), 2);

        // Shrill out-of-timbre fear (+7.4 st squeak) -> FAIL
        let shrill_fear = AnchorAcoustics {
            art_chars_per_sec: 24.0,
            median_f0_hz: Some(176.4),
            ..neutral
        };
        let v_shrill = validate_anchor_against_neutral(EmotionBucket::Fear, &shrill_fear, &neutral);
        assert!(!v_shrill.passed, "shrill +7.4st fear anchor must fail QC");

        // Badly mismatched tense anchor (1.70x art_cps + 6.5 st cliff) -> FAIL
        let bad_tense = AnchorAcoustics {
            art_chars_per_sec: 29.8,
            median_f0_hz: Some(168.0),
            ..neutral
        };
        let v_bad = validate_anchor_against_neutral(EmotionBucket::Tense, &bad_tense, &neutral);
        assert!(!v_bad.passed);
        assert_eq!(v_bad.issues.len(), 2);
    }
}
