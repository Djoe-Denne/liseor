//! Acoustic change-point detection over word-level prosody curves.
//!
//! Solves the "mid-paragraph accident" problem: when a calm paragraph abruptly turns into
//! fast, loud panic (or drops into a hushed whisper), a sliding window comparison detects
//! the exact word boundary where the vocal regime shifts so the hierarchical DAG splits
//! the paragraph into distinct `DeliveryUnit` leaves.

use crate::dsp::median_f32;
use crate::schema::{AcousticShiftKind, ChangePoint, ChapterBaseline, WordProsody};

/// Tuning parameters for acoustic regime-shift detection.
#[derive(Debug, Clone, Copy)]
pub struct ChangePointConfig {
    /// Number of words in the left and right comparison windows.
    pub window_words: usize,
    /// Minimum combined shift score to emit a change-point.
    pub min_score: f32,
    /// Minimum separation between emitted change-points (words).
    pub min_gap_words: usize,
    /// Minimum separation between emitted change-points (ms).
    pub min_gap_ms: u64,
    /// Pause length (ms) considered a strong prosodic/breath boundary.
    pub dramatic_pause_ms: u64,
}

impl Default for ChangePointConfig {
    fn default() -> Self {
        Self {
            window_words: 7,
            min_score: 2.85,
            min_gap_words: 10,
            min_gap_ms: 3_000,
            dramatic_pause_ms: 550,
        }
    }
}

/// Detect acoustic regime shifts across a chapter's word-prosody sequence.
pub fn detect_change_points(
    words: &[WordProsody],
    baseline: &ChapterBaseline,
    cfg: ChangePointConfig,
) -> Vec<ChangePoint> {
    let w = cfg.window_words.max(2);
    if words.len() < 2 * w {
        return Vec::new();
    }

    let mut candidates = Vec::new();
    for i in w..=(words.len() - w) {
        let left = &words[i - w..i];
        let right = &words[i..i + w];

        let left_rms = median_by(left, |p| p.rms_db);
        let right_rms = median_by(right, |p| p.rms_db);
        let delta_rms_db = right_rms - left_rms;

        let delta_rms_z = median_by(right, |p| p.z_rms) - median_by(left, |p| p.z_rms);
        // Compute un-smeared speaking rate directly on left and right windows so
        // pre-smoothed per-word rates never blur across the candidate boundary `i`.
        let left_wps = window_wps(left);
        let right_wps = window_wps(right);
        let delta_rate_z = ((right_wps - left_wps) / baseline.mad_wps.max(0.35)).clamp(-8.0, 8.0);
        let delta_tilt_z = median_by(right, |p| p.z_tilt) - median_by(left, |p| p.z_tilt);

        let left_f0 = median_opt(left, |p| p.f0_semitones);
        let right_f0 = median_opt(right, |p| p.f0_semitones);
        let delta_f0_st = match (left_f0, right_f0) {
            (Some(l), Some(r)) => r - l,
            _ => 0.0,
        };
        let delta_f0_z = median_by(right, |p| p.z_f0) - median_by(left, |p| p.z_f0);

        let pause_ms = words[i].pause_before_ms;
        // Boundary bonus: real narrative regime shifts almost always align with a breath pause.
        let pause_bonus = if pause_ms >= cfg.dramatic_pause_ms {
            0.85
        } else if pause_ms >= 220 {
            0.40
        } else if pause_ms >= 100 {
            0.15
        } else {
            0.0
        };

        // Combined dimensionless L2 magnitude across energy, rate, pitch, and whisper/tilt.
        let acoustic_norm = (delta_rms_z * delta_rms_z
            + delta_rate_z * delta_rate_z
            + 0.7 * delta_f0_z * delta_f0_z
            + 0.5 * delta_tilt_z * delta_tilt_z)
            .sqrt();
        let score = acoustic_norm + pause_bonus;

        if score < cfg.min_score {
            continue;
        }

        let kind = classify_shift(
            delta_rms_db,
            delta_rms_z,
            delta_rate_z,
            delta_f0_z,
            delta_tilt_z,
            pause_ms,
            cfg.dramatic_pause_ms,
        );

        let preview = build_preview(words, i, 4);

        candidates.push(ChangePoint {
            word_index: i,
            time_ms: words[i].start_ms,
            pause_before_ms: pause_ms,
            delta_rms_db,
            delta_rms_z,
            delta_rate_z,
            delta_f0_st,
            delta_f0_z,
            delta_tilt_z,
            score,
            kind,
            preview: Some(preview),
        });
    }

    // Greedy non-maximum suppression by descending score, then sort chronologically.
    candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut selected: Vec<ChangePoint> = Vec::new();
    for cand in candidates {
        let too_close = selected.iter().any(|kept| {
            let word_gap = cand.word_index.abs_diff(kept.word_index);
            let time_gap = cand.time_ms.abs_diff(kept.time_ms);
            word_gap < cfg.min_gap_words || time_gap < cfg.min_gap_ms
        });
        if !too_close {
            selected.push(cand);
        }
    }
    selected.sort_by_key(|cp| cp.word_index);
    selected
}

fn classify_shift(
    delta_rms_db: f32,
    delta_rms_z: f32,
    delta_rate_z: f32,
    delta_f0_z: f32,
    delta_tilt_z: f32,
    pause_ms: u64,
    dramatic_pause_ms: u64,
) -> AcousticShiftKind {
    // Whisper drop: noticeable volume drop + breathier tilt (or deep quiet drop)
    if delta_rms_db <= -3.5 && (delta_tilt_z >= 0.8 || delta_rms_z <= -1.6) {
        return AcousticShiftKind::WhisperDrop;
    }

    let big_rms = delta_rms_z.abs() >= 1.4;
    let big_rate = delta_rate_z.abs() >= 1.4;
    let big_f0 = delta_f0_z.abs() >= 1.5;

    let active_dims = usize::from(big_rms) + usize::from(big_rate) + usize::from(big_f0);
    if active_dims >= 2 {
        return AcousticShiftKind::MixedShift;
    }

    if big_rms && delta_rms_z > 0.0 {
        AcousticShiftKind::VolumeSurge
    } else if big_rate && delta_rate_z > 0.0 {
        AcousticShiftKind::SuddenAcceleration
    } else if big_rate && delta_rate_z < 0.0 {
        AcousticShiftKind::SuddenDeceleration
    } else if big_f0 {
        AcousticShiftKind::PitchSpike
    } else if pause_ms >= dramatic_pause_ms {
        AcousticShiftKind::DramaticPause
    } else {
        AcousticShiftKind::MixedShift
    }
}

fn window_wps(slice: &[WordProsody]) -> f32 {
    if slice.is_empty() {
        return 0.0;
    }
    let mut speaking_ms: u64 = 0;
    for (idx, w) in slice.iter().enumerate() {
        speaking_ms += w.duration_ms.max(30);
        if idx > 0 {
            speaking_ms += w.pause_before_ms.min(400);
        }
    }
    slice.len() as f32 / (speaking_ms as f32 / 1000.0).max(0.05)
}

fn median_by<F: Fn(&WordProsody) -> f32>(slice: &[WordProsody], f: F) -> f32 {
    let vals: Vec<f32> = slice.iter().map(f).collect();
    median_f32(&vals)
}

fn median_opt<F: Fn(&WordProsody) -> Option<f32>>(slice: &[WordProsody], f: F) -> Option<f32> {
    let vals: Vec<f32> = slice.iter().filter_map(f).collect();
    if vals.is_empty() {
        None
    } else {
        Some(median_f32(&vals))
    }
}

fn build_preview(words: &[WordProsody], split_idx: usize, ctx: usize) -> String {
    let left_start = split_idx.saturating_sub(ctx);
    let right_end = (split_idx + ctx).min(words.len());
    let left: Vec<&str> = words[left_start..split_idx]
        .iter()
        .map(|w| w.word.as_str())
        .collect();
    let right: Vec<&str> = words[split_idx..right_end]
        .iter()
        .map(|w| w.word.as_str())
        .collect();
    format!("...{} | {}...", left.join(" "), right.join(" "))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[allow(clippy::too_many_arguments)]
    fn synthetic_word(
        idx: usize,
        word: &str,
        start_ms: u64,
        dur_ms: u64,
        pause_before_ms: u64,
        rms_db: f32,
        z_rms: f32,
        z_rate: f32,
        z_f0: f32,
    ) -> WordProsody {
        WordProsody {
            word_index: idx,
            word: word.to_string(),
            start_ms,
            end_ms: start_ms + dur_ms,
            duration_ms: dur_ms,
            pause_before_ms,
            pause_after_ms: 40,
            confidence: 0.97,
            source_span: None,
            rms_db,
            f0_median_hz: Some(140.0),
            f0_semitones: Some(z_f0 * 2.0),
            voiced_ratio: 0.85,
            spectral_tilt_db: -10.0,
            local_wps: 3.0 + z_rate,
            z_rms,
            z_f0,
            z_rate,
            z_tilt: 0.0,
            hnr_db: 0.0,
            active_duration_ms: dur_ms,
            expected_duration_ms: dur_ms,
            elongation_ratio: 1.0,
            z_duration: 0.0,
            internal_hesitation_ms: 0,
        }
    }

    #[test]
    fn detects_mid_paragraph_accident_regime_shift() {
        // 10 calm slow words, 400ms breath pause, then 10 fast loud urgent words.
        let mut words = Vec::new();
        let mut t = 0_u64;
        for i in 0..10 {
            words.push(synthetic_word(
                i,
                "calm",
                t,
                420,
                if i == 0 { 0 } else { 60 },
                -24.0,
                -0.4,
                -0.5,
                -0.2,
            ));
            t += 480;
        }
        t += 400; // dramatic beat right before the accident
        for i in 10..20 {
            words.push(synthetic_word(
                i,
                "crash",
                t,
                210,
                if i == 10 { 400 } else { 20 },
                -14.5,
                2.2,
                2.0,
                1.8,
            ));
            t += 230;
        }

        let baseline = ChapterBaseline {
            sample_rate: 16_000,
            total_duration_ms: t,
            word_count: words.len(),
            median_rms_db: -20.0,
            mad_rms_db: 3.0,
            median_f0_hz: 140.0,
            mad_f0_semitones: 2.0,
            median_wps: 3.0,
            mad_wps: 0.6,
            median_spectral_tilt_db: -10.0,
            mad_spectral_tilt_db: 2.0,
            median_art_cps: 16.0,
            mad_art_cps: 2.0,
            global_pause_ratio: 0.2,
        };
        let cps = detect_change_points(&words, &baseline, ChangePointConfig::default());
        assert_eq!(cps.len(), 1, "expected exactly 1 regime shift, got {cps:?}");
        assert_eq!(
            cps[0].word_index, 10,
            "expected split right at word 10 ('crash'), got {}",
            cps[0].word_index
        );
        assert_eq!(cps[0].kind, AcousticShiftKind::MixedShift);
    }
}
