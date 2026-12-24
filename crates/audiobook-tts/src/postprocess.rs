//! Lightweight audiobook DSP post-processing primitives (silence trimming, RMS loudness
//! matching with soft peak limiting, subtle internal-monologue intimacy EQ, and pause-accurate
//! clause stitching).

use qwen3_tts::AudioBuffer;

use crate::emotion::SegmentKind;

/// Trim leading and trailing silence below `threshold_db` while preserving `pad_ms` of natural air.
pub fn trim_silence(samples: &[f32], sample_rate: u32, threshold_db: f32, pad_ms: u32) -> Vec<f32> {
    if samples.is_empty() || sample_rate == 0 {
        return Vec::new();
    }
    let threshold = 10.0_f32.powf(threshold_db / 20.0);
    let pad_samples = ((sample_rate as u64 * pad_ms as u64) / 1000) as usize;

    let first = samples.iter().position(|&s| s.abs() >= threshold);
    let last = samples.iter().rposition(|&s| s.abs() >= threshold);

    match (first, last) {
        (Some(f), Some(l)) if f <= l => {
            let start = f.saturating_sub(pad_samples);
            let end = (l + 1 + pad_samples).min(samples.len());
            samples[start..end].to_vec()
        }
        _ => Vec::new(),
    }
}

/// Normalize RMS loudness to `target_rms_dbfs` (e.g. `-20.0 dBFS`, standard audiobook target)
/// while clamping peaks cleanly below `ceiling_dbfs` (e.g. `-1.0 dBFS`).
pub fn normalize_rms_db(samples: &[f32], target_rms_dbfs: f32, ceiling_dbfs: f32) -> Vec<f32> {
    if samples.is_empty() {
        return Vec::new();
    }
    let sum_sq: f64 = samples.iter().map(|&s| (s as f64) * (s as f64)).sum();
    let rms = (sum_sq / samples.len() as f64).sqrt();
    if rms < 1e-8 {
        return samples.to_vec();
    }

    let target_rms = 10.0_f64.powf(target_rms_dbfs as f64 / 20.0);
    let ceiling = 10.0_f64.powf(ceiling_dbfs as f64 / 20.0);
    let peak = samples
        .iter()
        .map(|&s| (s as f64).abs())
        .fold(0.0_f64, f64::max);

    let desired_gain = target_rms / rms;
    let safe_gain = if peak > 1e-8 {
        desired_gain.min(ceiling / peak)
    } else {
        desired_gain
    };

    samples
        .iter()
        .map(|&s| ((s as f64) * safe_gain).clamp(-1.0, 1.0) as f32)
        .collect()
}

/// Apply a subtle high-pass (~140 Hz) + gentle `-2.0 dB` intimacy attenuation for internal
/// monologue clauses so the listener distinguishes unspoken thoughts from outward narration.
pub fn apply_internal_monologue_fx(samples: &[f32], sample_rate: u32) -> Vec<f32> {
    if samples.is_empty() || sample_rate == 0 {
        return Vec::new();
    }
    // Single-pole RC high-pass filter at 140 Hz
    let rc = 1.0 / (2.0 * std::f32::consts::PI * 140.0);
    let dt = 1.0 / sample_rate as f32;
    let alpha = rc / (rc + dt);
    let gain = 10.0_f32.powf(-2.0 / 20.0);

    let mut out = Vec::with_capacity(samples.len());
    let mut prev_x = samples[0];
    let mut prev_y = 0.0_f32;
    for &x in samples {
        let y = alpha * (prev_y + x - prev_x);
        out.push((y * gain).clamp(-1.0, 1.0));
        prev_x = x;
        prev_y = y;
    }
    out
}

/// Apply asymmetric raised-cosine fade-in (`fade_in_ms`) and fade-out (`fade_out_ms`) ramps so
/// clip attacks stay crisp while trailing consonants and breath tails decay naturally.
pub fn apply_asymmetric_cosine_fades(
    samples: &mut [f32],
    sample_rate: u32,
    fade_in_ms: u32,
    fade_out_ms: u32,
) {
    if samples.is_empty() || sample_rate == 0 {
        return;
    }
    let in_len =
        (((sample_rate as u64 * fade_in_ms as u64) / 1000) as usize).min(samples.len() / 4);
    let out_len =
        (((sample_rate as u64 * fade_out_ms as u64) / 1000) as usize).min(samples.len() / 3);
    if in_len > 1 {
        for (i, s) in samples.iter_mut().take(in_len).enumerate() {
            let t = i as f32 / (in_len - 1) as f32;
            *s *= 0.5 * (1.0 - (std::f32::consts::PI * t).cos());
        }
    }
    if out_len > 1 {
        let len = samples.len();
        for i in 0..out_len {
            let t = i as f32 / (out_len - 1) as f32;
            samples[len - out_len + i] *= 0.5 * (1.0 + (std::f32::consts::PI * t).cos());
        }
    }
}

/// Trim outer dead silence below `threshold_db` with independent head/tail padding so quiet
/// trailing consonants (`-s`, `-r`, `-t`, `-le`) and natural breath decay are never clipped.
pub fn trim_silence_asymmetric(
    samples: &[f32],
    sample_rate: u32,
    threshold_db: f32,
    head_pad_ms: u32,
    tail_pad_ms: u32,
) -> Vec<f32> {
    if samples.is_empty() || sample_rate == 0 {
        return Vec::new();
    }
    let threshold = 10.0_f32.powf(threshold_db / 20.0);
    let head_pad = ((sample_rate as u64 * head_pad_ms as u64) / 1000) as usize;
    let tail_pad = ((sample_rate as u64 * tail_pad_ms as u64) / 1000) as usize;
    let first = samples.iter().position(|&s| s.abs() >= threshold);
    let last = samples.iter().rposition(|&s| s.abs() >= threshold);
    match (first, last) {
        (Some(f), Some(l)) if f <= l => {
            let start = f.saturating_sub(head_pad);
            let end = (l + 1 + tail_pad).min(samples.len());
            samples[start..end].to_vec()
        }
        _ => Vec::new(),
    }
}

fn apply_biquad_lpf(samples: &mut [f32], sample_rate: u32, fc: f32, q: f32) {
    let w0 = 2.0 * std::f32::consts::PI * fc / sample_rate as f32;
    let cos_w0 = w0.cos();
    let alpha = w0.sin() / (2.0 * q);
    let a0 = 1.0 + alpha;
    let b0 = ((1.0 - cos_w0) * 0.5) / a0;
    let b1 = (1.0 - cos_w0) / a0;
    let b2 = b0;
    let a1 = (-2.0 * cos_w0) / a0;
    let a2 = (1.0 - alpha) / a0;

    let mut x1 = samples[0];
    let mut x2 = samples[0];
    let mut y1 = samples[0];
    let mut y2 = samples[0];
    for s in samples.iter_mut() {
        let x0 = *s;
        let y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
        *s = y0.clamp(-1.0, 1.0);
        x2 = x1;
        x1 = x0;
        y2 = y1;
        y1 = y0;
    }
}

/// Apply a transparent 4th-order Butterworth low-pass filter (`-24 dB/oct`, two cascaded biquads
/// at `cutoff_hz`, e.g. `8_400 Hz`) to remove high-frequency 12Hz neural vocoder fizz (`> 8.5 kHz`)
/// while keeping French vocal formants and crisp consonants (`80 Hz – 7.5 kHz`) maximally flat.
pub fn apply_vocoder_defizz_lpf(samples: &mut [f32], sample_rate: u32, cutoff_hz: f32) {
    if samples.len() < 4 || sample_rate == 0 {
        return;
    }
    let nyquist = sample_rate as f32 * 0.5;
    let fc = cutoff_hz.clamp(2_000.0, nyquist * 0.92);
    // Exact 4th-order Butterworth pole Q factors: 1/(2 cos(pi/8)) and 1/(2 cos(3*pi/8))
    apply_biquad_lpf(samples, sample_rate, fc, 0.541_196_1);
    apply_biquad_lpf(samples, sample_rate, fc, 1.306_563);
}

/// Apply a studio Linkwitz-Riley 2nd-order (`LR2`) split-band dynamic de-esser (`split_hz`, e.g.
/// `3_900 Hz`, `threshold_db`, e.g. `-33.0 dBFS`, `max_atten_db`, e.g. `-7.5 dB`).
///
/// Uses an exact magnitude-flat bilinear `LR2` crossover (`low - g_high * high`) paired with a
/// dual-criteria RMS sidechain (both absolute sibilance level `> threshold_db` and spectral
/// dominance `sib_rms / full_rms > 0.35`). Vowels (`80 Hz – 3.5 kHz`) stay untouched while harsh
/// metallic neural-vocoder `/s/` spikes (`4–8.4 kHz`) are smoothly attenuated without lisping.
pub fn apply_split_band_deesser(
    samples: &mut [f32],
    sample_rate: u32,
    split_hz: f32,
    threshold_db: f32,
    max_atten_db: f32,
) {
    if samples.len() < 4 || sample_rate == 0 {
        return;
    }
    let sr = sample_rate as f32;
    let fc = split_hz.clamp(2_200.0, sr * 0.38);
    let k = (std::f32::consts::PI * fc / sr).tan();
    let norm = 1.0 / (1.0 + k);
    let lp_b0 = k * norm;
    let lp_b1 = lp_b0;
    let lp_a1 = (k - 1.0) * norm;
    let hp_b0 = norm;
    let hp_b1 = -norm;
    let hp_a1 = (k - 1.0) * norm;

    let full_att = (-1.0 / (0.002 * sr)).exp();
    let full_rel = (-1.0 / (0.025 * sr)).exp();
    let sib_att = (-1.0 / (0.0015 * sr)).exp();
    let sib_rel = (-1.0 / (0.018 * sr)).exp();
    let gain_att = (-1.0 / (0.0015 * sr)).exp();
    let gain_rel = (-1.0 / (0.030 * sr)).exp();
    let min_gain_db = max_atten_db.min(0.0);

    let mut lp1_x1 = 0.0f32;
    let mut lp1_y1 = 0.0f32;
    let mut lp2_x1 = 0.0f32;
    let mut lp2_y1 = 0.0f32;

    let mut hp1_x1 = 0.0f32;
    let mut hp1_y1 = 0.0f32;
    let mut hp2_x1 = 0.0f32;
    let mut hp2_y1 = 0.0f32;

    let mut full_sq = 0.0f32;
    let mut sib_sq = 0.0f32;
    let mut gain_db = 0.0f32;

    for s in samples.iter_mut() {
        let x = *s;

        // 2nd-order Linkwitz-Riley low band (two cascaded 1st-order bilinear LPFs)
        let lp1 = lp_b0 * x + lp_b1 * lp1_x1 - lp_a1 * lp1_y1;
        lp1_x1 = x;
        lp1_y1 = lp1;
        let low = lp_b0 * lp1 + lp_b1 * lp2_x1 - lp_a1 * lp2_y1;
        lp2_x1 = lp1;
        lp2_y1 = low;

        // 2nd-order Linkwitz-Riley high band (two cascaded 1st-order bilinear HPFs)
        let hp1 = hp_b0 * x + hp_b1 * hp1_x1 - hp_a1 * hp1_y1;
        hp1_x1 = x;
        hp1_y1 = hp1;
        let high = hp_b0 * hp1 + hp_b1 * hp2_x1 - hp_a1 * hp2_y1;
        hp2_x1 = hp1;
        hp2_y1 = high;

        let x2 = x * x;
        let f_c = if x2 > full_sq { full_att } else { full_rel };
        full_sq = f_c * full_sq + (1.0 - f_c) * x2;

        let h2 = high * high;
        let s_c = if h2 > sib_sq { sib_att } else { sib_rel };
        sib_sq = s_c * sib_sq + (1.0 - s_c) * h2;

        let full_rms = full_sq.sqrt();
        let sib_rms = sib_sq.sqrt();
        let sib_db = 20.0 * (sib_rms + 1e-9).log10();
        let sib_ratio = sib_rms / (full_rms + 1e-6);

        let ratio_weight = ((sib_ratio - 0.35) / 0.25).clamp(0.0, 1.0);
        let excess_db = (sib_db - threshold_db).max(0.0);
        let target_gain_db = if ratio_weight > 0.0 && excess_db > 0.0 {
            (-excess_db * 0.80 * ratio_weight).clamp(min_gain_db, 0.0)
        } else {
            0.0
        };

        let g_c = if target_gain_db < gain_db {
            gain_att
        } else {
            gain_rel
        };
        gain_db = g_c * gain_db + (1.0 - g_c) * target_gain_db;
        let g_high = 10.0_f32.powf(gain_db / 20.0);

        // `low - high` is all-pass unity magnitude for LR2; scaling `high` attenuates > split_hz only.
        *s = (low - g_high * high).clamp(-1.0, 1.0);
    }
}

/// Apply a smooth studio downward noise-floor expander (`threshold_db`, e.g. `-44 dBFS`,
/// `ratio`, e.g. `2.6`, `max_atten_db`, e.g. `-18 dB`) that leaves active speech 100% untouched
/// while gently pulling quiet vocoder pause hiss and faint intake grit down toward `-70 dBFS`
/// without clipping trailing consonants.
pub fn apply_soft_noise_expander(
    samples: &mut [f32],
    sample_rate: u32,
    threshold_db: f32,
    ratio: f32,
    max_atten_db: f32,
) {
    if samples.is_empty() || sample_rate == 0 {
        return;
    }
    let sr = sample_rate as f32;
    // Track amplitude envelope (`|x|`, not squared power) so `-24 dB` decay takes ~65 ms instead of ~360 ms.
    let env_attack = (-1.0 / (0.004 * sr)).exp();
    let env_release = (-1.0 / (0.022 * sr)).exp();
    let gain_attack = (-1.0 / (0.008 * sr)).exp();
    let gain_release = (-1.0 / (0.045 * sr)).exp();
    let hold_samples = (0.025 * sr).round() as usize;
    let slope = (ratio - 1.0).max(0.0);
    let min_gain_db = max_atten_db.min(0.0);

    let mut env_abs = 0.0f32;
    let mut gain_db = 0.0f32;
    let mut hold_left = 0usize;

    for s in samples.iter_mut() {
        let mag = s.abs();
        let coeff = if mag > env_abs {
            env_attack
        } else {
            env_release
        };
        env_abs = coeff * env_abs + (1.0 - coeff) * mag;
        let level_db = 20.0 * (env_abs + 1e-9).log10();

        let target_gain_db = if level_db >= threshold_db {
            hold_left = hold_samples;
            0.0
        } else if hold_left > 0 {
            hold_left -= 1;
            0.0
        } else {
            ((level_db - threshold_db) * slope).clamp(min_gain_db, 0.0)
        };

        let g_coeff = if target_gain_db > gain_db {
            gain_attack
        } else {
            gain_release
        };
        gain_db = g_coeff * gain_db + (1.0 - g_coeff) * target_gain_db;
        *s *= 10.0_f32.powf(gain_db / 20.0);
    }
}

/// Mix an ultra-subtle continuous warm low-passed room-tone bed (`level_db`, e.g. `-74 dBFS`)
/// across a stitched chapter so inter-block pauses never drop into `-120 dBFS` digital vacuum
/// while remaining completely free of audible analog tape hiss.
pub fn mix_studio_room_tone(samples: &mut [f32], level_db: f32) {
    if samples.is_empty() {
        return;
    }
    let mut state: u32 = 0xA0D1_0B00;
    let mut b0 = 0.0f32;
    let mut b1 = 0.0f32;
    let mut b2 = 0.0f32;
    let mut lp = 0.0f32;
    let mut bed = Vec::with_capacity(samples.len());
    let mut sum_sq = 0.0f64;
    for _ in 0..samples.len() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        let w = ((state as f32) / (u32::MAX as f32)) * 2.0 - 1.0;
        b0 = 0.996 * b0 + w * 0.032;
        b1 = 0.980 * b1 + w * 0.040;
        b2 = 0.920 * b2 + w * 0.055;
        // Steep warm studio air rolloff (~280 Hz @ 24 kHz) -> zero audible HF hiss!
        lp = 0.93 * lp + 0.07 * (b0 + b1 + b2);
        sum_sq += (lp as f64) * (lp as f64);
        bed.push(lp);
    }
    let rms = (sum_sq / samples.len() as f64).sqrt().max(1e-9);
    let target = 10.0_f64.powf(level_db as f64 / 20.0);
    let gain = (target / rms) as f32;
    for (s, r) in samples.iter_mut().zip(bed.iter()) {
        *s = (*s + *r * gain).clamp(-1.0, 1.0);
    }
}

/// Apply short linear fade-in / fade-out ramps (`fade_ms`) to prevent boundary clicks.
pub fn apply_edge_fades(samples: &mut [f32], sample_rate: u32, fade_ms: u32) {
    if samples.is_empty() || sample_rate == 0 || fade_ms == 0 {
        return;
    }
    let fade_len = (((sample_rate as u64 * fade_ms as u64) / 1000) as usize).min(samples.len() / 2);
    if fade_len == 0 {
        return;
    }
    for (i, sample) in samples.iter_mut().take(fade_len).enumerate() {
        let g = (i as f32 + 1.0) / fade_len as f32;
        *sample *= g;
    }
    let len = samples.len();
    for i in 0..fade_len {
        let g = (i as f32 + 1.0) / fade_len as f32;
        samples[len - 1 - i] *= g;
    }
}

/// Pitch-preserving pure-Rust WSOLA (Waveform Similarity Overlap-Add, Verhelst & Roelands 1993)
/// speech time-scaler.
///
/// `rate_factor > 1.0` speaks faster (shorter output); `rate_factor < 1.0` speaks slower (longer
/// output). Designed for clean `±15%` rhythm conditioning on ICL reference anchors (leaving the
/// final neural vocoder output 100% DSP-free) or subtle post-render micro-locking.
pub fn time_scale_wsola(samples: &[f32], sample_rate: u32, rate_factor: f32) -> Vec<f32> {
    if samples.is_empty() || sample_rate == 0 {
        return Vec::new();
    }
    let rate = rate_factor.clamp(0.65, 1.50);
    if (rate - 1.0).abs() < 0.015 {
        return samples.to_vec();
    }

    // 32 ms Hann window (even length), 50% synthesis overlap, ±8 ms similarity search
    let mut win_len = ((sample_rate as f32 * 0.032).round() as usize).max(64);
    if !win_len.is_multiple_of(2) {
        win_len += 1;
    }
    let hs = win_len / 2;
    let delta = ((sample_rate as f32 * 0.008).round() as usize).max(16);
    if samples.len() <= win_len + delta + hs {
        return samples.to_vec();
    }

    let hann: Vec<f32> = (0..win_len)
        .map(|i| {
            let phase = 2.0 * std::f32::consts::PI * (i as f32) / (win_len as f32);
            0.5 * (1.0 - phase.cos())
        })
        .collect();

    let target_len = ((samples.len() as f64) / (rate as f64)).round() as usize;
    let mut out = vec![0.0f32; target_len + win_len];
    let mut norm = vec![0.0f32; target_len + win_len];

    // Place first frame directly at offset 0
    for i in 0..win_len {
        out[i] += samples[i] * hann[i];
        norm[i] += hann[i];
    }

    let mut prev_pos: usize = 0;
    let mut out_pos: usize = hs;
    let max_start = samples.len() - win_len;

    while out_pos < target_len {
        let nom_pos = ((out_pos as f64) * (rate as f64)).round() as usize;
        if nom_pos >= max_start {
            break;
        }

        // Natural continuation of previous placed frame in the source waveform
        let nat_start = (prev_pos + hs).min(max_start);
        let nat_slice = &samples[nat_start..nat_start + win_len];
        let nat_energy: f32 = nat_slice.iter().map(|&x| x * x).sum();

        let search_lo = nom_pos.saturating_sub(delta);
        let search_hi = (nom_pos + delta).min(max_start);

        let best_pos = if nat_energy < 1e-8 {
            nom_pos
        } else {
            // Coarse step-2 search followed by ±2 sample local refinement
            let mut best_p = nom_pos;
            let mut best_corr = f32::NEG_INFINITY;
            let mut p = search_lo;
            while p <= search_hi {
                let c = normalized_xcorr(&samples[p..p + win_len], nat_slice, nat_energy);
                if c > best_corr {
                    best_corr = c;
                    best_p = p;
                }
                p += 2;
            }
            let fine_lo = best_p.saturating_sub(2).max(search_lo);
            let fine_hi = (best_p + 2).min(search_hi);
            for fp in fine_lo..=fine_hi {
                let c = normalized_xcorr(&samples[fp..fp + win_len], nat_slice, nat_energy);
                if c > best_corr {
                    best_corr = c;
                    best_p = fp;
                }
            }
            best_p
        };

        for i in 0..win_len {
            out[out_pos + i] += samples[best_pos + i] * hann[i];
            norm[out_pos + i] += hann[i];
        }

        prev_pos = best_pos;
        out_pos += hs;
    }

    out.truncate(target_len);
    for (s, &w) in out.iter_mut().zip(norm.iter()) {
        if w > 1e-4 {
            *s = (*s / w).clamp(-1.0, 1.0);
        }
    }
    out
}

#[inline]
fn normalized_xcorr(a: &[f32], b: &[f32], b_energy: f32) -> f32 {
    let mut dot = 0.0f32;
    let mut a_energy = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        a_energy += x * x;
    }
    let denom = (a_energy * b_energy).sqrt();
    if denom < 1e-8 {
        0.0
    } else {
        dot / denom
    }
}

/// One mastered clause ready for timeline stitching.
#[derive(Debug, Clone)]
pub struct StitchedClause {
    pub samples: Vec<f32>,
    pub pause_before_ms: u32,
    pub pause_after_ms: u32,
    pub segment_kind: SegmentKind,
}

/// Master and stitch a sequence of clause waveforms at `sample_rate` with calibrated silences.
pub fn stitch_clauses(clauses: &[StitchedClause], sample_rate: u32) -> AudioBuffer {
    let mut out = Vec::new();
    for clause in clauses {
        let pre_zeros = ((sample_rate as u64 * clause.pause_before_ms as u64) / 1000) as usize;
        out.resize(out.len() + pre_zeros, 0.0);

        let trimmed = trim_silence(&clause.samples, sample_rate, -42.0, 35);
        let mut mastered = normalize_rms_db(&trimmed, -20.0, -1.0);
        if clause.segment_kind == SegmentKind::InternalMonologue {
            mastered = apply_internal_monologue_fx(&mastered, sample_rate);
        }
        apply_edge_fades(&mut mastered, sample_rate, 6);
        out.extend_from_slice(&mastered);

        let post_zeros = ((sample_rate as u64 * clause.pause_after_ms as u64) / 1000) as usize;
        out.resize(out.len() + post_zeros, 0.0);
    }
    AudioBuffer::new(out, sample_rate)
}

/// Pure-Rust **"La Boîte"** parenthetical aside DSP (`0 Python`, `0 VRAM`).
///
/// Gives an incidental aside (e.g. `"— il avait laissé tomber son chapeau dans le trou —"`)
/// the subtle narrative box used by pro audiobook actors:
/// - slightly brisker conversational cadence (`1.045x` WSOLA time-scale),
/// - gentle `-1.8 dB` intimacy dip,
/// - light `165 Hz` 1-pole HPF (reduces chest resonance) + soft `5.8 kHz` warmth roll-off.
pub fn apply_parenthetical_aside_fx(samples: &[f32], sample_rate: u32) -> Vec<f32> {
    if samples.is_empty() || sample_rate == 0 {
        return Vec::new();
    }
    let scaled = time_scale_wsola(samples, sample_rate, 1.045);
    let dt = 1.0 / sample_rate as f32;

    // Gentle 165 Hz 1-pole HPF
    let rc_hp = 1.0 / (2.0 * std::f32::consts::PI * 165.0);
    let alpha_hp = rc_hp / (rc_hp + dt);

    // Gentle 5.8 kHz 1-pole LPF (soft warmth, keeps sibilants non-harsh in the aside)
    let rc_lp = 1.0 / (2.0 * std::f32::consts::PI * 5_800.0);
    let alpha_lp = dt / (rc_lp + dt);

    let gain = 10.0_f32.powf(-1.8 / 20.0);
    let mut out = Vec::with_capacity(scaled.len());
    let mut prev_x = scaled[0];
    let mut prev_hp = 0.0_f32;
    let mut prev_lp = 0.0_f32;

    for &x in &scaled {
        let hp = alpha_hp * (prev_hp + x - prev_x);
        prev_x = x;
        prev_hp = hp;
        let lp = prev_lp + alpha_lp * (hp - prev_lp);
        prev_lp = lp;
        out.push((lp * gain).clamp(-1.0, 1.0));
    }
    out
}

fn find_quietest_valley(
    samples: &[f32],
    sample_rate: u32,
    center: usize,
    search_radius: usize,
) -> usize {
    let win = (((sample_rate as u64) * 25) / 1000).max(32) as usize;
    if samples.len() <= win {
        return center.min(samples.len());
    }
    let lo = center.saturating_sub(search_radius);
    let hi = (center + search_radius).min(samples.len() - win);
    if lo >= hi {
        return center.min(samples.len());
    }
    let step = (win / 4).max(16);
    let mut best_pos = center.clamp(lo, hi);
    let mut best_energy = f64::INFINITY;
    let mut pos = lo;
    while pos <= hi {
        let e: f64 = samples[pos..pos + win]
            .iter()
            .map(|&s| (s as f64) * (s as f64))
            .sum();
        if e < best_energy {
            best_energy = e;
            best_pos = pos + win / 2;
        }
        pos += step;
    }
    best_pos
}

/// Detect abrupt neural EOS endings — including clips where the 12 Hz codec padded 40–80 ms of
/// dead digital zeros right after a sharp syllable cut — and synthesize a natural acoustic release
/// tail so stitched inter-block pauses never sound like harsh digital cuts:
/// - **Natural gradual endings** (real speech decays smoothly over `>= 75 ms` from `-44 dBFS` down
///   to `-56 dBFS`): applies only a gentle `35 ms` cosine taper without extending.
/// - **Abrupt unvoiced fricative endings (`ZCR > 0.24`, e.g. `/s, f, ʃ, ʁ/`)**: strips any dead
///   trailing zeros after the cut and extends the final `32 ms` fricative air texture over `150 ms`
///   with an exponential decay envelope (`τ = 48 ms`).
/// - **Abrupt voiced / syllabic endings (`ZCR <= 0.24`, e.g. French mute `-e` in `effroyable`,
///   `monde`, `thane`)**: strips dead trailing zeros and synthesizes a `195 ms` warm damped
///   `2.2 kHz` vocal/room release (`τ = 62 ms`, 2-tap early reflection) crossfaded over the last
///   `20 ms` of the final syllable.
///
/// Returns `true` if an adaptive decay tail was appended (the caller should NOT fade-cut back into
/// the preceding speech).
pub fn apply_adaptive_eos_tail_decay(samples: &mut Vec<f32>, sample_rate: u32) -> bool {
    if samples.len() < 128 || sample_rate == 0 {
        return false;
    }
    let active_thr = 10.0_f32.powf(-38.0 / 20.0);
    let quiet_thr = 10.0_f32.powf(-56.0 / 20.0);
    let Some(active_end) = samples.iter().rposition(|&s| s.abs() >= active_thr) else {
        return false;
    };
    let quiet_end = samples
        .iter()
        .rposition(|&s| s.abs() >= quiet_thr)
        .unwrap_or(active_end);
    let natural_decay_ms =
        ((quiet_end.saturating_sub(active_end) as u64) * 1000) / sample_rate as u64;
    let remaining_ms =
        ((samples.len().saturating_sub(active_end + 1) as u64) * 1000) / sample_rate as u64;

    // Only skip extension when real audio genuinely decayed softly over >= 55 ms (-38 -> -56 dBFS)!
    if natural_decay_ms >= 55 && remaining_ms >= 65 {
        let fade_len =
            (((sample_rate as u64) * 35) / 1000).min((samples.len() / 4) as u64) as usize;
        if fade_len > 1 {
            let n = samples.len();
            for i in 0..fade_len {
                let t = i as f32 / (fade_len - 1) as f32;
                samples[n - fade_len + i] *= 0.5 * (1.0 + (std::f32::consts::PI * t).cos());
            }
        }
        return false;
    }

    // Strip any dead digital-zero codec padding after the abrupt speech cutoff so the decay tail
    // attaches directly to the real final syllable/consonant.
    let pad_keep = (((sample_rate as u64) * 8) / 1000) as usize;
    let cut_len = (active_end + 1 + pad_keep).min(samples.len());
    if cut_len >= 128 {
        samples.truncate(cut_len);
    }

    let tail_win = (((sample_rate as u64) * 40) / 1000)
        .max(64)
        .min(samples.len() as u64) as usize;
    let tail = &samples[samples.len() - tail_win..];

    // Classify ending as unvoiced fricative vs voiced/resonant via zero-crossing rate.
    let mut crossings = 0usize;
    for w in tail.windows(2) {
        if (w[0] < 0.0 && w[1] >= 0.0) || (w[0] >= 0.0 && w[1] < 0.0) {
            crossings += 1;
        }
    }
    let zcr = crossings as f32 / (tail.len().saturating_sub(1).max(1)) as f32;

    if zcr > 0.24 {
        // Unvoiced fricative tail: keep release short & natural (55 ms, tau=16 ms) with gentle
        // 4.8 kHz air roll-off so final `/s, f, ʃ/` fades cleanly into room tone without sounding
        // artificially stretched or hissy.
        let grain_len = (((sample_rate as u64) * 18) / 1000)
            .max(48)
            .min(samples.len() as u64) as usize;
        let hop = (grain_len / 2).max(16);
        let ext_len = (((sample_rate as u64) * 55) / 1000).max(grain_len as u64) as usize;
        let xfade_len = (((sample_rate as u64) * 10) / 1000).min((grain_len / 2) as u64) as usize;
        let tau = (sample_rate as f32) * 0.016;

        let grain: Vec<f32> = samples[samples.len() - grain_len..].to_vec();
        let hann: Vec<f32> = (0..grain_len)
            .map(|i| {
                let p = 2.0 * std::f32::consts::PI * i as f32 / (grain_len - 1).max(1) as f32;
                0.5 * (1.0 - p.cos())
            })
            .collect();

        let mut ext = vec![0.0f32; ext_len + grain_len];
        let mut norm = vec![0.0f32; ext_len + grain_len];
        let mut pos = 0usize;
        let mut step_idx = 0usize;
        while pos < ext_len {
            // Alternate forward/reversed grain to suppress periodic comb ringing on unvoiced air.
            let rev = step_idx % 2 == 1;
            for i in 0..grain_len {
                let src = if rev {
                    grain[grain_len - 1 - i]
                } else {
                    grain[i]
                };
                ext[pos + i] += src * hann[i];
                norm[pos + i] += hann[i];
            }
            pos += hop;
            step_idx += 1;
        }
        ext.truncate(ext_len);
        // 1-pole 4.8 kHz low-pass air roll-off so the fading sibilant softens naturally like room air
        let dt = 1.0 / sample_rate as f32;
        let rc = 1.0 / (2.0 * std::f32::consts::PI * 4_800.0);
        let lp_alpha = dt / (rc + dt);
        let mut lp_state = 0.0f32;
        for (i, s) in ext.iter_mut().enumerate() {
            let w = norm[i].max(0.25);
            let env = (-(i as f32) / tau).exp();
            let t = i as f32 / (ext_len - 1).max(1) as f32;
            let end_taper = if t > 0.65 {
                let u = (t - 0.65) / 0.35;
                0.5 * (1.0 + (std::f32::consts::PI * u).cos())
            } else {
                1.0
            };
            let raw = (*s / w) * env * end_taper;
            lp_state += lp_alpha * (raw - lp_state);
            *s = lp_state;
        }

        // Crossfade smoothly across the last `xfade_len` samples of the clip.
        let n = samples.len();
        for i in 0..xfade_len.min(ext.len()) {
            let t = i as f32 / xfade_len.max(1) as f32;
            let a = (0.5 * std::f32::consts::PI * t).cos();
            let b = (0.5 * std::f32::consts::PI * t).sin();
            samples[n - xfade_len + i] = samples[n - xfade_len + i] * a + ext[i] * b;
        }
        if ext.len() > xfade_len {
            samples.extend_from_slice(&ext[xfade_len..]);
        }
    } else {
        // Voiced / syllabic ending: warm 195 ms damped vocal/room release (2.2 kHz LPF + 2-tap early reflection).
        let seed_len = (((sample_rate as u64) * 60) / 1000)
            .max(64)
            .min(samples.len() as u64) as usize;
        let ext_len = (((sample_rate as u64) * 195) / 1000).max(128) as usize;
        let xfade_len = (((sample_rate as u64) * 20) / 1000).min((seed_len / 2) as u64) as usize;
        let seed = &samples[samples.len() - seed_len..];

        // 1-pole 2.2 kHz low-pass + gentle 2-tap early room reflection (11 ms & 19 ms)
        let dt = 1.0 / sample_rate as f32;
        let rc = 1.0 / (2.0 * std::f32::consts::PI * 2_200.0);
        let alpha = dt / (rc + dt);
        let tap1 = (((sample_rate as u64) * 11) / 1000).max(8) as usize;
        let tap2 = (((sample_rate as u64) * 19) / 1000).max(16) as usize;
        let tau = (sample_rate as f32) * 0.062;

        let mut buf = vec![0.0f32; ext_len];
        let mut lp = 0.0f32;
        for i in 0..ext_len {
            // Mirror-index the final 60 ms seed smoothly without step discontinuities
            let period = (seed_len - 1).max(1);
            let cycle = i / period;
            let rem = i % period;
            let idx = if cycle.is_multiple_of(2) {
                period - rem
            } else {
                rem
            };
            let drive = if i < seed_len {
                seed[idx] * (1.0 - (i as f32 / seed_len as f32) * 0.45)
            } else {
                0.0
            };
            let fb1 = if i >= tap1 { buf[i - tap1] * 0.48 } else { 0.0 };
            let fb2 = if i >= tap2 { buf[i - tap2] * 0.36 } else { 0.0 };
            let raw = drive * 0.42 + fb1 + fb2;
            lp += alpha * (raw - lp);
            buf[i] = lp;
        }

        // Apply exponential room decay + final cosine zero-taper
        for (i, s) in buf.iter_mut().enumerate() {
            let env = (-(i as f32) / tau).exp();
            let t = i as f32 / (ext_len - 1).max(1) as f32;
            let end_taper = if t > 0.75 {
                let u = (t - 0.75) / 0.25;
                0.5 * (1.0 + (std::f32::consts::PI * u).cos())
            } else {
                1.0
            };
            *s = (*s * env * end_taper).clamp(-1.0, 1.0);
        }

        // Crossfade over the final `xfade_len` samples so speech glides smoothly into room decay
        let n = samples.len();
        for i in 0..xfade_len.min(buf.len()) {
            let t = i as f32 / xfade_len.max(1) as f32;
            let a = 0.5 * (1.0 + (std::f32::consts::PI * t).cos());
            samples[n - xfade_len + i] = samples[n - xfade_len + i] * a + buf[i];
        }
        if buf.len() > xfade_len {
            samples.extend_from_slice(&buf[xfade_len..]);
        }
    }

    true
}

/// Single-pass pure-Rust anchor conditioning combining WSOLA pace scaling (`pace_factor`) and
/// optional pitch shifting (`semitones`, `±4.0` max) via ONE WSOLA pass + 4-point Catmull-Rom
/// cubic resampling.
///
/// Combining both transformations avoids double-WSOLA phase smearing and high-frequency grain loss
/// when a character voice shifts both cadence (`0.94x`/`1.06x`) and pitch on an ICL anchor.
pub fn condition_anchor_pace_and_pitch(
    samples: &[f32],
    sample_rate: u32,
    pace_factor: f32,
    semitones: f32,
) -> Vec<f32> {
    if samples.len() < 256 || sample_rate == 0 {
        return samples.to_vec();
    }
    let pace = pace_factor.clamp(0.75, 1.35);
    let need_pace = (pace - 1.0).abs() >= 0.015;
    let need_pitch = semitones.abs() >= 0.15;

    if !need_pace && !need_pitch {
        return samples.to_vec();
    }
    if !need_pitch {
        return time_scale_wsola(samples, sample_rate, pace);
    }

    let clamped_st = semitones.clamp(-4.0, 4.0);
    let pitch_ratio = 2.0_f32.powf(clamped_st / 12.0);
    // Single WSOLA pass at combined rate `pace / pitch_ratio`, followed by resampling at
    // `pitch_ratio`, yields exact target duration `len / pace` and pitch shifted by `clamped_st`.
    let wsola_rate = (pace / pitch_ratio).clamp(0.65, 1.50);
    let stretched = time_scale_wsola(samples, sample_rate, wsola_rate);
    if stretched.len() < 8 {
        return samples.to_vec();
    }

    let out_len = ((samples.len() as f64) / (pace as f64)).round().max(1.0) as usize;
    let max_idx = (stretched.len() - 1) as isize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = (i as f64) * (pitch_ratio as f64);
        let i0 = pos.floor() as isize;
        let t = (pos - i0 as f64) as f32;
        let sample_at = |idx: isize| -> f32 { stretched[idx.clamp(0, max_idx) as usize] };
        let p0 = sample_at(i0 - 1);
        let p1 = sample_at(i0);
        let p2 = sample_at(i0 + 1);
        let p3 = sample_at(i0 + 2);
        let t2 = t * t;
        let t3 = t2 * t;
        let v = 0.5
            * ((2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3);
        out.push(v.clamp(-1.0, 1.0));
    }
    out
}

/// Pure-Rust anchor-side pitch shift (`±4.0` semitones max) via WSOLA time-scaling followed by
/// 4-point Catmull-Rom cubic resampling back to the original duration.
///
/// Intended strictly for conditioning cached ICL reference anchors per character (never applied to
/// final synthesized output speech) so Qwen3-TTS generates distinct character voices 100% neurally.
pub fn pitch_shift_anchor_semitones(samples: &[f32], sample_rate: u32, semitones: f32) -> Vec<f32> {
    condition_anchor_pace_and_pitch(samples, sample_rate, 1.0, semitones)
}

fn crossfade_join(left: &[f32], right: &[f32], xfade_samples: usize) -> Vec<f32> {
    let xf = xfade_samples.min(left.len() / 2).min(right.len() / 2);
    if xf < 4 {
        let mut out = Vec::with_capacity(left.len() + right.len());
        out.extend_from_slice(left);
        out.extend_from_slice(right);
        return out;
    }
    let mut out = Vec::with_capacity(left.len() + right.len() - xf);
    out.extend_from_slice(&left[..left.len() - xf]);
    for i in 0..xf {
        let t = i as f32 / (xf - 1) as f32;
        let w_out = 0.5 * (1.0 + (std::f32::consts::PI * t).cos());
        let w_in = 1.0 - w_out;
        let s = left[left.len() - xf + i] * w_out + right[i] * w_in;
        out.push(s.clamp(-1.0, 1.0));
    }
    out.extend_from_slice(&right[xf..]);
    out
}

/// Apply **"La Boîte"** ([`apply_parenthetical_aside_fx`]) cleanly to an interior parenthetical
/// span inside a rendered narration block without breaking neural prosodic continuity.
///
/// Maps `[start_ratio, end_ratio]` (character-proportional bounds of the aside) into sample space,
/// snaps both boundaries to the quietest 25 ms acoustic valleys within `±12%` of the clip duration
/// (the natural pauses produced by `— ... —` or `(...)`), transforms the interior window, and
/// rejoins with 30 ms raised-cosine crossfades.
pub fn apply_parenthetical_aside_window(
    samples: &[f32],
    sample_rate: u32,
    start_ratio: f32,
    end_ratio: f32,
) -> Vec<f32> {
    if samples.len() < sample_rate as usize
        || sample_rate == 0
        || !(0.05..0.95).contains(&start_ratio)
        || !(0.10..=0.98).contains(&end_ratio)
        || (end_ratio - start_ratio) < 0.08
    {
        return samples.to_vec();
    }

    let n = samples.len();
    let radius = ((n as f32) * 0.12).round() as usize;
    let raw_s = ((n as f32) * start_ratio).round() as usize;
    let raw_e = ((n as f32) * end_ratio).round() as usize;

    let s_idx = find_quietest_valley(samples, sample_rate, raw_s, radius);
    let e_idx = find_quietest_valley(samples, sample_rate, raw_e, radius);

    // Require at least 0.35s inside the aside window so tiny spans stay safe.
    let min_aside = ((sample_rate as u64 * 350) / 1000) as usize;
    if e_idx <= s_idx + min_aside || e_idx >= n {
        return samples.to_vec();
    }

    let mid = apply_parenthetical_aside_fx(&samples[s_idx..e_idx], sample_rate);
    let xfade = ((sample_rate as u64 * 30) / 1000) as usize;
    let left_mid = crossfade_join(&samples[..s_idx], &mid, xfade);
    crossfade_join(&left_mid, &samples[e_idx..], xfade)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trim_silence_preserves_signal_and_padding() {
        let sr = 24_000;
        let mut buf = vec![0.0f32; 2400]; // 100ms silence
        buf.extend(vec![0.5f32; 2400]); // 100ms tone
        buf.extend(vec![0.0f32; 2400]); // 100ms silence

        let trimmed = trim_silence(&buf, sr, -40.0, 10);
        // 10ms pad = 240 samples each side -> 2400 + 480 = 2880 samples
        assert_eq!(trimmed.len(), 2880);
    }

    #[test]
    fn normalize_rms_respects_ceiling() {
        let samples = vec![0.05f32; 1000];
        let norm = normalize_rms_db(&samples, -20.0, -1.0);
        let max_abs = norm.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        assert!(max_abs > 0.09 && max_abs <= 0.90);
    }

    #[test]
    fn stitch_clauses_inserts_exact_pauses() {
        let sr = 24_000;
        let clauses = vec![
            StitchedClause {
                samples: vec![0.2f32; 2400],
                pause_before_ms: 100,
                pause_after_ms: 250,
                segment_kind: SegmentKind::Narration,
            },
            StitchedClause {
                samples: vec![0.2f32; 2400],
                pause_before_ms: 50,
                pause_after_ms: 100,
                segment_kind: SegmentKind::InternalMonologue,
            },
        ];
        let stitched = stitch_clauses(&clauses, sr);
        // Total samples = (100+100+250 + 50+100+100)ms * 24 = 700ms * 24 = 16800
        assert_eq!(stitched.len(), 16_800);
        assert_eq!(stitched.sample_rate, sr);
    }

    #[test]
    fn wsola_scales_duration_and_preserves_energy_for_slow_and_fast() {
        let sr = 24_000u32;
        let dur_s = 1.0f32;
        let n = (sr as f32 * dur_s) as usize;
        // 120 Hz harmonic speech-like test signal
        let signal: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f32 / sr as f32;
                0.25 * (2.0 * std::f32::consts::PI * 120.0 * t).sin()
                    + 0.12 * (2.0 * std::f32::consts::PI * 240.0 * t).sin()
            })
            .collect();

        let slower = time_scale_wsola(&signal, sr, 0.86);
        let expected_slow = (n as f32 / 0.86) as usize;
        assert!(
            (slower.len() as isize - expected_slow as isize).abs() < 64,
            "slower len {} vs expected {}",
            slower.len(),
            expected_slow
        );
        assert!(slower.iter().all(|s| s.is_finite()));

        let faster = time_scale_wsola(&signal, sr, 1.14);
        let expected_fast = (n as f32 / 1.14) as usize;
        assert!(
            (faster.len() as isize - expected_fast as isize).abs() < 64,
            "faster len {} vs expected {}",
            faster.len(),
            expected_fast
        );
        let orig_rms = (signal.iter().map(|s| s * s).sum::<f32>() / signal.len() as f32).sqrt();
        let fast_rms = (faster.iter().map(|s| s * s).sum::<f32>() / faster.len() as f32).sqrt();
        assert!(
            (fast_rms - orig_rms).abs() / orig_rms < 0.15,
            "RMS drifted too much: orig={orig_rms:.4} fast={fast_rms:.4}"
        );
    }

    #[test]
    fn vocoder_defizz_lpf_preserves_voice_and_attenuates_10khz_hiss() {
        let sr = 24_000u32;
        let n = 4_800usize;
        let mut voice: Vec<f32> = (0..n)
            .map(|i| 0.25 * (2.0 * std::f32::consts::PI * 400.0 * i as f32 / sr as f32).sin())
            .collect();
        let mut hiss: Vec<f32> = (0..n)
            .map(|i| 0.25 * (2.0 * std::f32::consts::PI * 10_500.0 * i as f32 / sr as f32).sin())
            .collect();
        let rms = |xs: &[f32]| (xs.iter().map(|s| s * s).sum::<f32>() / xs.len() as f32).sqrt();
        let v_before = rms(&voice);
        let h_before = rms(&hiss);

        apply_vocoder_defizz_lpf(&mut voice, sr, 8_400.0);
        apply_vocoder_defizz_lpf(&mut hiss, sr, 8_400.0);

        assert!(rms(&voice) / v_before > 0.97, "400 Hz voice must stay flat");
        assert!(
            rms(&hiss) / h_before < 0.45,
            "10.5 kHz vocoder fizz must be strongly attenuated"
        );
    }

    #[test]
    fn split_band_deesser_preserves_vowels_and_tames_harsh_6500hz_sibilance() {
        let sr = 24_000u32;
        let n = 4_800usize;
        // 300 Hz baritone vowel at -16 dBFS (amp ~0.22)
        let mut vowel: Vec<f32> = (0..n)
            .map(|i| 0.22 * (2.0 * std::f32::consts::PI * 300.0 * i as f32 / sr as f32).sin())
            .collect();
        // Harsh 6.5 kHz sibilant burst at -24 dBFS (amp ~0.09)
        let mut sib: Vec<f32> = (0..n)
            .map(|i| 0.09 * (2.0 * std::f32::consts::PI * 6_500.0 * i as f32 / sr as f32).sin())
            .collect();
        let rms = |xs: &[f32]| (xs.iter().map(|s| s * s).sum::<f32>() / xs.len() as f32).sqrt();
        let v_before = rms(&vowel[600..]);
        let s_before = rms(&sib[600..]);

        apply_split_band_deesser(&mut vowel, sr, 3_900.0, -33.0, -7.5);
        apply_split_band_deesser(&mut sib, sr, 3_900.0, -33.0, -7.5);

        let v_after = rms(&vowel[600..]);
        let s_after = rms(&sib[600..]);
        assert!(
            (v_after - v_before).abs() / v_before < 0.02,
            "300 Hz vowel must remain flat (before={v_before:.4}, after={v_after:.4})"
        );
        assert!(
            s_after < s_before * 0.65,
            "harsh 6.5 kHz sibilance must attenuate by >= 3.7 dB (before={s_before:.4}, after={s_after:.4})"
        );
    }

    #[test]
    fn soft_noise_expander_leaves_speech_intact_and_lowers_pause_hiss() {
        let sr = 24_000u32;
        let mut sig = vec![0.0f32; 24_000];
        // First 0.5s: active speech at ~-20 dBFS (amp 0.14)
        for (i, s) in sig.iter_mut().take(12_000).enumerate() {
            *s = 0.14 * (2.0 * std::f32::consts::PI * 220.0 * i as f32 / sr as f32).sin();
        }
        // Second 0.5s: quiet pause hiss at ~-52 dBFS (amp 0.0035)
        for (i, s) in sig.iter_mut().skip(12_000).enumerate() {
            *s = 0.0035 * (2.0 * std::f32::consts::PI * 3_500.0 * i as f32 / sr as f32).sin();
        }
        let rms = |xs: &[f32]| (xs.iter().map(|s| s * s).sum::<f32>() / xs.len() as f32).sqrt();
        let speech_before = rms(&sig[2_000..11_000]);
        let hiss_before = rms(&sig[18_000..23_000]);

        apply_soft_noise_expander(&mut sig, sr, -44.0, 2.6, -18.0);

        let speech_after = rms(&sig[2_000..11_000]);
        let hiss_after = rms(&sig[18_000..23_000]);
        assert!(
            (speech_after - speech_before).abs() / speech_before < 0.03,
            "active speech must stay untouched"
        );
        assert!(
            hiss_after < hiss_before * 0.35,
            "quiet pause hiss must drop by >= 9 dB (before={hiss_before:.5}, after={hiss_after:.5})"
        );
    }

    #[test]
    fn parenthetical_aside_window_dips_and_tightens_middle_span_at_valleys() {
        let sr = 24_000u32;
        let tone = |len: usize, amp: f32, hz: f32| -> Vec<f32> {
            (0..len)
                .map(|i| amp * (2.0 * std::f32::consts::PI * hz * i as f32 / sr as f32).sin())
                .collect()
        };
        // 1.0s prefix + 0.15s dash pause + 1.2s aside + 0.15s dash pause + 1.0s suffix = 3.5s
        let mut sig = Vec::new();
        sig.extend(tone(24_000, 0.25, 220.0));
        sig.extend(vec![0.0f32; 3_600]);
        sig.extend(tone(28_800, 0.25, 220.0));
        sig.extend(vec![0.0f32; 3_600]);
        sig.extend(tone(24_000, 0.25, 220.0));

        let out = apply_parenthetical_aside_window(&sig, sr, 0.30, 0.69);
        // Overall clip should be slightly shorter (~1.045x faster inside aside)
        assert!(
            out.len() < sig.len(),
            "aside window should tighten duration slightly (in={}, out={})",
            sig.len(),
            out.len()
        );
        let rms = |xs: &[f32]| (xs.iter().map(|s| s * s).sum::<f32>() / xs.len() as f32).sqrt();
        let prefix_rms = rms(&out[4_000..18_000]);
        let aside_rms = rms(&out[32_000..46_000]);
        assert!(
            aside_rms < prefix_rms * 0.88,
            "aside window must dip softly relative to narration (prefix={prefix_rms:.4}, aside={aside_rms:.4})"
        );
    }

    #[test]
    fn adaptive_eos_tail_decay_extends_abrupt_fricative_and_voiced_clips_only() {
        let sr = 24_000u32;
        // 1. Abrupt unvoiced fricative ending (high ZCR alternating noise at -24 dBFS)
        let mut fric: Vec<f32> = (0..12_000)
            .map(|i| {
                let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                0.08 * sign * ((i as f32 * 0.37).sin().abs() + 0.3)
            })
            .collect();
        let orig_len = fric.len();
        assert!(apply_adaptive_eos_tail_decay(&mut fric, sr));
        assert!(
            fric.len() > orig_len + 800 && fric.len() < orig_len + 1_800,
            "fricative tail must add short natural room release without over-stretching /s/ (got +{} samples)",
            fric.len() - orig_len
        );
        assert!(
            fric.last().unwrap().abs() < 1e-4,
            "extended tail must end at 0"
        );

        // 2. Abrupt voiced ending (120 Hz baritone vowel at -20 dBFS)
        let mut voiced: Vec<f32> = (0..12_000)
            .map(|i| 0.14 * (2.0 * std::f32::consts::PI * 120.0 * i as f32 / sr as f32).sin())
            .collect();
        assert!(apply_adaptive_eos_tail_decay(&mut voiced, sr));
        assert!(
            voiced.len() > orig_len + 2_500,
            "voiced tail must add room decay"
        );
        assert!(
            voiced.last().unwrap().abs() < 1e-4,
            "room decay must taper to 0"
        );

        // 3. Abrupt syllable cutoff padded by 60 ms of dead codec-frame zeros -> MUST STILL trigger!
        let mut zero_padded: Vec<f32> = (0..12_000)
            .map(|i| 0.14 * (2.0 * std::f32::consts::PI * 120.0 * i as f32 / sr as f32).sin())
            .collect();
        zero_padded.extend(vec![0.0f32; 1_440]); // 60 ms dead digital zeros
        assert!(
            apply_adaptive_eos_tail_decay(&mut zero_padded, sr),
            "abrupt cutoff followed by dead codec zeros must still receive tail decay"
        );
        assert!(zero_padded.len() > 12_000 + 3_000);

        // 4. Clip with genuine gradual 200 ms natural decay (-20 dB -> -65 dB) -> no extension!
        let mut natural = vec![0.14f32; 6_000];
        for i in 0..4_800 {
            let t = i as f32 / 4_800.0;
            let db = -20.0 - 45.0 * t;
            natural.push(10.0_f32.powf(db / 20.0));
        }
        let n_len = natural.len();
        assert!(!apply_adaptive_eos_tail_decay(&mut natural, sr));
        assert_eq!(natural.len(), n_len);
    }

    #[test]
    fn pitch_shift_anchor_preserves_duration_and_shifts_frequency() {
        let sr = 24_000u32;
        let f0 = 120.0f32;
        let sig: Vec<f32> = (0..24_000)
            .map(|i| 0.25 * (2.0 * std::f32::consts::PI * f0 * i as f32 / sr as f32).sin())
            .collect();
        let shifted = pitch_shift_anchor_semitones(&sig, sr, 2.0);
        assert_eq!(shifted.len(), sig.len());

        // Count zero crossings in steady middle region to verify ~+2 semitones (+12.2% freq)
        let zc =
            |xs: &[f32]| -> usize { xs.windows(2).filter(|w| w[0] < 0.0 && w[1] >= 0.0).count() };
        let z_orig = zc(&sig[4_000..20_000]) as f32;
        let z_shift = zc(&shifted[4_000..20_000]) as f32;
        let ratio = z_shift / z_orig;
        assert!(
            (ratio - 2.0_f32.powf(2.0 / 12.0)).abs() < 0.04,
            "expected +2 st freq ratio ~1.122, got {ratio:.3}"
        );

        // Single-pass combined pace + pitch conditioning scales duration and pitch together
        let combo = condition_anchor_pace_and_pitch(&sig, sr, 0.94, -1.5);
        let expected_len = (sig.len() as f32 / 0.94).round() as isize;
        assert!((combo.len() as isize - expected_len).abs() <= 4);
        assert!(combo.iter().all(|s| s.is_finite()));
    }
}
