//! Pure-Rust speech DSP primitives: WAV/raw-f32 loading, RMS dBFS, YIN F0 pitch tracking,
//! single-pole spectral tilt (whisper/breathiness cue), and robust median/MAD statistics.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use anyhow::{Context, Result};

/// Load raw little-endian 32-bit float mono PCM (e.g. `ffmpeg -f f32le -ac 1 -ar 16000`).
pub fn load_pcm_f32_le(path: &Path) -> Result<Vec<f32>> {
    let mut f = File::open(path)
        .with_context(|| format!("Failed to open raw f32le PCM file {}", path.display()))?;
    let meta = f.metadata()?;
    let byte_len = meta.len() as usize;
    if !byte_len.is_multiple_of(4) {
        anyhow::bail!(
            "Raw f32le PCM file {} has non-multiple-of-4 size ({byte_len} bytes)",
            path.display()
        );
    }
    let mut bytes = Vec::with_capacity(byte_len);
    f.read_to_end(&mut bytes)?;
    let mut out = Vec::with_capacity(byte_len / 4);
    for chunk in bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

/// Load a WAV file as mono `f32` samples in `[-1.0, 1.0]`, returning `(samples, sample_rate)`.
pub fn load_wav_mono_f32(path: &Path) -> Result<(Vec<f32>, u32)> {
    let mut reader = hound::WavReader::open(path)
        .with_context(|| format!("Failed to open WAV file {}", path.display()))?;
    let spec = reader.spec();
    let channels = spec.channels.max(1) as usize;

    let interleaved: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .collect::<std::result::Result<Vec<_>, _>>()
            .context("Failed reading float WAV samples")?,
        hound::SampleFormat::Int => {
            let max_val = ((1_i64 << (spec.bits_per_sample.saturating_sub(1))) as f32).max(1.0);
            reader
                .samples::<i32>()
                .map(|r| r.map(|v| (v as f32) / max_val))
                .collect::<std::result::Result<Vec<_>, _>>()
                .context("Failed reading integer WAV samples")?
        }
    };

    if channels == 1 {
        return Ok((interleaved, spec.sample_rate));
    }

    let mut mono = Vec::with_capacity(interleaved.len() / channels);
    for frame in interleaved.chunks_exact(channels) {
        let sum: f32 = frame.iter().copied().sum();
        mono.push(sum / channels as f32);
    }
    Ok((mono, spec.sample_rate))
}

/// Compute RMS energy in dBFS (floored at `-90.0 dB` for digital silence).
pub fn rms_db(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return -90.0;
    }
    let sum_sq: f64 = samples.iter().map(|&s| (s as f64) * (s as f64)).sum();
    let rms = (sum_sq / samples.len() as f64).sqrt();
    if rms <= 1e-4_5 {
        -90.0
    } else {
        (20.0 * rms.log10()).max(-90.0) as f32
    }
}

/// Estimate median Harmonics-to-Noise Ratio (`HNR` in dB) across active voiced `32 ms` frames
/// using normalized autocorrelation peak `r_max`: `10 * log10(r_max / (1 - r_max))`.
///
/// Lower `HNR` (~`1.5–2.8 dB`) flags dry, creaky, or breathy skeptical/dubitative phonation,
/// while clean resonant modal speech sits higher (`3.5–10+ dB`).
pub fn estimate_hnr_db(samples: &[f32], sample_rate: u32, fmin_hz: f32, fmax_hz: f32) -> f32 {
    if samples.len() < 128 || sample_rate == 0 {
        return 0.0;
    }
    let win = ((sample_rate as f32 * 0.032).round() as usize).max(128);
    let hop = (win / 2).max(64);
    let lag_min = ((sample_rate as f32 / fmax_hz.max(50.0)).floor() as usize).max(2);
    let lag_max = ((sample_rate as f32 / fmin_hz.max(30.0)).ceil() as usize).min(win / 2);
    if samples.len() < win || lag_max <= lag_min + 2 {
        return 0.0;
    }

    let mut hnrs = Vec::new();
    let mut pos = 0usize;
    while pos + win <= samples.len() {
        let fr = &samples[pos..pos + win];
        if rms_db(fr) >= -44.0 {
            let mean: f32 = fr.iter().copied().sum::<f32>() / (win as f32);
            let mut r0 = 0.0f64;
            for &x in fr {
                let d = (x - mean) as f64;
                r0 += d * d;
            }
            if r0 > 1e-9 {
                let mut best_r = 0.0f64;
                for lag in lag_min..=lag_max {
                    let mut sum = 0.0f64;
                    let lim = win - lag;
                    for j in 0..lim {
                        sum += ((fr[j] - mean) as f64) * ((fr[j + lag] - mean) as f64);
                    }
                    let r = sum / r0;
                    if r > best_r {
                        best_r = r;
                    }
                }
                if best_r > 0.40 {
                    let denom = (1.0 - best_r).max(1e-4);
                    let hnr = (10.0 * (best_r / denom).log10()) as f32;
                    hnrs.push(hnr.clamp(-5.0, 25.0));
                }
            }
        }
        pos += hop;
    }
    if hnrs.is_empty() {
        0.0
    } else {
        median_f32(&hnrs)
    }
}

/// Estimate spectral tilt in dB (`10 * log10(E_high / E_low)`) using a 1-pole low-pass filter
/// split at `cutoff_hz` (typically 1000 Hz).
///
/// Voiced modal speech concentrates energy below 1 kHz (negative tilt, ~ `-8` to `-18 dB`),
/// whereas whispers and unvoiced frication shift energy above 1 kHz (less negative / positive tilt).
pub fn spectral_tilt_db(samples: &[f32], sample_rate: u32, cutoff_hz: f32) -> f32 {
    if samples.len() < 4 || sample_rate == 0 {
        return 0.0;
    }
    let dt = 1.0 / sample_rate as f32;
    let rc = 1.0 / (2.0 * std::f32::consts::PI * cutoff_hz.max(50.0));
    let alpha = dt / (rc + dt);

    let mut lp = samples[0];
    let mut e_low: f64 = 0.0;
    let mut e_high: f64 = 0.0;
    for &x in samples {
        lp += alpha * (x - lp);
        let hp = x - lp;
        e_low += (lp as f64) * (lp as f64);
        e_high += (hp as f64) * (hp as f64);
    }
    let ratio = (e_high + 1e-12) / (e_low + 1e-12);
    (10.0 * ratio.log10()) as f32
}

/// Estimate fundamental frequency `F0` (Hz) for a single frame using the YIN algorithm
/// (de Cheveigné & Kawahara, 2002) with cumulative mean normalized difference (CMNDF)
/// and parabolic lag interpolation.
///
/// Returns `None` if the frame is silent or unvoiced (no clear periodic dip below `threshold`).
pub fn estimate_f0_yin(
    frame: &[f32],
    sample_rate: u32,
    fmin_hz: f32,
    fmax_hz: f32,
    threshold: f32,
) -> Option<f32> {
    let n = frame.len();
    if n < 64 || sample_rate == 0 {
        return None;
    }

    // Energy gate: skip silence / room tone.
    if rms_db(frame) < -48.0 {
        return None;
    }

    let tau_min = ((sample_rate as f32 / fmax_hz.max(50.0)).floor() as usize).max(2);
    let tau_max = ((sample_rate as f32 / fmin_hz.max(30.0)).ceil() as usize).min(n / 2);
    if tau_max <= tau_min + 2 {
        return None;
    }

    let w = n - tau_max;
    if w < 16 {
        return None;
    }

    // 1. Difference function d(tau)
    let mut diff = vec![0.0_f32; tau_max + 1];
    for (tau, slot) in diff.iter_mut().enumerate().skip(1) {
        let mut sum = 0.0_f32;
        for j in 0..w {
            let delta = frame[j] - frame[j + tau];
            sum += delta * delta;
        }
        *slot = sum;
    }

    // 2. Cumulative mean normalized difference function (CMNDF)
    let mut cmndf = vec![1.0_f32; tau_max + 1];
    let mut running_sum = 0.0_f32;
    for tau in 1..=tau_max {
        running_sum += diff[tau];
        if running_sum > 1e-12 {
            cmndf[tau] = diff[tau] * (tau as f32) / running_sum;
        } else {
            cmndf[tau] = 1.0;
        }
    }

    // 3. Absolute threshold: first local minimum below `threshold` in [tau_min, tau_max]
    let mut best_tau: Option<usize> = None;
    let mut tau = tau_min;
    while tau < tau_max {
        if cmndf[tau] < threshold {
            while tau + 1 < tau_max && cmndf[tau + 1] < cmndf[tau] {
                tau += 1;
            }
            best_tau = Some(tau);
            break;
        }
        tau += 1;
    }

    let tau = best_tau?;

    // 4. Parabolic interpolation around `tau` for sub-sample precision
    let refined_tau = if tau > 1 && tau < tau_max {
        let s0 = cmndf[tau - 1];
        let s1 = cmndf[tau];
        let s2 = cmndf[tau + 1];
        let denom = 2.0 * (2.0 * s1 - s2 - s0);
        if denom.abs() > 1e-9 {
            let delta = (s2 - s0) / denom;
            if delta.abs() <= 1.0 {
                tau as f32 + delta
            } else {
                tau as f32
            }
        } else {
            tau as f32
        }
    } else {
        tau as f32
    };

    if refined_tau <= 0.0 {
        return None;
    }
    let f0 = sample_rate as f32 / refined_tau;
    if f0 >= fmin_hz && f0 <= fmax_hz {
        Some(f0)
    } else {
        None
    }
}

/// Extract `(median_f0_hz, voiced_ratio)` over a speech segment using overlapping YIN frames.
pub fn segment_pitch_stats(
    samples: &[f32],
    sample_rate: u32,
    fmin_hz: f32,
    fmax_hz: f32,
) -> (Option<f32>, f32) {
    // 32 ms window, 10 ms hop — standard speech F0 framing.
    let win_len = ((sample_rate as f32 * 0.032).round() as usize).max(128);
    let hop_len = ((sample_rate as f32 * 0.010).round() as usize).max(64);

    if samples.len() < win_len {
        let f0 = estimate_f0_yin(samples, sample_rate, fmin_hz, fmax_hz, 0.18);
        return (f0, if f0.is_some() { 1.0 } else { 0.0 });
    }

    let mut f0s = Vec::new();
    let mut total_frames = 0usize;
    let mut pos = 0usize;
    while pos + win_len <= samples.len() {
        total_frames += 1;
        if let Some(f0) = estimate_f0_yin(
            &samples[pos..pos + win_len],
            sample_rate,
            fmin_hz,
            fmax_hz,
            0.18,
        ) {
            f0s.push(f0);
        }
        pos += hop_len;
    }

    let voiced_ratio = if total_frames > 0 {
        f0s.len() as f32 / total_frames as f32
    } else {
        0.0
    };
    let median_f0 = if f0s.is_empty() {
        None
    } else {
        Some(median_f32(&f0s))
    };
    (median_f0, voiced_ratio)
}

/// Extract `(median_f0_hz, p95_f0_hz, max_sustained_f0_hz, voiced_ratio)` over a speech segment
/// using overlapping 10 ms YIN frames.
///
/// - `p95_f0_hz` catches short falsetto exclamations in compact blocks (e.g. `"Ciel!"`).
/// - `max_sustained_f0_hz` takes the maximum 7-frame rolling median (~70–120 ms of voiced speech),
///   catching localized robotic high-pitch jumps inside long 12–15 s sentences (which can stay
///   below `p95`) while ignoring single-frame octave glitches.
pub fn segment_pitch_guard_metrics(
    samples: &[f32],
    sample_rate: u32,
    fmin_hz: f32,
    fmax_hz: f32,
) -> (Option<f32>, Option<f32>, Option<f32>, f32) {
    let win_len = ((sample_rate as f32 * 0.032).round() as usize).max(128);
    let hop_len = ((sample_rate as f32 * 0.010).round() as usize).max(64);
    if samples.len() < win_len {
        let f0 = estimate_f0_yin(samples, sample_rate, fmin_hz, fmax_hz, 0.18);
        return (f0, f0, f0, if f0.is_some() { 1.0 } else { 0.0 });
    }
    let mut chrono_f0s = Vec::new();
    let mut total_frames = 0usize;
    let mut pos = 0usize;
    while pos + win_len <= samples.len() {
        total_frames += 1;
        if let Some(f0) = estimate_f0_yin(
            &samples[pos..pos + win_len],
            sample_rate,
            fmin_hz,
            fmax_hz,
            0.18,
        ) {
            chrono_f0s.push(f0);
        }
        pos += hop_len;
    }
    let voiced_ratio = if total_frames > 0 {
        chrono_f0s.len() as f32 / total_frames as f32
    } else {
        0.0
    };
    if chrono_f0s.is_empty() {
        return (None, None, None, voiced_ratio);
    }

    // Rolling 7-voiced-frame median peak (immune to 1-2 frame octave glitches, catches >=100ms jumps)
    let win_f = 7usize;
    let max_sustained = if chrono_f0s.len() >= win_f {
        let mut best = 0.0f32;
        for w in chrono_f0s.windows(win_f) {
            let m = median_f32(w);
            if m > best {
                best = m;
            }
        }
        Some(best)
    } else {
        Some(median_f32(&chrono_f0s))
    };

    let mut sorted = chrono_f0s;
    sorted.sort_by(|a, b| a.total_cmp(b));
    let med = sorted[sorted.len() / 2];
    let p95_idx = (((sorted.len() - 1) as f32) * 0.95).round() as usize;
    let p95 = sorted[p95_idx.min(sorted.len() - 1)];
    (Some(med), Some(p95), max_sustained, voiced_ratio)
}

/// Extract `(median_f0_hz, p95_f0_hz, voiced_ratio)` over a speech segment using overlapping YIN
/// frames. The `p95` percentile catches short falsetto exclamations (e.g. a 248 Hz scream on
/// `"Ciel!"`) that are masked when looking only at the block median F0.
pub fn segment_pitch_quantiles(
    samples: &[f32],
    sample_rate: u32,
    fmin_hz: f32,
    fmax_hz: f32,
) -> (Option<f32>, Option<f32>, f32) {
    let (med, p95, _, voiced) = segment_pitch_guard_metrics(samples, sample_rate, fmin_hz, fmax_hz);
    (med, p95, voiced)
}

/// Convert a frequency ratio `f0 / ref_f0` into musical semitones (`12 * log2(f0 / ref)`).
pub fn hz_to_semitones(f0_hz: f32, ref_hz: f32) -> f32 {
    if f0_hz <= 0.0 || ref_hz <= 0.0 {
        return 0.0;
    }
    12.0 * (f0_hz / ref_hz).log2()
}

/// Exact median of finite `f32` values (returns `0.0` if empty).
pub fn median_f32(values: &[f32]) -> f32 {
    let mut finite: Vec<f32> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        return 0.0;
    }
    finite.sort_by(|a, b| a.total_cmp(b));
    let mid = finite.len() / 2;
    if finite.len().is_multiple_of(2) {
        0.5 * (finite[mid - 1] + finite[mid])
    } else {
        finite[mid]
    }
}

/// Robust scale estimator: `1.4826 * median(|x - median(x)|)`, clamped to `min_scale`.
pub fn robust_mad_f32(values: &[f32], median: f32, min_scale: f32) -> f32 {
    let devs: Vec<f32> = values
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .map(|v| (v - median).abs())
        .collect();
    if devs.is_empty() {
        return min_scale;
    }
    (1.4826 * median_f32(&devs)).max(min_scale)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine_wave(freq_hz: f32, sample_rate: u32, dur_secs: f32, amp: f32) -> Vec<f32> {
        let n = (sample_rate as f32 * dur_secs) as usize;
        (0..n)
            .map(|i| {
                amp * (2.0 * std::f32::consts::PI * freq_hz * i as f32 / sample_rate as f32).sin()
            })
            .collect()
    }

    #[test]
    fn yin_tracks_synthetic_speech_pitches_accurately() {
        let sr = 16_000;
        for target_hz in [110.0_f32, 165.0, 240.0] {
            let sig = sine_wave(target_hz, sr, 0.12, 0.3);
            let (f0, voiced) = segment_pitch_stats(&sig, sr, 65.0, 450.0);
            let est = f0.expect("pure sine should be detected as voiced");
            assert!(
                (est - target_hz).abs() < 2.0,
                "expected ~{target_hz} Hz, got {est} Hz"
            );
            assert!(voiced > 0.9);
        }
    }

    #[test]
    fn spectral_tilt_distinguishes_low_voiced_vs_high_breathy() {
        let sr = 16_000;
        let low = sine_wave(220.0, sr, 0.1, 0.25);
        let high = sine_wave(3500.0, sr, 0.1, 0.25);
        let tilt_low = spectral_tilt_db(&low, sr, 1000.0);
        let tilt_high = spectral_tilt_db(&high, sr, 1000.0);
        assert!(
            tilt_high > tilt_low + 15.0,
            "expected high-freq tilt ({tilt_high:.1}) >> low-freq tilt ({tilt_low:.1})"
        );
    }

    #[test]
    fn rms_db_matches_known_amplitude() {
        let sr = 16_000;
        let sig = sine_wave(200.0, sr, 0.2, 0.5);
        // Sine wave of amplitude 0.5 has RMS = 0.5 / sqrt(2) ~= 0.3536 -> -9.03 dBFS
        let db = rms_db(&sig);
        assert!((db - (-9.03)).abs() < 0.15, "got {db:.2} dB");
        assert!(rms_db(&vec![0.0; 100]) <= -89.9);
    }

    #[test]
    fn sustained_pitch_guard_catches_localized_falsetto_jump_in_long_block() {
        let sr = 16_000;
        // 3.8s steady 100 Hz baritone + 0.16s localized 200 Hz (+12 st) jump (4% of block -> below p95!)
        let mut sig = sine_wave(100.0, sr, 2.0, 0.3);
        sig.extend(sine_wave(200.0, sr, 0.16, 0.3));
        sig.extend(sine_wave(100.0, sr, 1.8, 0.3));
        let (med, p95, max_sust, voiced) = segment_pitch_guard_metrics(&sig, sr, 55.0, 420.0);
        assert!(voiced > 0.9);
        assert!((med.unwrap() - 100.0).abs() < 3.0);
        assert!(p95.unwrap() < 115.0, "4% jump stays hidden below p95");
        assert!(
            max_sust.unwrap() > 190.0,
            "rolling 7-frame sustained peak must catch 160ms +12st robotic jump (got {:?})",
            max_sust
        );
    }
}
