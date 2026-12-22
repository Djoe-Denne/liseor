//! Pure-Rust Speech Emotion Recognition (`emotion2vec+ Large` ONNX via `ort`).
//!
//! Runs `Voldorn/emotion2vec-plus-large-onnx` (`emotion2vec_plus_large.onnx`) natively in Rust
//! on CPU or CUDA with ZERO Python runtime dependency, producing 9-class emotional valence
//! probabilities (`angry`, `disgusted`, `fearful`, `happy`, `neutral`, `other`, `sad`,
//! `surprised`, `unknown`) for any aligned speech span.

#[cfg(feature = "ser-onnx")]
use std::path::Path;
#[cfg(feature = "ser-onnx")]
use std::sync::Mutex;

#[cfg(feature = "ser-onnx")]
use anyhow::{bail, Context, Result};

#[cfg(any(feature = "ser-onnx", test))]
use crate::schema::SerEmotionScores;

/// Target sample rate required by `emotion2vec+`.
pub const EMOTION2VEC_SR: u32 = 16_000;
/// Minimum audio length (0.40s @ 16 kHz) so internal frame convolution never underflows.
pub const MIN_SER_SAMPLES: usize = 6_400;
/// Maximum audio length (25.0s @ 16 kHz) to keep utterance attention fast & bounded.
pub const MAX_SER_SAMPLES: usize = 400_000;

/// Lightweight linear resampler to 16 kHz mono `f32` in `[-1.0, 1.0]`.
pub fn resample_to_16k(samples: &[f32], src_sr: u32) -> Vec<f32> {
    if samples.is_empty() || src_sr == 0 {
        return Vec::new();
    }
    if src_sr == EMOTION2VEC_SR {
        return samples.to_vec();
    }
    let ratio = src_sr as f64 / EMOTION2VEC_SR as f64;
    let out_len = ((samples.len() as f64) / ratio).round().max(1.0) as usize;
    let mut out = Vec::with_capacity(out_len);
    let last = samples.len() - 1;
    for i in 0..out_len {
        let pos = i as f64 * ratio;
        let idx = (pos.floor() as usize).min(last);
        let frac = (pos - idx as f64) as f32;
        let s0 = samples[idx];
        let s1 = samples[(idx + 1).min(last)];
        out.push((s0 + (s1 - s0) * frac).clamp(-1.0, 1.0));
    }
    out
}

/// Extract a padded 16 kHz audio slice `[start_ms - pad .. end_ms + pad]` from full chapter audio,
/// honoring an optional `audio_offset_ms` and enforcing `[MIN_SER_SAMPLES..MAX_SER_SAMPLES]`.
pub fn extract_ser_slice_16k(
    full_audio: &[f32],
    sample_rate: u32,
    audio_offset_ms: u64,
    start_ms: u64,
    end_ms: u64,
    edge_pad_ms: u64,
) -> Vec<f32> {
    if full_audio.is_empty() || sample_rate == 0 || end_ms <= start_ms {
        return Vec::new();
    }
    let abs_start_ms = audio_offset_ms
        .saturating_add(start_ms)
        .saturating_sub(edge_pad_ms);
    let abs_end_ms = audio_offset_ms
        .saturating_add(end_ms)
        .saturating_add(edge_pad_ms);

    let s0 = ((abs_start_ms as u128 * sample_rate as u128) / 1000) as usize;
    let s1 = ((abs_end_ms as u128 * sample_rate as u128) / 1000) as usize;
    let s0 = s0.min(full_audio.len());
    let s1 = s1.min(full_audio.len());
    if s1 <= s0 {
        return Vec::new();
    }

    let mut slice = resample_to_16k(&full_audio[s0..s1], sample_rate);
    if slice.len() > MAX_SER_SAMPLES {
        slice.truncate(MAX_SER_SAMPLES);
    } else if slice.len() < MIN_SER_SAMPLES {
        slice.resize(MIN_SER_SAMPLES, 0.0);
    }
    slice
}

/// Pure-Rust ONNX Runtime wrapper for `emotion2vec_plus_large.onnx` (CPU or CUDA).
#[cfg(feature = "ser-onnx")]
pub struct Emotion2VecClassifier {
    session: Mutex<ort::session::Session>,
    device: String,
}

#[cfg(feature = "ser-onnx")]
impl Emotion2VecClassifier {
    /// Load `emotion2vec_plus_large.onnx` onto `"cuda"` or `"cpu"`.
    pub fn load(model_path: &Path, device: &str) -> Result<Self> {
        let eps = if device.eq_ignore_ascii_case("cuda") {
            vec![
                ort::ep::CUDA::default().with_device_id(0).build(),
                ort::ep::CPU::default().build(),
            ]
        } else if device.eq_ignore_ascii_case("cpu") {
            vec![ort::ep::CPU::default().build()]
        } else {
            bail!("Unsupported emotion2vec+ device '{device}', expected 'cpu' or 'cuda'");
        };

        let session = ort::session::Session::builder()
            .context("Failed to create ONNX Runtime session builder for emotion2vec+")?
            .with_execution_providers(eps)
            .context("Failed to register ONNX execution providers for emotion2vec+")?
            .commit_from_file(model_path)
            .with_context(|| {
                format!(
                    "Failed to load emotion2vec+ ONNX from {}",
                    model_path.display()
                )
            })?;

        Ok(Self {
            session: Mutex::new(session),
            device: device.to_ascii_lowercase(),
        })
    }

    pub fn device(&self) -> &str {
        &self.device
    }

    /// Classify a 16 kHz mono `f32` utterance in `[-1.0, 1.0]` into 9-class probabilities.
    pub fn classify_16k(&self, samples_16k: &[f32]) -> Result<SerEmotionScores> {
        let mut buf: Vec<f32>;
        let slice = if samples_16k.len() < MIN_SER_SAMPLES {
            buf = samples_16k.to_vec();
            buf.resize(MIN_SER_SAMPLES, 0.0);
            buf.as_slice()
        } else if samples_16k.len() > MAX_SER_SAMPLES {
            &samples_16k[..MAX_SER_SAMPLES]
        } else {
            samples_16k
        };

        let input = ort::value::TensorRef::from_array_view(([1usize, slice.len()], slice))
            .context("Failed to build emotion2vec+ input tensor")?;
        let mut session = self
            .session
            .lock()
            .map_err(|_| anyhow::anyhow!("emotion2vec+ ONNX session mutex poisoned"))?;
        let outputs = session
            .run(ort::inputs![input])
            .context("emotion2vec+ ONNX forward pass failed")?;
        if outputs.len() == 0 {
            bail!("emotion2vec+ ONNX produced no output tensors");
        }
        let (_, vals) = outputs[0]
            .try_extract_tensor::<f32>()
            .context("Failed to extract f32 score tensor from emotion2vec+ ONNX")?;
        if vals.len() < 9 {
            bail!(
                "Expected 9 emotion2vec+ probability scores, got {}",
                vals.len()
            );
        }
        let mut probs = [0.0f32; 9];
        probs.copy_from_slice(&vals[..9]);
        Ok(SerEmotionScores::from_probs(&probs))
    }

    /// Slice `[start_ms..end_ms]` (with `120 ms` edge context) from full chapter audio and classify.
    pub fn classify_span_ms(
        &self,
        full_audio: &[f32],
        sample_rate: u32,
        audio_offset_ms: u64,
        start_ms: u64,
        end_ms: u64,
    ) -> Result<SerEmotionScores> {
        let slice = extract_ser_slice_16k(
            full_audio,
            sample_rate,
            audio_offset_ms,
            start_ms,
            end_ms,
            120,
        );
        if slice.is_empty() {
            return Ok(SerEmotionScores::from_probs(&[
                0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
            ]));
        }
        self.classify_16k(&slice)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::SerEmotionLabel;

    #[test]
    fn resamples_and_pads_short_slices_cleanly() {
        let audio_24k = vec![0.25f32; 4_800]; // 0.2s @ 24kHz
        let resampled = resample_to_16k(&audio_24k, 24_000);
        assert_eq!(resampled.len(), 3_200);

        let padded = extract_ser_slice_16k(&audio_24k, 24_000, 0, 0, 200, 0);
        assert_eq!(padded.len(), MIN_SER_SAMPLES);

        let scores =
            SerEmotionScores::from_probs(&[0.05, 0.01, 0.34, 0.02, 0.52, 0.01, 0.02, 0.03, 0.0]);
        assert_eq!(scores.top_label, SerEmotionLabel::Neutral);
        let (exp_lbl, exp_p) = scores.strongest_expressive();
        assert_eq!(exp_lbl, SerEmotionLabel::Fearful);
        assert!((exp_p - 0.34).abs() < 1e-6);
    }
}
