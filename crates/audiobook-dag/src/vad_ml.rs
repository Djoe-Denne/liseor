//! Pure-Rust loader and inference engine for optional external `LaBSE -> VAD` linear heads.
//!
//! No model weights are embedded in this crate so users may supply locally trained weights
//! without redistributing third-party or non-commercial (`CC BY-NC-SA 4.0`) teacher artifacts.
//! At inference time, this module runs in `0 Python`, `0 VRAM`, and `< 0.01 ms/node` using the
//! sentence embeddings already produced by Stage 1 (`LaBSE`).

use std::fs;
use std::path::Path;

use anyhow::{bail, Context, Result};
use audiobook_tts::{EmotionBucket, SegmentKind};
use serde::{Deserialize, Serialize};

use crate::schema::ChapterDag;

/// Number of deterministic text/punctuation/incise cues concatenated after embeddings.
pub const VAD_CUE_COUNT: usize = 10;

/// Serialized linear regression head predicting speaker-normalized `[z_a, z_d, z_v]`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct VadAxisWeights {
    pub weights: Vec<f32>,
    pub bias: f32,
}

/// Optional external `LaBSE -> VAD` model file (`JSON`).
///
/// Expected feature layout: `[emb_tgt (emb_dim), emb_ctx * ctx_scale (emb_dim), cues_std * cue_scale (10)]`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct VadLinearModel {
    pub emb_dim: usize,
    pub ctx_scale: f32,
    pub cue_scale: f32,
    pub cue_means: Vec<f32>,
    pub cue_stds: Vec<f32>,
    pub arousal: VadAxisWeights,
    pub dominance: VadAxisWeights,
    pub valence: VadAxisWeights,
    #[serde(default)]
    pub license_note: Option<String>,
}

/// Predicted continuous speaker-normalized delivery coordinates plus coarse subtype flag.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VadPrediction {
    pub z_arousal: f32,
    pub z_dominance: f32,
    pub z_valence: f32,
    /// True when high predicted Arousal + Dominance coincides with imperative/exclamatory
    /// dialogue cues (distinguishing commands from scolding/invective confrontation).
    pub is_command_like: bool,
    /// True when high predicted Arousal + Dominance coincides with negative Valence.
    pub is_confrontation_like: bool,
}

impl VadLinearModel {
    /// Load and validate a `VadLinearModel` JSON artifact from disk.
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        let raw = fs::read_to_string(p)
            .with_context(|| format!("failed to read VAD model JSON at {}", p.display()))?;
        Self::from_json(&raw)
    }

    /// Parse and validate a `VadLinearModel` from a JSON string.
    pub fn from_json(raw: &str) -> Result<Self> {
        let model: Self =
            serde_json::from_str(raw).context("failed to deserialize VadLinearModel JSON")?;
        model.validate()?;
        Ok(model)
    }

    fn expected_dim(&self) -> usize {
        self.emb_dim * 2 + VAD_CUE_COUNT
    }

    fn validate(&self) -> Result<()> {
        if self.emb_dim == 0 {
            bail!("VadLinearModel emb_dim must be > 0");
        }
        if self.cue_means.len() != VAD_CUE_COUNT || self.cue_stds.len() != VAD_CUE_COUNT {
            bail!(
                "VadLinearModel cue scalers must have length {}, got {} / {}",
                VAD_CUE_COUNT,
                self.cue_means.len(),
                self.cue_stds.len()
            );
        }
        let exp = self.expected_dim();
        for (name, axis) in [
            ("arousal", &self.arousal),
            ("dominance", &self.dominance),
            ("valence", &self.valence),
        ] {
            if axis.weights.len() != exp {
                bail!(
                    "VadLinearModel axis `{name}` weight len {} != expected {exp}",
                    axis.weights.len()
                );
            }
        }
        Ok(())
    }

    /// Predict clipped `[-3.0, +3.0]` speaker-normalized `[z_a, z_d, z_v]` from Stage-1
    /// embeddings and deterministic text cues.
    pub fn predict(
        &self,
        emb_tgt: &[f32],
        emb_ctx: &[f32],
        cues: &[f32; VAD_CUE_COUNT],
        kind: SegmentKind,
        fr_text: &str,
    ) -> Result<VadPrediction> {
        if emb_tgt.len() != self.emb_dim || emb_ctx.len() != self.emb_dim {
            bail!(
                "embedding dim mismatch: expected {}, got tgt={} ctx={}",
                self.emb_dim,
                emb_tgt.len(),
                emb_ctx.len()
            );
        }

        let dot = |axis: &VadAxisWeights| -> f32 {
            let mut acc = axis.bias;
            let (w_tgt, rest) = axis.weights.split_at(self.emb_dim);
            let (w_ctx, w_cue) = rest.split_at(self.emb_dim);
            for (w, v) in w_tgt.iter().zip(emb_tgt.iter()) {
                acc += w * v;
            }
            for (w, v) in w_ctx.iter().zip(emb_ctx.iter()) {
                acc += w * (v * self.ctx_scale);
            }
            for i in 0..VAD_CUE_COUNT {
                let std = self.cue_stds[i].max(1e-6);
                let z = (cues[i] - self.cue_means[i]) / std;
                acc += w_cue[i] * (z * self.cue_scale);
            }
            acc.clamp(-3.0, 3.0)
        };

        let z_a = dot(&self.arousal);
        let z_d = dot(&self.dominance);
        let z_v = dot(&self.valence);
        let high_ad = z_a >= 1.1 && z_d >= 0.9;
        let has_cmd_cue =
            kind == SegmentKind::Dialogue && (fr_text.contains('!') || fr_text.contains("…"));
        let is_command_like = high_ad && has_cmd_cue && z_v >= -1.2;
        let is_confrontation_like = high_ad && z_v <= -0.5;

        Ok(VadPrediction {
            z_arousal: z_a,
            z_dominance: z_d,
            z_valence: z_v,
            is_command_like,
            is_confrontation_like,
        })
    }
}

/// Extract the 10 deterministic text/punctuation/neighbor-incise cues consumed by [`VadLinearModel`].
pub fn extract_vad_cues(
    kind: SegmentKind,
    fr_text: &str,
    en_text: &str,
    prev_fr: &str,
    next_fr: &str,
) -> [f32; VAD_CUE_COUNT] {
    let words = fr_text.split_whitespace().count().max(1);
    let is_dlg = if kind == SegmentKind::Dialogue {
        1.0
    } else {
        0.0
    };
    let is_mono = if kind == SegmentKind::InternalMonologue {
        1.0
    } else {
        0.0
    };
    let has_excl = if fr_text.contains('!') || en_text.contains('!') {
        1.0
    } else {
        0.0
    };
    let excl_cnt = fr_text.chars().filter(|&c| c == '!').count().min(3) as f32;
    let has_quest = if fr_text.contains('?') || en_text.contains('?') {
        1.0
    } else {
        0.0
    };
    let has_ellip = if fr_text.contains('…') || fr_text.contains("...") {
        1.0
    } else {
        0.0
    };
    let is_short = if words <= 5 { 1.0 } else { 0.0 };
    let log_words = (words as f32 + 1.0).ln();

    let ctx_nb = format!("{prev_fr} {next_fr}").to_lowercase();
    const SHOUT_MARKERS: &[&str] = &[
        "braill", "hurl", "cria", "crie", "crié", "aboy", "gueul", "beugl", "lança", "lancé",
        "siffl", "rugi", "grond", "yell", "shout", "scream", "bark", "snap",
    ];
    const WHISPER_MARKERS: &[&str] = &["murmur", "chuchot", "souffl", "whisper", "mutter"];
    let nb_shout = if SHOUT_MARKERS.iter().any(|k| ctx_nb.contains(k)) {
        1.0
    } else {
        0.0
    };
    let nb_whisper = if WHISPER_MARKERS.iter().any(|k| ctx_nb.contains(k)) {
        1.0
    } else {
        0.0
    };

    [
        is_dlg, is_mono, has_excl, excl_cnt, has_quest, has_ellip, is_short, log_words, nb_shout,
        nb_whisper,
    ]
}

/// Summary statistics produced by [`apply_vad_ml_to_dag`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VadApplySummary {
    pub scored_nodes: usize,
    pub lifted_emotions: usize,
    pub intensity_adjusted: usize,
    pub command_like_nodes: usize,
    pub confrontation_like_nodes: usize,
}

/// Attach Pure-Rust `LaBSE -> VAD` predictions to every non-attribution node of `dag` and
/// conservatively refine neutral fallback emotions / intensity without clobbering acoustic
/// `Whisper`, `Attribution`, or strong SER-confirmed emotions.
pub fn apply_vad_ml_to_dag(
    dag: &mut ChapterDag,
    model: &VadLinearModel,
    emb_tgt: &[Vec<f32>],
    emb_ctx: &[Vec<f32>],
) -> Result<VadApplySummary> {
    let n = dag.nodes.len();
    if emb_tgt.len() != n || emb_ctx.len() != n {
        bail!(
            "embedding count mismatch: dag has {n} nodes, got tgt={} ctx={}",
            emb_tgt.len(),
            emb_ctx.len()
        );
    }

    let snapshot: Vec<(String, String)> = dag
        .nodes
        .iter()
        .map(|node| (node.fr_text.clone(), node.en_text.clone()))
        .collect();

    let mut summary = VadApplySummary::default();
    for (i, node) in dag.nodes.iter_mut().enumerate() {
        if node.segment_kind == SegmentKind::Attribution {
            continue;
        }
        let prev_fr = i
            .checked_sub(1)
            .map(|p| snapshot[p].0.as_str())
            .unwrap_or("");
        let next_fr = snapshot.get(i + 1).map(|(s, _)| s.as_str()).unwrap_or("");
        let cues = extract_vad_cues(
            node.segment_kind,
            &snapshot[i].0,
            &snapshot[i].1,
            prev_fr,
            next_fr,
        );
        let pred = model.predict(
            &emb_tgt[i],
            &emb_ctx[i],
            &cues,
            node.segment_kind,
            &snapshot[i].0,
        )?;
        node.vad_ml = Some(pred);
        summary.scored_nodes += 1;
        if pred.is_command_like {
            summary.command_like_nodes += 1;
        }
        if pred.is_confrontation_like {
            summary.confrontation_like_nodes += 1;
        }

        if node.directive.emotion == EmotionBucket::Whisper {
            continue;
        }
        let has_ser = node
            .prosody
            .as_ref()
            .and_then(|p| p.ser_emotion.as_ref())
            .is_some();
        let vad_intensity = (0.52 + 0.18 * pred.z_arousal).clamp(0.30, 0.95);
        let prev_int = node.directive.intensity;
        node.directive.intensity = if has_ser {
            (0.70 * prev_int + 0.30 * vad_intensity).clamp(0.25, 0.98)
        } else {
            (0.45 * prev_int + 0.55 * vad_intensity).clamp(0.25, 0.98)
        };
        if (node.directive.intensity - prev_int).abs() >= 0.03 {
            summary.intensity_adjusted += 1;
        }

        // Only lift neutral/cold weak defaults so strong SER/explicit emotion rules stay authoritative.
        let is_weak_default = matches!(
            node.directive.emotion,
            EmotionBucket::Neutral | EmotionBucket::Cold
        ) && prev_int < 0.72;
        if !has_ser && is_weak_default {
            if pred.is_confrontation_like {
                node.directive.emotion = EmotionBucket::Anger;
                node.directive.intensity = node.directive.intensity.max(0.78);
                summary.lifted_emotions += 1;
            } else if pred.is_command_like {
                node.directive.emotion = EmotionBucket::Tense;
                node.directive.intensity = node.directive.intensity.max(0.76);
                summary.lifted_emotions += 1;
            } else if pred.z_arousal >= 0.9 && pred.z_valence <= -0.5 {
                node.directive.emotion = EmotionBucket::Tense;
                node.directive.intensity = node.directive.intensity.max(0.68);
                summary.lifted_emotions += 1;
            } else if pred.z_arousal <= -0.6
                && pred.z_valence <= -0.5
                && matches!(
                    node.segment_kind,
                    SegmentKind::Narration | SegmentKind::InternalMonologue
                )
            {
                node.directive.emotion = EmotionBucket::Ominous;
                // Keep lift floor above `ReadingStyle::Literary`'s `0.58` ominous anchor gate.
                node.directive.intensity = node.directive.intensity.max(0.60);
                summary.lifted_emotions += 1;
            }
        }
    }

    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn predicts_synthetic_vad_and_distinguishes_command_vs_confrontation() {
        let model = VadLinearModel {
            emb_dim: 2,
            ctx_scale: 0.5,
            cue_scale: 0.25,
            cue_means: vec![0.0; VAD_CUE_COUNT],
            cue_stds: vec![1.0; VAD_CUE_COUNT],
            arousal: VadAxisWeights {
                weights: vec![
                    1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                ],
                bias: 0.5,
            },
            dominance: VadAxisWeights {
                weights: vec![
                    0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                ],
                bias: 0.5,
            },
            valence: VadAxisWeights {
                weights: vec![
                    0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                ],
                bias: 0.0,
            },
            license_note: Some("synthetic unit test fixture".to_string()),
        };
        let raw = serde_json::to_string(&model).unwrap();
        let loaded = VadLinearModel::from_json(&raw).unwrap();

        let cues = extract_vad_cues(SegmentKind::Dialogue, "En avant !", "Forward!", "", "");
        let cmd = loaded
            .predict(
                &[1.2, 0.2],
                &[0.0, 0.0],
                &cues,
                SegmentKind::Dialogue,
                "En avant !",
            )
            .unwrap();
        assert!(cmd.is_command_like);
        assert!(!cmd.is_confrontation_like);

        let conf = loaded
            .predict(
                &[1.2, -1.0],
                &[0.0, 0.0],
                &cues,
                SegmentKind::Dialogue,
                "En avant !",
            )
            .unwrap();
        assert!(conf.is_confrontation_like);
    }

    #[test]
    fn rejects_mismatched_embedding_dimension() {
        let model = VadLinearModel {
            emb_dim: 2,
            ctx_scale: 0.5,
            cue_scale: 0.25,
            cue_means: vec![0.0; VAD_CUE_COUNT],
            cue_stds: vec![1.0; VAD_CUE_COUNT],
            arousal: VadAxisWeights {
                weights: vec![0.0; 14],
                bias: 0.0,
            },
            dominance: VadAxisWeights {
                weights: vec![0.0; 14],
                bias: 0.0,
            },
            valence: VadAxisWeights {
                weights: vec![0.0; 14],
                bias: 0.0,
            },
            license_note: None,
        };
        assert!(model
            .predict(
                &[0.0],
                &[0.0, 0.0],
                &[0.0; VAD_CUE_COUNT],
                SegmentKind::Narration,
                "Test."
            )
            .is_err());
    }
}
