//! Bertalign / Vecalign-style Dynamic Programming bitext sentence aligner.
//!
//! Supports `1:1`, `1:2`, `2:1`, `1:3`, `3:1`, `2:2`, `1:0`, and `0:1` sentence beads using
//! **exact embeddings of merged multi-sentence spans** (`1`, `2`, and `3`-sentence windows)
//! combined with a mild character-length-ratio prior and bead-complexity regularization.

use std::collections::HashMap;

use anyhow::Result;
use serde::{Deserialize, Serialize};

use crate::embedder::{dot_f32, MultilingualEmbedder};
use crate::segment::TextSentence;

/// Candidate alignment step `(delta_en, delta_fr)` and its regularization penalty.
///
/// Multi-sentence merges (`2:2`, `1:3`, `3:1`) carry higher regularization because
/// longer spans naturally get slightly higher cosine similarity; this keeps clean
/// sentence-by-sentence `1:1` alignment unless merging genuinely improves correspondence.
const BEADS: &[(usize, usize, f32)] = &[
    (1, 1, 0.00),
    (1, 2, 0.08),
    (2, 1, 0.08),
    (2, 2, 0.24),
    (1, 3, 0.18),
    (3, 1, 0.18),
    (1, 0, 0.45),
    (0, 1, 0.45),
];

/// Configuration for DP bitext alignment.
#[derive(Debug, Clone, Copy)]
pub struct AlignConfig {
    /// Expected ratio `fr_chars / en_chars` for literary EN->FR prose (~1.12).
    pub expected_len_ratio: f32,
    /// Weight of the soft log-length-ratio penalty.
    pub len_penalty_weight: f32,
    /// Half-width of the diagonal Sakoe-Chiba search band (sentences).
    pub band_width: usize,
}

impl Default for AlignConfig {
    fn default() -> Self {
        Self {
            expected_len_ratio: 1.12,
            len_penalty_weight: 0.12,
            band_width: 24,
        }
    }
}

/// One aligned bitext bead pairing `de` English sentence(s) with `df` French sentence(s).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BitextBead {
    pub bead_index: usize,
    pub bead_type: String,
    pub en_sentence_indices: Vec<usize>,
    pub fr_sentence_indices: Vec<usize>,
    pub en_text: String,
    pub fr_text: String,
    /// Raw cosine similarity between the merged EN and FR embeddings (`0.0` for `1:0` / `0:1`).
    pub similarity: f32,
}

/// Precomputed exact L2-normalized embeddings for 1-, 2-, and 3-sentence contiguous spans.
pub struct SpanEmbeddingBank {
    /// Map `(start_idx, count)` -> L2-normalized embedding.
    pub map: HashMap<(usize, usize), Vec<f32>>,
}

impl SpanEmbeddingBank {
    /// Embed all 1-, 2-, and 3-sentence spans in one batched pass.
    pub fn build(sentences: &[TextSentence], embedder: &MultilingualEmbedder) -> Result<Self> {
        let mut keys = Vec::new();
        let mut texts = Vec::new();
        let n = sentences.len();

        for len in 1..=3 {
            if len > n {
                break;
            }
            for start in 0..=(n - len) {
                let joined = sentences[start..start + len]
                    .iter()
                    .map(|s| s.text.as_str())
                    .collect::<Vec<_>>()
                    .join(" ");
                keys.push((start, len));
                texts.push(joined);
            }
        }

        let vecs = embedder.encode(&texts)?;
        let mut map = HashMap::with_capacity(keys.len());
        for (k, v) in keys.into_iter().zip(vecs.into_iter()) {
            map.insert(k, v);
        }
        Ok(Self { map })
    }

    pub fn get(&self, start: usize, len: usize) -> Option<&[f32]> {
        self.map.get(&(start, len)).map(Vec::as_slice)
    }
}

/// Run optimal monotonic DP bitext alignment between `en` and `fr` sentences.
pub fn align_bitext(
    en: &[TextSentence],
    fr: &[TextSentence],
    en_bank: &SpanEmbeddingBank,
    fr_bank: &SpanEmbeddingBank,
    cfg: AlignConfig,
) -> Vec<BitextBead> {
    let n = en.len();
    let m = fr.len();
    if n == 0 && m == 0 {
        return Vec::new();
    }

    let neg_inf = f32::NEG_INFINITY;
    let stride = m + 1;
    let mut dp = vec![neg_inf; (n + 1) * stride];
    let mut back: Vec<(u8, u8)> = vec![(0, 0); (n + 1) * stride];
    dp[0] = 0.0;

    let ratio = if n > 0 { m as f32 / n as f32 } else { 1.0 };
    let band = cfg.band_width.max(n.abs_diff(m) + 10);

    for i in 0..=n {
        let diag_j = (i as f32 * ratio).round() as usize;
        let j_min = diag_j.saturating_sub(band);
        let j_max = (diag_j + band).min(m);

        for j in j_min..=j_max {
            let cur = dp[i * stride + j];
            if !cur.is_finite() {
                continue;
            }

            for &(de, df, bead_pen) in BEADS {
                let ni = i + de;
                let nj = j + df;
                if ni > n || nj > m {
                    continue;
                }
                let score = if de == 0 || df == 0 {
                    // Skip penalty scales softly so skipping doesn't beat weak valid matches.
                    -bead_pen
                } else {
                    let sim = match (en_bank.get(i, de), fr_bank.get(j, df)) {
                        (Some(ve), Some(vf)) => dot_f32(ve, vf),
                        _ => 0.0,
                    };
                    let en_chars: usize = en[i..ni].iter().map(|s| s.text.chars().count()).sum();
                    let fr_chars: usize = fr[j..nj].iter().map(|s| s.text.chars().count()).sum();
                    let actual_ratio = (fr_chars.max(1) as f32) / (en_chars.max(1) as f32);
                    let len_pen =
                        cfg.len_penalty_weight * (actual_ratio / cfg.expected_len_ratio).ln().abs();
                    // Weight multi-sentence merges by `(de + df) / 2` so 1:1 + 1:1 and 2:2 live on
                    // the exact same additive scale (critical for fair DP comparison!).
                    let span_weight = 0.5 * (de + df) as f32;
                    span_weight * (sim - len_pen) - bead_pen
                };

                let cand = cur + score;
                let dst = ni * stride + nj;
                if cand > dp[dst] {
                    dp[dst] = cand;
                    back[dst] = (de as u8, df as u8);
                }
            }
        }
    }

    // Backtrack from (n, m) -> (0, 0)
    let mut steps = Vec::new();
    let mut ci = n;
    let mut cj = m;
    while ci > 0 || cj > 0 {
        let (de, df) = back[ci * stride + cj];
        if de == 0 && df == 0 {
            // Fallback if band missed (should not happen with adaptive band)
            if ci > 0 && cj > 0 {
                steps.push((ci - 1, 1, cj - 1, 1));
                ci -= 1;
                cj -= 1;
            } else if ci > 0 {
                steps.push((ci - 1, 1, cj, 0));
                ci -= 1;
            } else {
                steps.push((ci, 0, cj - 1, 1));
                cj -= 1;
            }
        } else {
            let de = de as usize;
            let df = df as usize;
            steps.push((ci - de, de, cj - df, df));
            ci -= de;
            cj -= df;
        }
    }
    steps.reverse();

    steps
        .into_iter()
        .enumerate()
        .map(|(bead_index, (ei, de, fj, df))| {
            let en_sentence_indices: Vec<usize> = (ei..ei + de).collect();
            let fr_sentence_indices: Vec<usize> = (fj..fj + df).collect();
            let en_text = en[ei..ei + de]
                .iter()
                .map(|s| s.text.as_str())
                .collect::<Vec<_>>()
                .join(" ");
            let fr_text = fr[fj..fj + df]
                .iter()
                .map(|s| s.text.as_str())
                .collect::<Vec<_>>()
                .join(" ");
            let similarity = if de > 0 && df > 0 {
                match (en_bank.get(ei, de), fr_bank.get(fj, df)) {
                    (Some(ve), Some(vf)) => dot_f32(ve, vf),
                    _ => 0.0,
                }
            } else {
                0.0
            };
            BitextBead {
                bead_index,
                bead_type: format!("{de}:{df}"),
                en_sentence_indices,
                fr_sentence_indices,
                en_text,
                fr_text,
                similarity,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use audiobook_prosody::TextSpan;

    fn mk_sent(idx: usize, text: &str) -> TextSentence {
        TextSentence {
            index: idx,
            paragraph_index: 0,
            text: text.to_string(),
            span: TextSpan {
                start_byte: idx * 10,
                end_byte: idx * 10 + text.len(),
            },
        }
    }

    #[test]
    fn dp_aligns_1_to_2_literary_sentence_split_cleanly() {
        // EN has 2 sentences; FR translates EN[0] as 2 sentences (FR[0]+FR[1]) and EN[1] as FR[2].
        let en = vec![
            mk_sent(
                0,
                "Then came the night of the first falling star, and people watched.",
            ),
            mk_sent(1, "Ogilvy walked across the common."),
        ];
        let fr = vec![
            mk_sent(0, "Puis vint la nuit où tomba le premier météore."),
            mk_sent(1, "Les gens observaient le ciel."),
            mk_sent(2, "Ogilvy traversa la lande."),
        ];

        let mut en_map = HashMap::new();
        let mut fr_map = HashMap::new();
        // Unit basis vectors: topic A = [1, 0], topic B = [0, 1]
        en_map.insert((0, 1), vec![1.0, 0.0]);
        en_map.insert((1, 1), vec![0.0, 1.0]);
        en_map.insert((0, 2), vec![0.707, 0.707]);

        fr_map.insert((0, 1), vec![0.85, 0.0]);
        fr_map.insert((1, 1), vec![0.80, 0.0]);
        fr_map.insert((2, 1), vec![0.0, 1.0]);
        fr_map.insert((0, 2), vec![0.99, 0.0]); // exact match for EN[0] when merged!
        fr_map.insert((1, 2), vec![0.5, 0.5]);
        fr_map.insert((0, 3), vec![0.7, 0.7]);

        let beads = align_bitext(
            &en,
            &fr,
            &SpanEmbeddingBank { map: en_map },
            &SpanEmbeddingBank { map: fr_map },
            AlignConfig::default(),
        );
        assert_eq!(beads.len(), 2, "got: {beads:?}");
        assert_eq!(beads[0].bead_type, "1:2");
        assert_eq!(beads[0].en_sentence_indices, vec![0]);
        assert_eq!(beads[0].fr_sentence_indices, vec![0, 1]);
        assert_eq!(beads[1].bead_type, "1:1");
        assert_eq!(beads[1].en_sentence_indices, vec![1]);
        assert_eq!(beads[1].fr_sentence_indices, vec![2]);
    }
}
