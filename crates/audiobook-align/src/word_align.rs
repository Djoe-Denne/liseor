//! Cross-lingual (`EN -> FR` and `FR -> FR`) word-level emphasis projection.
//!
//! Maps expressively elongated source-language content words (detected by `audiobook-prosody`)
//! onto their exact French target words using a hybrid 3-signal scorer:
//! 1. Diacritic-normalized orthographic / cognate similarity (`"vast" <-> "vaste"`, exact `FR <-> FR`),
//! 2. Optional `LaBSE` / `XLM-RoBERTa` multilingual cosine similarity (`"scholar" <-> "lettré"`),
//! 3. Soft monotonic relative-position prior (`sigma = 0.35`, tolerant to EN/FR adjective reordering).

use std::collections::HashSet;

use audiobook_prosody::EmphasizedWord;
use serde::{Deserialize, Serialize};

use crate::embedder::MultilingualEmbedder;

/// One source-language word elongation projected onto its corresponding French target word.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProjectedWordEmphasis {
    pub source_word: String,
    pub fr_word: String,
    /// 0-based index among tokenized French content/surface words in the unit or block text.
    pub fr_word_index: usize,
    /// Relative position `[0.0..=1.0]` of `fr_word` inside the French unit/block text.
    pub fr_relative_pos: f32,
    pub source_elongation_ratio: f32,
    pub source_z_duration: f32,
    pub alignment_confidence: f32,
    /// Conservative recommended vowel-nucleus stretch in milliseconds (`45..=85 ms`).
    pub target_vowel_stretch_ms: u32,
}

#[derive(Debug, Clone)]
struct FrToken {
    index: usize,
    surface: String,
    normalized: String,
    rel_pos: f32,
    is_content: bool,
}

/// Tokenize a French sentence/block into clean surface words (splitting elisions like `l'espace`
/// into `espace` while preserving sequential word positions).
pub fn tokenize_french_words(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for chunk in text.split(|c: char| c.is_whitespace() || matches!(c, '—' | '–' | '/')) {
        let trimmed = chunk.trim_matches(|c: char| !c.is_alphabetic());
        if trimmed.is_empty() {
            continue;
        }
        // Split French elided proclitics (`l'espace`, `d'indices`, `s'exécute`, `qu'une`) so
        // the lexical stem (`espace`, `indices`, `exécute`) matches cleanly.
        if let Some(pos) = trimmed.find(['\'', '’']) {
            let prefix = &trimmed[..pos];
            let suffix = &trimmed[pos + trimmed[pos..].chars().next().map_or(1, char::len_utf8)..];
            let clean_suf = suffix.trim_matches(|c: char| !c.is_alphabetic());
            if prefix.chars().count() <= 2 && clean_suf.chars().count() >= 2 {
                out.push(clean_suf.to_string());
                continue;
            }
        }
        out.push(trimmed.to_string());
    }
    out
}

/// Project source-language emphasized words onto their target French words.
///
/// When `embedder` (`LaBSE` / multilingual encoder) is supplied, non-cognate cross-lingual pairs
/// (e.g. `"shadow" -> "ombre"`, `"scholar" -> "lettré"`) are aligned semantically in a single
/// batched forward pass. Without an embedder, cognate + same-language + positional matching runs
/// deterministically on CPU with 0 VRAM.
pub fn project_word_emphases(
    fr_text: &str,
    emphasized: &[EmphasizedWord],
    embedder: Option<&MultilingualEmbedder>,
) -> Vec<ProjectedWordEmphasis> {
    if emphasized.is_empty() || fr_text.trim().is_empty() {
        return Vec::new();
    }

    let raw_words = tokenize_french_words(fr_text);
    if raw_words.is_empty() {
        return Vec::new();
    }
    let total_fr = raw_words.len();
    let fr_tokens: Vec<FrToken> = raw_words
        .into_iter()
        .enumerate()
        .map(|(index, surface)| {
            let normalized = normalize_ascii_stem(&surface);
            let rel_pos = if total_fr <= 1 {
                0.5
            } else {
                index as f32 / (total_fr - 1) as f32
            };
            let is_content = normalized.chars().count() >= 3 && !is_french_stopword(&surface);
            FrToken {
                index,
                surface,
                normalized,
                rel_pos,
                is_content,
            }
        })
        .collect();

    let content_indices: Vec<usize> = fr_tokens
        .iter()
        .enumerate()
        .filter(|(_, t)| t.is_content)
        .map(|(i, _)| i)
        .collect();
    if content_indices.is_empty() {
        return Vec::new();
    }

    // Optional single-batch multilingual embedding of source emphasized words + candidate FR words.
    let sem_matrix: Option<Vec<Vec<f32>>> = embedder.and_then(|emb| {
        let mut batch = Vec::with_capacity(emphasized.len() + content_indices.len());
        for src in emphasized {
            batch.push(src.word.to_lowercase());
        }
        for &ci in &content_indices {
            batch.push(fr_tokens[ci].surface.to_lowercase());
        }
        let vecs = emb.encode(&batch).ok()?;
        if vecs.len() != batch.len() {
            return None;
        }
        let n_src = emphasized.len();
        let mut sims = vec![vec![0.0f32; content_indices.len()]; n_src];
        for s_idx in 0..n_src {
            for c_pos in 0..content_indices.len() {
                sims[s_idx][c_pos] =
                    dot_product(&vecs[s_idx], &vecs[n_src + c_pos]).clamp(0.0, 1.0);
            }
        }
        Some(sims)
    });

    let mut used_fr: HashSet<usize> = HashSet::new();
    let mut projected = Vec::new();

    for (s_idx, src) in emphasized.iter().enumerate() {
        let src_norm = normalize_ascii_stem(&src.word);
        if src_norm.len() < 3 {
            continue;
        }

        let mut best: Option<(usize, f32)> = None;
        for (c_pos, &tok_idx) in content_indices.iter().enumerate() {
            if used_fr.contains(&tok_idx) {
                continue;
            }
            let tok = &fr_tokens[tok_idx];
            let ortho = orthographic_cognate_score(&src_norm, &tok.normalized);
            let pos_delta = src.relative_pos - tok.rel_pos;
            let pos_prior = (-(pos_delta * pos_delta) / (2.0 * 0.35 * 0.35)).exp();

            let (score, accepted) = if let Some(ref sims) = sem_matrix {
                let sem = sims[s_idx][c_pos];
                let combined = if ortho >= 0.88 {
                    0.85 * ortho + 0.15 * pos_prior
                } else {
                    0.62 * sem + 0.23 * ortho + 0.15 * pos_prior
                };
                (combined, combined >= 0.50 && (sem >= 0.45 || ortho >= 0.65))
            } else {
                let combined = 0.78 * ortho + 0.22 * pos_prior;
                (combined, ortho >= 0.55 && combined >= 0.55)
            };

            if accepted && best.is_none_or(|(_, b_score)| score > b_score) {
                best = Some((tok_idx, score));
            }
        }

        if let Some((tok_idx, conf)) = best {
            used_fr.insert(tok_idx);
            let tok = &fr_tokens[tok_idx];
            let excess = (src.elongation_ratio - 1.35).clamp(0.0, 1.40);
            let target_vowel_stretch_ms = (42.0 + excess * 34.0).round().clamp(45.0, 85.0) as u32;
            projected.push(ProjectedWordEmphasis {
                source_word: src.word.clone(),
                fr_word: tok.surface.clone(),
                fr_word_index: tok.index,
                fr_relative_pos: tok.rel_pos,
                source_elongation_ratio: src.elongation_ratio,
                source_z_duration: src.z_duration,
                alignment_confidence: conf,
                target_vowel_stretch_ms,
            });
        }
    }

    projected.sort_by_key(|p| p.fr_word_index);
    projected
}

fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Strip French accents and non-alphabetic characters to produce an ASCII comparison key.
pub fn normalize_ascii_stem(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.trim().to_lowercase().chars() {
        let mapped = match ch {
            'à' | 'á' | 'â' | 'ä' => 'a',
            'ç' => 'c',
            'è' | 'é' | 'ê' | 'ë' => 'e',
            'ì' | 'í' | 'î' | 'ï' => 'i',
            'ò' | 'ó' | 'ô' | 'ö' => 'o',
            'ù' | 'ú' | 'û' | 'ü' => 'u',
            'œ' => {
                out.push_str("oe");
                continue;
            }
            'æ' => {
                out.push_str("ae");
                continue;
            }
            c if c.is_ascii_alphabetic() => c,
            _ => continue,
        };
        out.push(mapped);
    }
    out
}

/// Orthographic / cognate similarity in `[0.0..=1.0]` combining exact/stem match and
/// Sørensen–Dice character bigram similarity (catches `vast <-> vaste`, `structure <-> structure`,
/// `monstrous <-> monstrueux`, `inscriptions <-> inscription`).
pub fn orthographic_cognate_score(a: &str, b: &str) -> f32 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    if a == b {
        return 1.0;
    }
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    let min_len = ab.len().min(bb.len());
    let max_len = ab.len().max(bb.len());
    if min_len >= 4 {
        let common_prefix = ab.iter().zip(bb.iter()).take_while(|(x, y)| x == y).count();
        if common_prefix == min_len && max_len <= min_len + 2 {
            return 0.92;
        }
    }
    if min_len < 2 {
        return 0.0;
    }
    let a_bi: Vec<&[u8]> = ab.windows(2).collect();
    let b_bi: Vec<&[u8]> = bb.windows(2).collect();
    let mut used = vec![false; b_bi.len()];
    let mut matches = 0usize;
    for bg in &a_bi {
        if let Some(pos) = b_bi
            .iter()
            .enumerate()
            .position(|(idx, cand)| !used[idx] && cand == bg)
        {
            used[pos] = true;
            matches += 1;
        }
    }
    (2.0 * matches as f32) / ((a_bi.len() + b_bi.len()) as f32)
}

fn is_french_stopword(word: &str) -> bool {
    let low = word.to_lowercase();
    matches!(
        low.as_str(),
        "le" | "la"
            | "les"
            | "un"
            | "une"
            | "des"
            | "de"
            | "du"
            | "au"
            | "aux"
            | "et"
            | "ou"
            | "où"
            | "mais"
            | "donc"
            | "car"
            | "que"
            | "qui"
            | "dont"
            | "dans"
            | "sur"
            | "sous"
            | "par"
            | "pour"
            | "avec"
            | "sans"
            | "chez"
            | "vers"
            | "entre"
            | "est"
            | "sont"
            | "était"
            | "étaient"
            | "avait"
            | "avaient"
            | "ont"
            | "être"
            | "avoir"
            | "il"
            | "elle"
            | "ils"
            | "elles"
            | "nous"
            | "vous"
            | "je"
            | "tu"
            | "on"
            | "ce"
            | "cet"
            | "cette"
            | "ces"
            | "son"
            | "sa"
            | "ses"
            | "leur"
            | "leurs"
            | "notre"
            | "votre"
            | "ne"
            | "pas"
            | "plus"
            | "très"
            | "bien"
            | "tout"
            | "tous"
            | "toute"
            | "toutes"
            | "comme"
            | "alors"
            | "quand"
            | "si"
            | "aussi"
            | "encore"
            | "même"
            | "peut"
            | "fait"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_emph(word: &str, rel_pos: f32, ratio: f32) -> EmphasizedWord {
        EmphasizedWord {
            word_index: 0,
            word: word.to_string(),
            relative_pos: rel_pos,
            active_duration_ms: 560,
            expected_duration_ms: 300,
            elongation_ratio: ratio,
            z_duration: 2.1,
            z_rms: 0.4,
            f0_semitones: Some(1.2),
        }
    }

    #[test]
    fn projects_cognate_and_same_language_word_emphases_accurately() {
        let fr = "Ils entrent dans une salle particulièrement vaste, puis observent une nouvelle structure.";
        let emphs = vec![
            mk_emph("VAST", 0.45, 1.85),
            mk_emph("STRUCTURE", 0.95, 1.60),
        ];
        let proj = project_word_emphases(fr, &emphs, None);
        assert_eq!(proj.len(), 2);
        assert_eq!(proj[0].fr_word, "vaste");
        assert!(proj[0].target_vowel_stretch_ms >= 50 && proj[0].target_vowel_stretch_ms <= 85);
        assert_eq!(proj[1].fr_word, "structure");
        assert!(proj[1].alignment_confidence >= 0.90);
    }

    #[test]
    fn handles_elided_french_nouns_and_rejects_stopwords() {
        let fr = "Une ombre se dresse au centre de l’espace silencieux.";
        let emphs = vec![mk_emph("ESPACE", 0.85, 1.70)];
        let proj = project_word_emphases(fr, &emphs, None);
        assert_eq!(proj.len(), 1);
        assert_eq!(proj[0].fr_word, "espace");
    }

    #[test]
    fn splits_em_dash_and_slash_compound_tokens_for_word_emphasis_projection() {
        // MED-09: `ombre—vaste/lumière` must split cleanly into individual words!
        let fr = "Une ombre—vaste/lumière s’étendait devant eux.";
        let emphs = vec![mk_emph("VAST", 0.35, 1.80)];
        let proj = project_word_emphases(fr, &emphs, None);
        assert_eq!(proj.len(), 1);
        assert_eq!(proj[0].fr_word, "vaste");
    }
}
