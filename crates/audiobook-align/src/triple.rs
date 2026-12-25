//! Triple-Source projection (`Ebook EN` <-> `Ebook FR` <-> `Audiobook EN` + `Prosody`).
//!
//! Uses exact UTF-8 `TextSpan` provenance from `wav2vec2-rs` to link each aligned EN-FR bead
//! to its exact `[start_ms, end_ms]` interval and prosodic profile in the English audiobook,
//! and automatically splits beads into sub-clause `DeliveryUnit`s whenever an internal
//! acoustic change-point (e.g. a calm-to-panic shift mid-sentence) is detected.

use audiobook_prosody::{summarize_word_span, ChapterProsodyReport, ProsodicSpanSummary, TextSpan};
use serde::{Deserialize, Serialize};

use crate::dp::BitextBead;
use crate::embedder::MultilingualEmbedder;
use crate::segment::{split_french_at_relative_pos, TextSentence};
use crate::word_align::{project_word_emphases, ProjectedWordEmphasis};

/// One projected French delivery unit enriched with its aligned English source text,
/// exact English audiobook time window, and acoustic prosody summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProjectedUnit {
    pub unit_index: usize,
    pub bead_index: usize,
    pub bead_type: String,
    pub paragraph_index_fr: Option<usize>,
    pub split_from_changepoint: bool,
    pub bitext_similarity: f32,
    pub en_text: String,
    pub fr_text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub en_span: Option<TextSpan>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fr_span: Option<TextSpan>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prosody: Option<ProsodicSpanSummary>,
    /// Expressively elongated source-language words projected onto target French words.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub word_emphases: Vec<ProjectedWordEmphasis>,
}

/// Complete triple-source alignment report for one chapter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TripleAlignmentReport {
    pub en_sentence_count: usize,
    pub fr_sentence_count: usize,
    pub bead_count: usize,
    pub unit_count: usize,
    pub changepoint_splits: usize,
    pub median_similarity: f32,
    pub min_similarity: f32,
    pub unmapped_audio_beads: usize,
    pub units: Vec<ProjectedUnit>,
}

/// Project aligned EN-FR bitext beads without audio/prosody (text-only full-book audit mode).
pub fn project_bitext_only(
    en_sentences: &[TextSentence],
    fr_sentences: &[TextSentence],
    beads: &[BitextBead],
) -> TripleAlignmentReport {
    let mut sims: Vec<f32> = beads
        .iter()
        .filter(|b| !b.en_sentence_indices.is_empty() && !b.fr_sentence_indices.is_empty())
        .map(|b| b.similarity)
        .collect();
    sims.sort_by(|a, b| a.total_cmp(b));
    let median_similarity = if sims.is_empty() {
        0.0
    } else {
        sims[sims.len() / 2]
    };
    let min_similarity = sims.first().copied().unwrap_or(0.0);

    let units: Vec<ProjectedUnit> = beads
        .iter()
        .enumerate()
        .map(|(unit_index, bead)| {
            let en_span = span_for_indices(en_sentences, &bead.en_sentence_indices);
            let fr_span = span_for_indices(fr_sentences, &bead.fr_sentence_indices);
            let para_fr = bead
                .fr_sentence_indices
                .first()
                .and_then(|&idx| fr_sentences.get(idx))
                .map(|s| s.paragraph_index);
            ProjectedUnit {
                unit_index,
                bead_index: bead.bead_index,
                bead_type: bead.bead_type.clone(),
                paragraph_index_fr: para_fr,
                split_from_changepoint: false,
                bitext_similarity: bead.similarity,
                en_text: bead.en_text.clone(),
                fr_text: bead.fr_text.clone(),
                en_span,
                fr_span,
                prosody: None,
                word_emphases: Vec::new(),
            }
        })
        .collect();

    TripleAlignmentReport {
        en_sentence_count: en_sentences.len(),
        fr_sentence_count: fr_sentences.len(),
        bead_count: beads.len(),
        unit_count: units.len(),
        changepoint_splits: 0,
        median_similarity,
        min_similarity,
        unmapped_audio_beads: 0,
        units,
    }
}

/// Project aligned EN-FR bitext beads onto `wav2vec2-rs` word timings & `audiobook-prosody`
/// curves, splitting beads when an internal acoustic change-point falls cleanly inside them.
pub fn project_triple_source(
    en_source_text: &str,
    en_sentences: &[TextSentence],
    fr_sentences: &[TextSentence],
    beads: &[BitextBead],
    prosody: &ChapterProsodyReport,
) -> TripleAlignmentReport {
    project_triple_source_with_embedder(
        en_source_text,
        en_sentences,
        fr_sentences,
        beads,
        prosody,
        None,
    )
}

/// Same as [`project_triple_source`], additionally using an optional [`MultilingualEmbedder`]
/// (`LaBSE` / `XLM-RoBERTa`) to project expressively elongated non-cognate source words onto their
/// target French words.
pub fn project_triple_source_with_embedder(
    en_source_text: &str,
    en_sentences: &[TextSentence],
    fr_sentences: &[TextSentence],
    beads: &[BitextBead],
    prosody: &ChapterProsodyReport,
    embedder: Option<&MultilingualEmbedder>,
) -> TripleAlignmentReport {
    let mut units = Vec::with_capacity(beads.len() + prosody.change_points.len());
    let mut changepoint_splits = 0usize;
    let mut unmapped_audio_beads = 0usize;

    let mut sims: Vec<f32> = beads
        .iter()
        .filter(|b| !b.en_sentence_indices.is_empty() && !b.fr_sentence_indices.is_empty())
        .map(|b| b.similarity)
        .collect();
    sims.sort_by(|a, b| a.total_cmp(b));
    let median_similarity = if sims.is_empty() {
        0.0
    } else {
        sims[sims.len() / 2]
    };
    let min_similarity = sims.first().copied().unwrap_or(0.0);

    for bead in beads {
        let en_span = span_for_indices(en_sentences, &bead.en_sentence_indices);
        let fr_span = span_for_indices(fr_sentences, &bead.fr_sentence_indices);
        let para_fr = bead
            .fr_sentence_indices
            .first()
            .and_then(|&idx| fr_sentences.get(idx))
            .map(|s| s.paragraph_index);

        let word_range = en_span.and_then(|sp| find_word_range_for_span(prosody, sp));
        let summary = word_range.and_then(|(w0, w1)| summarize_word_span(prosody, w0, w1));
        if summary.is_none() && !bead.en_sentence_indices.is_empty() {
            unmapped_audio_beads += 1;
        }

        // Check whether a strong acoustic change-point falls strictly inside this bead's
        // English word range with at least 4 words on each side — if so, project the split
        // onto the French text!
        if let (Some((w0, w1)), Some(ref sum)) = (word_range, &summary) {
            if let Some(&cp_word) = sum
                .internal_change_point_words
                .iter()
                .find(|&&cp| cp >= w0 + 4 && w1 >= cp + 4)
            {
                let rel_pos = (cp_word - w0) as f32 / (w1 - w0).max(1) as f32;
                if let Some((fr_left, fr_right)) =
                    split_french_at_relative_pos(&bead.fr_text, rel_pos)
                {
                    let (en_left, en_right) =
                        split_en_by_word_index(en_source_text, prosody, en_span, w0, cp_word, w1);
                    let left_sum = summarize_word_span(prosody, w0, cp_word);
                    let right_sum = summarize_word_span(prosody, cp_word, w1);
                    changepoint_splits += 1;

                    let left_emph = left_sum
                        .as_ref()
                        .map(|s| project_word_emphases(&fr_left, &s.emphasized_words, embedder))
                        .unwrap_or_default();
                    let right_emph = right_sum
                        .as_ref()
                        .map(|s| project_word_emphases(&fr_right, &s.emphasized_words, embedder))
                        .unwrap_or_default();

                    units.push(ProjectedUnit {
                        unit_index: units.len(),
                        bead_index: bead.bead_index,
                        bead_type: bead.bead_type.clone(),
                        paragraph_index_fr: para_fr,
                        split_from_changepoint: true,
                        bitext_similarity: bead.similarity,
                        en_text: en_left,
                        fr_text: fr_left,
                        en_span,
                        fr_span,
                        prosody: left_sum,
                        word_emphases: left_emph,
                    });
                    units.push(ProjectedUnit {
                        unit_index: units.len(),
                        bead_index: bead.bead_index,
                        bead_type: bead.bead_type.clone(),
                        paragraph_index_fr: para_fr,
                        split_from_changepoint: true,
                        bitext_similarity: bead.similarity,
                        en_text: en_right,
                        fr_text: fr_right,
                        en_span,
                        fr_span,
                        prosody: right_sum,
                        word_emphases: right_emph,
                    });
                    continue;
                }
            }
        }

        let unit_emph = summary
            .as_ref()
            .map(|s| project_word_emphases(&bead.fr_text, &s.emphasized_words, embedder))
            .unwrap_or_default();

        units.push(ProjectedUnit {
            unit_index: units.len(),
            bead_index: bead.bead_index,
            bead_type: bead.bead_type.clone(),
            paragraph_index_fr: para_fr,
            split_from_changepoint: false,
            bitext_similarity: bead.similarity,
            en_text: bead.en_text.clone(),
            fr_text: bead.fr_text.clone(),
            en_span,
            fr_span,
            prosody: summary,
            word_emphases: unit_emph,
        });
    }

    TripleAlignmentReport {
        en_sentence_count: en_sentences.len(),
        fr_sentence_count: fr_sentences.len(),
        bead_count: beads.len(),
        unit_count: units.len(),
        changepoint_splits,
        median_similarity,
        min_similarity,
        unmapped_audio_beads,
        units,
    }
}

fn span_for_indices(sentences: &[TextSentence], indices: &[usize]) -> Option<TextSpan> {
    let first = sentences.get(*indices.first()?)?;
    let last = sentences.get(*indices.last()?)?;
    Some(TextSpan {
        start_byte: first.span.start_byte,
        end_byte: last.span.end_byte,
    })
}

fn find_word_range_for_span(
    prosody: &ChapterProsodyReport,
    span: TextSpan,
) -> Option<(usize, usize)> {
    let mut first: Option<usize> = None;
    let mut last: Option<usize> = None;

    for (idx, w) in prosody.words.iter().enumerate() {
        let Some(ws) = w.source_span else {
            continue;
        };
        // Overlap test: word span intersects sentence span
        if ws.end_byte > span.start_byte && ws.start_byte < span.end_byte {
            if first.is_none() {
                first = Some(idx);
            }
            last = Some(idx + 1);
        } else if ws.start_byte >= span.end_byte && first.is_some() {
            break;
        }
    }

    match (first, last) {
        (Some(s), Some(e)) if s < e => Some((s, e)),
        _ => None,
    }
}

fn split_en_by_word_index(
    en_source_text: &str,
    prosody: &ChapterProsodyReport,
    bead_en_span: Option<TextSpan>,
    w0: usize,
    split: usize,
    w1: usize,
) -> (String, String) {
    // Prefer slicing original mixed-case English prose (with quotes and punctuation intact!)
    // via UTF-8 `source_span` provenance from `wav2vec2-rs`.
    if let (Some(full_span), Some(split_span)) = (
        bead_en_span,
        prosody.words.get(split).and_then(|w| w.source_span),
    ) {
        let mut cut = split_span
            .start_byte
            .clamp(full_span.start_byte, full_span.end_byte);
        if en_source_text.is_char_boundary(full_span.start_byte)
            && en_source_text.is_char_boundary(full_span.end_byte)
        {
            // Snap `cut` left to a valid UTF-8 char boundary if an upstream span offset drifted
            // (e.g. CRLF vs LF line-ending normalization).
            while cut > full_span.start_byte && !en_source_text.is_char_boundary(cut) {
                cut -= 1;
            }
            // Walk left over an opening quote attached directly to the split word (e.g. `“There’s`).
            while cut > full_span.start_byte {
                if let Some((prev_idx, ch)) = en_source_text[full_span.start_byte..cut]
                    .char_indices()
                    .next_back()
                {
                    if matches!(ch, '“' | '"' | '‘' | '(') {
                        cut = full_span.start_byte + prev_idx;
                        continue;
                    }
                }
                break;
            }
            let left = en_source_text[full_span.start_byte..cut].trim().to_string();
            let right = en_source_text[cut..full_span.end_byte].trim().to_string();
            if !left.is_empty() && !right.is_empty() {
                return (left, right);
            }
        }
    }

    let left = prosody.words[w0..split]
        .iter()
        .map(|w| w.word.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    let right = prosody.words[split..w1]
        .iter()
        .map(|w| w.word.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    (left, right)
}
