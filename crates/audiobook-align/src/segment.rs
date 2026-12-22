//! Literary sentence, paragraph, and clause segmentation for English and French prose
//! with exact UTF-8 byte spans (`TextSpan`) preserved from the original chapter text.

use audiobook_prosody::TextSpan;
use serde::{Deserialize, Serialize};

/// A single segmented sentence inside a chapter with exact UTF-8 byte provenance.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextSentence {
    pub index: usize,
    pub paragraph_index: usize,
    pub text: String,
    pub span: TextSpan,
}

/// Split a chapter into sentences while preserving paragraph boundaries (`\n\n`) and exact
/// UTF-8 byte offsets into `source`.
///
/// Handles common EN/FR abbreviations (`Mr.`, `Mrs.`, `Dr.`, `St.`, `M.`, `Mme.`, `etc.`),
/// ellipses (`...`, `…`), closing quotes (`"`, `”`, `’`, `»`), and French dialogue dashes.
pub fn segment_sentences(source: &str) -> Vec<TextSentence> {
    let mut sentences = Vec::new();
    let para_ranges = split_paragraph_spans(source);

    for (para_idx, (p_start, p_end)) in para_ranges.into_iter().enumerate() {
        let para = &source[p_start..p_end];
        let local_spans = split_paragraph_into_sentences(para);
        for (l_start, l_end) in local_spans {
            let abs_start = p_start + l_start;
            let abs_end = p_start + l_end;
            let slice = &source[abs_start..abs_end];
            let (trim_s, trim_e) = trim_byte_bounds(slice);
            if trim_s < trim_e {
                let start_byte = abs_start + trim_s;
                let end_byte = abs_start + trim_e;
                sentences.push(TextSentence {
                    index: sentences.len(),
                    paragraph_index: para_idx,
                    text: source[start_byte..end_byte].to_string(),
                    span: TextSpan {
                        start_byte,
                        end_byte,
                    },
                });
            }
        }
    }

    sentences
}

/// Split a clause/sentence string into candidate sub-clauses at punctuation boundaries
/// (`—`, `--`, `;`, `:`, `,`, `.`, `!`, `?`, `…`) returning byte ranges inside `text`.
///
/// Used to project mid-sentence EN acoustic change-points onto natural French clause splits.
pub fn split_french_at_relative_pos(text: &str, rel_pos: f32) -> Option<(String, String)> {
    let total_chars = text.chars().count();
    if total_chars < 24 {
        return None;
    }

    let target_char = ((total_chars as f32) * rel_pos.clamp(0.15, 0.85)).round() as usize;
    let mut best_byte: Option<usize> = None;
    let mut best_dist = usize::MAX;
    let mut best_priority = 0u8;

    let chars: Vec<(usize, char)> = text.char_indices().collect();
    for idx in 1..chars.len().saturating_sub(1) {
        let (_byte_pos, ch) = chars[idx];
        let next_byte = chars[idx + 1].0;
        let next_ch = chars[idx + 1].1;

        // Only split right AFTER punctuation followed by whitespace (or opening dash/quote).
        let priority = match ch {
            '.' | '!' | '?' | '…' if next_ch.is_whitespace() => 3,
            ';' | ':' | '—' | '–' if next_ch.is_whitespace() => 2,
            ',' if next_ch.is_whitespace() => 1,
            _ => 0,
        };
        if priority == 0 {
            continue;
        }

        // Enforce minimum viable side length (>= 10 chars on both sides).
        if idx < 10 || chars.len().saturating_sub(idx) < 10 {
            continue;
        }

        let dist = idx.abs_diff(target_char);
        // Prefer closer split; break ties / slight distance trade-offs by punctuation strength.
        let effective_dist = dist.saturating_sub((priority as usize) * 4);
        let best_eff = best_dist.saturating_sub((best_priority as usize) * 4);
        if best_byte.is_none() || effective_dist < best_eff {
            best_byte = Some(next_byte);
            best_dist = dist;
            best_priority = priority;
        }
    }

    let split_at = best_byte?;
    let left = text[..split_at].trim().to_string();
    let right = text[split_at..].trim().to_string();
    if left.is_empty() || right.is_empty() {
        None
    } else {
        Some((left, right))
    }
}

fn split_paragraph_spans(source: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let bytes = source.as_bytes();
    let mut start: Option<usize> = None;
    let mut i = 0;

    while i < bytes.len() {
        // Detect blank line (`\n\n` or `\r\n\r\n` with optional spaces/tabs between newlines)
        if bytes[i] == b'\n' {
            let mut j = i + 1;
            while j < bytes.len() && (bytes[j] == b' ' || bytes[j] == b'\t' || bytes[j] == b'\r') {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'\n' {
                if let Some(s) = start.take() {
                    spans.push((s, i));
                }
                i = j + 1;
                continue;
            }
        }
        if start.is_none() && !bytes[i].is_ascii_whitespace() {
            start = Some(i);
        }
        i += 1;
    }

    if let Some(s) = start {
        spans.push((s, bytes.len()));
    }
    spans
}

fn split_paragraph_into_sentences(para: &str) -> Vec<(usize, usize)> {
    let chars: Vec<(usize, char)> = para.char_indices().collect();
    let mut spans = Vec::new();
    let mut sent_start = 0usize;
    let mut i = 0usize;

    while i < chars.len() {
        let (byte_pos, ch) = chars[i];
        let is_terminal = matches!(ch, '.' | '!' | '?' | '…');
        if !is_terminal {
            i += 1;
            continue;
        }

        // Consume consecutive terminal punctuation (`...`, `?!`, `!!`)
        let mut end_idx = i;
        while end_idx + 1 < chars.len() && matches!(chars[end_idx + 1].1, '.' | '!' | '?' | '…') {
            end_idx += 1;
        }

        // Skip abbreviations on single period (`Mr.`, `Dr.`, `M.`, `Mme.`, `St.`, `etc.`)
        if ch == '.' && end_idx == i && is_abbreviation(&para[sent_start..byte_pos]) {
            i = end_idx + 1;
            continue;
        }

        // Consume immediately trailing closing quotes / parentheses / brackets
        while end_idx + 1 < chars.len()
            && matches!(
                chars[end_idx + 1].1,
                '"' | '”' | '\'' | '’' | '»' | ')' | ']'
            )
        {
            end_idx += 1;
        }

        // Check what follows: must be end-of-paragraph or whitespace followed by a sentence starter
        let next_idx = end_idx + 1;
        if next_idx >= chars.len() {
            spans.push((sent_start, para.len()));
            sent_start = para.len();
            break;
        }

        if chars[next_idx].1.is_whitespace() {
            let mut look = next_idx;
            while look < chars.len() && chars[look].1.is_whitespace() {
                look += 1;
            }
            if look >= chars.len() {
                spans.push((sent_start, para.len()));
                sent_start = para.len();
                break;
            }
            let starter = chars[look].1;
            // Do not split after `!` or `?` followed immediately by a lowercase dialogue tag
            // (`"Help!" cried Ogilvy.` / `« Ciel ! » s'écria Ogilvy.`)
            let is_lowercase_tag = starter.is_lowercase();
            if !is_lowercase_tag {
                let split_byte = chars[next_idx].0;
                spans.push((sent_start, split_byte));
                sent_start = chars[look].0;
                i = look;
                continue;
            }
        }

        i = end_idx + 1;
    }

    if sent_start < para.len() {
        spans.push((sent_start, para.len()));
    }
    spans
}

fn is_abbreviation(prefix_before_dot: &str) -> bool {
    let token = prefix_before_dot
        .rsplit(|c: char| c.is_whitespace() || matches!(c, '"' | '“' | '«' | '(' | '-' | '—'))
        .next()
        .unwrap_or("");
    if token.is_empty() {
        return false;
    }
    // Single uppercase initial (`H.` in `H. G. Wells`, `M.` in French `Monsieur`)
    if token.chars().count() == 1 && token.chars().all(|c| c.is_uppercase()) {
        return true;
    }
    matches!(
        token.to_ascii_lowercase().as_str(),
        "mr" | "mrs"
            | "ms"
            | "dr"
            | "prof"
            | "st"
            | "jr"
            | "sr"
            | "vs"
            | "etc"
            | "fig"
            | "no"
            | "mme"
            | "mmes"
            | "mlle"
            | "mlles"
            | "mm"
            | "mgr"
            | "vol"
            | "ch"
            | "chap"
            | "p"
            | "pp"
    )
}

fn trim_byte_bounds(s: &str) -> (usize, usize) {
    let start = s
        .char_indices()
        .find(|(_, c)| !c.is_whitespace())
        .map(|(i, _)| i)
        .unwrap_or(s.len());
    let end = s
        .char_indices()
        .rev()
        .find(|(_, c)| !c.is_whitespace())
        .map(|(i, c)| i + c.len_utf8())
        .unwrap_or(start);
    (start, end)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segments_literary_en_and_fr_preserving_abbreviations_and_dialogue_tags() {
        let en = "Mr. Ogilvy stood still. \"Good heavens!\" cried he. \"There are men in it!\"\n\nThen came the night.";
        let sents = segment_sentences(en);
        assert_eq!(sents.len(), 4, "got: {sents:?}");
        assert_eq!(sents[0].text, "Mr. Ogilvy stood still.");
        assert_eq!(sents[1].text, "\"Good heavens!\" cried he.");
        assert_eq!(sents[2].text, "\"There are men in it!\"");
        assert_eq!(sents[3].text, "Then came the night.");
        assert_eq!(sents[3].paragraph_index, 1);

        for s in &sents {
            assert_eq!(&en[s.span.start_byte..s.span.end_byte], s.text);
        }

        let fr = "--Ciel! s’écria Ogilvy, il y a des hommes là-dedans! Il faut prévenir la police.";
        let fr_sents = segment_sentences(fr);
        assert_eq!(fr_sents.len(), 2, "got: {fr_sents:?}");
        assert_eq!(
            fr_sents[0].text,
            "--Ciel! s’écria Ogilvy, il y a des hommes là-dedans!"
        );
        assert_eq!(fr_sents[1].text, "Il faut prévenir la police.");
    }

    #[test]
    fn splits_french_sentence_near_relative_changepoint() {
        let s =
            "La route était calme sous la pluie fine, puis soudain un camion surgit du virage !";
        let (left, right) = split_french_at_relative_pos(s, 0.5).expect("should split at comma");
        assert_eq!(left, "La route était calme sous la pluie fine,");
        assert_eq!(right, "puis soudain un camion surgit du virage !");
    }
}
