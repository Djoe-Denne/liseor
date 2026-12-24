//! # audiobook-align
//!
//! Pure-Rust EN-FR literary bitext alignment (Candle `LaBSE` / `XLM-RoBERTa` embeddings +
//! Vecalign/Bertalign-style DP) and triple-source projection (`Ebook EN` <-> `Ebook FR` <->
//! `Audiobook EN` word timings & acoustic prosody).

pub mod dp;
pub mod embedder;
pub mod segment;
pub mod triple;
pub mod word_align;

pub use dp::{align_bitext, AlignConfig, BitextBead, SpanEmbeddingBank};
pub use embedder::MultilingualEmbedder;
pub use segment::{segment_sentences, split_french_at_relative_pos, TextSentence};
pub use triple::{
    project_bitext_only, project_triple_source, project_triple_source_with_embedder, ProjectedUnit,
    TripleAlignmentReport,
};
pub use word_align::{
    normalize_ascii_stem, orthographic_cognate_score, project_word_emphases, tokenize_french_words,
    ProjectedWordEmphasis,
};
