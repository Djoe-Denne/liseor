//! Pure-Rust Candle inference engine for `ModernBookNLP` (`gasmichel/ModernBookNLP`,
//! `ModernBERT_T2000.safetensors`, built on `answerdotai/ModernBERT-large`).
//!
//! Architecture parity with `gasmichel/ModernBookNLP_QA` (`ModernQA` / `Baseline`):
//! - Backbone: `ModernBert` (`answerdotai/ModernBERT-large`, 28 layers, H=1024, RoPE local+global).
//! - Span representation: `concat(H[st], H[et])` of shape `[2*H]` (`2048`) for every quote and
//!   candidate person mention in a sliding context window (up to ~1900 subword tokens, ~512 overlap).
//! - Pairwise scoring head (`proj`):
//!   `Linear(4096 -> 2048) -> BatchNorm1d(2048, eval) -> GELU(erf) -> Linear(2048 -> 1)`
//!   producing a `[num_quotes, num_mentions]` score matrix, followed by softmax per quote and
//!   max-confidence merge across overlapping windows.

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::{Linear, Module, VarBuilder};
use candle_transformers::models::modernbert::{Config as ModernBertConfig, ModernBert};
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

/// Kind of candidate person mention fed to `ModernBookNLP`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MentionKind {
    Proper,
    Nominal,
    FirstPerson,
    ThirdPronoun,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextQuoteSpan {
    pub quote_idx: usize,
    pub byte_start: usize,
    pub byte_end: usize,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextMentionSpan {
    pub mention_idx: usize,
    pub byte_start: usize,
    pub byte_end: usize,
    pub text: String,
    pub kind: MentionKind,
}

/// One quote's attribution output across three evaluation modes:
/// 1. `raw_best_*`: exact `ModernBookNLP` softmax over all candidate mentions (`PROP + NOM + PRON`).
/// 2. `entity_only_*`: softmax restricted to non-3rd-person-pronoun mentions (`PROP + NOM + I`),
///    directly testing zero-coref resolution.
/// 3. `resolved_entity`: if `raw_best` picked a 3rd-person pronoun (`he`/`she`), resolves it via
///    nearest compatible entity mention or `entity_only` winner.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModernQaQuotePrediction {
    pub quote_idx: usize,
    pub quote_text: String,
    pub raw_best_mention: Option<String>,
    pub raw_best_kind: Option<MentionKind>,
    pub raw_best_prob: f32,
    pub entity_only_mention: Option<String>,
    pub entity_only_kind: Option<MentionKind>,
    pub entity_only_prob: f32,
    pub resolved_speaker: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModernQaChapterReport {
    pub quote_count: usize,
    pub mention_count: usize,
    pub window_count: usize,
    pub elapsed_ms: f64,
    pub predictions: Vec<ModernQaQuotePrediction>,
}

/// Pure-Rust `ModernBookNLP` (`ModernBERT-large` T2000) scorer.
pub struct ModernBookNlpQa {
    bert: ModernBert,
    proj_fc1: Linear,
    bn_scale: Tensor,
    bn_shift: Tensor,
    proj_fc2: Linear,
    tokenizer: Tokenizer,
    device: Device,
}

impl ModernBookNlpQa {
    /// Load `ModernBERT_T2000.safetensors`, `config.json`, and `tokenizer.json` from `model_dir`.
    pub fn load(model_dir: &Path, device_spec: &str) -> Result<Self> {
        let device = select_device(device_spec)?;
        let cfg_path = model_dir.join("config.json");
        let tok_path = model_dir.join("tokenizer.json");
        let weights_path = model_dir.join("ModernBERT_T2000.safetensors");

        // Strip `classifier_pooling` without `id2label` so candle's flattened Option<ClassifierConfig>
        // deserializes cleanly across all HF ModernBERT configs.
        let cfg_raw = std::fs::read_to_string(&cfg_path)
            .with_context(|| format!("Failed to read {}", cfg_path.display()))?;
        let mut cfg_val: serde_json::Value = serde_json::from_str(&cfg_raw)?;
        if let Some(obj) = cfg_val.as_object_mut() {
            if !obj.contains_key("id2label") {
                obj.remove("classifier_pooling");
            }
        }
        let config: ModernBertConfig = serde_json::from_value(cfg_val)
            .with_context(|| format!("Failed to parse ModernBERT config {}", cfg_path.display()))?;

        let mut tokenizer = Tokenizer::from_file(&tok_path)
            .map_err(|e| anyhow::anyhow!("Failed to load tokenizer {}: {e}", tok_path.display()))?;
        tokenizer.with_padding(None);
        let _ = tokenizer.with_truncation(None);

        // SAFETY: checkpoint file is immutable and read-only during inference.
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(
                std::slice::from_ref(&weights_path),
                DType::F32,
                &device,
            )
            .with_context(|| format!("Failed to mmap {}", weights_path.display()))?
        };

        // Candle's ModernBert expects `model.*` keys whereas ModernBookNLP saves `bert.*`.
        let bert_vb = vb
            .clone()
            .rename_f(|name| name.replacen("model.", "bert.", 1));
        let bert = ModernBert::load(bert_vb, &config)
            .context("Failed to load ModernBERT backbone from ModernBERT_T2000.safetensors")?;

        let hidden = config.hidden_size;
        let proj_fc1 = candle_nn::linear(hidden * 4, hidden * 2, vb.pp("proj.0"))
            .context("Failed to load proj.0")?;
        let bn_w = vb.get(hidden * 2, "proj.1.weight")?;
        let bn_b = vb.get(hidden * 2, "proj.1.bias")?;
        let bn_mean = vb.get(hidden * 2, "proj.1.running_mean")?;
        let bn_var = vb.get(hidden * 2, "proj.1.running_var")?;
        let bn_inv_std = (bn_var + 1e-5f64)?.sqrt()?.recip()?;
        let bn_scale = (&bn_w * &bn_inv_std)?;
        let bn_shift = (&bn_b - (&bn_mean * &bn_scale)?)?;
        let proj_fc2 =
            candle_nn::linear(hidden * 2, 1, vb.pp("proj.3")).context("Failed to load proj.3")?;

        Ok(Self {
            bert,
            proj_fc1,
            bn_scale,
            bn_shift,
            proj_fc2,
            tokenizer,
            device,
        })
    }

    /// Run `ModernBookNLP` (`ModernBERT-large` T2000) speaker attribution over a full English
    /// chapter string using overlapping ~1850-subword windows (~512-token overlap).
    pub fn attribute_chapter(&self, en_chapter: &str) -> Result<ModernQaChapterReport> {
        let t0 = Instant::now();
        let normalized = en_chapter.replace("\r\n", "\n");
        let en_chapter = normalized.as_str();
        let quotes = extract_en_quotes(en_chapter);
        let mentions = extract_en_person_mentions(en_chapter);

        if quotes.is_empty() || mentions.is_empty() {
            return Ok(ModernQaChapterReport {
                quote_count: quotes.len(),
                mention_count: mentions.len(),
                window_count: 0,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                predictions: Vec::new(),
            });
        }

        let windows = build_byte_windows(en_chapter, &self.tokenizer, 1850, 500)?;

        // Per-quote best across overlapping windows (exact `modern_qa.py` max-prob merge).
        let mut best_raw: HashMap<usize, (usize, f32)> = HashMap::new();
        let mut best_entity: HashMap<usize, (usize, f32)> = HashMap::new();

        for &(win_start, win_end) in &windows {
            let win_text = &en_chapter[win_start..win_end];
            let win_quotes: Vec<&TextQuoteSpan> = quotes
                .iter()
                .filter(|q| q.byte_start >= win_start && q.byte_end <= win_end)
                .collect();
            if win_quotes.is_empty() {
                continue;
            }
            let win_mentions: Vec<&TextMentionSpan> = mentions
                .iter()
                .filter(|m| m.byte_start >= win_start && m.byte_end <= win_end)
                .collect();
            if win_mentions.is_empty() {
                continue;
            }

            let enc = self
                .tokenizer
                .encode(win_text, true)
                .map_err(|e| anyhow::anyhow!("ModernBERT tokenization error: {e}"))?;
            let ids = enc.get_ids();
            let offsets = enc.get_offsets();
            let special = enc.get_special_tokens_mask();
            if ids.is_empty() {
                continue;
            }

            // Resolve inclusive (st, et) subword spans for quotes & mentions inside this window.
            let mut q_spans: Vec<(&TextQuoteSpan, usize, usize)> = Vec::new();
            for q in &win_quotes {
                if let Some((st, et)) = byte_span_to_token_span(
                    offsets,
                    special,
                    q.byte_start - win_start,
                    q.byte_end - win_start,
                ) {
                    q_spans.push((q, st, et));
                }
            }
            let mut m_spans: Vec<(&TextMentionSpan, usize, usize)> = Vec::new();
            for m in &win_mentions {
                if let Some((st, et)) = byte_span_to_token_span(
                    offsets,
                    special,
                    m.byte_start - win_start,
                    m.byte_end - win_start,
                ) {
                    m_spans.push((m, st, et));
                }
            }
            if q_spans.is_empty() || m_spans.is_empty() {
                continue;
            }

            let seq_len = ids.len();
            let input_ids = Tensor::from_slice(ids, (1, seq_len), &self.device)?;
            let att_mask = Tensor::ones((1, seq_len), DType::U32, &self.device)?;

            let hidden = self.bert.forward(&input_ids, &att_mask)?.i(0)?; // [seq_len, H]

            let q_emb = gather_span_endpoints(
                &hidden,
                &q_spans.iter().map(|&(_, s, e)| (s, e)).collect::<Vec<_>>(),
            )?;
            let m_emb = gather_span_endpoints(
                &hidden,
                &m_spans.iter().map(|&(_, s, e)| (s, e)).collect::<Vec<_>>(),
            )?;

            let score_mat = self.score_pairs(&q_emb, &m_emb)?; // [Q, M] on CPU Vec<Vec<f32>>

            for (qi, &(q, _, _)) in q_spans.iter().enumerate() {
                let raw_logits = &score_mat[qi];

                // Mode 1: All mentions NOT strictly inside this quote (exact ModernBookNLP)
                let mut valid_all: Vec<(usize, f32)> = Vec::new();
                // Mode 2: Non-3rd-person-pronoun mentions (`Proper`, `Nominal`, `FirstPerson`)
                let mut valid_ent: Vec<(usize, f32)> = Vec::new();

                for (mi, &(m, _, _)) in m_spans.iter().enumerate() {
                    let inside_quote = m.byte_start >= q.byte_start && m.byte_end <= q.byte_end;
                    if inside_quote {
                        continue;
                    }
                    let logit = raw_logits[mi];
                    valid_all.push((m.mention_idx, logit));
                    if m.kind != MentionKind::ThirdPronoun {
                        valid_ent.push((m.mention_idx, logit));
                    }
                }

                if let Some((best_m, best_p)) = softmax_argmax(&valid_all) {
                    best_raw
                        .entry(q.quote_idx)
                        .and_modify(|e| {
                            if best_p > e.1 {
                                *e = (best_m, best_p);
                            }
                        })
                        .or_insert((best_m, best_p));
                }
                if let Some((best_m, best_p)) = softmax_argmax(&valid_ent) {
                    best_entity
                        .entry(q.quote_idx)
                        .and_modify(|e| {
                            if best_p > e.1 {
                                *e = (best_m, best_p);
                            }
                        })
                        .or_insert((best_m, best_p));
                }
            }
        }

        let mut predictions = Vec::with_capacity(quotes.len());
        for q in &quotes {
            let (raw_text, raw_kind, raw_prob) = match best_raw.get(&q.quote_idx) {
                Some(&(mi, p)) => (Some(mentions[mi].text.clone()), Some(mentions[mi].kind), p),
                None => (None, None, 0.0),
            };
            let (ent_text, ent_kind, ent_prob) = match best_entity.get(&q.quote_idx) {
                Some(&(mi, p)) => (Some(mentions[mi].text.clone()), Some(mentions[mi].kind), p),
                None => (None, None, 0.0),
            };

            // Mode 3: resolve pronoun hits cleanly to canonical speaker label
            let resolved_speaker = match raw_kind {
                Some(MentionKind::FirstPerson) => Some("protagonist (I)".to_string()),
                Some(MentionKind::Proper) | Some(MentionKind::Nominal) => raw_text.clone(),
                Some(MentionKind::ThirdPronoun) => {
                    // Use Mode 2's top non-pronoun entity if confident, else nearest preceding non-pronoun mention
                    if let Some(ref et) = ent_text {
                        if ent_kind == Some(MentionKind::FirstPerson) {
                            // Never map `he`/`she` to `I`! Fall back to nearest preceding Proper/Nominal.
                            nearest_preceding_entity(&mentions, q.byte_start)
                        } else {
                            Some(et.clone())
                        }
                    } else {
                        nearest_preceding_entity(&mentions, q.byte_start)
                    }
                }
                None => ent_text.clone(),
            };

            predictions.push(ModernQaQuotePrediction {
                quote_idx: q.quote_idx,
                quote_text: q.text.clone(),
                raw_best_mention: raw_text,
                raw_best_kind: raw_kind,
                raw_best_prob: raw_prob,
                entity_only_mention: ent_text,
                entity_only_kind: ent_kind,
                entity_only_prob: ent_prob,
                resolved_speaker,
            });
        }

        Ok(ModernQaChapterReport {
            quote_count: quotes.len(),
            mention_count: mentions.len(),
            window_count: windows.len(),
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            predictions,
        })
    }

    /// Score all `(Q, M)` pairs through `proj` in VRAM-bounded chunks of 2048 pairs.
    fn score_pairs(&self, q_emb: &Tensor, m_emb: &Tensor) -> Result<Vec<Vec<f32>>> {
        let q_len = q_emb.dim(0)?;
        let m_len = m_emb.dim(0)?;
        let dim = q_emb.dim(1)?; // 2*H = 2048

        let mut all_scores = vec![vec![0.0f32; m_len]; q_len];
        let q_chunk = (2048 / m_len.max(1)).clamp(1, q_len);

        let mut qi = 0;
        while qi < q_len {
            let take = (q_len - qi).min(q_chunk);
            let q_slice = q_emb.narrow(0, qi, take)?; // [take, 2H]

            // Expand to [take * m_len, 4H]
            let q_rep = q_slice
                .unsqueeze(1)?
                .broadcast_as((take, m_len, dim))?
                .reshape((take * m_len, dim))?;
            let m_rep = m_emb
                .unsqueeze(0)?
                .broadcast_as((take, m_len, dim))?
                .reshape((take * m_len, dim))?;
            let pairs = Tensor::cat(&[&q_rep, &m_rep], 1)?; // [take * m_len, 4H]

            let h = self.proj_fc1.forward(&pairs)?;
            let h = h
                .broadcast_mul(&self.bn_scale)?
                .broadcast_add(&self.bn_shift)?;
            let h = h.gelu_erf()?;
            let logits = self.proj_fc2.forward(&h)?.squeeze(1)?; // [take * m_len]
            let flat: Vec<f32> = logits.to_device(&Device::Cpu)?.to_vec1()?;

            for r in 0..take {
                let row = &flat[r * m_len..(r + 1) * m_len];
                all_scores[qi + r].copy_from_slice(row);
            }
            qi += take;
        }
        Ok(all_scores)
    }
}

fn gather_span_endpoints(hidden: &Tensor, spans: &[(usize, usize)]) -> Result<Tensor> {
    let starts: Vec<u32> = spans.iter().map(|&(s, _)| s as u32).collect();
    let ends: Vec<u32> = spans.iter().map(|&(_, e)| e as u32).collect();
    let dev = hidden.device();
    let st_idx = Tensor::from_vec(starts, (spans.len(),), dev)?;
    let et_idx = Tensor::from_vec(ends, (spans.len(),), dev)?;
    let h_st = hidden.index_select(&st_idx, 0)?;
    let h_et = hidden.index_select(&et_idx, 0)?;
    Ok(Tensor::cat(&[&h_st, &h_et], 1)?)
}

fn byte_span_to_token_span(
    offsets: &[(usize, usize)],
    special: &[u32],
    byte_start: usize,
    byte_end: usize,
) -> Option<(usize, usize)> {
    let mut min_pos: Option<usize> = None;
    let mut max_pos: usize = 0;
    for (pos, &(a, b)) in offsets.iter().enumerate() {
        if special.get(pos).copied().unwrap_or(0) != 0 {
            continue;
        }
        if a < byte_end && b > byte_start {
            if min_pos.is_none() {
                min_pos = Some(pos);
            }
            max_pos = pos;
        }
    }
    min_pos.map(|s| (s, max_pos))
}

fn softmax_argmax(items: &[(usize, f32)]) -> Option<(usize, f32)> {
    if items.is_empty() {
        return None;
    }
    let max_l = items
        .iter()
        .map(|&(_, l)| l)
        .fold(f32::NEG_INFINITY, f32::max);
    let mut sum_exp = 0.0f64;
    let mut best_id = items[0].0;
    let mut best_exp = -1.0f64;
    for &(id, l) in items {
        let e = ((l - max_l) as f64).exp();
        sum_exp += e;
        if e > best_exp {
            best_exp = e;
            best_id = id;
        }
    }
    Some((best_id, (best_exp / sum_exp.max(1e-12)) as f32))
}

fn nearest_preceding_entity(mentions: &[TextMentionSpan], byte_pos: usize) -> Option<String> {
    mentions
        .iter()
        .rev()
        .find(|m| {
            m.byte_end <= byte_pos && matches!(m.kind, MentionKind::Proper | MentionKind::Nominal)
        })
        .map(|m| m.text.clone())
}

/// Build overlapping paragraph-aligned byte windows fitting within `max_tokens` ModernBERT tokens.
fn build_byte_windows(
    text: &str,
    tokenizer: &Tokenizer,
    max_tokens: usize,
    overlap_tokens: usize,
) -> Result<Vec<(usize, usize)>> {
    // Split into paragraph byte spans `(start, end)`.
    let mut paras: Vec<(usize, usize, usize)> = Vec::new(); // (start, end, approx_subwords)
    let mut pos = 0usize;
    let bytes = text.as_bytes();
    while pos < text.len() {
        while pos < text.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos >= text.len() {
            break;
        }
        let start = pos;
        let end = match text[start..].find("\n\n") {
            Some(rel) => start + rel,
            None => text.len(),
        };
        let slice = &text[start..end];
        let tok_len = tokenizer
            .encode(slice, false)
            .map(|e| e.len())
            .unwrap_or_else(|_| slice.split_whitespace().count() * 2);
        paras.push((start, end, tok_len.max(1)));
        pos = end;
    }

    if paras.is_empty() {
        return Ok(Vec::new());
    }

    let mut windows = Vec::new();
    let mut p_start = 0usize;
    while p_start < paras.len() {
        let mut p_end = p_start;
        let mut acc = 2usize; // [CLS] + [SEP]
        while p_end < paras.len() && (p_end == p_start || acc + paras[p_end].2 <= max_tokens) {
            acc += paras[p_end].2 + 1;
            p_end += 1;
        }
        let b_start = paras[p_start].0;
        let b_end = paras[p_end - 1].1;
        windows.push((b_start, b_end));

        if p_end >= paras.len() {
            break;
        }
        // Step back by ~overlap_tokens so boundary quotes get full left+right context.
        let mut next_start = p_end;
        let mut back_toks = 0usize;
        while next_start > p_start + 1 && back_toks < overlap_tokens {
            next_start -= 1;
            back_toks += paras[next_start].2;
        }
        if next_start <= p_start {
            next_start = p_start + 1;
        }
        p_start = next_start;
    }
    Ok(windows)
}

/// Extract quoted spans (`“...”` or `"..."`, including Victorian multi-paragraph unclosed quotes)
/// from raw English prose.
pub fn extract_en_quotes(text: &str) -> Vec<TextQuoteSpan> {
    let mut quotes = Vec::new();
    let mut para_start = 0usize;

    for raw_para in text.split("\n\n") {
        let base = para_start;
        let mut open_byte: Option<usize> = None;

        for (rel, ch) in raw_para.char_indices() {
            match ch {
                '“' => {
                    if open_byte.is_none() {
                        open_byte = Some(rel);
                    }
                }
                '”' => {
                    if let Some(st) = open_byte.take() {
                        let en = rel + ch.len_utf8();
                        let qtxt = raw_para[st..en].trim();
                        if qtxt.chars().count() >= 3 {
                            let idx = quotes.len();
                            quotes.push(TextQuoteSpan {
                                quote_idx: idx,
                                byte_start: base + st,
                                byte_end: base + en,
                                text: qtxt.to_string(),
                            });
                        }
                    }
                }
                '"' => {
                    if let Some(st) = open_byte.take() {
                        let en = rel + 1;
                        let qtxt = raw_para[st..en].trim();
                        if qtxt.chars().count() >= 3 {
                            let idx = quotes.len();
                            quotes.push(TextQuoteSpan {
                                quote_idx: idx,
                                byte_start: base + st,
                                byte_end: base + en,
                                text: qtxt.to_string(),
                            });
                        }
                    } else {
                        open_byte = Some(rel);
                    }
                }
                _ => {}
            }
        }
        // Victorian multi-paragraph continuation: paragraph opens `“` without closing `”`
        if let Some(st) = open_byte {
            let trimmed_end = raw_para.trim_end().len();
            if trimmed_end > st + 3 {
                let idx = quotes.len();
                quotes.push(TextQuoteSpan {
                    quote_idx: idx,
                    byte_start: base + st,
                    byte_end: base + trimmed_end,
                    text: raw_para[st..trimmed_end].trim().to_string(),
                });
            }
        }
        para_start += raw_para.len() + 2;
    }
    quotes
}

const PERSON_ROLE_NOUNS: &[&str] = &[
    "curate",
    "artilleryman",
    "soldier",
    "brother",
    "wife",
    "husband",
    "woman",
    "women",
    "man",
    "men",
    "girl",
    "boy",
    "lady",
    "gentleman",
    "policeman",
    "constable",
    "driver",
    "cabman",
    "doctor",
    "captain",
    "colonel",
    "lieutenant",
    "officer",
    "astronomer",
    "journalist",
    "stranger",
    "fellow",
    "voice",
    "crowd",
    "people",
    "innkeeper",
    "landlord",
    "servant",
    "sailor",
    "shopman",
    "cyclist",
    "clergyman",
    "vicar",
    "parson",
    "guard",
    "watchman",
    "porter",
    "mother",
    "father",
    "sister",
    "son",
    "daughter",
    "friend",
    "companion",
    "neighbour",
    "neighbor",
    "messenger",
    "sergeant",
    "corporal",
    "general",
    "gunner",
    "engineer",
    "scientist",
    "professor",
    "commander",
    "pilot",
    "child",
    "children",
    "youth",
    "person",
    "fugitive",
    "refugee",
    "newsboy",
    "porter",
    "steward",
    "mate",
    "skipper",
];

const NOM_DETERMINERS: &[&str] = &[
    "the", "a", "an", "my", "his", "her", "our", "their", "this", "that", "one", "some", "another",
];

const NOM_ADJECTIVES: &[&str] = &[
    "poor",
    "old",
    "young",
    "little",
    "tall",
    "slender",
    "stout",
    "grey-headed",
    "bearded",
    "pale",
    "dirty",
    "wounded",
    "strange",
    "other",
    "first",
    "second",
    "elder",
    "younger",
    "dead",
    "excited",
    "frightened",
    "dusty",
    "ragged",
    "dark",
    "white",
    "black-bearded",
    "middle-aged",
];

const NON_PERSON_CAPITALS: &[&str] = &[
    "martian",
    "martians",
    "mars",
    "earth",
    "london",
    "woking",
    "horsell",
    "ottershaw",
    "chobham",
    "weybridge",
    "shepperton",
    "walton",
    "sunbury",
    "kingston",
    "wimbledon",
    "putney",
    "richmond",
    "mortlake",
    "leatherhead",
    "guildford",
    "maybury",
    "byfleet",
    "addlestone",
    "pyrfords",
    "pyrford",
    "staines",
    "clapham",
    "waterloo",
    "surrey",
    "berkshire",
    "middlesex",
    "essex",
    "kent",
    "thames",
    "england",
    "english",
    "british",
    "french",
    "europe",
    "sunday",
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "june",
    "july",
    "august",
    "may",
    "april",
    "march",
    "january",
    "february",
    "september",
    "october",
    "november",
    "december",
    "common",
    "hill",
    "road",
    "street",
    "bridge",
    "station",
    "house",
    "park",
    "heath",
    "lane",
    "college",
    "church",
    "abbey",
    "god",
    "lord",
    "heaven",
    "heavens",
    "christ",
    "sodom",
    "gomorrah",
    "heat-ray",
    "black",
    "smoke",
    "thunder",
    "child",
    "daily",
    "chronicle",
    "times",
    "punch",
    "hussars",
    "cardigan",
    "the",
    "and",
    "but",
    "for",
    "nor",
    "yet",
    "then",
    "there",
    "this",
    "that",
    "these",
    "those",
    "they",
    "them",
    "their",
    "what",
    "when",
    "where",
    "why",
    "how",
    "who",
    "which",
    "while",
    "after",
    "before",
    "until",
    "once",
    "soon",
    "still",
    "now",
    "here",
    "well",
    "good",
    "yes",
    "not",
    "all",
    "some",
    "many",
    "most",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "hundreds",
    "stop",
    "come",
    "look",
    "listen",
    "wait",
    "keep",
    "stay",
    "dont",
    "don",
    "can",
    "cannot",
    "will",
    "would",
    "could",
    "should",
    "have",
    "had",
    "has",
    "was",
    "were",
    "are",
    "our",
    "your",
    "you",
    "its",
    "from",
    "into",
    "upon",
    "over",
    "under",
    "with",
    "without",
    "about",
    "through",
    "between",
    "towards",
    "across",
    "near",
    "perhaps",
    "suddenly",
    "presently",
    "indeed",
    "however",
    "already",
    "almost",
    "always",
    "never",
    "nothing",
    "something",
    "everything",
    "everyone",
    "nobody",
    "someone",
    "people",
    "men",
    "women",
    "man",
    "woman",
    "sir",
    "madam",
    "dear",
    "eh",
    "oh",
    "ah",
    "alas",
    "woe",
    "fire",
    "water",
    "air",
    "sun",
    "moon",
    "night",
    "day",
    "morning",
    "evening",
    "afternoon",
    "time",
    "life",
    "death",
    "war",
    "peace",
    "iron",
    "metal",
    "sand",
    "pit",
    "cylinder",
    "book",
    "chapter",
];

/// Extract BookNLP-style candidate `PER` mentions (`Proper`, `Nominal`, `FirstPerson`,
/// `ThirdPronoun`) with exact UTF-8 byte spans over English prose.
pub fn extract_en_person_mentions(text: &str) -> Vec<TextMentionSpan> {
    // Tokenize into word spans `(byte_start, byte_end, raw_word, sentence_initial)`.
    let mut words: Vec<(usize, usize, &str, bool)> = Vec::new();
    let mut at_sent_start = true;
    let mut i = 0usize;
    let bytes = text.as_bytes();
    while i < text.len() {
        let ch = text[i..].chars().next().unwrap();
        if ch.is_alphabetic() {
            let start = i;
            i += ch.len_utf8();
            while i < text.len() {
                let c = text[i..].chars().next().unwrap();
                if c.is_alphabetic() || c == '-' || c == '\'' || c == '’' {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            // Trim trailing apostrophe/hyphen
            let mut end = i;
            while end > start {
                let prev = text[..end].chars().next_back().unwrap();
                if matches!(prev, '-' | '\'' | '’') {
                    end -= prev.len_utf8();
                } else {
                    break;
                }
            }
            if end > start {
                words.push((start, end, &text[start..end], at_sent_start));
                at_sent_start = false;
            }
        } else {
            if matches!(ch, '.' | '!' | '?' | '\n' | '“' | '"') {
                at_sent_start = true;
            }
            i += ch.len_utf8();
        }
    }

    let mut mentions = Vec::new();
    let mut w = 0usize;
    while w < words.len() {
        let (bs, be, tok, sent_init) = words[w];
        let lower = tok.to_ascii_lowercase();

        // 1. First-person singular `I` (exact uppercase)
        if tok == "I" {
            let idx = mentions.len();
            mentions.push(TextMentionSpan {
                mention_idx: idx,
                byte_start: bs,
                byte_end: be,
                text: "I".to_string(),
                kind: MentionKind::FirstPerson,
            });
            w += 1;
            continue;
        }

        // 2. Third-person singular pronouns (`he`, `she`, `him`, `her`, `his`)
        if matches!(lower.as_str(), "he" | "she" | "him" | "her" | "his") {
            let idx = mentions.len();
            mentions.push(TextMentionSpan {
                mention_idx: idx,
                byte_start: bs,
                byte_end: be,
                text: tok.to_string(),
                kind: MentionKind::ThirdPronoun,
            });
            w += 1;
            continue;
        }

        // 3. Nominal person mention: `[det] [adj?] [role_noun]` (e.g. `the curate`, `my wife`,
        //    `the slender lady`, `the artilleryman`, `one of the men`)
        if NOM_DETERMINERS.contains(&lower.as_str()) {
            // Check `one of the men`
            if lower == "one"
                && w + 3 < words.len()
                && words[w + 1].2.eq_ignore_ascii_case("of")
                && words[w + 2].2.eq_ignore_ascii_case("the")
                && PERSON_ROLE_NOUNS.contains(&words[w + 3].2.to_ascii_lowercase().as_str())
            {
                let end_b = words[w + 3].1;
                let idx = mentions.len();
                mentions.push(TextMentionSpan {
                    mention_idx: idx,
                    byte_start: bs,
                    byte_end: end_b,
                    text: text[bs..end_b].to_string(),
                    kind: MentionKind::Nominal,
                });
                w += 4;
                continue;
            }

            if w + 1 < words.len() {
                let n1 = words[w + 1].2.to_ascii_lowercase();
                if PERSON_ROLE_NOUNS.contains(&n1.as_str()) {
                    let end_b = words[w + 1].1;
                    let idx = mentions.len();
                    mentions.push(TextMentionSpan {
                        mention_idx: idx,
                        byte_start: bs,
                        byte_end: end_b,
                        text: text[bs..end_b].to_string(),
                        kind: MentionKind::Nominal,
                    });
                    w += 2;
                    continue;
                }
                if NOM_ADJECTIVES.contains(&n1.as_str()) && w + 2 < words.len() {
                    let n2 = words[w + 2].2.to_ascii_lowercase();
                    if PERSON_ROLE_NOUNS.contains(&n2.as_str()) {
                        let end_b = words[w + 2].1;
                        let idx = mentions.len();
                        mentions.push(TextMentionSpan {
                            mention_idx: idx,
                            byte_start: bs,
                            byte_end: end_b,
                            text: text[bs..end_b].to_string(),
                            kind: MentionKind::Nominal,
                        });
                        w += 3;
                        continue;
                    }
                }
            }
        }

        // 4. Honorific + Proper Name (`Mr. Ogilvy`, `Miss Elphinstone`, `Mrs. Elphinstone`, `Dr. ...`)
        if matches!(
            lower.as_str(),
            "mr" | "mrs" | "ms" | "miss" | "dr" | "captain" | "colonel" | "sir" | "lord" | "lady"
        ) && w + 1 < words.len()
            && words[w + 1]
                .2
                .chars()
                .next()
                .is_some_and(char::is_uppercase)
            && !NON_PERSON_CAPITALS.contains(&words[w + 1].2.to_ascii_lowercase().as_str())
        {
            let mut end_w = w + 1;
            if end_w + 1 < words.len()
                && !words[end_w + 1].3
                && words[end_w + 1]
                    .2
                    .chars()
                    .next()
                    .is_some_and(char::is_uppercase)
                && !NON_PERSON_CAPITALS.contains(&words[end_w + 1].2.to_ascii_lowercase().as_str())
            {
                end_w += 1;
            }
            let end_b = words[end_w].1;
            let idx = mentions.len();
            mentions.push(TextMentionSpan {
                mention_idx: idx,
                byte_start: bs,
                byte_end: end_b,
                text: text[bs..end_b].to_string(),
                kind: MentionKind::Proper,
            });
            w = end_w + 1;
            continue;
        }

        // 5. Standalone Proper Name (`Ogilvy`, `Henderson`, `Stent`, `George`, `Elphinstone`)
        let is_title_cap = tok.chars().count() >= 3
            && tok.chars().next().is_some_and(char::is_uppercase)
            && tok.chars().skip(1).any(char::is_lowercase)
            && !tok.contains('\'')
            && !tok.contains('’')
            && !NON_PERSON_CAPITALS.contains(&lower.as_str());

        if is_title_cap {
            // Skip sentence-initial words unless they are NOT preceded by nothing-special AND
            // look like a real name (skip common English gerunds/past participles at sentence start)
            let likely_non_name_start = sent_init
                && (lower.ends_with("ing")
                    || lower.ends_with("ed")
                    || lower.ends_with("ly")
                    || lower.ends_with("tion")
                    || lower.ends_with("ment"));
            // Skip names immediately after geographic prepositions (`in Woking`, `at Horsell`, `to London`)
            let prev_is_geo_prep = w > 0
                && matches!(
                    words[w - 1].2.to_ascii_lowercase().as_str(),
                    "in" | "into"
                        | "at"
                        | "over"
                        | "from"
                        | "towards"
                        | "across"
                        | "near"
                        | "through"
                );
            if !likely_non_name_start && !prev_is_geo_prep {
                let mut end_w = w;
                if end_w + 1 < words.len()
                    && !words[end_w + 1].3
                    && words[end_w + 1].0 <= words[end_w].1 + 2
                    && words[end_w + 1]
                        .2
                        .chars()
                        .next()
                        .is_some_and(char::is_uppercase)
                    && words[end_w + 1].2.chars().skip(1).any(char::is_lowercase)
                    && !NON_PERSON_CAPITALS
                        .contains(&words[end_w + 1].2.to_ascii_lowercase().as_str())
                {
                    end_w += 1;
                }
                let end_b = words[end_w].1;
                let idx = mentions.len();
                mentions.push(TextMentionSpan {
                    mention_idx: idx,
                    byte_start: bs,
                    byte_end: end_b,
                    text: text[bs..end_b].to_string(),
                    kind: MentionKind::Proper,
                });
                w = end_w + 1;
                continue;
            }
        }

        w += 1;
    }

    let _ = bytes;
    mentions
}

fn select_device(spec: &str) -> Result<Device> {
    match spec.to_ascii_lowercase().as_str() {
        "cpu" => Ok(Device::Cpu),
        "cuda" => Ok(Device::new_cuda(0).context("Failed to initialize CUDA device 0")?),
        "auto" => Ok(Device::new_cuda(0).unwrap_or(Device::Cpu)),
        other => anyhow::bail!("Unsupported device specifier '{other}' (expected auto|cuda|cpu)"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_quotes_and_person_mentions_from_wells_excerpt() {
        let text = "When Ogilvy saw Henderson in his garden, he called over the palings.\n\n“Henderson,” he called, “you saw that shooting star last night?”\n\n“Don’t, dear!” said my wife.";
        let qs = extract_en_quotes(text);
        assert_eq!(qs.len(), 3, "got: {qs:?}");
        assert_eq!(qs[0].text, "“Henderson,”");
        assert_eq!(qs[2].text, "“Don’t, dear!”");

        let ms = extract_en_person_mentions(text);
        let texts: Vec<&str> = ms.iter().map(|m| m.text.as_str()).collect();
        assert!(texts.contains(&"Ogilvy"), "mentions: {texts:?}");
        assert!(texts.contains(&"Henderson"), "mentions: {texts:?}");
        assert!(texts.contains(&"he"), "mentions: {texts:?}");
        assert!(texts.contains(&"my wife"), "mentions: {texts:?}");
    }
}
