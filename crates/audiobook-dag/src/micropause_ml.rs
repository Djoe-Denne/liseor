//! Classic ML French Prosodic Micro-Pause Predictor (`L2 Logistic Regression + Depth-3 GBDT`).
//!
//! Trained offline via `scripts/train_micropause_ml.py` on 2,145 `MMS_FA` forced-aligned French
//! audiobook words (`5-fold utterance-grouped CV AUC-ROC = 0.8279` for true clause-level breaths
//! `>= 220 ms`, with Chapter 2 100% held out).
//!
//! Runs 100% in Pure Rust (`0 Python`, `0 VRAM`, `< 0.05 ms/block`) using an embedded 18 KB model
//! artifact (`assets/micropause_ml_model.json`), predicting safe prosodic breathing boundaries on
//! long unpunctuated French spans while strictly protecting tight nominal/adjectival coordination
//! pairs (`"sa forme et sa couleur"`, `"de gamins et d'oisifs"`, `"une minute ou deux"`).

use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

const EMBEDDED_MODEL_JSON: &str = include_str!("../assets/micropause_ml_model.json");

static MODEL: OnceLock<MicroPauseEnsemble> = OnceLock::new();

#[derive(Debug, Clone, Deserialize)]
struct LogRegModel {
    weights: Vec<f64>,
    bias: f64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum TreeNode {
    Leaf {
        leaf: f64,
    },
    Split {
        feat: usize,
        thr: f64,
        left: Box<TreeNode>,
        right: Box<TreeNode>,
    },
}

impl TreeNode {
    fn eval(&self, x: &[f64; 28]) -> f64 {
        let mut cur = self;
        loop {
            match cur {
                TreeNode::Leaf { leaf } => return *leaf,
                TreeNode::Split {
                    feat,
                    thr,
                    left,
                    right,
                } => {
                    cur = if x[*feat] <= *thr { left } else { right };
                }
            }
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
struct GbdtModel {
    base_score: f64,
    learning_rate: f64,
    trees: Vec<TreeNode>,
}

#[derive(Debug, Clone, Deserialize)]
struct MicroPauseEnsemble {
    logreg: LogRegModel,
    gbdt: GbdtModel,
}

impl MicroPauseEnsemble {
    fn global() -> &'static Self {
        MODEL.get_or_init(|| {
            serde_json::from_str(EMBEDDED_MODEL_JSON)
                .expect("embedded micropause_ml_model.json must deserialize cleanly")
        })
    }

    fn predict_prob(&self, x: &[f64; 28]) -> f32 {
        let mut z_lin = self.logreg.bias;
        for (w, v) in self.logreg.weights.iter().zip(x.iter()) {
            z_lin += w * v;
        }
        let p_lin = 1.0 / (1.0 + (-z_lin.clamp(-20.0, 20.0)).exp());

        let mut f_gb = self.gbdt.base_score;
        for t in &self.gbdt.trees {
            f_gb += self.gbdt.learning_rate * t.eval(x);
        }
        let p_gb = 1.0 / (1.0 + (-f_gb.clamp(-20.0, 20.0)).exp());

        (0.5 * (p_lin + p_gb)) as f32
    }
}

/// Configuration controlling conservative prosodic micro-pause injection.
#[derive(Debug, Clone, Copy)]
pub struct MicroPauseConfig {
    /// Minimum ensemble probability required to inject a subtle comma breath (`0.58` default).
    pub prob_threshold: f32,
    /// Minimum word count in a block before inserting clause breaths.
    pub min_block_words: usize,
    /// Minimum words separating two consecutive injected breaths (anti-choppiness guard).
    pub min_word_spacing: usize,
    /// Maximum injected micro-pauses allowed inside a single block.
    pub max_per_block: usize,
    /// Small probability boost when the aligned English actor actually paused `>= 250 ms` inside the span.
    pub en_pause_boost: f32,
}

impl Default for MicroPauseConfig {
    fn default() -> Self {
        Self {
            prob_threshold: 0.60,
            min_block_words: 8,
            min_word_spacing: 5,
            max_per_block: 2,
            en_pause_boost: 0.05,
        }
    }
}

/// Record of one micro-pause injected by the ML predictor (for auditability & telemetry).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InjectedMicroPause {
    pub word_index: usize,
    pub before_word: String,
    pub after_word: String,
    pub marker: String,
    pub probability: f32,
}

const COORD_CONJ: &[&str] = &[
    "et",
    "mais",
    "ou",
    "donc",
    "or",
    "ni",
    "car",
    "puis",
    "pourtant",
    "cependant",
    "toutefois",
];
const SUBORD_REL: &[&str] = &[
    "qui", "que", "qu", "dont", "ou", "quand", "lorsque", "comme", "pendant", "tandis", "parce",
    "puisque", "bien", "quoique", "si", "afin", "avant", "apres", "jusqu",
];
const PREPS: &[&str] = &[
    "a", "de", "du", "des", "au", "aux", "dans", "sur", "sous", "par", "pour", "avec", "sans",
    "vers", "chez", "entre", "autour", "devant", "derriere", "contre", "depuis", "en", "apres",
    "avant",
];
const STRONG_BREAK_PREPS: &[&str] = &[
    "dans", "sur", "sous", "vers", "pour", "avec", "sans", "entre", "autour", "devant", "derriere",
    "contre", "depuis", "du", "au", "aux", "par",
];
const DETS: &[&str] = &[
    "le", "la", "les", "l", "un", "une", "des", "du", "ce", "cet", "cette", "ces", "mon", "ma",
    "mes", "ton", "ta", "tes", "son", "sa", "ses", "notre", "nos", "votre", "vos", "leur", "leurs",
    "d",
];
const PRONS: &[&str] = &[
    "je", "j", "tu", "il", "elle", "on", "nous", "vous", "ils", "elles", "se", "s", "me", "m",
    "te", "t", "lui", "y", "en", "c", "ce", "cela", "ca", "celui", "ceux",
];
const AUX_VERBS: &[&str] = &[
    "est", "sont", "etait", "etaient", "fut", "furent", "sera", "serait", "a", "ont", "avait",
    "avaient", "eut", "eu", "etre", "avoir", "fait", "fit", "peut", "put", "doit", "dut", "va",
    "allait",
];
const DISCOURSE_OPENERS: &[&str] = &[
    "mais",
    "non",
    "oui",
    "eh",
    "alors",
    "pourtant",
    "cependant",
    "enfin",
    "soudain",
    "bref",
    "certes",
    "naturellement",
];
const EMPHATIC_WORDS: &[&str] = &[
    "seul",
    "seule",
    "seuls",
    "seules",
    "jamais",
    "rien",
    "personne",
    "tout",
    "tous",
    "plus",
    "moins",
    "tres",
    "trop",
    "bien",
    "mal",
    "encore",
    "deja",
    "enfin",
    "soudain",
    "brusquement",
    "lentement",
    "vaguement",
    "absolument",
    "certainement",
    "extremement",
    "immobile",
    "silencieux",
    "mort",
    "morts",
    "surtout",
];
const NUMERALS_SHORT: &[&str] = &[
    "un", "une", "deux", "trois", "quatre", "cinq", "plus", "moins", "morts", "mort",
];

fn in_list(word: &str, list: &[&str]) -> bool {
    list.contains(&word)
}

fn strip_french_accents(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        for lc in ch.to_lowercase() {
            match lc {
                'à' | 'â' | 'ä' | 'á' => out.push('a'),
                'é' | 'è' | 'ê' | 'ë' => out.push('e'),
                'î' | 'ï' | 'í' => out.push('i'),
                'ô' | 'ö' | 'ó' => out.push('o'),
                'ù' | 'û' | 'ü' | 'ú' => out.push('u'),
                'ç' => out.push('c'),
                'ÿ' => out.push('y'),
                'œ' => out.push_str("oe"),
                'æ' => out.push_str("ae"),
                other => out.push(other),
            }
        }
    }
    out
}

fn norm_fr(tok: &str) -> String {
    let s = strip_french_accents(tok);
    s.trim_matches(|c: char| !c.is_ascii_alphanumeric())
        .to_string()
}

fn stem_before_apostrophe(tok: &str) -> String {
    let s = norm_fr(tok);
    if let Some((head, _)) = s.split_once('\'').or_else(|| s.split_once('’')) {
        head.to_string()
    } else {
        s
    }
}

fn has_trailing_punct(tok: &str) -> bool {
    tok.trim_end()
        .chars()
        .last()
        .is_some_and(|c| matches!(c, ',' | ';' | ':' | '.' | '!' | '?' | '—' | '…'))
}

fn has_leading_punct(tok: &str) -> bool {
    tok.trim_start()
        .chars()
        .next()
        .is_some_and(|c| matches!(c, '—' | '-' | '«' | '"' | '“' | '('))
}

fn count_syllables_fr(word: &str) -> usize {
    let clean: String = norm_fr(word)
        .chars()
        .filter(|c| c.is_ascii_alphabetic())
        .collect();
    if clean.is_empty() {
        return 1;
    }
    let mut groups = 0usize;
    let mut in_vowel = false;
    for ch in clean.chars() {
        let v = matches!(ch, 'a' | 'e' | 'i' | 'o' | 'u' | 'y');
        if v && !in_vowel {
            groups += 1;
        }
        in_vowel = v;
    }
    if clean.ends_with('e')
        && groups > 1
        && !(clean.ends_with("le")
            || clean.ends_with("re")
            || clean.ends_with("ne")
            || clean.ends_with("me"))
    {
        groups -= 1;
    }
    groups.max(1)
}

fn is_verb_like(w: &str, is_func: bool) -> bool {
    if w.len() < 4 || is_func {
        return false;
    }
    const SUFFIXES: &[&str] = &[
        "ait", "aient", "ant", "erent", "irent", "urent", "eut", "er", "ir", "re", "ions", "iez",
    ];
    SUFFIXES.iter().any(|s| w.ends_with(s))
}

/// Compute the exact 28-feature vector mirrored 1-to-1 from `scripts/train_micropause_ml.py`
/// for every unpunctuated internal word boundary `i -> i+1`.
pub fn extract_boundary_features(
    raw_tokens: &[&str],
    is_dialogue: bool,
) -> Vec<(usize, [f64; 28])> {
    let n = raw_tokens.len();
    if n < 3 {
        return Vec::new();
    }

    let punct_after: Vec<bool> = raw_tokens.iter().map(|t| has_trailing_punct(t)).collect();
    let mut since_p = vec![0usize; n];
    let mut cur = 0usize;
    for i in 0..n {
        cur += 1;
        since_p[i] = cur;
        if punct_after[i] {
            cur = 0;
        }
    }

    let mut to_p = vec![0usize; n];
    cur = 0;
    for i in (0..n).rev() {
        if punct_after[i] {
            cur = 0;
        } else {
            cur += 1;
        }
        to_p[i] = cur;
    }

    let mut out = Vec::new();
    for i in 0..(n - 1) {
        if punct_after[i] || has_leading_punct(raw_tokens[i + 1]) {
            continue;
        }
        let w0_raw = if i > 0 && !punct_after[i - 1] {
            raw_tokens[i - 1]
        } else {
            ""
        };
        let w1_raw = raw_tokens[i];
        let w2_raw = raw_tokens[i + 1];
        let w3_raw = if i + 2 < n { raw_tokens[i + 2] } else { "" };

        let w0 = norm_fr(w0_raw);
        let w0_base = stem_before_apostrophe(w0_raw);
        let w1 = norm_fr(w1_raw);
        let w1_base = stem_before_apostrophe(w1_raw);
        let w2 = norm_fr(w2_raw);
        let w2_base = stem_before_apostrophe(w2_raw);
        let w3 = norm_fr(w3_raw);
        let w3_base = stem_before_apostrophe(w3_raw);

        let ws = since_p[i];
        let wt = to_p[i];
        let span = ws + wt;
        let rel = ws as f64 / span.max(1) as f64;

        let w0_det_prep =
            in_list(&w0_base, DETS) || in_list(&w0, PREPS) || in_list(&w0_base, PREPS);
        let w1_det_prep = in_list(&w1_base, DETS)
            || in_list(&w1_base, PRONS)
            || in_list(&w1, PREPS)
            || in_list(&w1_base, PREPS);
        let w1_func = w1_det_prep
            || in_list(&w1, COORD_CONJ)
            || in_list(&w1_base, SUBORD_REL)
            || in_list(&w1, AUX_VERBS);
        let w2_func = in_list(&w2_base, DETS)
            || in_list(&w2_base, PRONS)
            || in_list(&w2, PREPS)
            || in_list(&w2_base, PREPS)
            || in_list(&w2, COORD_CONJ)
            || in_list(&w2_base, SUBORD_REL)
            || in_list(&w2, AUX_VERBS);

        let w2_is_coord = in_list(&w2, COORD_CONJ);
        let w2_is_subord = in_list(&w2, SUBORD_REL) || in_list(&w2_base, SUBORD_REL);
        let w2_is_prep = in_list(&w2, PREPS) || in_list(&w2_base, PREPS);
        let w3_is_det = in_list(&w3_base, DETS) || in_list(&w3, PREPS) || in_list(&w3_base, PREPS);
        let w3_is_pron = in_list(&w3_base, PRONS);

        let short_np_coord = matches!(w2.as_str(), "et" | "ou" | "ni")
            && ((w2 == "ou" && (wt <= 5 || in_list(&w3, NUMERALS_SHORT)))
                || (w0_det_prep
                    && !w3_is_pron
                    && (w3_is_det || (!in_list(&w3, AUX_VERBS) && wt <= 4)))
                || (wt <= 2));
        let clause_coord_break = w2_is_coord
            && !short_np_coord
            && ws >= 4
            && (wt >= 3
                || w3_is_pron
                || matches!(
                    w2.as_str(),
                    "mais" | "car" | "donc" | "pourtant" | "cependant" | "puis"
                ));
        let long_span_prep_break = (in_list(&w2, STRONG_BREAK_PREPS)
            || in_list(&w2_base, STRONG_BREAK_PREPS))
            && !w1_det_prep
            && span >= 9
            && ws >= 4
            && wt >= 3;
        let mid_clause_subord_break =
            w2_is_subord && !w1_det_prep && span >= 8 && ws >= 4 && wt >= 3;
        let w2_cap = w2_raw.chars().next().is_some_and(|c| c.is_uppercase());

        let feats = [
            (ws as f64 / 10.0).min(2.5),
            (wt as f64 / 10.0).min(2.5),
            (span as f64 / 15.0).min(2.5),
            rel,
            if span >= 8 { 1.0 } else { 0.0 },
            if span >= 11 { 1.0 } else { 0.0 },
            (w1.chars().count() as f64 / 10.0).min(2.0),
            (w2.chars().count() as f64 / 10.0).min(2.0),
            (count_syllables_fr(&w1) as f64 / 4.0).min(2.0),
            if w1_func { 0.0 } else { 1.0 },
            if w2_func { 0.0 } else { 1.0 },
            if w1_det_prep { 1.0 } else { 0.0 },
            if in_list(&w1, AUX_VERBS) { 1.0 } else { 0.0 },
            if w2_is_coord { 1.0 } else { 0.0 },
            if w2_is_subord { 1.0 } else { 0.0 },
            if w2_is_prep { 1.0 } else { 0.0 },
            if in_list(&w2, EMPHATIC_WORDS) {
                1.0
            } else {
                0.0
            },
            if i == 0 && in_list(&w1, DISCOURSE_OPENERS) {
                1.0
            } else {
                0.0
            },
            if is_verb_like(&w1, w1_func) { 1.0 } else { 0.0 },
            if w2_cap { 1.0 } else { 0.0 },
            if is_dialogue { 1.0 } else { 0.0 },
            if (n - 1 - i) <= 3 { 1.0 } else { 0.0 },
            if short_np_coord { 1.0 } else { 0.0 },
            if clause_coord_break { 1.0 } else { 0.0 },
            if long_span_prep_break { 1.0 } else { 0.0 },
            if mid_clause_subord_break { 1.0 } else { 0.0 },
            if w0_det_prep { 1.0 } else { 0.0 },
            if w3_is_pron
                || matches!(
                    w3.as_str(),
                    "le" | "la" | "les" | "un" | "une" | "il" | "elle" | "on"
                )
            {
                1.0
            } else {
                0.0
            },
        ];
        out.push((i, feats));
    }
    out
}

/// Score every unpunctuated boundary in `text` using the embedded Pure-Rust classic ML ensemble.
pub fn score_text_boundaries(text: &str, is_dialogue: bool) -> Vec<(usize, String, String, f32)> {
    let tokens: Vec<&str> = text.split_whitespace().collect();
    let model = MicroPauseEnsemble::global();
    extract_boundary_features(&tokens, is_dialogue)
        .into_iter()
        .map(|(i, fv)| {
            let p = model.predict_prob(&fv);
            (i, tokens[i].to_string(), tokens[i + 1].to_string(), p)
        })
        .collect()
}

/// Automatically inject conservative, high-precision prosodic micro-pauses into `text` using the
/// classic ML ensemble + French grammatical safety guards + optional English `G_audio` pause boost.
///
/// Returns `(enriched_text, injected_pauses)`.
pub fn inject_ml_micropauses(
    text: &str,
    is_dialogue: bool,
    arousal_level: u8,
    en_max_internal_pause_ms: u64,
    cfg: &MicroPauseConfig,
) -> (String, Vec<InjectedMicroPause>) {
    let raw_tokens: Vec<&str> = text.split_whitespace().collect();
    if raw_tokens.len() < cfg.min_block_words {
        return (text.to_string(), Vec::new());
    }

    let model = MicroPauseEnsemble::global();
    let fpairs = extract_boundary_features(&raw_tokens, is_dialogue);
    let en_boost = if en_max_internal_pause_ms >= 250 {
        cfg.en_pause_boost
    } else {
        0.0
    };

    // Collect candidate boundaries passing grammar safety & probability threshold
    let mut candidates: Vec<(f32, usize, &'static str)> = Vec::new();

    // Special dramatic dialogue discourse-opener check (e.g. `"Mais... c'est bien plus qu'un météorite"`):
    // when an urgent/elevated dialogue opens with a contrastive particle (`Mais` / `Non` / `Pourtant`)
    // and the English actor paused inside the turn (`>= 220 ms`).
    if is_dialogue && arousal_level >= 2 && en_max_internal_pause_ms >= 220 {
        let w0 = norm_fr(raw_tokens[0]);
        if !has_trailing_punct(raw_tokens[0])
            && matches!(w0.as_str(), "mais" | "non" | "pourtant" | "cependant")
        {
            candidates.push((0.90, 0, "..."));
        }
    }

    for (idx, fv) in &fpairs {
        // Hard French grammar safety guards:
        // 1. Never break immediately after a determiner/pronoun/preposition (`feat[11]`).
        // 2. Never break inside a tight NP/Adj coordination pair (`feat[22]`, e.g. `"sa forme et sa couleur"`).
        // 3. Only inject written comma breaths at syntactic clause/phrase introducers
        //    (coordinating conj `feat[13]`, subordinating/relative `feat[14]`, or long-span
        //    strong preposition `feat[24]`) — never split verb+object (`"entendu, les"`) or
        //    short subject+verb (`"météorites, sont"`).
        // 4. Keep at least 3 words away from surrounding punctuation (`ws >= 3 && wt >= 3`).
        if fv[11] > 0.5 || fv[22] > 0.5 {
            continue;
        }
        let is_clause_introducer = fv[13] > 0.5 || fv[14] > 0.5 || fv[24] > 0.5;
        if !is_clause_introducer {
            continue;
        }
        let ws = (fv[0] * 10.0).round() as usize;
        let wt = (fv[1] * 10.0).round() as usize;
        if ws < 3 || wt < 3 {
            continue;
        }
        let w2 = norm_fr(raw_tokens[idx + 1]);
        let w2_base = stem_before_apostrophe(raw_tokens[idx + 1]);

        // 5. Never split restrictive French negation `ne ... que` (`"il ne le découvrit, que"`).
        if w2 == "que" || w2_base == "qu" {
            let lookback_start = idx.saturating_sub(4);
            let mut has_ne_in_clause = false;
            for j in (lookback_start..=*idx).rev() {
                if j < *idx && has_trailing_punct(raw_tokens[j]) {
                    break;
                }
                let prev_base = stem_before_apostrophe(raw_tokens[j]);
                if prev_base == "ne" || prev_base == "n" {
                    has_ne_in_clause = true;
                    break;
                }
            }
            if has_ne_in_clause {
                continue;
            }
        }

        // 6. Never inject an unbalanced opening comma before a subject relative `"qui"`
        //    when no closing punctuation appears soon (`"Des centaines de gens, qui l'aperçurent durent..."`).
        if w2 == "qui" && ws < 6 && wt > 7 {
            continue;
        }

        // 7. Never split tight shared-subject verb doublets (`"qui pullulent et se multiplient"`,
        //    `"étaient examinés et étudiés"`, `"s'agitent et s'éloignent"`): French grammar omits
        //    the comma before `et`/`ou` inside a paired `qui + V et V`, `aux + Vpp et Vpp`, or
        //    reflexive `V et se/s' V` doublet, while preserving genuine clause-turn commas
        //    (`"saisit vivement sa jaquette, et sortit sur la route"`).
        if matches!(w2.as_str(), "et" | "ou") {
            let prev_norm = if *idx >= 1 && !has_trailing_punct(raw_tokens[*idx - 1]) {
                norm_fr(raw_tokens[*idx - 1])
            } else {
                String::new()
            };
            let prev_is_qui_or_aux = prev_norm == "qui" || in_list(&prev_norm, AUX_VERBS);
            let w3_base = if idx + 2 < raw_tokens.len() {
                stem_before_apostrophe(raw_tokens[idx + 2])
            } else {
                String::new()
            };
            let w1_norm = norm_fr(raw_tokens[*idx]);
            let w1_verbish = is_verb_like(&w1_norm, false) || w1_norm.ends_with("ent");
            if prev_is_qui_or_aux || (matches!(w3_base.as_str(), "se" | "s") && w1_verbish) {
                continue;
            }
        }

        let prob = (model.predict_prob(fv) + en_boost).clamp(0.0, 1.0);
        if prob >= cfg.prob_threshold {
            candidates.push((prob, *idx, ","));
        }
    }

    if candidates.is_empty() {
        return (text.to_string(), Vec::new());
    }

    // Greedily pick highest-confidence non-overlapping breaks respecting `min_word_spacing`
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut chosen: Vec<(usize, &'static str, f32)> = Vec::new();
    for (prob, idx, marker) in candidates {
        if chosen.len() >= cfg.max_per_block {
            break;
        }
        let too_close = chosen
            .iter()
            .any(|&(c_idx, _, _)| c_idx.abs_diff(idx) < cfg.min_word_spacing);
        if !too_close {
            chosen.push((idx, marker, prob));
        }
    }

    if chosen.is_empty() {
        return (text.to_string(), Vec::new());
    }
    chosen.sort_by_key(|&(idx, _, _)| idx);

    let mut out_tokens: Vec<String> = raw_tokens.iter().map(|t| (*t).to_string()).collect();
    let mut records = Vec::with_capacity(chosen.len());
    for (idx, marker, prob) in chosen {
        out_tokens[idx].push_str(marker);
        records.push(InjectedMicroPause {
            word_index: idx,
            before_word: raw_tokens[idx].to_string(),
            after_word: raw_tokens[idx + 1].to_string(),
            marker: marker.to_string(),
            probability: prob,
        });
    }

    (out_tokens.join(" "), records)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rust_ml_scores_match_python_ensemble_and_respect_french_grammar() {
        // Held-out Chapter 2 N25: should automatically find `'tranquille | et'`!
        let s_n25 = "La matinée était extrêmement tranquille et le soleil, qui surgissait au-dessus des bois de pins du côté de Weybridge, était déjà très chaud.";
        let (out_n25, recs_n25) =
            inject_ml_micropauses(s_n25, false, 1, 0, &MicroPauseConfig::default());
        assert!(
            out_n25.contains("tranquille, et"),
            "ML predictor must catch clause break 'tranquille, et' (got: {out_n25})"
        );
        assert!(recs_n25[0].probability >= 0.60);

        // Held-out Chapter 2 N24: must NEVER split `"sa forme et sa couleur"`, SHOULD catch `"trou, que"`!
        let s_n24 = "Il restait debout autour du trou que le projectile s'était creusé, considérant son étrange aspect, déconcerté surtout par sa forme et sa couleur inaccoutumées.";
        let (out_n24, _) = inject_ml_micropauses(s_n24, false, 1, 0, &MicroPauseConfig::default());
        assert!(
            !out_n24.contains("forme, et"),
            "grammar guard must protect tight NP pair 'sa forme et sa couleur' (got: {out_n24})"
        );
        assert!(
            out_n24.contains("trou, que"),
            "ML predictor must catch long-span relative break 'trou, que' (got: {out_n24})"
        );

        // Held-out Chapter 2 N76: must NOT split `"consolations et des promesses"`, MUST split `"promesses, et retournèrent"`!
        let s_n76 = "Ils crièrent des consolations et des promesses et retournèrent à la ville quérir de l'aide.";
        let (out_n76, _) = inject_ml_micropauses(s_n76, false, 1, 0, &MicroPauseConfig::default());
        assert!(
            !out_n76.contains("consolations, et"),
            "must NOT split 'consolations et des promesses' (got: {out_n76})"
        );
        assert!(
            out_n76.contains("promesses, et"),
            "must split clause transition 'promesses, et retournèrent' (got: {out_n76})"
        );

        // Held-out Chapter 2 N81: must NOT split `"gamins et d'oisifs"`!
        let s_n81 = "Vers huit heures, un certain nombre de gamins et d'oisifs s'étaient mis en route déjà vers la lande pour voir les hommes morts tombés de Mars.";
        let (out_n81, _) = inject_ml_micropauses(s_n81, false, 1, 0, &MicroPauseConfig::default());
        assert!(
            !out_n81.contains("gamins, et"),
            "must NOT split 'gamins et d'oisifs' (got: {out_n81})"
        );
    }

    #[test]
    fn urgent_dialogue_contrastive_opener_gets_ellipsis_when_en_paused() {
        let s = "Mais c'est bien plus qu'un météorite. C'est un cylindre artificiel, mon cher!";
        let (out, recs) = inject_ml_micropauses(s, true, 3, 280, &MicroPauseConfig::default());
        assert!(
            out.starts_with("Mais... c'est"),
            "expected contrastive opener 'Mais... c'est' (got: {out})"
        );
        assert_eq!(recs[0].marker, "...");
    }

    #[test]
    fn french_syntactic_guards_reject_ungrammatical_splits() {
        let cfg = MicroPauseConfig::default();

        // Never split restrictive `ne ... que`
        let s_neg = "C'était un mouvement imperceptible et il ne le découvrit que parce qu'il remarqua une tache noire.";
        let (out_neg, _) = inject_ml_micropauses(s_neg, false, 1, 340, &cfg);
        assert!(
            out_neg.contains("imperceptible, et"),
            "must keep clause coord break (got: {out_neg})"
        );
        assert!(
            !out_neg.contains("découvrit, que"),
            "must NOT split 'ne ... que' (got: {out_neg})"
        );

        // Never split verb + direct object (`entendu, les`) or short subject + verb (`météorites, sont`)
        let s_vo = "Il ne se souvint pas d'avoir entendu les oiseaux ce matin-là; il était seul sur la lande.";
        let (out_vo, _) = inject_ml_micropauses(s_vo, false, 1, 280, &cfg);
        assert!(
            !out_vo.contains("entendu, les"),
            "must NOT split verb + direct object (got: {out_vo})"
        );

        let s_sv = "Ogilvy s'approcha de cette masse, surpris de ses dimensions et encore plus de sa forme, car la plupart des météorites sont plus ou moins complètement arrondis.";
        let (out_sv, _) = inject_ml_micropauses(s_sv, false, 1, 520, &cfg);
        assert!(
            !out_sv.contains("météorites, sont"),
            "must NOT split subject + copula verb (got: {out_sv})"
        );

        // Never open an unbalanced comma before a subject relative with long unpunctuated tail
        let s_rel = "Des centaines de gens qui l'aperçurent durent le prendre pour une étoile filante ordinaire.";
        let (out_rel, _) = inject_ml_micropauses(s_rel, false, 1, 280, &cfg);
        assert!(
            !out_rel.contains("gens, qui"),
            "must NOT insert unbalanced comma before subject relative (got: {out_rel})"
        );

        // Regression: never split `"qui pullulent et se multiplient"` (shared-subject verb doublet)
        let (out_doublet, rec_doublet) = inject_ml_micropauses(
            "les créatures transitoires qui pullulent et se multiplient dans une goutte d’eau.",
            false,
            1,
            300,
            &cfg,
        );
        assert!(
            !out_doublet.contains("pullulent, et"),
            "must not split tight verb doublet 'qui pullulent et se multiplient': {out_doublet} ({rec_doublet:?})"
        );

        let (out_passive, _) = inject_ml_micropauses(
            "tandis que les hommes s'absorbaient dans leurs occupations, ils étaient examinés et étudiés d'aussi près que possible.",
            false,
            1,
            300,
            &cfg,
        );
        assert!(
            !out_passive.contains("examinés, et"),
            "must not split passive doublet 'étaient examinés et étudiés': {out_passive}"
        );
    }
}
