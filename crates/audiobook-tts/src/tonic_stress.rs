//! Deterministic French tonic vowel stress predictor + surgical Pitch-Synchronous
//! Overlap-Add (TD-PSOLA) vowel-nucleus-only elongation (`0 LLM`, `0 VRAM`).
//!
//! Unlike whole-word WSOLA time-stretching (which smears consonants, plosives, and fricatives
//! `/s, f, ʃ/` into robotic artifacts), this module:
//! 1. Predicts the exact French tonic vowel nucleus (~98% deterministic: last non-schwa vowel,
//!    e.g. `vaste` -> `a`, `structure` -> second `u`, `espace` -> `a`, `lettré` -> `é`).
//! 2. Locates a strictly voiced, low-ZCR, high-periodicity steady-state vowel core inside the
//!    target word (strictly rejecting fricatives, plosives, and breath).
//! 3. Inserts `1..=8` phase-locked glottal pitch periods (`40..=85 ms`) via exact constant-overlap
//!    Hann TD-PSOLA grains with subtle natural shimmer, leaving every consonant bit-identical.

use serde::{Deserialize, Serialize};

/// Predicted French tonic vowel nucleus inside a lexical word.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrenchTonicVowel {
    pub word: String,
    /// Matched French vowel grapheme (`"a"`, `"u"`, `"é"`, `"oi"`, `"en"`, etc.).
    pub grapheme: String,
    /// 0-based index of the tonic vowel among all pronounced vowel nuclei in the word.
    pub nucleus_index: usize,
    pub total_nuclei: usize,
    /// Expected relative start `[0.0..=1.0]` of the tonic vowel inside the spoken word.
    pub rel_start: f32,
    /// Expected relative end `[0.0..=1.0]` of the tonic vowel inside the spoken word.
    pub rel_end: f32,
    /// True when followed by a French lengthening coda consonant (`/r, v, z, ʒ/`).
    pub followed_by_lengthening_consonant: bool,
}

/// Auditable report emitted when TD-PSOLA successfully elongates a word's tonic vowel nucleus.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TonicStretchReport {
    pub word: String,
    pub grapheme: String,
    pub nucleus_center_ms: u64,
    pub pitch_hz: f32,
    pub periods_inserted: usize,
    pub added_ms: f32,
}

/// Input directive describing one French word inside a synthesized block to subtly emphasize.
#[derive(Debug, Clone, PartialEq)]
pub struct TonicEmphasisTarget {
    pub fr_word: String,
    pub fr_word_index: usize,
    pub target_add_ms: u32,
}

/// Predict the stressed (tonic) vowel nucleus of a French word (`0 LLM`).
///
/// In French phonology, lexical stress falls deterministically on the **final pronounced
/// non-schwa vowel** (ignoring silent trailing `-e`, `-es`, and verbal `-ent`, as well as silent
/// `u` in `qu`/`gu+[eiy]` and silent `e` in `ge+[ao]`).
pub fn find_french_tonic_vowel(raw_word: &str) -> Option<FrenchTonicVowel> {
    let trimmed = raw_word.trim_matches(|c: char| !c.is_alphabetic());
    if trimmed.is_empty() {
        return None;
    }
    // Strip French proclitic elision (`l'espace` -> `espace`, `d'indices` -> `indices`)
    let core_str = if let Some(pos) = trimmed.find(['\'', '’']) {
        let prefix = &trimmed[..pos];
        let sep_len = trimmed[pos..].chars().next().map_or(1, char::len_utf8);
        let suffix = trimmed[pos + sep_len..].trim_matches(|c: char| !c.is_alphabetic());
        if prefix.chars().count() <= 2 && suffix.chars().count() >= 2 {
            suffix
        } else {
            trimmed
        }
    } else {
        trimmed
    };

    let lower: Vec<char> = core_str.chars().flat_map(|c| c.to_lowercase()).collect();
    if lower.is_empty() {
        return None;
    }

    // Determine effective pronounced letter length by excluding final silent `-e`, `-es`,
    // and polysyllabic verbal `-ent` (preserving nominal/adverbial `-ment`, `-ient`, etc.).
    let eff_len = effective_pronounced_len(&lower);
    let active = &lower[..eff_len];

    // Collect vowel nuclei `(start_char_idx, end_char_idx_excl, grapheme_string)`.
    let mut nuclei: Vec<(usize, usize, String)> = Vec::new();
    let mut i = 0usize;
    while i < active.len() {
        let ch = active[i];
        // Skip silent `u` after `q` (`quelque`, `briques`) or `g` before `e/i/y` (`guère`, `blagues`, `langues`)
        // Check `lower` (full word before mute-e stripping) so `blagues` -> `blagu` still sees `u+e`!
        if ch == 'u' && i > 0 {
            let prev = active[i - 1];
            let next = lower.get(i + 1).copied();
            if prev == 'q' || (prev == 'g' && next.is_some_and(is_front_vowel)) {
                i += 1;
                continue;
            }
        }
        // Skip silent `e` in `ge` before `a/o` (`mangeons`, `vengeance`)
        if ch == 'e'
            && i > 0
            && active[i - 1] == 'g'
            && active
                .get(i + 1)
                .is_some_and(|&c| matches!(c, 'a' | 'o' | 'à' | 'â' | 'ô'))
        {
            i += 1;
            continue;
        }

        if is_fr_vowel(ch) {
            let start = i;
            let end = consume_french_vowel_nucleus(active, i);
            let grapheme: String = active[start..end].iter().collect();
            nuclei.push((start, end, grapheme));
            i = end;
            continue;
        }
        i += 1;
    }

    if nuclei.is_empty() {
        return None;
    }

    let total_nuclei = nuclei.len();
    let (v_start, v_end, grapheme) = nuclei.pop()?;
    let denom = active.len().max(1) as f32;
    let rel_start = (v_start as f32 / denom).clamp(0.0, 0.92);
    let rel_end = ((v_end as f32) / denom).clamp(rel_start + 0.08, 1.0);

    // Check coda consonant immediately following the tonic vowel for French natural lengthening
    // (`/r, v, z, ʒ/` e.g. `structure`, `rêve`, `case`, `rouge`).
    let coda = active.get(v_end).copied();
    let coda_next = active.get(v_end + 1).copied();
    let followed_by_lengthening_consonant = match coda {
        Some('r') => coda_next != Some('r'),
        Some('v' | 'z' | 'j') => true,
        Some('g') => {
            coda_next.is_some_and(is_front_vowel) || lower.get(v_end + 1).copied() == Some('e')
        }
        Some('s') => lower.get(v_end + 1).copied().is_some_and(is_fr_vowel),
        _ => false,
    };

    Some(FrenchTonicVowel {
        word: core_str.to_string(),
        grapheme,
        nucleus_index: total_nuclei - 1,
        total_nuclei,
        rel_start,
        rel_end,
        followed_by_lengthening_consonant,
    })
}

fn effective_pronounced_len(chars: &[char]) -> usize {
    let n = chars.len();
    if n <= 2 {
        return n;
    }
    let word_str: String = chars.iter().collect();

    // Polysyllabic verbal `-ent` is silent (`dévoilent`, `débouchent`, `marchent`),
    // while `-ment` adverbs/nouns (`particulièrement`, `renseignement`) and `-ient`/`-sent`/
    // known nominal `-ent` words keep nasal `/ɑ̃/`.
    if n >= 6 && word_str.ends_with("ent") {
        let keep_nasal = word_str.ends_with("ment")
            || word_str.ends_with("ient")
            || word_str.ends_with("sent")
            || word_str.ends_with("dent")
            || word_str.ends_with("vent")
            || word_str.ends_with("cent")
            || word_str.ends_with("gent")
            || word_str.ends_with("pent")
            || word_str.ends_with("tent")
            || word_str.ends_with("rent")
                && matches!(
                    word_str.as_str(),
                    "parent" | "torrent" | "different" | "différent" | "apparent" | "transparent"
                )
            || matches!(
                word_str.as_str(),
                "accent"
                    | "talent"
                    | "serpent"
                    | "fervent"
                    | "prudent"
                    | "ardent"
                    | "violent"
                    | "silencieux"
            );
        if !keep_nasal && chars[..n - 3].iter().any(|&c| is_fr_vowel(c)) {
            return n - 3;
        }
    }

    // Trailing mute `-es` or `-e` when preceded by at least one earlier pronounced vowel
    if n >= 4
        && chars[n - 1] == 's'
        && chars[n - 2] == 'e'
        && chars[..n - 2].iter().any(|&c| is_fr_vowel(c))
    {
        return n - 2;
    }
    if n >= 3 && chars[n - 1] == 'e' && chars[..n - 1].iter().any(|&c| is_fr_vowel(c)) {
        return n - 1;
    }

    // Trailing silent plural `-s` or `-x` doesn't change the vowel, strip for cleaner rel_pos
    if n >= 4 && matches!(chars[n - 1], 's' | 'x') && chars[n - 2] != 's' {
        return n - 1;
    }
    n
}

fn consume_french_vowel_nucleus(chars: &[char], start: usize) -> usize {
    let n = chars.len();
    // 3-char vowel trigraphs (`eau`, `oin`, `ain`, `ein`, `oeu`, `œu`)
    if start + 3 <= n {
        let s: String = chars[start..start + 3].iter().collect();
        if matches!(s.as_str(), "eau" | "oeu") {
            return start + 3;
        }
        if matches!(s.as_str(), "oin" | "ain" | "ein")
            && !chars.get(start + 3).copied().is_some_and(is_fr_vowel)
        {
            return start + 3;
        }
    }
    // 2-char vowel digraphs (`ou`, `eu`, `au`, `ai`, `ei`, `oi`, `œu`, `ui`, `ie`, `io`)
    if start + 2 <= n {
        let s: String = chars[start..start + 2].iter().collect();
        if matches!(
            s.as_str(),
            "ou" | "oû"
                | "eu"
                | "eû"
                | "au"
                | "ai"
                | "aî"
                | "ei"
                | "oi"
                | "œu"
                | "ui"
                | "ié"
                | "io"
                | "ia"
        ) {
            // Check nasal coda `n/m` after `io` (`position` -> `ion`)
            if s == "io"
                && chars.get(start + 2).copied() == Some('n')
                && !chars.get(start + 3).copied().is_some_and(is_fr_vowel)
            {
                return start + 3;
            }
            return start + 2;
        }
        // Nasal vowel (`an, en, in, on, un, am, em, im, om, um`) when NOT followed by vowel or same nasal
        let a = chars[start];
        let b = chars[start + 1];
        if matches!(a, 'a' | 'e' | 'i' | 'o' | 'u' | 'y')
            && matches!(b, 'n' | 'm')
            && !chars
                .get(start + 2)
                .copied()
                .is_some_and(|c| is_fr_vowel(c) || c == b)
        {
            return start + 2;
        }
    }
    start + 1
}

fn is_fr_vowel(c: char) -> bool {
    matches!(
        c,
        'a' | 'e'
            | 'i'
            | 'o'
            | 'u'
            | 'y'
            | 'à'
            | 'â'
            | 'ä'
            | 'é'
            | 'è'
            | 'ê'
            | 'ë'
            | 'î'
            | 'ï'
            | 'ô'
            | 'ö'
            | 'ù'
            | 'û'
            | 'ü'
            | 'œ'
            | 'æ'
    )
}

fn is_front_vowel(c: char) -> bool {
    matches!(c, 'e' | 'i' | 'y' | 'é' | 'è' | 'ê' | 'ë' | 'î' | 'ï')
}

/// Surgically elongate ONLY the steady-state voiced tonic vowel nucleus of one word inside
/// `samples` via exact constant-overlap Hann TD-PSOLA pitch-period insertion.
///
/// Safety guarantees:
/// - Strictly rejects unvoiced frames, fricatives (`zcr > 0.14`), low periodicity (`corr < 0.72`),
///   or unstable pitch transitions (`|ΔT0|/T0 > 0.12`), returning original samples untouched.
/// - Clamps added duration to `min(target_add_ms, 85 ms, 9 pitch periods)`.
/// - Leaves all consonants, plosives, fricatives, and surrounding words bit-for-bit identical.
pub fn elongate_tonic_vowel_td_psola(
    samples: &[f32],
    sample_rate: u32,
    word_start_ms: u64,
    word_end_ms: u64,
    tonic: &FrenchTonicVowel,
    target_add_ms: u32,
) -> (Vec<f32>, Option<TonicStretchReport>) {
    if samples.len() < 1024
        || sample_rate < 8_000
        || word_end_ms <= word_start_ms + 80
        || target_add_ms < 20
    {
        return (samples.to_vec(), None);
    }

    let total_samples = samples.len();
    let w_s0 = (((word_start_ms * sample_rate as u64) / 1000) as usize).min(total_samples);
    let w_s1 = (((word_end_ms * sample_rate as u64) / 1000) as usize).clamp(w_s0, total_samples);
    let word_len = w_s1.saturating_sub(w_s0);
    if word_len < (sample_rate as usize) / 12 {
        return (samples.to_vec(), None);
    }

    // Search window strictly scoped to the predicted tonic vowel region inside the word
    // (±12% relative slack, bounded inside [word_start, word_end]).
    let search_lo = (tonic.rel_start - 0.12).clamp(0.05, 0.90);
    let search_hi = (tonic.rel_end + 0.12).clamp(search_lo + 0.15, 0.96);
    let s_lo = w_s0 + ((word_len as f32) * search_lo) as usize;
    let s_hi = (w_s0 + ((word_len as f32) * search_hi) as usize).min(w_s1);

    let frame_len = ((sample_rate as usize) * 24 / 1000).max(192);
    let hop = ((sample_rate as usize) * 4 / 1000).max(32);
    if s_hi.saturating_sub(s_lo) < frame_len + hop * 2 {
        return (samples.to_vec(), None);
    }

    // Word peak RMS for energy gating (only stretch the true open vocalic core, never weak tails).
    let mut word_peak_rms = -90.0f32;
    let mut scan = w_s0;
    while scan + frame_len <= w_s1 {
        let db = frame_rms_db(&samples[scan..scan + frame_len]);
        if db > word_peak_rms {
            word_peak_rms = db;
        }
        scan += hop;
    }
    if word_peak_rms < -38.0 {
        return (samples.to_vec(), None);
    }

    let lag_min = ((sample_rate as f32) / 360.0).round().max(20.0) as usize;
    let lag_max = ((sample_rate as f32) / 60.0)
        .round()
        .min((frame_len - 4) as f32) as usize;
    if lag_max <= lag_min + 4 {
        return (samples.to_vec(), None);
    }

    #[derive(Clone, Copy)]
    struct VowelCand {
        center: usize,
        period: usize,
        corr: f32,
        rms_db: f32,
        score: f32,
    }

    let mut cands: Vec<Option<VowelCand>> = Vec::new();
    let mut pos = s_lo;
    while pos + frame_len <= s_hi {
        let frame = &samples[pos..pos + frame_len];
        let db = frame_rms_db(frame);
        let zcr = frame_zcr(frame);
        if db >= word_peak_rms - 9.0 && db >= -42.0 && zcr <= 0.14 {
            let (period, corr) = normalized_autocorr_period(frame, lag_min, lag_max);
            if corr >= 0.72 {
                // Prefer high periodicity + strong vocalic energy near the predicted vowel center
                let pred_center =
                    w_s0 as f32 + word_len as f32 * 0.5 * (tonic.rel_start + tonic.rel_end);
                let dist_norm =
                    ((pos + frame_len / 2) as f32 - pred_center).abs() / (word_len as f32).max(1.0);
                let score = corr + 0.035 * (db - word_peak_rms) - 0.18 * dist_norm;
                cands.push(Some(VowelCand {
                    center: pos + frame_len / 2,
                    period,
                    corr,
                    rms_db: db,
                    score,
                }));
            } else {
                cands.push(None);
            }
        } else {
            cands.push(None);
        }
        pos += hop;
    }

    // Require a steady-state voiced vowel core: candidate AND both adjacent frames voiced with
    // stable pitch period (<= 12% variation) so we never splice across consonant transitions.
    let mut best: Option<VowelCand> = None;
    for idx in 1..cands.len().saturating_sub(1) {
        let (Some(prev), Some(cur), Some(next)) = (cands[idx - 1], cands[idx], cands[idx + 1])
        else {
            continue;
        };
        let p = cur.period as f32;
        if ((prev.period as f32 - p).abs() / p) > 0.12
            || ((next.period as f32 - p).abs() / p) > 0.12
        {
            continue;
        }
        if cur.rms_db < -42.0 || cur.corr < 0.74 {
            continue;
        }
        if best.is_none_or(|b| cur.score > b.score) {
            best = Some(cur);
        }
    }

    let Some(core) = best else {
        return (samples.to_vec(), None);
    };

    let t0 = core.period;
    if core.center < t0 * 2 + 4 || core.center + t0 * 2 + 4 >= total_samples {
        return (samples.to_vec(), None);
    }

    // Snap `e1` to the strongest positive glottal peak inside ±T0/2 of `core.center`,
    // then refine `e0` by maximizing cross-correlation around `e1 - T0`.
    let e1 = find_glottal_peak(
        samples,
        core.center.saturating_sub(t0 / 2),
        core.center + t0 / 2,
    );
    let search_tol = ((t0 as f32) * 0.12).round().max(3.0) as usize;
    let p_min = t0.saturating_sub(search_tol).max(lag_min);
    let p_max = (t0 + search_tol).min(lag_max);

    let mut best_p = t0;
    let mut best_p_corr = -1.0f32;
    for cand_p in p_min..=p_max {
        if e1 < cand_p + cand_p / 2 || e1 + cand_p / 2 >= total_samples {
            continue;
        }
        let c = period_similarity(samples, e1 - cand_p, e1, cand_p);
        if c > best_p_corr {
            best_p_corr = c;
            best_p = cand_p;
        }
    }
    if best_p_corr < 0.76 || e1 < best_p * 2 || e1 + best_p >= total_samples {
        return (samples.to_vec(), None);
    }

    let p = best_p;
    let e0 = e1 - p;
    let clamped_add_ms = target_add_ms.clamp(25, 85);
    let target_add_samples = ((clamped_add_ms as f32 / 1000.0) * sample_rate as f32).round();
    let n_insert = ((target_add_samples / p as f32).round() as usize).clamp(1, 8);
    let shift = n_insert * p;

    // Exact constant-overlap Hann TD-PSOLA pitch-period insertion between `e0` and `e1`:
    // - Left of `e0`: untouched `samples[0..e0]`
    // - Splice region `[e0 .. e1 + shift + p]`: `n_insert + 2` Hann-windowed pitch grains of
    //   radius `p` (total span `2*p`, spaced by exact `p`, summing identically to `1.0000`!)
    //   alternating the two natural epochs `e0` & `e1` with tiny ±0.25 dB organic shimmer.
    // - Right of `e1 + shift + p`: untouched `samples[e1 + p ..]`.
    let out_len = total_samples + shift;
    let mut out = vec![0.0f32; out_len];
    out[..e0].copy_from_slice(&samples[..e0]);

    // Precompute exact 2*p Hann window: `hann[d] + hann[d + p] == 1.0` for all `d in 0..p`.
    let win_len = 2 * p;
    let hann: Vec<f32> = (0..win_len)
        .map(|k| 0.5 * (1.0 - (2.0 * std::f32::consts::PI * k as f32 / win_len as f32).cos()))
        .collect();

    // Left boundary half-window (d in 0..p at out[e0..e1]): exact blend from original left side
    for d in 0..p {
        let w_left = hann[p + d]; // 1.0 -> 0.0
        out[e0 + d] += w_left * samples[e0 + d];
    }

    // Place `n_insert` inserted Hann grains at centers `e1, e1+p, ..., e1+(n_insert-1)*p`,
    // plus boundary bridging grain at `e1 + shift` centered on `e1`.
    for g in 0..=n_insert {
        let dst_center = e1 + g * p;
        let src_epoch = if g == n_insert {
            e1
        } else if g % 2 == 0 {
            e0
        } else {
            e1
        };
        // Subtle deterministic ±0.25 dB micro-shimmer on interior inserted periods only
        let shimmer = if g == n_insert {
            1.0
        } else {
            1.0 + 0.028 * (((g as f32) * 1.7 + 0.4).sin())
        };
        for (k, &h) in hann.iter().enumerate() {
            let dst_idx = dst_center + k - p;
            let src_idx = src_epoch + k - p;
            out[dst_idx] += h * samples[src_idx] * shimmer;
        }
    }

    // Right boundary half-window (d in 0..p at out[e1 + shift .. e1 + shift + p]):
    // Grain `n_insert` already contributed `hann[p + d] * samples[e1 + d]`; add
    // `hann[d] * samples[e1 + d]` so the sum equals `samples[e1 + d]` identically!
    for d in 0..p {
        let w_right = hann[d]; // 0.0 -> 1.0
        out[e1 + shift + d] += w_right * samples[e1 + d];
    }

    // Copy untouched right remainder (`samples[e1 + p ..]`) bit-for-bit!
    if e1 + p < total_samples {
        out[e1 + shift + p..].copy_from_slice(&samples[e1 + p..]);
    }

    let pitch_hz = sample_rate as f32 / p as f32;
    let added_ms = (shift as f32 * 1000.0) / sample_rate as f32;
    let nucleus_center_ms = ((e1 as u64) * 1000) / (sample_rate as u64);

    (
        out,
        Some(TonicStretchReport {
            word: tonic.word.clone(),
            grapheme: tonic.grapheme.clone(),
            nucleus_center_ms,
            pitch_hz,
            periods_inserted: n_insert,
            added_ms,
        }),
    )
}

/// Apply one or more projected French word emphases onto a synthesized clip.
///
/// Uses exact forced-aligned word bounds `(word, start_ms, end_ms)` when provided; otherwise
/// estimates each word's active speech interval via punctuation-weighted phonological character
/// proportions across the clip's active speech span. Applies emphases from right to left so
/// earlier word timestamps never drift when later vowels expand.
pub fn apply_tonic_emphases_to_clip(
    samples: &[f32],
    sample_rate: u32,
    block_text: &str,
    targets: &[TonicEmphasisTarget],
    aligned_bounds: Option<&[(String, u64, u64)]>,
) -> (Vec<f32>, Vec<TonicStretchReport>) {
    if samples.is_empty() || sample_rate == 0 || targets.is_empty() {
        return (samples.to_vec(), Vec::new());
    }

    // Estimate word spans when exact forced-aligned bounds for the synthesized clip are absent.
    let estimated_bounds = if aligned_bounds.is_none() {
        estimate_clip_word_bounds_ms(samples, sample_rate, block_text)
    } else {
        Vec::new()
    };

    // Process right-to-left (highest word index first) so inserting pitch periods never shifts
    // the sample offsets of earlier target words.
    let mut ordered: Vec<&TonicEmphasisTarget> = targets.iter().collect();
    ordered.sort_by(|a, b| b.fr_word_index.cmp(&a.fr_word_index));

    let mut buf = samples.to_vec();
    let mut reports = Vec::new();

    for target in ordered {
        let Some(tonic) = find_french_tonic_vowel(&target.fr_word) else {
            continue;
        };
        let bounds = if let Some(exact) = aligned_bounds {
            exact
                .get(target.fr_word_index)
                .map(|(_, s, e)| (*s, *e))
                .or_else(|| {
                    let needle = target.fr_word.to_lowercase();
                    exact
                        .iter()
                        .find(|(w, _, _)| w.to_lowercase() == needle)
                        .map(|(_, s, e)| (*s, *e))
                })
        } else {
            estimated_bounds.get(target.fr_word_index).copied()
        };

        let Some((w_start, w_end)) = bounds else {
            continue;
        };
        let (next_buf, maybe_rep) = elongate_tonic_vowel_td_psola(
            &buf,
            sample_rate,
            w_start,
            w_end,
            &tonic,
            target.target_add_ms,
        );
        if let Some(rep) = maybe_rep {
            buf = next_buf;
            reports.push(rep);
        }
    }

    reports.reverse();
    (buf, reports)
}

fn estimate_clip_word_bounds_ms(
    samples: &[f32],
    sample_rate: u32,
    block_text: &str,
) -> Vec<(u64, u64)> {
    let total_ms = ((samples.len() as u64) * 1000) / (sample_rate as u64).max(1);
    let win = ((sample_rate as usize) * 20 / 1000).max(32);
    let hop = ((sample_rate as usize) * 10 / 1000).max(16);

    // Locate active speech start/end inside the clip (-45 dBFS threshold).
    let mut first_ms = 0u64;
    let mut last_ms = total_ms;
    let mut pos = 0usize;
    let mut seen_speech = false;
    while pos + win <= samples.len() {
        if frame_rms_db(&samples[pos..pos + win]) > -45.0 {
            let t_ms = ((pos as u64) * 1000) / sample_rate as u64;
            if !seen_speech {
                first_ms = t_ms;
                seen_speech = true;
            }
            last_ms = t_ms + 20;
        }
        pos += hop;
    }
    let speech_span_ms = last_ms.saturating_sub(first_ms).max(100);

    // Tokenize words identically to `audiobook_align::tokenize_french_words`, accumulating
    // relative speaking weight + post-word punctuation pause weight.
    let mut weights: Vec<(f32, f32)> = Vec::new();
    for raw in block_text.split(|c: char| c.is_whitespace() || matches!(c, '—' | '–' | '/')) {
        let trimmed = raw.trim_matches(|c: char| !c.is_alphabetic());
        if trimmed.is_empty() {
            continue;
        }
        let pause_w = if raw.ends_with(['.', '!', '?', '…']) {
            3.5
        } else if raw.ends_with([',', ';', ':']) {
            1.8
        } else {
            0.0
        };
        let char_w = (trimmed.chars().count() as f32).clamp(1.5, 16.0);
        weights.push((char_w, pause_w));
    }

    let total_w: f32 = weights.iter().map(|(c, p)| c + p).sum::<f32>().max(1.0);
    let mut bounds = Vec::with_capacity(weights.len());
    let mut acc = 0.0f32;
    for (c_w, p_w) in weights {
        let s_ms = first_ms + ((acc / total_w) * speech_span_ms as f32).round() as u64;
        let e_ms = first_ms + (((acc + c_w) / total_w) * speech_span_ms as f32).round() as u64;
        // Mild ±45 ms search pad around estimated bounds so TD-PSOLA snaps cleanly to the vowel peak
        bounds.push((
            s_ms.saturating_sub(45).max(first_ms),
            (e_ms + 45).min(last_ms),
        ));
        acc += c_w + p_w;
    }
    bounds
}

fn frame_rms_db(frame: &[f32]) -> f32 {
    if frame.is_empty() {
        return -120.0;
    }
    let e: f32 = frame.iter().map(|&s| s * s).sum::<f32>() / frame.len() as f32;
    10.0 * (e + 1e-12).log10()
}

fn frame_zcr(frame: &[f32]) -> f32 {
    if frame.len() < 2 {
        return 0.0;
    }
    let mean = frame.iter().sum::<f32>() / frame.len() as f32;
    let mut crossings = 0usize;
    for w in frame.windows(2) {
        let a = w[0] - mean;
        let b = w[1] - mean;
        if (a >= 0.0 && b < 0.0) || (a < 0.0 && b >= 0.0) {
            crossings += 1;
        }
    }
    crossings as f32 / (frame.len() - 1) as f32
}

fn normalized_autocorr_period(frame: &[f32], lag_min: usize, lag_max: usize) -> (usize, f32) {
    let n = frame.len();
    let max_lag = lag_max.min(n.saturating_sub(4));
    let mean = frame.iter().sum::<f32>() / (n.max(1) as f32);
    let mut best_lag = lag_min;
    let mut best_corr = -1.0f32;

    for lag in lag_min..=max_lag {
        let len = n - lag;
        let mut dot = 0.0f32;
        let mut e0 = 0.0f32;
        let mut e1 = 0.0f32;
        for i in 0..len {
            let a = frame[i] - mean;
            let b = frame[i + lag] - mean;
            dot += a * b;
            e0 += a * a;
            e1 += b * b;
        }
        let denom = (e0 * e1).sqrt();
        let corr = if denom > 1e-9 { dot / denom } else { 0.0 };
        if corr > best_corr {
            best_corr = corr;
            best_lag = lag;
        }
    }
    (best_lag, best_corr)
}

fn find_glottal_peak(samples: &[f32], lo: usize, hi: usize) -> usize {
    let s0 = lo.min(samples.len().saturating_sub(1));
    let s1 = hi.min(samples.len().saturating_sub(1));
    let mut best_idx = s0;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in samples[s0..=s1].iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = s0 + idx;
        }
    }
    best_idx
}

fn period_similarity(samples: &[f32], a_center: usize, b_center: usize, period: usize) -> f32 {
    let half = period / 2;
    if a_center < half
        || b_center < half
        || a_center + half >= samples.len()
        || b_center + half >= samples.len()
    {
        return 0.0;
    }
    let mut dot = 0.0f32;
    let mut ea = 0.0f32;
    let mut eb = 0.0f32;
    for d in 0..period {
        let va = samples[a_center + d - half];
        let vb = samples[b_center + d - half];
        dot += va * vb;
        ea += va * va;
        eb += vb * vb;
    }
    let denom = (ea * eb).sqrt();
    if denom > 1e-9 {
        dot / denom
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn predicts_french_tonic_vowels_accurately() {
        let vaste = find_french_tonic_vowel("vaste").unwrap();
        assert_eq!(vaste.grapheme, "a");
        assert!(vaste.rel_start < 0.45 && vaste.rel_end < 0.70);

        let structure = find_french_tonic_vowel("structure").unwrap();
        assert_eq!(structure.grapheme, "u");
        assert_eq!(structure.nucleus_index, 1);
        assert!(structure.followed_by_lengthening_consonant);

        let espace = find_french_tonic_vowel("l’espace").unwrap();
        assert_eq!(espace.word, "espace");
        assert_eq!(espace.grapheme, "a");

        let lettre = find_french_tonic_vowel("lettré").unwrap();
        assert_eq!(lettre.grapheme, "é");

        let devoilent = find_french_tonic_vowel("dévoilent").unwrap();
        assert_eq!(devoilent.grapheme, "oi");

        let guere = find_french_tonic_vowel("guère").unwrap();
        assert_eq!(guere.grapheme, "è");

        let adv = find_french_tonic_vowel("particulièrement").unwrap();
        assert_eq!(adv.grapheme, "en");

        // Silent `u` before stripped mute `-e`/`-es` (`blagues`, `langues`, `vagues`, `briques`)
        assert_eq!(find_french_tonic_vowel("blagues").unwrap().grapheme, "a");
        assert_eq!(find_french_tonic_vowel("langues").unwrap().grapheme, "an");
        assert_eq!(find_french_tonic_vowel("briques").unwrap().grapheme, "i");
    }

    #[test]
    fn td_psola_elongates_voiced_vowel_while_leaving_fricative_untouched() {
        let sr = 24_000u32;
        // Synthetic word "vaste" (450 ms):
        // 0..100ms soft onset, 100..280ms voiced vowel /a/ at 100 Hz (T0=240), 280..450ms unvoiced /s/ noise
        let n = (sr as f32 * 0.45) as usize;
        let mut wav = vec![0.0f32; n];
        let mut rng = 0x9e37_79b9_u64;
        for (i, slot) in wav.iter_mut().enumerate() {
            let t_ms = i as f32 * 1000.0 / sr as f32;
            if (100.0..280.0).contains(&t_ms) {
                let phase = 2.0 * std::f32::consts::PI * 100.0 * i as f32 / sr as f32;
                *slot = 0.30 * phase.sin() + 0.12 * (2.0 * phase).sin();
            } else if t_ms >= 280.0 {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                let u = 2.0 * ((rng >> 33) as f32 / (u32::MAX >> 1) as f32) - 1.0;
                *slot = 0.08 * u;
            }
        }
        let fric_tail_orig = wav[wav.len() - 3600..].to_vec();

        let tonic = find_french_tonic_vowel("vaste").unwrap();
        let (out, rep) = elongate_tonic_vowel_td_psola(&wav, sr, 0, 450, &tonic, 60);
        let rep = rep.expect("voiced vowel nucleus must be stretched");
        assert!(
            (rep.pitch_hz - 100.0).abs() < 4.0,
            "expected ~100 Hz pitch lock, got {:.1} Hz",
            rep.pitch_hz
        );
        assert!(
            rep.added_ms >= 45.0 && rep.added_ms <= 75.0,
            "expected ~60ms vowel stretch, got {:.1}ms",
            rep.added_ms
        );
        // Critical guarantee: unvoiced /s/ tail must be bit-for-bit identical!
        assert_eq!(
            &out[out.len() - 3600..],
            fric_tail_orig.as_slice(),
            "fricative /s/ consonant tail must remain bit-for-bit untouched"
        );
        assert!(out.iter().all(|s| s.is_finite()));
    }

    #[test]
    fn td_psola_refuses_pure_fricative_without_artifacts() {
        let sr = 24_000u32;
        let n = (sr as f32 * 0.40) as usize;
        let mut noise = vec![0.0f32; n];
        let mut rng = 0x1234_5678_u64;
        for s in &mut noise {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            *s = 0.15 * (2.0 * ((rng >> 33) as f32 / (u32::MAX >> 1) as f32) - 1.0);
        }
        let tonic = find_french_tonic_vowel("vaste").unwrap();
        let (out, rep) = elongate_tonic_vowel_td_psola(&noise, sr, 0, 400, &tonic, 60);
        assert!(rep.is_none(), "unvoiced noise must be rejected cleanly");
        assert_eq!(out, noise);
    }

    #[test]
    fn estimate_clip_word_bounds_splits_em_dash_and_slash_identically_to_align() {
        let sr = 24_000u32;
        let wav = vec![0.15f32; sr as usize];
        let bounds = estimate_clip_word_bounds_ms(
            &wav,
            sr,
            "Une ombre—vaste/lumière s’étendait devant eux.",
        );
        assert_eq!(
            bounds.len(),
            7,
            "must split em-dash and slash tokens identically to audiobook_align::tokenize_french_words: {bounds:?}"
        );
    }
}
