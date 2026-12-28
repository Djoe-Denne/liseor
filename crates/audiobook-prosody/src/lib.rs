//! # audiobook-prosody
//!
//! Pure-Rust acoustic prosody extraction and mid-paragraph change-point detection over
//! forced-aligned audiobooks (`wav2vec2-rs` `WordTiming` JSON + mono audio).
//!
//! Runs 100% on CPU with 0 VRAM so it never contends with local TTS or LLM workloads.

pub mod changepoint;
pub mod dsp;
pub mod schema;
pub mod ser;

use std::path::Path;

use anyhow::{Context, Result};

pub use changepoint::{detect_change_points, ChangePointConfig};
pub use dsp::{
    estimate_f0_yin, estimate_hnr_db, hz_to_semitones, load_pcm_f32_le, load_wav_mono_f32,
    median_f32, rms_db, robust_mad_f32, segment_pitch_guard_metrics, segment_pitch_quantiles,
    segment_pitch_stats, spectral_tilt_db,
};
pub use schema::{
    AcousticEnergyHint, AcousticPacingHint, AcousticShiftKind, AlignedTranscript, AlignedWord,
    ChangePoint, ChapterBaseline, ChapterProsodyReport, EmphasizedWord, ProsodicSpanSummary,
    SerEmotionLabel, SerEmotionScores, TextSpan, WordProsody,
};
#[cfg(feature = "ser-onnx")]
pub use ser::Emotion2VecClassifier;

/// Configuration for chapter-level prosody analysis.
#[derive(Debug, Clone, Copy)]
pub struct ProsodyConfig {
    /// Minimum F0 tracked by YIN (Hz). `65 Hz` covers deep male voices cleanly.
    pub f0_min_hz: f32,
    /// Maximum F0 tracked by YIN (Hz). `450 Hz` covers expressive female/child spikes.
    pub f0_max_hz: f32,
    /// Cutoff frequency (Hz) splitting low vs high energy for spectral tilt.
    pub spectral_tilt_cutoff_hz: f32,
    /// Half-window size (words) for local speaking-rate smoothing (`2*r + 1` words).
    pub rate_half_window_words: usize,
    /// Change-point detection parameters.
    pub changepoint: ChangePointConfig,
}

impl Default for ProsodyConfig {
    fn default() -> Self {
        Self {
            f0_min_hz: 65.0,
            f0_max_hz: 450.0,
            spectral_tilt_cutoff_hz: 1_000.0,
            rate_half_window_words: 2,
            changepoint: ChangePointConfig::default(),
        }
    }
}

/// Load a `wav2vec2-rs` alignment JSON file.
pub fn load_aligned_transcript(path: &Path) -> Result<AlignedTranscript> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("Failed to read alignment JSON {}", path.display()))?;
    serde_json::from_str(&raw)
        .with_context(|| format!("Failed to parse alignment JSON {}", path.display()))
}

/// Acoustically refine forced-aligned word boundaries against the actual 10 ms frame RMS
/// envelope to remove leading and trailing silence bleeding (such as CTC blank-expansion or
/// Whisper pre-pause drift) while preserving onset plosives (`20 ms`) and release fricatives (`30 ms`).
pub fn tighten_aligned_words(
    samples: &[f32],
    sample_rate: u32,
    aligned_words: &[AlignedWord],
) -> Vec<AlignedWord> {
    if aligned_words.is_empty() || samples.is_empty() || sample_rate == 0 {
        return aligned_words.to_vec();
    }

    // Estimate chapter active speech level to derive an adaptive noise/silence floor.
    let mut active_word_rms = Vec::with_capacity(aligned_words.len());
    for w in aligned_words {
        let s0 = ms_to_sample(w.start_ms, sample_rate).min(samples.len());
        let s1 = ms_to_sample(w.end_ms, sample_rate).clamp(s0, samples.len());
        if s1 > s0 + 16 {
            let db = rms_db(&samples[s0..s1]);
            if db > -65.0 {
                active_word_rms.push(db);
            }
        }
    }
    if active_word_rms.is_empty() {
        return aligned_words.to_vec();
    }
    let med_rms = median_f32(&active_word_rms);
    let speech_floor_db = (med_rms - 22.0).clamp(-46.0, -34.0);

    let win_len = ((sample_rate as usize) * 20 / 1000).max(32);
    let hop_len = ((sample_rate as usize) * 10 / 1000).max(16);
    let total_ms = ((samples.len() as u64) * 1000) / (sample_rate as u64);

    let mut refined = aligned_words.to_vec();
    for i in 0..refined.len() {
        let orig_start = refined[i].start_ms.min(total_ms);
        let orig_end = refined[i].end_ms.clamp(orig_start, total_ms);
        let mut new_start = orig_start;
        let mut new_end = orig_end;

        if orig_end.saturating_sub(orig_start) > 50 {
            let s0 = ms_to_sample(orig_start, sample_rate).min(samples.len());
            let s1 = ms_to_sample(orig_end, sample_rate).clamp(s0, samples.len());
            if s1.saturating_sub(s0) >= win_len {
                let seg = &samples[s0..s1];
                let mut first_active: Option<usize> = None;
                let mut last_active: Option<usize> = None;
                let mut frame_idx = 0usize;
                let mut pos = 0usize;
                while pos + win_len <= seg.len() {
                    let db = rms_db(&seg[pos..pos + win_len]);
                    if db > speech_floor_db {
                        if first_active.is_none() {
                            first_active = Some(frame_idx);
                        }
                        last_active = Some(frame_idx);
                    }
                    pos += hop_len;
                    frame_idx += 1;
                }

                if let (Some(fa), Some(la)) = (first_active, last_active) {
                    let n_frames = frame_idx.max(1);
                    let lead_sil_ms = (fa as u64) * 10;
                    let tail_sil_ms = ((n_frames - 1).saturating_sub(la) as u64) * 10;

                    new_start = if lead_sil_ms >= 30 {
                        orig_start + lead_sil_ms.saturating_sub(20)
                    } else {
                        orig_start
                    };
                    new_end = if tail_sil_ms >= 40 {
                        orig_end.saturating_sub(tail_sil_ms.saturating_sub(30))
                    } else {
                        orig_end
                    };

                    if new_end < new_start + 40 {
                        let mid = (new_start + new_end) / 2;
                        new_start = mid.saturating_sub(20).max(orig_start);
                        new_end = (new_start + 40).min(orig_end);
                    }
                }
            }
        }

        // Preserve monotonic non-overlapping order for ALL words (including short/unvoiced ones)
        // without collapsing overlapped spans to 0 ms (rust-perf-reviewer #11).
        if i > 0 && new_start < refined[i - 1].end_ms {
            new_start = refined[i - 1].end_ms;
            if new_end < new_start + 20 {
                new_end = (new_start + 20).min(total_ms);
            }
        }
        refined[i].start_ms = new_start;
        refined[i].end_ms = new_end;
    }

    refined
}

/// Language-aware phonological weight approximating spoken phoneme count for English and French
/// words (accounts for silent trailing `-e`/`-es`/`-ent`, common digraphs/trigraphs, and doubled
/// consonants so expected word duration is not skewed by orthographic silent letters).
pub fn phonological_weight(word: &str) -> f32 {
    let mut letters: Vec<char> = word
        .chars()
        .filter(|c| c.is_alphabetic())
        .flat_map(|c| c.to_lowercase())
        .collect();
    if letters.is_empty() {
        return 1.0;
    }
    // Strip common silent plural/mute-e endings on polysyllabic words
    if letters.len() >= 4 {
        let len = letters.len();
        if letters[len - 1] == 's' && letters[len - 2] == 'e' && !is_vowel_ch(letters[len - 3]) {
            letters.truncate(len - 2);
        } else if letters[len - 1] == 'e' && !is_vowel_ch(letters[len - 2]) {
            letters.truncate(len - 1);
        } else if len >= 6
            && letters[len - 3..] == ['e', 'n', 't']
            && letters[len - 4] != 'm'
            && letters[len - 4] != 'i'
            && letters[len - 4] != 's'
        {
            letters.truncate(len - 3);
        }
    }

    let n = letters.len();
    let mut weight = 0.0f32;
    let mut i = 0usize;
    while i < n {
        if i + 2 < n {
            let tri = [letters[i], letters[i + 1], letters[i + 2]];
            if matches!(
                tri,
                ['e', 'a', 'u']
                    | ['o', 'i', 'n']
                    | ['a', 'i', 'n']
                    | ['e', 'i', 'n']
                    | ['g', 'h', 't']
                    | ['s', 'c', 'h']
                    | ['t', 'c', 'h']
                    | ['o', 'u', 'g']
            ) {
                weight += 1.2;
                i += 3;
                continue;
            }
        }
        if i + 1 < n {
            let a = letters[i];
            let b = letters[i + 1];
            if a == b && !is_vowel_ch(a) {
                weight += 1.0;
                i += 2;
                continue;
            }
            if matches!(
                (a, b),
                ('c', 'h')
                    | ('s', 'h')
                    | ('t', 'h')
                    | ('p', 'h')
                    | ('q', 'u')
                    | ('g', 'n')
                    | ('k', 'n')
                    | ('w', 'r')
                    | ('w', 'h')
                    | ('c', 'k')
                    | ('g', 'h')
                    | ('n', 'g')
                    | ('o', 'u')
                    | ('a', 'u')
                    | ('a', 'i')
                    | ('e', 'i')
                    | ('e', 'u')
                    | ('o', 'i')
                    | ('o', 'e')
                    | ('e', 'a')
                    | ('e', 'e')
                    | ('o', 'o')
                    | ('a', 'n')
                    | ('e', 'n')
                    | ('i', 'n')
                    | ('o', 'n')
                    | ('u', 'n')
            ) {
                weight += 1.0;
                i += 2;
                continue;
            }
        }
        weight += 1.0;
        i += 1;
    }

    weight.max(1.0)
}

fn is_vowel_ch(c: char) -> bool {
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

fn is_emphasis_stopword(word: &str) -> bool {
    let clean: String = word
        .chars()
        .filter(|c| c.is_alphabetic())
        .flat_map(|c| c.to_lowercase())
        .collect();
    matches!(
        clean.as_str(),
        // English high-frequency function words
        "the"
            | "and"
            | "that"
            | "with"
            | "from"
            | "this"
            | "they"
            | "them"
            | "their"
            | "there"
            | "then"
            | "than"
            | "what"
            | "when"
            | "where"
            | "which"
            | "while"
            | "were"
            | "been"
            | "have"
            | "into"
            | "onto"
            | "over"
            | "under"
            | "about"
            | "would"
            | "could"
            | "should"
            | "will"
            | "just"
            | "some"
            | "said"
            | "chapter"
            // French high-frequency function words
            | "pour"
            | "dans"
            | "avec"
            | "sans"
            | "mais"
            | "comme"
            | "alors"
            | "cette"
            | "leurs"
            | "notre"
            | "votre"
            | "nous"
            | "vous"
            | "elles"
            | "sont"
            | "était"
            | "avait"
            | "fait"
            | "tout"
            | "tous"
            | "plus"
            | "très"
            | "aussi"
            | "donc"
            | "chez"
            | "vers"
            | "entre"
            | "après"
            | "avant"
            | "chapitre"
    )
}

/// Analyze an entire chapter's audio against its word-level forced alignment.
pub fn analyze_chapter(
    samples: &[f32],
    sample_rate: u32,
    aligned_words: &[AlignedWord],
    cfg: ProsodyConfig,
) -> ChapterProsodyReport {
    let total_duration_ms = if sample_rate > 0 {
        ((samples.len() as u64) * 1000) / (sample_rate as u64)
    } else {
        0
    };

    if aligned_words.is_empty() || samples.is_empty() || sample_rate == 0 {
        return ChapterProsodyReport {
            baseline: ChapterBaseline {
                sample_rate,
                total_duration_ms,
                word_count: 0,
                median_rms_db: -90.0,
                mad_rms_db: 1.0,
                median_f0_hz: 150.0,
                mad_f0_semitones: 1.0,
                median_wps: 3.0,
                mad_wps: 0.5,
                median_spectral_tilt_db: -10.0,
                mad_spectral_tilt_db: 2.0,
                median_art_cps: 16.0,
                mad_art_cps: 2.0,
                global_pause_ratio: 0.0,
            },
            words: Vec::new(),
            change_points: Vec::new(),
        };
    }

    let tightened = tighten_aligned_words(samples, sample_rate, aligned_words);
    let aligned_words = tightened.as_slice();

    let n = aligned_words.len();
    let mut raw_rms = Vec::with_capacity(n);
    let mut raw_f0: Vec<Option<f32>> = Vec::with_capacity(n);
    let mut raw_voiced = Vec::with_capacity(n);
    let mut raw_tilt = Vec::with_capacity(n);
    let mut raw_hnr = Vec::with_capacity(n);
    let mut raw_wps = Vec::with_capacity(n);

    for (i, w) in aligned_words.iter().enumerate() {
        let mut start_idx = ms_to_sample(w.start_ms, sample_rate).min(samples.len());
        let mut end_idx = ms_to_sample(w.end_ms, sample_rate).clamp(start_idx, samples.len());
        // Pad ultra-short function words (< 60ms) by ±20ms so RMS and YIN have enough signal.
        let min_len = ((sample_rate as f32 * 0.060) as usize).max(64);
        if end_idx.saturating_sub(start_idx) < min_len {
            let pad = (min_len - end_idx.saturating_sub(start_idx)) / 2;
            start_idx = start_idx.saturating_sub(pad);
            end_idx = (end_idx + pad).min(samples.len());
        }
        let slice = &samples[start_idx..end_idx];

        let db = rms_db(slice);
        let (f0_med, voiced) =
            segment_pitch_stats(slice, sample_rate, cfg.f0_min_hz, cfg.f0_max_hz);
        let tilt = spectral_tilt_db(slice, sample_rate, cfg.spectral_tilt_cutoff_hz);
        let hnr = estimate_hnr_db(slice, sample_rate, cfg.f0_min_hz, cfg.f0_max_hz);

        raw_rms.push(db);
        raw_f0.push(f0_med);
        raw_voiced.push(voiced);
        raw_tilt.push(tilt);
        raw_hnr.push(hnr);

        // Local speaking rate (words/sec) over a centered window around word `i`,
        // clamped at breath pauses (>= 250ms) so regimes never smear across pauses.
        let (win_l, win_r) =
            pause_bounded_window(aligned_words, i, cfg.rate_half_window_words, 250);
        let wps = local_speech_rate_wps(&aligned_words[win_l..win_r]);
        raw_wps.push(wps);
    }

    // Compute robust chapter baseline (median & scaled MAD).
    let active_rms: Vec<f32> = raw_rms.iter().copied().filter(|&v| v > -65.0).collect();
    let median_rms_db = median_f32(&active_rms);
    let mad_rms_db = robust_mad_f32(&active_rms, median_rms_db, 1.5);

    let voiced_f0s: Vec<f32> = raw_f0.iter().filter_map(|&v| v).collect();
    let median_f0_hz = if voiced_f0s.is_empty() {
        150.0
    } else {
        median_f32(&voiced_f0s)
    };
    let f0_semitones: Vec<Option<f32>> = raw_f0
        .iter()
        .map(|opt| opt.map(|hz| hz_to_semitones(hz, median_f0_hz)))
        .collect();
    let voiced_st: Vec<f32> = f0_semitones.iter().filter_map(|&v| v).collect();
    let mad_f0_semitones = robust_mad_f32(&voiced_st, 0.0, 1.5);

    let median_wps = median_f32(&raw_wps);
    let mad_wps = robust_mad_f32(&raw_wps, median_wps, 0.35);

    let median_spectral_tilt_db = median_f32(&raw_tilt);
    let mad_spectral_tilt_db = robust_mad_f32(&raw_tilt, median_spectral_tilt_db, 2.0);

    let baseline = ChapterBaseline {
        sample_rate,
        total_duration_ms,
        word_count: n,
        median_rms_db,
        mad_rms_db,
        median_f0_hz,
        mad_f0_semitones,
        median_wps,
        mad_wps,
        median_spectral_tilt_db,
        mad_spectral_tilt_db,
        median_art_cps: 0.0,
        mad_art_cps: 1.5,
        global_pause_ratio: 0.0,
    };

    let mut words = Vec::with_capacity(n);
    for (i, w) in aligned_words.iter().enumerate() {
        let pause_before_ms = if i == 0 {
            w.start_ms
        } else {
            w.start_ms.saturating_sub(aligned_words[i - 1].end_ms)
        };
        let pause_after_ms = if i + 1 < n {
            aligned_words[i + 1].start_ms.saturating_sub(w.end_ms)
        } else {
            total_duration_ms.saturating_sub(w.end_ms)
        };

        let z_rms = ((raw_rms[i] - median_rms_db) / mad_rms_db).clamp(-6.0, 6.0);
        let z_f0 = match f0_semitones[i] {
            Some(st) => (st / mad_f0_semitones).clamp(-6.0, 6.0),
            None => 0.0,
        };
        let z_rate = ((raw_wps[i] - median_wps) / mad_wps).clamp(-6.0, 6.0);
        let z_tilt =
            ((raw_tilt[i] - median_spectral_tilt_db) / mad_spectral_tilt_db).clamp(-6.0, 6.0);

        let active_ms = w.end_ms.saturating_sub(w.start_ms);
        let alpha_len = w.word.chars().filter(|c| c.is_alphabetic()).count();
        let internal_hesitation_ms = if alpha_len <= 3 && active_ms >= 600 {
            let s0 = ms_to_sample(w.start_ms, sample_rate).min(samples.len());
            let s1 = ms_to_sample(w.end_ms, sample_rate).clamp(s0, samples.len());
            detect_internal_hesitation_dip_ms(&samples[s0..s1], sample_rate)
        } else {
            0
        };

        words.push(WordProsody {
            word_index: i,
            word: w.word.clone(),
            start_ms: w.start_ms,
            end_ms: w.end_ms,
            duration_ms: active_ms,
            pause_before_ms,
            pause_after_ms,
            confidence: w.confidence,
            source_span: w.source_span,
            rms_db: raw_rms[i],
            f0_median_hz: raw_f0[i],
            f0_semitones: f0_semitones[i],
            voiced_ratio: raw_voiced[i],
            spectral_tilt_db: raw_tilt[i],
            local_wps: raw_wps[i],
            z_rms,
            z_f0,
            z_rate,
            z_tilt,
            hnr_db: raw_hnr[i],
            active_duration_ms: active_ms,
            expected_duration_ms: 0,
            elongation_ratio: 1.0,
            z_duration: 0.0,
            internal_hesitation_ms,
        });
    }

    let change_points = detect_change_points(&words, &baseline, cfg.changepoint);

    let mut report = ChapterProsodyReport {
        baseline,
        words,
        change_points,
    };
    ensure_rhythm_baseline(&mut report);
    report
}

/// Populate `baseline.median_art_cps`, `baseline.mad_art_cps`, and `baseline.global_pause_ratio`
/// from `report.words` (safe to call on older cached `ch*_prosody.json` reports).
pub fn ensure_rhythm_baseline(report: &mut ChapterProsodyReport) {
    if report.words.is_empty() {
        return;
    }
    let mut win_art_cps = Vec::with_capacity(report.words.len());
    let mut total_speech_ms = 0u64;
    for (i, w) in report.words.iter().enumerate() {
        total_speech_ms += w.duration_ms;
        // Pause-bounded centered window (±2 words) for stable speech-only articulation rate
        let mut l = i;
        for _ in 0..2 {
            if l == 0 || report.words[l].pause_before_ms >= 250 {
                break;
            }
            l -= 1;
        }
        let mut r = i + 1;
        for _ in 0..2 {
            if r >= report.words.len() || report.words[r].pause_before_ms >= 250 {
                break;
            }
            r += 1;
        }
        let slice = &report.words[l..r];
        let chars: usize = slice
            .iter()
            .map(|x| x.word.chars().filter(|c| c.is_alphanumeric()).count())
            .sum();
        let sp_ms: u64 = slice.iter().map(|x| x.duration_ms.max(30)).sum();
        if chars > 0 && sp_ms >= 60 {
            win_art_cps.push(chars as f32 / (sp_ms as f32 / 1000.0));
        }
    }
    if !win_art_cps.is_empty() {
        let med = median_f32(&win_art_cps);
        let mad = robust_mad_f32(&win_art_cps, med, 1.5);
        report.baseline.median_art_cps = med;
        report.baseline.mad_art_cps = mad;
    }
    if report.baseline.total_duration_ms > 0 {
        let speech_frac =
            (total_speech_ms as f32 / report.baseline.total_duration_ms as f32).clamp(0.0, 1.0);
        report.baseline.global_pause_ratio = 1.0 - speech_frac;
    }

    // Populate per-word phonological expected duration, elongation ratio, and robust log-duration
    // z-score across the chapter (automatically adjusts for natural phrase-final lengthening).
    let mut weight_rates: Vec<f32> = Vec::with_capacity(report.words.len());
    for w in &mut report.words {
        if w.active_duration_ms == 0 {
            w.active_duration_ms = w.duration_ms;
        }
        let wt = phonological_weight(&w.word);
        if wt >= 2.5 && w.active_duration_ms >= 80 && w.pause_after_ms < 220 {
            weight_rates.push(wt / (w.active_duration_ms as f32 / 1000.0));
        }
    }
    let med_weight_rate = if weight_rates.is_empty() {
        report.baseline.median_art_cps.max(8.0) * 0.85
    } else {
        median_f32(&weight_rates).clamp(5.0, 30.0)
    };

    let mut content_log_ratios: Vec<f32> = Vec::with_capacity(report.words.len());
    for w in &mut report.words {
        let wt = phonological_weight(&w.word);
        let pre_pausal_factor = if w.pause_after_ms >= 220 { 1.18 } else { 1.0 };
        let exp_ms = ((wt / med_weight_rate) * 1000.0 * pre_pausal_factor)
            .round()
            .clamp(50.0, 2_000.0) as u64;
        let ratio = (w.active_duration_ms as f32 / exp_ms.max(1) as f32).clamp(0.2, 6.0);
        w.expected_duration_ms = exp_ms;
        w.elongation_ratio = ratio;
        if wt >= 2.5 && !is_emphasis_stopword(&w.word) && w.active_duration_ms >= 80 {
            content_log_ratios.push(ratio.ln());
        }
    }
    let med_log = if content_log_ratios.is_empty() {
        0.0
    } else {
        median_f32(&content_log_ratios)
    };
    let mad_log = robust_mad_f32(&content_log_ratios, med_log, 0.18);
    for w in &mut report.words {
        let lr = w.elongation_ratio.max(0.1).ln();
        w.z_duration = ((lr - med_log) / mad_log).clamp(-6.0, 6.0);
    }
}

/// Summarize prosody for any word range `[start_word, end_word_exclusive)`.
pub fn summarize_word_span(
    report: &ChapterProsodyReport,
    start_word: usize,
    end_word_exclusive: usize,
) -> Option<ProsodicSpanSummary> {
    let end = end_word_exclusive.min(report.words.len());
    if start_word >= end {
        return None;
    }
    let slice = &report.words[start_word..end];
    let first = &slice[0];
    let last = &slice[slice.len() - 1];

    let rms_vals: Vec<f32> = slice.iter().map(|w| w.rms_db).collect();
    let rms_db = median_f32(&rms_vals);
    let z_rms =
        ((rms_db - report.baseline.median_rms_db) / report.baseline.mad_rms_db).clamp(-6.0, 6.0);

    let f0_hz_vals: Vec<f32> = slice.iter().filter_map(|w| w.f0_median_hz).collect();
    let f0_st_vals: Vec<f32> = slice.iter().filter_map(|w| w.f0_semitones).collect();
    let f0_median_hz = if f0_hz_vals.is_empty() {
        None
    } else {
        Some(median_f32(&f0_hz_vals))
    };
    let f0_range_semitones = if f0_st_vals.len() >= 2 {
        let mut sorted = f0_st_vals.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let p10 = sorted[(sorted.len() / 10).min(sorted.len() - 1)];
        let p90 = sorted[((sorted.len() * 9) / 10).min(sorted.len() - 1)];
        (p90 - p10).max(0.0)
    } else {
        0.0
    };
    let z_f0 = if f0_st_vals.is_empty() {
        0.0
    } else {
        (median_f32(&f0_st_vals) / report.baseline.mad_f0_semitones).clamp(-6.0, 6.0)
    };

    let voiced_ratio = slice.iter().map(|w| w.voiced_ratio).sum::<f32>() / slice.len() as f32;
    let tilt_vals: Vec<f32> = slice.iter().map(|w| w.spectral_tilt_db).collect();
    let spectral_tilt_db = median_f32(&tilt_vals);
    let z_tilt = ((spectral_tilt_db - report.baseline.median_spectral_tilt_db)
        / report.baseline.mad_spectral_tilt_db)
        .clamp(-6.0, 6.0);

    let words_per_sec = span_speech_rate_wps(slice);
    let z_rate =
        ((words_per_sec - report.baseline.median_wps) / report.baseline.mad_wps).clamp(-6.0, 6.0);

    let pacing_hint = if z_rate >= 1.6 {
        AcousticPacingHint::Urgent
    } else if z_rate >= 0.75 {
        AcousticPacingHint::Fast
    } else if z_rate <= -0.85 {
        AcousticPacingHint::Slow
    } else {
        AcousticPacingHint::Normal
    };

    // True whispers are both substantially quieter AND unvoiced/breathy (high spectral tilt +
    // low voiced ratio). Quiet voiced narration with sibilants stays `Quiet`, never `Whisper`.
    let energy_hint = if z_rms <= -2.0 && voiced_ratio < 0.30 && z_tilt >= 1.0 {
        AcousticEnergyHint::Whisper
    } else if z_rms <= -0.9 {
        AcousticEnergyHint::Quiet
    } else if z_rms >= 1.5 {
        AcousticEnergyHint::Loud
    } else if z_rms >= 0.75 {
        AcousticEnergyHint::Elevated
    } else {
        AcousticEnergyHint::Normal
    };

    let internal_change_point_words: Vec<usize> = report
        .change_points
        .iter()
        .filter(|cp| cp.word_index > start_word && cp.word_index < end)
        .map(|cp| cp.word_index)
        .collect();

    // Rich rhythm & expressive dynamic features (speech-only articulation rate, internal dramatic
    // pauses, peak pitch p90, pitch slope, energy p90 & dynamic range).
    let duration_ms = last.end_ms.saturating_sub(first.start_ms);
    let speech_duration_ms: u64 = slice.iter().map(|w| w.duration_ms).sum();
    let alnum_chars: usize = slice
        .iter()
        .map(|w| w.word.chars().filter(|c| c.is_alphanumeric()).count())
        .sum();
    let art_chars_per_sec = if speech_duration_ms >= 50 && alnum_chars > 0 {
        alnum_chars as f32 / (speech_duration_ms as f32 / 1000.0)
    } else {
        0.0
    };
    let baseline_art = if report.baseline.median_art_cps > 1.0 {
        report.baseline.median_art_cps
    } else {
        // Fallback for older reports where `ensure_rhythm_baseline` was not yet called
        let all_chars: usize = report
            .words
            .iter()
            .map(|w| w.word.chars().filter(|c| c.is_alphanumeric()).count())
            .sum();
        let all_sp: u64 = report.words.iter().map(|w| w.duration_ms).sum();
        if all_sp >= 100 && all_chars > 0 {
            all_chars as f32 / (all_sp as f32 / 1000.0)
        } else {
            16.5
        }
    };
    let art_rate_ratio = if art_chars_per_sec > 0.5 && baseline_art > 0.5 {
        (art_chars_per_sec / baseline_art).clamp(0.45, 2.0)
    } else {
        1.0
    };

    let mut internal_pause_count = 0usize;
    let mut internal_pause_total_ms = 0u64;
    let mut max_internal_pause_ms = 0u64;
    for (rel_i, w) in slice.iter().enumerate() {
        if rel_i > 0 {
            if w.pause_before_ms > max_internal_pause_ms {
                max_internal_pause_ms = w.pause_before_ms;
            }
            if w.pause_before_ms >= 150 {
                internal_pause_count += 1;
                internal_pause_total_ms += w.pause_before_ms;
            }
        }
        if w.internal_hesitation_ms >= 150 {
            if w.internal_hesitation_ms > max_internal_pause_ms {
                max_internal_pause_ms = w.internal_hesitation_ms;
            }
            internal_pause_count += 1;
            internal_pause_total_ms += w.internal_hesitation_ms;
        }
    }
    let pause_ratio = if duration_ms > 0 {
        1.0 - (speech_duration_ms as f32 / duration_ms as f32).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let f0_p90_semitones = percentile_f32(&f0_st_vals, 0.90).unwrap_or(0.0);
    let f0_slope_st_per_sec = compute_f0_slope_st_per_sec(slice);
    let (final_f0_slope_st_per_sec, final_f0_delta_st) = compute_final_f0_contour(slice);
    let rms_tail_db = compute_rms_tail_db(&rms_vals);
    let hnr_vals: Vec<f32> = slice
        .iter()
        .filter(|w| w.voiced_ratio >= 0.25 && w.hnr_db != 0.0)
        .map(|w| w.hnr_db)
        .collect();
    let hnr_db = if hnr_vals.is_empty() {
        0.0
    } else {
        median_f32(&hnr_vals)
    };
    let f0_iqr_semitones = match (
        percentile_f32(&f0_st_vals, 0.75),
        percentile_f32(&f0_st_vals, 0.25),
    ) {
        (Some(p75), Some(p25)) => (p75 - p25).max(0.0),
        _ => 0.0,
    };
    let z_rms_vals: Vec<f32> = slice.iter().map(|w| w.z_rms).collect();
    let rms_p90_z = percentile_f32(&z_rms_vals, 0.90).unwrap_or(z_rms);
    let rms_dynamic_range_db = match (
        percentile_f32(&rms_vals, 0.90),
        percentile_f32(&rms_vals, 0.10),
    ) {
        (Some(p90), Some(p10)) => (p90 - p10).max(0.0),
        _ => 0.0,
    };

    // Detect expressively elongated content words inside this span (capped at top 2 by z_duration).
    let span_len = slice.len().max(1);
    let min_active_rms = report.baseline.median_rms_db - 18.0;
    let mut emphasized_words: Vec<EmphasizedWord> = slice
        .iter()
        .enumerate()
        .filter_map(|(rel_idx, w)| {
            let wt = phonological_weight(&w.word);
            let active_ms = if w.active_duration_ms > 0 {
                w.active_duration_ms
            } else {
                w.duration_ms
            };
            if wt < 2.8
                || is_emphasis_stopword(&w.word)
                || active_ms < 350
                || w.elongation_ratio < 1.45
                || w.z_duration < 1.45
                || w.rms_db < min_active_rms
            {
                return None;
            }
            let relative_pos = if span_len <= 1 {
                0.5
            } else {
                rel_idx as f32 / (span_len - 1) as f32
            };
            Some(EmphasizedWord {
                word_index: w.word_index,
                word: w.word.clone(),
                relative_pos,
                active_duration_ms: active_ms,
                expected_duration_ms: w.expected_duration_ms,
                elongation_ratio: w.elongation_ratio,
                z_duration: w.z_duration,
                z_rms: w.z_rms,
                f0_semitones: w.f0_semitones,
            })
        })
        .collect();
    if emphasized_words.len() > 2 {
        emphasized_words.sort_by(|a, b| b.z_duration.total_cmp(&a.z_duration));
        emphasized_words.truncate(2);
        emphasized_words.sort_by_key(|e| e.word_index);
    }

    Some(ProsodicSpanSummary {
        start_word,
        end_word_exclusive: end,
        start_ms: first.start_ms,
        end_ms: last.end_ms,
        duration_ms,
        word_count: slice.len(),
        pause_before_ms: first.pause_before_ms,
        pause_after_ms: last.pause_after_ms,
        rms_db,
        z_rms,
        f0_median_hz,
        f0_range_semitones,
        z_f0,
        voiced_ratio,
        spectral_tilt_db,
        z_tilt,
        words_per_sec,
        z_rate,
        pacing_hint,
        energy_hint,
        internal_change_point_words,
        speech_duration_ms,
        art_chars_per_sec,
        art_rate_ratio,
        internal_pause_count,
        internal_pause_total_ms,
        max_internal_pause_ms,
        pause_ratio,
        f0_p90_semitones,
        f0_slope_st_per_sec,
        rms_p90_z,
        rms_dynamic_range_db,
        final_f0_slope_st_per_sec,
        final_f0_delta_st,
        rms_tail_db,
        hnr_db,
        f0_iqr_semitones,
        ser_emotion: None,
        emphasized_words,
    })
}

fn compute_final_f0_contour(slice: &[WordProsody]) -> (f32, f32) {
    let mut pts: Vec<(f32, f32)> = Vec::new();
    let t0 = slice.first().map(|w| w.start_ms).unwrap_or(0);
    for w in slice {
        if let Some(st) = w.f0_semitones {
            let mid_sec = ((w.start_ms + w.end_ms) / 2).saturating_sub(t0) as f32 / 1000.0;
            pts.push((mid_sec, st));
        }
    }
    let n = pts.len();
    if n < 3 {
        return (0.0, 0.0);
    }
    let tail_start = ((n as f32 * 0.65).floor() as usize).min(n.saturating_sub(2));
    let head_end = ((n as f32 * 0.65).ceil() as usize).max(1).min(n);
    let head_vals: Vec<f32> = pts[..head_end].iter().map(|(_, y)| *y).collect();
    let tail_vals: Vec<f32> = pts[tail_start..].iter().map(|(_, y)| *y).collect();
    let delta = median_f32(&tail_vals) - median_f32(&head_vals);

    let tail = &pts[tail_start..];
    let tn = tail.len() as f32;
    let mx = tail.iter().map(|(x, _)| *x).sum::<f32>() / tn;
    let my = tail.iter().map(|(_, y)| *y).sum::<f32>() / tn;
    let mut num = 0.0f32;
    let mut den = 0.0f32;
    for &(x, y) in tail {
        let dx = x - mx;
        num += dx * (y - my);
        den += dx * dx;
    }
    let slope = if den < 0.02 {
        0.0
    } else {
        (num / den).clamp(-30.0, 30.0)
    };
    (slope, delta)
}

fn compute_rms_tail_db(rms_vals: &[f32]) -> f32 {
    let n = rms_vals.len();
    if n < 3 {
        return 0.0;
    }
    let head_end = ((n as f32 * 0.35).ceil() as usize).max(1).min(n);
    let tail_start = ((n as f32 * 0.70).floor() as usize).min(n.saturating_sub(1));
    median_f32(&rms_vals[tail_start..]) - median_f32(&rms_vals[..head_end])
}

fn percentile_f32(values: &[f32], q: f32) -> Option<f32> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let idx = ((sorted.len().saturating_sub(1)) as f32 * q.clamp(0.0, 1.0)).round() as usize;
    sorted.get(idx).copied()
}

fn compute_f0_slope_st_per_sec(slice: &[WordProsody]) -> f32 {
    let mut pts: Vec<(f32, f32)> = Vec::new();
    let t0 = slice.first().map(|w| w.start_ms).unwrap_or(0);
    for w in slice {
        if let Some(st) = w.f0_semitones {
            let mid_sec = ((w.start_ms + w.end_ms) / 2).saturating_sub(t0) as f32 / 1000.0;
            pts.push((mid_sec, st));
        }
    }
    if pts.len() < 2 {
        return 0.0;
    }
    let n = pts.len() as f32;
    let mx = pts.iter().map(|(x, _)| *x).sum::<f32>() / n;
    let my = pts.iter().map(|(_, y)| *y).sum::<f32>() / n;
    let mut num = 0.0f32;
    let mut den = 0.0f32;
    for (x, y) in pts {
        let dx = x - mx;
        num += dx * (y - my);
        den += dx * dx;
    }
    if den < 0.05 {
        0.0
    } else {
        (num / den).clamp(-20.0, 20.0)
    }
}

fn detect_internal_hesitation_dip_ms(seg: &[f32], sample_rate: u32) -> u64 {
    let win = ((sample_rate as usize) * 20 / 1000).max(32);
    let hop = ((sample_rate as usize) * 10 / 1000).max(16);
    if seg.len() < win + hop * 10 {
        return 0;
    }
    let mut frame_dbs = Vec::new();
    let mut peak = -120.0f32;
    let mut pos = 0usize;
    while pos + win <= seg.len() {
        let db = rms_db(&seg[pos..pos + win]);
        if db > peak {
            peak = db;
        }
        frame_dbs.push(db);
        pos += hop;
    }
    if peak < -35.0 {
        return 0;
    }
    let dip_thresh = (peak - 10.0).min(-23.0);
    let mut best_run = 0usize;
    let mut cur_run = 0usize;
    for db in frame_dbs {
        if db <= dip_thresh {
            cur_run += 1;
            if cur_run > best_run {
                best_run = cur_run;
            }
        } else {
            cur_run = 0;
        }
    }
    let dip_ms = (best_run as u64) * 10;
    if dip_ms >= 150 {
        dip_ms
    } else {
        0
    }
}

fn ms_to_sample(ms: u64, sample_rate: u32) -> usize {
    ((ms * sample_rate as u64) / 1000) as usize
}

fn pause_bounded_window(
    words: &[AlignedWord],
    center: usize,
    half_win: usize,
    pause_break_ms: u64,
) -> (usize, usize) {
    let mut left = center;
    for _ in 0..half_win {
        if left == 0 {
            break;
        }
        let gap = words[left].start_ms.saturating_sub(words[left - 1].end_ms);
        if gap >= pause_break_ms {
            break;
        }
        left -= 1;
    }
    let mut right = center + 1;
    for _ in 0..half_win {
        if right >= words.len() {
            break;
        }
        let gap = words[right]
            .start_ms
            .saturating_sub(words[right - 1].end_ms);
        if gap >= pause_break_ms {
            break;
        }
        right += 1;
    }
    (left, right)
}

fn local_speech_rate_wps(window: &[AlignedWord]) -> f32 {
    if window.is_empty() {
        return 0.0;
    }
    // Sum spoken word durations + short intra-phrase gaps (<= 400ms) so long inter-sentence
    // pauses don't falsely look like slow articulation.
    let mut speaking_ms: u64 = 0;
    for (idx, w) in window.iter().enumerate() {
        speaking_ms += w.end_ms.saturating_sub(w.start_ms).max(30);
        if idx > 0 {
            let gap = w.start_ms.saturating_sub(window[idx - 1].end_ms);
            speaking_ms += gap.min(400);
        }
    }
    let secs = (speaking_ms as f32 / 1000.0).max(0.05);
    window.len() as f32 / secs
}

fn span_speech_rate_wps(window: &[WordProsody]) -> f32 {
    if window.is_empty() {
        return 0.0;
    }
    let mut speaking_ms: u64 = 0;
    for (idx, w) in window.iter().enumerate() {
        speaking_ms += w.duration_ms.max(30);
        if idx > 0 {
            speaking_ms += w.pause_before_ms.min(400);
        }
    }
    let secs = (speaking_ms as f32 / 1000.0).max(0.05);
    window.len() as f32 / secs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analyzes_synthetic_chapter_and_flags_energy_and_rate_shift() {
        let sr = 16_000u32;
        let total_secs = 8.0f32;
        let n_samples = (sr as f32 * total_secs) as usize;
        let mut audio = vec![0.0f32; n_samples];
        let mut aligned = Vec::new();

        // First 8 words: calm 150 Hz, quiet amplitude 0.06, slow (450ms word + 100ms pause)
        let mut t_ms = 0u64;
        for i in 0..8 {
            let start = t_ms;
            let end = start + 420;
            let s0 = ms_to_sample(start, sr);
            let s1 = ms_to_sample(end, sr).min(n_samples);
            for (k, slot) in audio[s0..s1].iter_mut().enumerate() {
                *slot = 0.06 * (2.0 * std::f32::consts::PI * 150.0 * k as f32 / sr as f32).sin();
            }
            aligned.push(AlignedWord {
                word: format!("CALM{i}"),
                start_ms: start,
                end_ms: end,
                confidence: 0.98,
                source_span: None,
            });
            t_ms = end + 100;
        }

        // 450ms breath pause, then 8 urgent words: 240 Hz, loud amplitude 0.45, fast (180ms + 20ms)
        t_ms += 350;
        for i in 0..8 {
            let start = t_ms;
            let end = start + 180;
            let s0 = ms_to_sample(start, sr);
            let s1 = ms_to_sample(end, sr).min(n_samples);
            for (k, slot) in audio[s0..s1].iter_mut().enumerate() {
                *slot = 0.45 * (2.0 * std::f32::consts::PI * 240.0 * k as f32 / sr as f32).sin();
            }
            aligned.push(AlignedWord {
                word: format!("CRASH{i}"),
                start_ms: start,
                end_ms: end,
                confidence: 0.98,
                source_span: None,
            });
            t_ms = end + 20;
        }

        let cfg = ProsodyConfig {
            changepoint: ChangePointConfig {
                window_words: 4,
                min_score: 1.8,
                ..ChangePointConfig::default()
            },
            ..ProsodyConfig::default()
        };
        let report = analyze_chapter(&audio, sr, &aligned, cfg);
        assert_eq!(report.words.len(), 16);
        assert!(
            !report.change_points.is_empty(),
            "expected at least one detected shift between calm and crash regimes"
        );
        let pivot = report.change_points[0].word_index;
        assert_eq!(
            pivot, 8,
            "expected exact pivot at word 8 ('CRASH0'), got {pivot}"
        );

        let calm_span = summarize_word_span(&report, 0, 8).unwrap();
        let crash_span = summarize_word_span(&report, 8, 16).unwrap();
        assert!(crash_span.rms_db > calm_span.rms_db + 12.0);
        assert!(crash_span.words_per_sec > calm_span.words_per_sec * 1.5);
        assert!(crash_span.art_chars_per_sec > calm_span.art_chars_per_sec * 1.5);
        assert!(crash_span.art_rate_ratio > calm_span.art_rate_ratio * 1.5);
        assert!(crash_span.f0_p90_semitones > calm_span.f0_p90_semitones + 4.0);
        assert!(report.baseline.median_art_cps > 5.0);
    }

    #[test]
    fn tighten_aligned_words_strips_silence_bleed_and_detects_real_elongation() {
        let sr = 16_000u32;
        let mut audio = vec![0.0f32; sr as usize * 6];
        let mut add_tone = |start_ms: u64, dur_ms: u64| {
            let s0 = ms_to_sample(start_ms, sr);
            let s1 = ms_to_sample(start_ms + dur_ms, sr).min(audio.len());
            for (k, slot) in audio[s0..s1].iter_mut().enumerate() {
                *slot = 0.25 * (2.0 * std::f32::consts::PI * 140.0 * k as f32 / sr as f32).sin();
            }
        };

        // Six ordinary 4-5 letter words (~240ms speech each), one fake bleed word (240ms speech + 560ms silence),
        // and one genuinely elongated word ("VAST" = 620ms of real speech).
        let mut words = Vec::new();
        let mut t = 100u64;
        for (idx, w) in ["stone", "table", "light", "blade", "crown", "field"]
            .iter()
            .enumerate()
        {
            add_tone(t, 240);
            let end = if idx == 2 { t + 800 } else { t + 240 }; // "light" has +560ms dead silence bleed!
            words.push(AlignedWord {
                word: (*w).to_string(),
                start_ms: t,
                end_ms: end,
                confidence: 0.95,
                source_span: None,
            });
            t = end + 80;
        }
        // Truly elongated word ("vast" = 620ms actual speech!)
        add_tone(t, 620);
        words.push(AlignedWord {
            word: "vast".to_string(),
            start_ms: t,
            end_ms: t + 620,
            confidence: 0.95,
            source_span: None,
        });
        t += 680;
        add_tone(t, 240);
        words.push(AlignedWord {
            word: "chamber".to_string(),
            start_ms: t,
            end_ms: t + 240,
            confidence: 0.95,
            source_span: None,
        });

        let report = analyze_chapter(&audio, sr, &words, ProsodyConfig::default());
        // Word 2 ("light") must have its +560ms trailing silence bleed removed and restored to pause_after_ms!
        assert!(
            report.words[2].active_duration_ms <= 300,
            "bled silence on 'light' must be stripped, got {}ms",
            report.words[2].active_duration_ms
        );
        assert!(
            report.words[2].pause_after_ms >= 500,
            "stripped silence must become pause_after_ms, got {}ms",
            report.words[2].pause_after_ms
        );

        let span = summarize_word_span(&report, 0, report.words.len()).unwrap();
        assert!(
            span.emphasized_words.iter().any(|e| e.word == "vast"),
            "genuinely elongated 'vast' must be flagged in emphasized_words: {:?}",
            span.emphasized_words
        );
        assert!(
            !span.emphasized_words.iter().any(|e| e.word == "light"),
            "silence-bled 'light' must NOT trigger false elongation: {:?}",
            span.emphasized_words
        );
    }

    #[test]
    fn tighten_aligned_words_never_collapses_overlapping_words_to_zero() {
        // MED-09: overlapping words (`prev.end_ms > cur.start_ms`) must keep positive active duration!
        let sr = 16_000u32;
        let mut audio = vec![0.0f32; sr as usize * 2];
        for (k, slot) in audio[1600..12_800].iter_mut().enumerate() {
            *slot = 0.2 * (2.0 * std::f32::consts::PI * 150.0 * k as f32 / sr as f32).sin();
        }
        let words = vec![
            AlignedWord {
                word: "premier".into(),
                start_ms: 100,
                end_ms: 500,
                confidence: 0.9,
                source_span: None,
            },
            AlignedWord {
                word: "deuxième".into(),
                start_ms: 420, // overlaps previous word by 80ms!
                end_ms: 800,
                confidence: 0.9,
                source_span: None,
            },
        ];
        let report = analyze_chapter(&audio, sr, &words, ProsodyConfig::default());
        assert!(
            report.words[1].active_duration_ms > 0
                && report.words[1].end_ms > report.words[1].start_ms,
            "overlapping word must not collapse to 0ms: {:?}",
            report.words[1]
        );
    }
}
