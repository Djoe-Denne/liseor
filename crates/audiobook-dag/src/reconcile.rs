//! `G_text ⊕ G_audio` Reconciliation Engine (0 LLM) + Surgical Escalation Queue.
//!
//! Combines deterministic textual signals (speech verb, punctuation, lexical emotion cues,
//! segment kind) with measured English audiobook prosody (`z_rms`, `z_rate`, `z_f0`,
//! `AcousticPacingHint`, `AcousticEnergyHint`, pauses) to synthesize a `DeliveryDirective`
//! ready for `audiobook-tts`, flagging ONLY genuinely ambiguous or conflicting nodes for
//! optional Layer-C LLM review.

use std::collections::{BTreeMap, HashMap, HashSet};

use audiobook_prosody::{
    AcousticEnergyHint, AcousticPacingHint, ProsodicSpanSummary, SerEmotionLabel, SerEmotionScores,
};
use audiobook_tts::{DeliveryDirective, EmotionBucket, Pacing, SegmentKind};

use crate::schema::{
    AttributionSource, ChapterDag, DagEdge, DeliveryNode, EscalationReason, NarrativePerspective,
    TransitionKind,
};

/// Ordered 4-level arousal ladder (`0=Whisper`, `1=Neutral`, `2=Tense/Engaged`, `3=Peak Fear/Anger`).
/// Enables mathematically smooth temporal emotion transitions along `NextDelivery` DAG edges.
pub fn emotion_arousal_level(emotion: EmotionBucket, intensity: f32) -> u8 {
    match emotion {
        EmotionBucket::Whisper => 0,
        EmotionBucket::Neutral | EmotionBucket::Cold => 1,
        EmotionBucket::Tense
        | EmotionBucket::Ominous
        | EmotionBucket::Warm
        | EmotionBucket::Sad => 2,
        EmotionBucket::Ironic => {
            if intensity >= 0.68 {
                2
            } else {
                1
            }
        }
        EmotionBucket::Fear | EmotionBucket::Anger => {
            if intensity >= 0.72 {
                3
            } else {
                2
            }
        }
    }
}

/// Configurable parameters for Generic Rule #1 (Multimodal Arousal State Machine & Temporal
/// Smoothing), including a cultural/narrator expressiveness gain (`audio_arousal_weight`).
#[derive(Debug, Clone, Copy)]
pub struct SmoothingConfig {
    /// Gain applied to source-audiobook z-scored prosody (`1.0` default; `<1.0` for hyper-theatrical
    /// source readers, `>1.0` for understated source readers).
    pub audio_arousal_weight: f32,
    /// Minimum weighted `z_f0` required for pure narration to reach Peak (`Level 3`) without dialogue.
    pub narration_peak_min_z_f0: f32,
    /// Minimum weighted `z_rms` required for pure narration to reach Peak (`Level 3`) without dialogue.
    pub narration_peak_min_z_rms: f32,
}

impl Default for SmoothingConfig {
    fn default() -> Self {
        Self {
            audio_arousal_weight: 1.0,
            narration_peak_min_z_f0: 2.0,
            narration_peak_min_z_rms: 1.2,
        }
    }
}

/// Per-character emotional and physical momentum tracked independently across a scene so
/// panicked/breathless characters retain residual urgency while newly entering calm characters
/// remain genuinely nonchalant.
#[derive(Debug, Clone, Copy)]
struct CharacterEmotionalState {
    arousal: f32,
    physical_exertion: f32,
    turns_spoken: usize,
}

impl Default for CharacterEmotionalState {
    fn default() -> Self {
        Self {
            arousal: 1.0,
            physical_exertion: 0.0,
            turns_spoken: 0,
        }
    }
}

/// Infer each scene's narratological perspective (`FirstPersonRetrospective`, `CloseThird`,
/// `OmniscientThird`) and dominant focal character from narration pronouns and character activity
/// when not explicitly annotated upstream.
pub fn infer_scene_narratology(dag: &mut ChapterDag) {
    let has_protagonist = dag.characters.iter().any(|c| c.id == "protagonist");

    for scene in &mut dag.scenes {
        let para_set: HashSet<usize> = scene.paragraph_ids.iter().copied().collect();
        let mut first_person_hits = 0usize;
        let mut past_tense_hits = 0usize;
        let mut char_dialogue_counts: BTreeMap<&str, usize> = BTreeMap::new();

        for n in &dag.nodes {
            if !para_set.is_empty() && !para_set.contains(&n.paragraph_id) {
                continue;
            }
            if n.segment_kind == SegmentKind::Narration {
                let low = format!(" {} ", n.fr_text.to_lowercase());
                if low.contains(" je ")
                    || low.contains(" j’")
                    || low.contains(" j'")
                    || low.contains(" moi ")
                {
                    first_person_hits += 1;
                }
                if low.contains("était")
                    || low.contains("avait")
                    || low.contains("fut ")
                    || low.contains("s’écria")
                    || low.contains("vit ")
                {
                    past_tense_hits += 1;
                }
            } else if n.segment_kind == SegmentKind::Dialogue
                && n.speaker_id != "narrator"
                && n.speaker_id != "unknown"
            {
                *char_dialogue_counts
                    .entry(n.speaker_id.as_str())
                    .or_insert(0) += 1;
            }
        }

        if scene.focal_character_id.is_none() {
            // Deterministic tie-break: highest dialogue count, then lexicographically smallest ID (MED-08)
            scene.focal_character_id = char_dialogue_counts
                .into_iter()
                .max_by(|(id_a, c_a), (id_b, c_b)| c_a.cmp(c_b).then_with(|| id_b.cmp(id_a)))
                .map(|(id, _)| id.to_string());
        }

        if scene.perspective == NarrativePerspective::OmniscientThird {
            if first_person_hits >= 3 {
                if has_protagonist {
                    scene.narrator_id = "protagonist".to_string();
                }
                scene.perspective = if past_tense_hits >= 2 {
                    NarrativePerspective::FirstPersonRetrospective
                } else {
                    NarrativePerspective::FirstPersonPresent
                };
            } else if scene.focal_character_id.is_some() {
                scene.perspective = NarrativePerspective::CloseThird;
            }
        }
    }
}

fn contains_whole_word(haystack: &str, word: &str) -> bool {
    if word.is_empty() {
        return false;
    }
    let mut start = 0usize;
    while let Some(rel) = haystack[start..].find(word) {
        let abs = start + rel;
        let end = abs + word.len();
        let left_ok = abs == 0
            || !haystack[..abs]
                .chars()
                .next_back()
                .is_some_and(char::is_alphabetic);
        let right_ok = end == haystack.len()
            || !haystack[end..]
                .chars()
                .next()
                .is_some_and(char::is_alphabetic);
        if left_ok && right_ok {
            return true;
        }
        start = end;
    }
    false
}

pub(crate) fn has_exertion_cue(fr_text: &str, en_text: &str) -> bool {
    let fr = fr_text.to_lowercase();
    let en = en_text.to_lowercase();
    const FR_EXERT: &[&str] = &[
        "courir",
        "courut",
        "courait",
        "essouffl",
        "halet",
        "fuir",
        "fuyait",
        "escalada",
        "s’élança",
        "s'élança",
        "trembl",
    ];
    const EN_EXERT: &[&str] = &[
        "running",
        "wildly",
        "breathless",
        "panting",
        "scrambled",
        "fled",
        "fleeing",
        "trembl",
    ];
    FR_EXERT.iter().any(|k| fr.contains(k))
        || EN_EXERT.iter().any(|k| en.contains(k))
        || contains_whole_word(&en, "ran")
}

pub(crate) fn has_calming_cue(fr_text: &str, en_text: &str) -> bool {
    let fr = fr_text.to_lowercase();
    let en = en_text.to_lowercase();
    fr.contains("calma")
        || fr.contains("apaisa")
        || en.contains("calmed")
        || en.contains("soothed")
        || en.contains("quieted")
}

fn is_casual_nonchalant_cue(fr_text: &str, en_text: &str) -> bool {
    let fr = fr_text.to_lowercase();
    let en = en_text.to_lowercase();
    fr.contains("bonne affaire")
        || fr.contains("eh bien")
        || fr.contains("tout bonnement")
        || en.contains("good job")
        || en.contains("well?")
}

/// Generic Rule #1 + Pro Narratology & Per-Character Emotional State Machine:
/// - Infers scene perspective (`OmniscientThird`, `CloseThird`, `FirstPersonRetrospective`,
///   `FirstPersonPresent`) and focal character.
/// - Maintains independent `CharacterEmotionalState[speaker_id]` (arousal + physical exertion)
///   so panicked/running characters carry residual breathlessness into later turns while newly
///   entering calm characters stay genuinely nonchalant.
/// - Enforces Narration Peak Cap (tempo-only contagion on close focalization, never panic timbre),
///   anti-flicker filtering, and anti-cliff smoothing (`|ΔL| <= 1`).
pub fn smooth_dag_emotions(dag: &mut ChapterDag, cfg: SmoothingConfig) {
    infer_scene_narratology(dag);

    let sudden_targets: HashSet<usize> = dag
        .edges
        .iter()
        .filter_map(|e| match e {
            DagEdge::NextDelivery {
                to_node,
                transition: TransitionKind::SuddenShift,
                ..
            } => Some(*to_node),
            _ => None,
        })
        .collect();

    // Collect indices of spoken (non-attribution) nodes in sequence order
    let active_indices: Vec<usize> = dag
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, n)| n.segment_kind != SegmentKind::Attribution)
        .map(|(i, _)| i)
        .collect();

    if active_indices.is_empty() {
        return;
    }

    let w = cfg.audio_arousal_weight.clamp(0.4, 2.0);
    let focal_default = dag
        .scenes
        .first()
        .and_then(|s| s.focal_character_id.clone());
    let scene_perspective = dag
        .scenes
        .first()
        .map(|s| s.perspective)
        .unwrap_or(NarrativePerspective::OmniscientThird);

    // Pre-scan which dialogue paragraphs contain casual/nonchalant cues (e.g. `"Bonne affaire."`)
    let mut para_has_casual: HashSet<usize> = HashSet::new();
    for n in &dag.nodes {
        if n.segment_kind == SegmentKind::Dialogue
            && (n.directive.emotion == EmotionBucket::Warm
                || is_casual_nonchalant_cue(&n.fr_text, &n.en_text))
        {
            para_has_casual.insert(n.paragraph_id);
        }
    }

    // Pass 0: Per-character emotional & physical state continuity across the scene
    let mut char_states: HashMap<String, CharacterEmotionalState> = HashMap::new();
    let mut active_focal = focal_default.clone();
    let mut prev_para = dag.nodes[active_indices[0]].paragraph_id;

    for &idx in &active_indices {
        let n = &mut dag.nodes[idx];
        if n.paragraph_id != prev_para {
            // Gentle narrative-time decay on paragraph boundaries (without wiping exertion!)
            for st in char_states.values_mut() {
                st.arousal = 1.0 + (st.arousal - 1.0) * 0.88;
                st.physical_exertion *= 0.88;
            }
            prev_para = n.paragraph_id;
        }

        if n.segment_kind == SegmentKind::Narration {
            if let Some(ref focal) = active_focal {
                let st = char_states.entry(focal.clone()).or_default();
                if has_exertion_cue(&n.fr_text, &n.en_text) {
                    st.physical_exertion = (st.physical_exertion + 0.78).min(1.0);
                    st.arousal = st.arousal.max(2.4);
                } else if has_calming_cue(&n.fr_text, &n.en_text) {
                    st.arousal = 1.0 + (st.arousal - 1.0) * 0.65;
                    st.physical_exertion *= 0.72;
                }
            }
            continue;
        }

        if n.segment_kind == SegmentKind::Dialogue
            && n.speaker_id != "narrator"
            && n.speaker_id != "unknown"
        {
            let spk = n.speaker_id.clone();
            let st = char_states.entry(spk.clone()).or_default();
            let cur_l = emotion_arousal_level(n.directive.emotion, n.directive.intensity);

            if n.arbitration.is_none() {
                // (a) Breathless / panicked character momentum: if this character is still running/shaken
                //     AND source EN prosody confirms high vocal urgency (`z_f0 >= 1.8 && z_rms >= 1.0`),
                //     elevate flat `Tense` -> breathless `Fear` (e.g. Ogilvy's `"Il est là-bas, sur la lande!"`).
                let strong_en_urgency = n
                    .prosody
                    .as_ref()
                    .is_some_and(|p| p.z_f0 * w >= 1.8 && p.z_rms * w >= 1.0);
                if n.directive.emotion == EmotionBucket::Tense
                    && (st.physical_exertion >= 0.35 || st.arousal >= 2.0)
                    && strong_en_urgency
                {
                    n.directive.emotion = EmotionBucket::Fear;
                    n.directive.intensity = n.directive.intensity.max(0.82);
                }

                // (b) Fresh nonchalant character protection: if a calm character entering the scene
                //     (`turns_spoken <= 2`, `arousal <= 1.3`, `exertion < 0.2`) speaks in a casual
                //     paragraph (`"Bonne affaire."`) at slow/relaxed EN tempo (`z_rate <= -0.8`),
                //     prevent mild exclamations (`"Diable!"`) from being misread as dramatic `Tense`!
                let slow_relaxed_en = n.prosody.as_ref().is_some_and(|p| p.z_rate <= -0.8);
                if n.directive.emotion == EmotionBucket::Tense
                    && st.turns_spoken <= 2
                    && st.arousal <= 1.35
                    && st.physical_exertion < 0.20
                    && para_has_casual.contains(&n.paragraph_id)
                    && slow_relaxed_en
                {
                    n.directive.emotion = EmotionBucket::Neutral;
                    n.directive.intensity = 0.52;
                }
            }

            // Update ONLY this character's state from their own spoken turn
            let new_l = emotion_arousal_level(n.directive.emotion, n.directive.intensity) as f32;
            st.arousal = (st.arousal * 0.45 + new_l * 0.55).max(if cur_l >= 3 { 2.6 } else { 0.0 });
            if cur_l >= 3 {
                st.physical_exertion = st.physical_exertion.max(0.55);
            }
            st.turns_spoken += 1;

            // Only update focal character when the speaker is the scene's focal character or first speaker
            if active_focal.is_none() {
                active_focal = Some(spk);
            }
        }
    }

    let mut levels: Vec<u8> = active_indices
        .iter()
        .map(|&i| {
            let n = &dag.nodes[i];
            emotion_arousal_level(n.directive.emotion, n.directive.intensity)
        })
        .collect();

    // Pass 1: Narration structural peak & timbre cap (Pro Audiobook Narratology Rule):
    // - Retrospective/third-person narration NEVER adopts screaming/gasping panic dialogue timbre
    //   (`Fear`/`Anger`), even at moderate intensity (`L=2` e.g. 0.68) — it adopts the character's
    //   tempo & energy via `Tense`/`Ominous` instead.
    // - Only `FirstPersonPresent` direct crisis with confirmed extreme EN audio peaks may reach L=3.
    for (k, &idx) in active_indices.iter().enumerate() {
        let n = &dag.nodes[idx];
        if n.segment_kind == SegmentKind::Narration && levels[k] >= 3 {
            let confirmed_peak = n.prosody.as_ref().is_some_and(|p| {
                p.z_f0 * w >= cfg.narration_peak_min_z_f0
                    && p.z_rms * w >= cfg.narration_peak_min_z_rms
            });
            let allow_direct_first_person =
                scene_perspective == NarrativePerspective::FirstPersonPresent && confirmed_peak;
            if !allow_direct_first_person {
                levels[k] = 2;
            }
        }
    }

    // Pass 2: Anti-flicker for isolated 1-node narration spikes (`[1, 2, 1]`) with weak audio backing
    if active_indices.len() >= 3 {
        let orig = levels.clone();
        for k in 1..active_indices.len() - 1 {
            let idx = active_indices[k];
            let n = &dag.nodes[idx];
            if n.segment_kind != SegmentKind::Narration || sudden_targets.contains(&n.node_id) {
                continue;
            }
            let prev_l = orig[k - 1];
            let next_l = orig[k + 1];
            if prev_l <= 1 && next_l <= 1 && orig[k] >= 2 {
                // Low-arousal SER-corroborated `Sad` is somber coloration, not an unbacked arousal spike.
                let ser_backed_sad = n.directive.emotion == EmotionBucket::Sad
                    && n.prosody
                        .as_ref()
                        .and_then(|p| p.ser_emotion)
                        .is_some_and(|s| s.sad >= 0.75);
                let strong_audio = ser_backed_sad
                    || n.prosody
                        .as_ref()
                        .is_some_and(|p| p.z_f0 * w >= 1.3 || p.z_rms * w >= 1.15);
                if !strong_audio {
                    levels[k] = prev_l.max(next_l);
                }
            }
        }
    }

    // Pass 3: Anti-cliff ramp (`|ΔL| <= 1`) on consecutive same-paragraph narration without SuddenShift
    for k in 1..active_indices.len() {
        let prev_idx = active_indices[k - 1];
        let cur_idx = active_indices[k];
        let prev_n = &dag.nodes[prev_idx];
        let cur_n = &dag.nodes[cur_idx];
        if cur_n.segment_kind != SegmentKind::Narration
            || cur_n.paragraph_id != prev_n.paragraph_id
            || sudden_targets.contains(&cur_n.node_id)
        {
            continue;
        }
        let pl = levels[k - 1];
        let cl = levels[k];
        if cl > pl + 1 {
            levels[k] = pl + 1;
        } else if pl > cl + 1 {
            levels[k] = pl - 1;
        }
    }

    // Write smoothed levels cleanly back into each node's `DeliveryDirective`
    for (k, &idx) in active_indices.iter().enumerate() {
        let n = &mut dag.nodes[idx];
        let old_l = emotion_arousal_level(n.directive.emotion, n.directive.intensity);
        let new_l = levels[k];
        // Guard against moderate-intensity (`L=2`) `Fear`/`Anger` leaking into narration even when
        // `new_l == old_l`: pure narration at `L=2` always renders via `Tense` (or `Ominous` if slow),
        // never via the gasping/high-pitched panicked-dialogue anchor.
        if n.segment_kind == SegmentKind::Narration
            && new_l <= 2
            && matches!(
                n.directive.emotion,
                EmotionBucket::Fear | EmotionBucket::Anger
            )
        {
            n.directive.emotion = if new_l == 1 {
                EmotionBucket::Neutral
            } else {
                EmotionBucket::Tense
            };
            n.directive.intensity = n.directive.intensity.clamp(0.45, 0.72);
        }
        if new_l != old_l {
            match new_l {
                0 => {
                    n.directive.emotion = EmotionBucket::Whisper;
                    n.directive.intensity = 0.72;
                }
                1 => {
                    n.directive.emotion = EmotionBucket::Neutral;
                    n.directive.intensity = 0.45;
                }
                2 => {
                    // Downgrading Peak -> Engaged keeps Tense (preserving Sad/Warm/Ironic if already set)
                    if matches!(
                        n.directive.emotion,
                        EmotionBucket::Fear | EmotionBucket::Anger | EmotionBucket::Neutral
                    ) {
                        n.directive.emotion = EmotionBucket::Tense;
                    }
                    n.directive.intensity = n.directive.intensity.clamp(0.58, 0.72);
                }
                _ => {
                    n.directive.intensity = n.directive.intensity.max(0.80);
                }
            }
        }
    }
}

/// Infer a zero-LLM reconciled `DeliveryDirective` from text cues + acoustic prosody,
/// returning `(directive, escalation_reasons)`.
pub fn reconcile_node(
    fr_text: &str,
    en_text: &str,
    segment_kind: SegmentKind,
    speech_verb: Option<&str>,
    attribution_source: AttributionSource,
    attribution_confidence: f32,
    prosody: Option<&ProsodicSpanSummary>,
) -> (DeliveryDirective, Vec<EscalationReason>) {
    let mut reasons = Vec::new();

    if attribution_confidence < 0.75 || attribution_source == AttributionSource::Unresolved {
        reasons.push(EscalationReason::AmbiguousSpeaker);
    }

    // 1. Textual emotion cue (speech verb + punctuation + lightweight EN/FR dramatic lexicon)
    let (text_emotion, text_strength) =
        infer_text_emotion(fr_text, en_text, segment_kind, speech_verb);

    // 2. Acoustic prosody mapping + optional emotion2vec+ 9-class valence SER
    let (audio_pacing, audio_energy, z_rms, z_f0, z_rate, ser) = match prosody {
        Some(p) => (
            p.pacing_hint,
            p.energy_hint,
            p.z_rms,
            p.z_f0,
            p.z_rate,
            p.ser_emotion,
        ),
        None => (
            AcousticPacingHint::Normal,
            AcousticEnergyHint::Normal,
            0.0,
            0.0,
            0.0,
            None,
        ),
    };

    let pacing = match segment_kind {
        SegmentKind::Attribution => Pacing::Normal,
        _ => match audio_pacing {
            AcousticPacingHint::Slow => Pacing::Slow,
            AcousticPacingHint::Normal => Pacing::Normal,
            AcousticPacingHint::Fast => Pacing::Fast,
            AcousticPacingHint::Urgent => Pacing::Urgent,
        },
    };

    // 3. Reconcile G_text ⊕ G_audio
    let (emotion, intensity, note) = match segment_kind {
        SegmentKind::Attribution => (EmotionBucket::Neutral, 0.35, None),
        SegmentKind::InternalMonologue => {
            let emo = if text_emotion != EmotionBucket::Neutral {
                text_emotion
            } else {
                EmotionBucket::Whisper
            };
            (
                emo,
                text_strength.clamp(0.65, 0.85),
                Some("inward reflective thought".to_string()),
            )
        }
        _ => {
            // Audio whisper overrides neutral text (subtext / hushed suspense!)
            if audio_energy == AcousticEnergyHint::Whisper {
                if text_emotion == EmotionBucket::Neutral && segment_kind == SegmentKind::Narration
                {
                    reasons.push(EscalationReason::TextAudioConflict);
                }
                (
                    EmotionBucket::Whisper,
                    0.78,
                    Some("hushed whisper matched to source audio".to_string()),
                )
            } else if text_emotion != EmotionBucket::Neutral {
                // Text carries explicit dramatic emotion -> calibrate intensity from audio energy/pitch!
                let audio_boost = ((z_rms.max(0.0) + z_f0.max(0.0) * 0.5 + z_rate.max(0.0) * 0.3)
                    * 0.12)
                    .clamp(0.0, 0.30);
                let final_intensity = (text_strength + audio_boost).clamp(0.45, 0.95);
                let mut resolved_emo = text_emotion;
                let mut note = if z_f0 >= 1.5 || audio_energy == AcousticEnergyHint::Loud {
                    Some("heightened vocal pitch and urgency matching source delivery".to_string())
                } else {
                    None
                };
                if let Some(s) = ser {
                    if resolved_emo == EmotionBucket::Warm && (s.angry >= 0.65 || s.fearful >= 0.65)
                    {
                        reasons.push(EscalationReason::TextAudioConflict);
                    }
                    if resolved_emo == EmotionBucket::Tense {
                        if s.angry >= 0.55 && s.angry > s.fearful * 1.4 {
                            resolved_emo = EmotionBucket::Anger;
                            note = Some(format!(
                                "emotion2vec+ angry valence ({:.2}) refined lexical tense",
                                s.angry
                            ));
                        } else if s.fearful >= 0.50 && segment_kind == SegmentKind::Dialogue {
                            resolved_emo = EmotionBucket::Fear;
                            note = Some(format!(
                                "emotion2vec+ fearful valence ({:.2}) refined dialogue tense",
                                s.fearful
                            ));
                        }
                    }
                }
                (resolved_emo, final_intensity, note)
            } else if let Some((ser_emo, ser_int, ser_note, conflict)) =
                infer_emotion_from_ser(ser, segment_kind, z_rms)
            {
                if conflict {
                    reasons.push(EscalationReason::TextAudioConflict);
                }
                (ser_emo, ser_int, Some(ser_note))
            } else {
                // Text looks lexically neutral -> inspect audio for unstated tension, irony, or FID!
                let strong_audio_shift = audio_energy == AcousticEnergyHint::Loud
                    || z_rms >= 1.25
                    || z_f0 >= 1.65
                    || (audio_energy == AcousticEnergyHint::Elevated && z_f0 >= 1.0);

                if strong_audio_shift {
                    if segment_kind == SegmentKind::Narration {
                        // Neutral narration read with strong pitch/energy surge: either dramatic climax
                        // or Free Indirect Discourse -> flag for surgical Layer-C LLM check!
                        reasons.push(EscalationReason::TextAudioConflict);
                    }
                    let emo = if audio_pacing == AcousticPacingHint::Urgent || z_f0 >= 1.8 {
                        EmotionBucket::Tense
                    } else {
                        EmotionBucket::Warm
                    };
                    (
                        emo,
                        0.72,
                        Some("elevated prosodic energy detected in source audiobook".to_string()),
                    )
                } else if audio_energy == AcousticEnergyHint::Quiet
                    && audio_pacing == AcousticPacingHint::Slow
                {
                    (
                        EmotionBucket::Tense,
                        0.55,
                        Some("quiet deliberate suspense".to_string()),
                    )
                } else {
                    (EmotionBucket::Neutral, 0.45, None)
                }
            }
        }
    };

    let mut directive = DeliveryDirective::new(emotion)
        .with_segment_kind(segment_kind)
        .with_pacing(pacing)
        .with_intensity(intensity);
    if let Some(n) = note {
        directive = directive.with_free_note(n);
    }

    (directive, reasons)
}

/// Map `emotion2vec+` 9-class valence probabilities onto a concrete `EmotionBucket` when the
/// source audio carries a confident emotional cue on lexically neutral text.
/// Returns `(emotion, intensity, note, is_text_audio_conflict)`.
fn infer_emotion_from_ser(
    ser: Option<SerEmotionScores>,
    segment_kind: SegmentKind,
    z_rms: f32,
) -> Option<(EmotionBucket, f32, String, bool)> {
    let s = ser?;
    let (label, prob) = s.strongest_expressive();
    let is_narration = segment_kind == SegmentKind::Narration;

    match label {
        SerEmotionLabel::Angry if prob >= 0.48 && s.angry > s.fearful * 1.3 => {
            let emo = if is_narration {
                EmotionBucket::Tense
            } else {
                EmotionBucket::Anger
            };
            Some((
                emo,
                (0.62 + prob * 0.30).clamp(0.62, 0.92),
                format!("emotion2vec+ angry valence ({prob:.2})"),
                prob >= 0.65 && is_narration,
            ))
        }
        SerEmotionLabel::Fearful if prob >= 0.42 => {
            let emo = if is_narration {
                EmotionBucket::Tense
            } else {
                EmotionBucket::Fear
            };
            Some((
                emo,
                (0.60 + prob * 0.32).clamp(0.60, 0.92),
                format!("emotion2vec+ fearful valence ({prob:.2})"),
                prob >= 0.62 && is_narration,
            ))
        }
        SerEmotionLabel::Happy if prob >= 0.50 && s.neutral < 0.50 => Some((
            EmotionBucket::Warm,
            (0.58 + prob * 0.25).clamp(0.58, 0.85),
            format!("emotion2vec+ warm/happy valence ({prob:.2})"),
            false,
        )),
        SerEmotionLabel::Sad if prob >= 0.45 && z_rms <= 0.8 => Some((
            EmotionBucket::Sad,
            (0.56 + prob * 0.28).clamp(0.56, 0.85),
            format!("emotion2vec+ sad/melancholic valence ({prob:.2})"),
            false,
        )),
        SerEmotionLabel::Disgusted if prob >= 0.48 => Some((
            EmotionBucket::Ironic,
            (0.58 + prob * 0.24).clamp(0.58, 0.82),
            format!("emotion2vec+ disgusted/acerbic valence ({prob:.2})"),
            false,
        )),
        SerEmotionLabel::Surprised if prob >= 0.48 => Some((
            EmotionBucket::Tense,
            (0.60 + prob * 0.25).clamp(0.60, 0.85),
            format!("emotion2vec+ surprised valence ({prob:.2})"),
            false,
        )),
        _ => None,
    }
}

/// Post-pass check: if a character's dialogue lines split across multiple strongly diverging
/// `ECAPA-TDNN` audio clusters, flag minority-cluster nodes for surgical review.
pub fn check_audio_cluster_consistency(
    nodes: &mut [DeliveryNode],
    characters: &[crate::schema::CharacterEntity],
) {
    for ch in characters {
        if ch.id == crate::characters::NARRATOR_ID || ch.audio_cluster_votes.len() <= 1 {
            continue;
        }
        let total_votes: usize = ch.audio_cluster_votes.values().sum();
        if total_votes < 3 {
            continue;
        }
        let Some((&dominant_cid, &dom_count)) =
            ch.audio_cluster_votes.iter().max_by_key(|(_, &c)| c)
        else {
            continue;
        };
        // Only flag clear minority outliers when the character has a real dominant cluster.
        if dom_count * 2 > total_votes {
            for node in nodes.iter_mut() {
                if node.speaker_id == ch.id
                    && node.segment_kind == SegmentKind::Dialogue
                    && node.audio_voice_cluster.is_some_and(|c| c != dominant_cid)
                    && node.attribution_confidence < 0.92
                    && !node
                        .escalation_reasons
                        .contains(&EscalationReason::AudioClusterDisagreement)
                {
                    node.escalation_reasons
                        .push(EscalationReason::AudioClusterDisagreement);
                    node.needs_llm_escalation = true;
                }
            }
        }
    }
}

fn infer_text_emotion(
    fr_text: &str,
    en_text: &str,
    kind: SegmentKind,
    speech_verb: Option<&str>,
) -> (EmotionBucket, f32) {
    let verb = speech_verb.unwrap_or("").to_ascii_lowercase();
    if matches!(
        verb.as_str(),
        "murmura" | "murmurait" | "chuchota" | "souffla" | "whispered" | "murmured" | "muttered"
    ) {
        return (EmotionBucket::Whisper, 0.78);
    }
    if matches!(
        verb.as_str(),
        "hurla" | "grogna" | "protesta" | "snapped" | "growled" | "yelled" | "screamed"
    ) {
        return (EmotionBucket::Anger, 0.80);
    }
    if matches!(verb.as_str(), "ricana" | "railla" | "ironisa" | "plaisanta") {
        return (EmotionBucket::Ironic, 0.70);
    }

    let combined = format!(
        "{} {}",
        fr_text.to_ascii_lowercase(),
        en_text.to_ascii_lowercase()
    );
    let has_exclam = fr_text.contains('!') || en_text.contains('!');
    let has_question = fr_text.contains('?') || en_text.contains('?');

    // Fear / horror / alarm lexicon (EN + FR)
    let fear_hits = [
        "ciel!",
        "good heavens",
        "good lord",
        "mon dieu",
        "diable!",
        "rôtis",
        "roasted",
        "s'échapper",
        "s’échapper",
        "escape",
        "horreur",
        "terreur",
        "terrible",
        "effroi",
        "panique",
        "mort",
        "dead",
        "danger",
        "fuir",
        "flee",
        "impossible",
        "étrange",
        "strange",
        "follement",
        "wildly",
        "hallucin",
        "lunatic",
        "fou",
    ]
    .iter()
    .filter(|&&kw| {
        if matches!(kw, "fou" | "mort" | "dead" | "fuir" | "flee") {
            contains_whole_word(&combined, kw)
        } else {
            combined.contains(kw)
        }
    })
    .count();

    if fear_hits >= 2 || (fear_hits >= 1 && (has_exclam || kind == SegmentKind::Dialogue)) {
        if kind == SegmentKind::Narration {
            // Generic Rule #1: lexical cues alone in narration produce Tense (Level 2),
            // reserving Peak Fear (Level 3) for dialogue or confirmed extreme acoustic climaxes.
            let strength = if has_exclam || fear_hits >= 2 {
                0.70
            } else {
                0.60
            };
            return (EmotionBucket::Tense, strength);
        }
        let strength = if has_exclam { 0.82 } else { 0.68 };
        return (EmotionBucket::Fear, strength);
    }

    // Tense / urgent action lexicon
    let tense_hits = [
        "dévissait",
        "unscrewing",
        "cylindre",
        "cylinder",
        "soudain",
        "suddenly",
        "at once",
        "immédiatement",
        "sans perdre",
        "hurried",
        "courir",
        "running",
        "s'écria",
        "cria",
        "cried",
        "called",
        "surgit",
        "bruit",
        "silenc",
        "hissing",
        "sifflement",
        "chaud",
        "brûl",
        "heat",
        "flamme",
        "flame",
    ]
    .iter()
    .filter(|&&kw| combined.contains(kw))
    .count();

    if matches!(
        verb.as_str(),
        "s'écria" | "s’écria" | "cria" | "cried" | "shouted" | "exclaimed"
    ) {
        return (
            if has_exclam {
                EmotionBucket::Fear
            } else {
                EmotionBucket::Tense
            },
            0.76,
        );
    }

    if tense_hits >= 2 || (has_exclam && kind == SegmentKind::Dialogue) {
        return (EmotionBucket::Tense, if has_exclam { 0.74 } else { 0.60 });
    }

    // Warm / reassured dialogue
    if combined.contains("bonne affaire")
        || combined.contains("that's good")
        || combined.contains("that’s good")
    {
        return (EmotionBucket::Warm, 0.62);
    }

    if has_question && kind == SegmentKind::Dialogue {
        return (EmotionBucket::Tense, 0.56);
    }

    (EmotionBucket::Neutral, 0.45)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::{DagCoverageStats, ParagraphNode, SceneNode};

    fn mk_node(
        id: usize,
        para: usize,
        kind: SegmentKind,
        emo: EmotionBucket,
        intensity: f32,
        z_f0: f32,
        z_rms: f32,
    ) -> DeliveryNode {
        DeliveryNode {
            node_id: id,
            paragraph_id: para,
            source_unit_index: id,
            fr_text: format!("phrase {id}"),
            en_text: format!("sentence {id}"),
            segment_kind: kind,
            speaker_id: if kind == SegmentKind::Dialogue {
                "ogilvy".into()
            } else {
                "narrator".into()
            },
            addressee_id: None,
            attribution_source: AttributionSource::NarratorDefault,
            attribution_confidence: 0.98,
            speech_verb: None,
            audio_voice_cluster: None,
            narrator_voice_similarity: None,
            prosody: Some(ProsodicSpanSummary {
                start_word: 0,
                end_word_exclusive: 5,
                start_ms: 0,
                end_ms: 1000,
                duration_ms: 1000,
                word_count: 5,
                pause_before_ms: 200,
                pause_after_ms: 200,
                rms_db: -20.0,
                z_rms,
                f0_median_hz: Some(130.0),
                f0_range_semitones: 2.0,
                z_f0,
                voiced_ratio: 0.7,
                spectral_tilt_db: -10.0,
                z_tilt: 0.0,
                words_per_sec: 3.0,
                z_rate: 0.0,
                pacing_hint: AcousticPacingHint::Normal,
                energy_hint: AcousticEnergyHint::Normal,
                internal_change_point_words: Vec::new(),
                speech_duration_ms: 800,
                art_chars_per_sec: 16.5,
                art_rate_ratio: 1.0,
                internal_pause_count: 0,
                internal_pause_total_ms: 0,
                max_internal_pause_ms: 0,
                pause_ratio: 0.2,
                f0_p90_semitones: z_f0 * 2.0,
                f0_slope_st_per_sec: 0.0,
                rms_p90_z: z_rms,
                rms_dynamic_range_db: 4.0,
                final_f0_slope_st_per_sec: 0.0,
                final_f0_delta_st: 0.0,
                rms_tail_db: 0.0,
                hnr_db: 0.0,
                f0_iqr_semitones: 0.0,
                ser_emotion: None,
                emphasized_words: Vec::new(),
            }),
            word_emphases: Vec::new(),
            directive: DeliveryDirective::new(emo)
                .with_segment_kind(kind)
                .with_intensity(intensity),
            rhetorical_stance: None,
            arbitration: None,
            vad_ml: None,
            pause_before_ms: 200,
            pause_after_ms: 200,
            needs_llm_escalation: false,
            escalation_reasons: Vec::new(),
        }
    }

    #[test]
    fn smooth_dag_caps_narration_fear_suppresses_flicker_and_preserves_dialogue_peaks() {
        let mut dag = ChapterDag {
            scenes: vec![SceneNode {
                scene_id: 0,
                paragraph_ids: vec![0, 1],
                active_character_ids: vec!["narrator".into(), "ogilvy".into()],
                narrator_id: "narrator".into(),
                focal_character_id: Some("ogilvy".into()),
                perspective: NarrativePerspective::CloseThird,
            }],
            paragraphs: vec![
                ParagraphNode {
                    paragraph_id: 0,
                    source_paragraph_index: Some(0),
                    is_dialogue_turn: true,
                    macro_speaker_id: "ogilvy".into(),
                    child_node_ids: vec![0],
                },
                ParagraphNode {
                    paragraph_id: 1,
                    source_paragraph_index: Some(1),
                    is_dialogue_turn: false,
                    macro_speaker_id: "narrator".into(),
                    child_node_ids: vec![1, 2, 3],
                },
            ],
            nodes: vec![
                // Dialogue climax -> MUST stay Fear (Level 3)
                mk_node(
                    0,
                    0,
                    SegmentKind::Dialogue,
                    EmotionBucket::Fear,
                    0.90,
                    3.2,
                    1.4,
                ),
                // Neutral narration
                mk_node(
                    1,
                    1,
                    SegmentKind::Narration,
                    EmotionBucket::Neutral,
                    0.45,
                    0.1,
                    0.1,
                ),
                // Isolated narration spike without strong audio -> capped + anti-flickered to Neutral
                mk_node(
                    2,
                    1,
                    SegmentKind::Narration,
                    EmotionBucket::Fear,
                    0.84,
                    0.4,
                    0.3,
                ),
                // Neutral narration
                mk_node(
                    3,
                    1,
                    SegmentKind::Narration,
                    EmotionBucket::Neutral,
                    0.45,
                    0.0,
                    0.0,
                ),
            ],
            edges: vec![],
            characters: vec![],
            audio_clusters: vec![],
            stats: DagCoverageStats {
                total_nodes: 4,
                narration_nodes: 3,
                dialogue_nodes: 1,
                attribution_nodes: 0,
                internal_monologue_nodes: 0,
                free_indirect_nodes: 0,
                characters_discovered: 1,
                dialogue_attributed_without_llm: 1,
                dialogue_attribution_pct: 100.0,
                total_resolved_without_llm: 4,
                total_resolved_without_llm_pct: 100.0,
                llm_escalation_count: 0,
                llm_escalation_pct: 0.0,
                audio_clusters_found: 0,
                text_audio_conflicts: 0,
            },
        };

        smooth_dag_emotions(&mut dag, SmoothingConfig::default());
        assert_eq!(dag.nodes[0].directive.emotion, EmotionBucket::Fear);
        assert_eq!(dag.nodes[2].directive.emotion, EmotionBucket::Neutral);
    }

    #[test]
    fn per_character_state_preserves_breathless_ogilvy_while_keeping_henderson_nonchalant() {
        let mut n_run = mk_node(
            0,
            0,
            SegmentKind::Narration,
            EmotionBucket::Tense,
            0.72,
            0.8,
            0.9,
        );
        n_run.fr_text = "Il se mit à courir follement vers Woking.".into();
        n_run.en_text = "He set off running wildly into Woking.".into();

        let mut n_hend1 = mk_node(
            1,
            1,
            SegmentKind::Dialogue,
            EmotionBucket::Neutral,
            0.45,
            -0.3,
            -1.0,
        );
        n_hend1.speaker_id = "henderson".into();
        n_hend1.fr_text = "Eh bien?".into();
        n_hend1.en_text = "Well?".into();

        // Ogilvy's urgent turn after running wildly -> should promote Tense -> breathless Fear!
        let mut n_og = mk_node(
            2,
            2,
            SegmentKind::Dialogue,
            EmotionBucket::Tense,
            0.85,
            2.6,
            1.8,
        );
        n_og.speaker_id = "ogilvy".into();
        n_og.fr_text = "Il est là-bas, sur la lande, maintenant.".into();
        n_og.en_text = "It's out on the common now.".into();

        // Henderson's casual relaxed response -> should de-escalate false lexical Tense -> Neutral!
        let mut n_hend2 = mk_node(
            3,
            3,
            SegmentKind::Dialogue,
            EmotionBucket::Tense,
            0.75,
            1.0,
            1.4,
        );
        n_hend2.speaker_id = "henderson".into();
        n_hend2.fr_text = "Diable!".into();
        n_hend2.en_text = "Good Lord!".into();
        n_hend2.prosody.as_mut().unwrap().z_rate = -1.19;

        let mut n_hend3 = mk_node(
            4,
            3,
            SegmentKind::Dialogue,
            EmotionBucket::Warm,
            0.70,
            0.5,
            0.8,
        );
        n_hend3.speaker_id = "henderson".into();
        n_hend3.fr_text = "Bonne affaire.".into();
        n_hend3.en_text = "Good job.".into();

        let mut dag = ChapterDag {
            scenes: vec![SceneNode {
                scene_id: 0,
                paragraph_ids: vec![0, 1, 2, 3],
                active_character_ids: vec!["narrator".into(), "ogilvy".into(), "henderson".into()],
                narrator_id: "narrator".into(),
                focal_character_id: Some("ogilvy".into()),
                perspective: NarrativePerspective::CloseThird,
            }],
            paragraphs: vec![],
            nodes: vec![n_run, n_hend1, n_og, n_hend2, n_hend3],
            edges: vec![],
            characters: vec![],
            audio_clusters: vec![],
            stats: DagCoverageStats {
                total_nodes: 5,
                narration_nodes: 1,
                dialogue_nodes: 4,
                attribution_nodes: 0,
                internal_monologue_nodes: 0,
                free_indirect_nodes: 0,
                characters_discovered: 2,
                dialogue_attributed_without_llm: 4,
                dialogue_attribution_pct: 100.0,
                total_resolved_without_llm: 5,
                total_resolved_without_llm_pct: 100.0,
                llm_escalation_count: 0,
                llm_escalation_pct: 0.0,
                audio_clusters_found: 0,
                text_audio_conflicts: 0,
            },
        };

        smooth_dag_emotions(&mut dag, SmoothingConfig::default());
        assert_eq!(
            dag.nodes[2].directive.emotion,
            EmotionBucket::Fear,
            "breathless Ogilvy must escalate to Fear on high EN energy"
        );
        assert_eq!(
            dag.nodes[3].directive.emotion,
            EmotionBucket::Neutral,
            "calm Henderson must NOT be forced into Tense on 'Diable! Bonne affaire.'"
        );
    }

    #[test]
    fn retrospective_narration_never_uses_panic_fear_timbre() {
        // Regression for Ch2 B06 (`t=59s`) and B18 (`t=192s`): retrospective narration with
        // moderate-intensity `Fear` (`0.68`, L=2) or high-peak `Fear` (`0.88`, L=3) must stay in
        // narrator register (`Tense`), never jumping to the panicked-dialogue `Fear` anchor.
        let mut n_nar_l2 = mk_node(
            0,
            0,
            SegmentKind::Narration,
            EmotionBucket::Fear,
            0.68,
            1.8,
            1.4,
        );
        n_nar_l2.fr_text = "Cependant, la plus étrange de toutes les choses dut tomber pendant que j'étais assis là.".into();

        let mut n_nar_l3 = mk_node(
            1,
            0,
            SegmentKind::Narration,
            EmotionBucket::Fear,
            0.88,
            2.6,
            1.8,
        );
        n_nar_l3.fr_text =
            "Il restait debout autour du trou, déconcerté par son étrange aspect.".into();

        let n_dlg = mk_node(
            2,
            1,
            SegmentKind::Dialogue,
            EmotionBucket::Fear,
            0.90,
            3.0,
            1.6,
        );

        let mut dag = ChapterDag {
            scenes: vec![SceneNode {
                scene_id: 0,
                paragraph_ids: vec![0, 1],
                active_character_ids: vec!["narrator".into(), "ogilvy".into()],
                narrator_id: "narrator".into(),
                focal_character_id: Some("ogilvy".into()),
                perspective: NarrativePerspective::FirstPersonRetrospective,
            }],
            paragraphs: vec![],
            nodes: vec![n_nar_l2, n_nar_l3, n_dlg],
            edges: vec![],
            characters: vec![],
            audio_clusters: vec![],
            stats: DagCoverageStats {
                total_nodes: 3,
                narration_nodes: 2,
                dialogue_nodes: 1,
                attribution_nodes: 0,
                internal_monologue_nodes: 0,
                free_indirect_nodes: 0,
                characters_discovered: 1,
                dialogue_attributed_without_llm: 1,
                dialogue_attribution_pct: 100.0,
                total_resolved_without_llm: 3,
                total_resolved_without_llm_pct: 100.0,
                llm_escalation_count: 0,
                llm_escalation_pct: 0.0,
                audio_clusters_found: 0,
                text_audio_conflicts: 0,
            },
        };

        smooth_dag_emotions(&mut dag, SmoothingConfig::default());
        assert_eq!(
            dag.nodes[0].directive.emotion,
            EmotionBucket::Tense,
            "L=2 Fear narration (B06 regression) must downgrade to Tense"
        );
        assert_eq!(
            dag.nodes[1].directive.emotion,
            EmotionBucket::Tense,
            "L=3 Fear retrospective narration (B18 regression) must cap at Tense"
        );
        assert_eq!(
            dag.nodes[2].directive.emotion,
            EmotionBucket::Fear,
            "genuine panicked Dialogue must preserve Fear"
        );
    }

    #[test]
    fn emotion2vec_valence_disambiguates_angry_happy_and_sad_on_neutral_text() {
        let mk_pros = |probs: [f32; 9], z_rms: f32| ProsodicSpanSummary {
            start_word: 0,
            end_word_exclusive: 6,
            start_ms: 0,
            end_ms: 2000,
            duration_ms: 2000,
            word_count: 6,
            pause_before_ms: 200,
            pause_after_ms: 200,
            rms_db: -20.0,
            z_rms,
            f0_median_hz: Some(120.0),
            f0_range_semitones: 3.0,
            z_f0: 0.8,
            voiced_ratio: 0.75,
            spectral_tilt_db: -10.0,
            z_tilt: 0.0,
            words_per_sec: 3.0,
            z_rate: 0.0,
            pacing_hint: AcousticPacingHint::Normal,
            energy_hint: AcousticEnergyHint::Normal,
            internal_change_point_words: vec![],
            speech_duration_ms: 1600,
            art_chars_per_sec: 17.0,
            art_rate_ratio: 1.0,
            internal_pause_count: 0,
            internal_pause_total_ms: 0,
            max_internal_pause_ms: 0,
            pause_ratio: 0.2,
            f0_p90_semitones: 1.5,
            f0_slope_st_per_sec: 0.0,
            rms_p90_z: z_rms,
            rms_dynamic_range_db: 5.0,
            final_f0_slope_st_per_sec: 0.0,
            final_f0_delta_st: 0.0,
            rms_tail_db: 0.0,
            hnr_db: 0.0,
            f0_iqr_semitones: 0.0,
            ser_emotion: Some(SerEmotionScores::from_probs(&probs)),
            emphasized_words: Vec::new(),
        };

        let p_angry = mk_pros([0.74, 0.01, 0.08, 0.01, 0.12, 0.01, 0.01, 0.02, 0.0], 1.1);
        let (d_angry, _) = reconcile_node(
            "Vous savez très bien ce que je veux dire.",
            "You know very well what I mean.",
            SegmentKind::Dialogue,
            None,
            AttributionSource::ExplicitIncise,
            0.95,
            Some(&p_angry),
        );
        assert_eq!(d_angry.emotion, EmotionBucket::Anger);

        let p_happy = mk_pros([0.01, 0.0, 0.01, 0.72, 0.22, 0.01, 0.01, 0.02, 0.0], 0.9);
        let (d_happy, _) = reconcile_node(
            "Il est arrivé ce matin.",
            "He arrived this morning.",
            SegmentKind::Dialogue,
            None,
            AttributionSource::ExplicitIncise,
            0.95,
            Some(&p_happy),
        );
        assert_eq!(d_happy.emotion, EmotionBucket::Warm);

        let p_sad = mk_pros([0.01, 0.01, 0.04, 0.01, 0.30, 0.02, 0.60, 0.01, 0.0], -0.4);
        let (d_sad, _) = reconcile_node(
            "La maison était vide.",
            "The house was empty.",
            SegmentKind::Narration,
            None,
            AttributionSource::NarratorDefault,
            0.99,
            Some(&p_sad),
        );
        assert_eq!(d_sad.emotion, EmotionBucket::Sad);
    }

    #[test]
    fn whole_word_fear_cues_do_not_match_foule_or_mortier() {
        // HIGH-12: `foule` / `fouettait` / `mortier` must not match `fou` / `mort`!
        let (d, _) = reconcile_node(
            "La foule avançait sur le mortier pendant que le vent fouettait la bannière.",
            "The crowd marched past the mortar while the wind lashed the banner.",
            SegmentKind::Narration,
            None,
            AttributionSource::NarratorDefault,
            0.99,
            None,
        );
        assert_eq!(
            d.emotion,
            EmotionBucket::Neutral,
            "foule/mortier/fouettait must not trigger Fear/Tense, got {:?}",
            d.emotion
        );
    }
}
