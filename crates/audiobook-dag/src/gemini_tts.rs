//! Engine C: Pure-Rust Gemini TTS client (`gemini-3.8-flash-tts` / `gemini-2.5-pro-preview-tts`)
//! via `ureq` + `base64` returning 24 kHz mono audio steered by single-narrator DAG blocks.

use std::fs;
use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use audiobook_tts::postprocess::{
    apply_asymmetric_cosine_fades, apply_edge_fades, mix_studio_room_tone, normalize_rms_db,
    trim_silence, trim_silence_asymmetric,
};
use audiobook_tts::{AudioBuffer, EmotionBucket, Pacing, SegmentKind};
use base64::Engine as _;
use serde_json::{json, Value};

use crate::anchor_qc::{
    envelope_penalty, measure_anchor_acoustics, measure_anchor_wav,
    validate_anchor_against_neutral, validate_neutral_anchor, AnchorAcoustics, AnchorEnvelope,
};
use crate::render::{ChapterRenderManifest, RenderedNodeEntry, SingleNarratorBlock};

pub struct GeminiTtsClient {
    api_key: String,
    model: String,
    voice_name: String,
    agent: ureq::Agent,
}

impl GeminiTtsClient {
    pub fn new(api_key: String, model: impl Into<String>, voice_name: impl Into<String>) -> Self {
        let agent = ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_secs(20))
            .timeout_read(Duration::from_secs(180))
            .timeout_write(Duration::from_secs(30))
            .build();
        Self {
            api_key,
            model: model.into(),
            voice_name: voice_name.into(),
            agent,
        }
    }

    /// Synthesize one French audiobook block with inline `[bracket]` acting cues (never spoken
    /// aloud by Gemini 3.8 TTS!) and return 24 kHz `AudioBuffer`.
    pub fn synthesize_block(
        &self,
        blk: &SingleNarratorBlock,
    ) -> Result<(AudioBuffer, String, f64)> {
        let tag = english_bracket_tag(blk);
        let text = format!("[{tag}] {}", blk.text);
        let (buf, wall_ms) = self.synthesize_raw_text(&text)?;
        Ok((buf, tag, wall_ms))
    }

    /// Synthesize an entire multi-block scene in ONE single continuous Gemini TTS call using
    /// inline `[bracket]` stage directions between blocks (zero inter-block stitching seams!).
    pub fn synthesize_oneshot_scene(
        &self,
        blocks: &[SingleNarratorBlock],
        out_wav: &Path,
    ) -> Result<(f64, f64)> {
        let mut script = String::new();
        for (i, blk) in blocks.iter().enumerate() {
            let tag = english_bracket_tag(blk);
            if i > 0 {
                script.push('\n');
            }
            script.push_str(&format!("[{tag}] {}\n", blk.text));
        }
        let (raw, wall_ms) = self.synthesize_raw_text(&script)?;
        let trimmed = trim_silence(&raw.samples, raw.sample_rate, -42.0, 50);
        let mut mastered = normalize_rms_db(&trimmed, -20.0, -1.0);
        apply_edge_fades(&mut mastered, raw.sample_rate, 10);
        let out = AudioBuffer::new(mastered, raw.sample_rate);
        let dur = out.duration() as f64;
        out.save(out_wav)?;
        Ok((dur, wall_ms))
    }

    /// Synthesize a multi-block scene in continuous paragraph-aligned chunks (`<= max_chars`,
    /// ~40–50s each) with inline `[bracket]` stage directions — keeping organic emotional arcs
    /// without triggering long-horizon pacing drift seen past ~70s in single mega-calls.
    pub fn synthesize_chunked_continuous_scenes(
        &self,
        blocks: &[SingleNarratorBlock],
        max_chars_per_scene: usize,
        out_wav: &Path,
    ) -> Result<(f64, f64)> {
        let mut scenes: Vec<Vec<&SingleNarratorBlock>> = Vec::new();
        for blk in blocks {
            let need_new = match scenes.last() {
                None => true,
                Some(cur) => {
                    let cur_chars: usize = cur.iter().map(|b| b.text.len() + 20).sum();
                    let prev_para = cur.last().unwrap().paragraph_id;
                    cur_chars + blk.text.len() > max_chars_per_scene
                        && blk.paragraph_id != prev_para
                }
            };
            if need_new {
                scenes.push(vec![blk]);
            } else {
                scenes.last_mut().unwrap().push(blk);
            }
        }

        let mut stitched: Vec<f32> = Vec::new();
        let mut sr = 24_000u32;
        let mut total_wall_ms = 0.0f64;
        let stem = out_wav
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("chunks");
        let chunks_dir = out_wav
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(format!("chunks_{stem}"));
        fs::create_dir_all(&chunks_dir)?;

        println!(
            "  Gemini chunked continuous render: {} blocks -> {} scenes (max {} chars/scene)",
            blocks.len(),
            scenes.len(),
            max_chars_per_scene
        );

        for (s_idx, scene) in scenes.iter().enumerate() {
            let chunk_wav = chunks_dir.join(format!("scene_{s_idx:03}.wav"));
            let mut script = String::new();
            for (i, blk) in scene.iter().enumerate() {
                let tag = english_bracket_tag(blk);
                let styled_text = format_gemini_styled_text(blk, &tag);
                if i > 0 {
                    script.push('\n');
                }
                script.push_str(&format!("[{tag}] {styled_text}\n"));
            }
            let (raw, wms, cached) = if chunk_wav.exists()
                && fs::metadata(&chunk_wav)
                    .map(|m| m.len() > 44)
                    .unwrap_or(false)
            {
                (AudioBuffer::load(&chunk_wav)?, 0.0, true)
            } else {
                let (buf, ms) = self.synthesize_raw_text(&script)?;
                buf.save(&chunk_wav)?;
                (buf, ms, false)
            };
            total_wall_ms += wms;
            sr = raw.sample_rate;
            if s_idx > 0 {
                let gap_ms = scene[0].pause_before_ms.clamp(480, 1_250) as u64;
                let gap = ((sr as u64 * gap_ms) / 1000) as usize;
                stitched.resize(stitched.len() + gap, 0.0);
            }
            let trimmed = trim_silence_asymmetric(&raw.samples, sr, -54.0, 45, 135);
            let mut mastered = normalize_rms_db(&trimmed, -20.0, -1.0);
            apply_asymmetric_cosine_fades(&mut mastered, sr, 14, 45);
            let (f0_med, _) = audiobook_prosody::segment_pitch_stats(&mastered, sr, 55.0, 420.0);
            let dur_s = mastered.len() as f64 / sr as f64;
            println!(
                "  [C-chunk {:02}/{:02}] {:>2} blks | {:>5.1}s | F0={:>5.1}Hz | {} | {}",
                s_idx + 1,
                scenes.len(),
                scene.len(),
                dur_s,
                f0_med.unwrap_or(0.0),
                if cached {
                    "CACHED ".to_string()
                } else {
                    format!("{:>5.0}ms", wms)
                },
                scene[0].text.chars().take(48).collect::<String>()
            );
            stitched.extend_from_slice(&mastered);
        }

        mix_studio_room_tone(&mut stitched, -74.0);
        let out = AudioBuffer::new(stitched, sr);
        let dur = out.duration() as f64;
        out.save(out_wav)?;
        Ok((dur, total_wall_ms))
    }

    /// Synthesize an **acoustically calibrated** 5-emotion anchor bank (`neutral`, `tense`,
    /// `fear`, `whisper`, `warm`) for ONE locked voice (`self.voice_name`), enforcing Generic
    /// Rule #3 (`anchor_qc` tempo + pitch-shift consistency envelope vs `neutral`, up to 4 retries).
    pub fn generate_acted_anchor_bank(
        &self,
        out_dir: &Path,
        resume: bool,
    ) -> Result<Vec<(EmotionBucket, std::path::PathBuf, String)>> {
        fs::create_dir_all(out_dir)?;
        let env = AnchorEnvelope::default();

        // Step 1: Calibrate `neutral` baseline first to a crisp, natural audiobook tempo (15..20 car/s).
        let neutral_text = EmotionBucket::Neutral.french_anchor_sentence();
        let neutral_wav = out_dir.join("neutral.wav");
        let neutral_ac = if resume
            && neutral_wav.exists()
            && fs::metadata(&neutral_wav)
                .map(|m| m.len() > 44)
                .unwrap_or(false)
        {
            let ac = measure_anchor_wav(&neutral_wav, neutral_text)?;
            println!(
                "  [Anchor neutral] CACHED {:.1} car/s F0={:.1}Hz -> {}",
                ac.chars_per_sec,
                ac.median_f0_hz.unwrap_or(0.0),
                neutral_wav.display()
            );
            ac
        } else {
            let base_prompts = [
                "calm measured literary French audiobook narration, comfortable moderate pace, clear relaxed storytelling",
                "classic French literary audiobook narrator, unhurried steady cadence, warm natural breathing",
                "natural conversational French storytelling voice, measured medium pace, clear calm diction",
                "composed attentive French audiobook narrator, steady literary rhythm",
            ];
            let mut best: Option<(AudioBuffer, AnchorAcoustics, f32, f64)> = None;
            let mut feedback = String::new();
            for (attempt, base_tag) in base_prompts.iter().enumerate() {
                let tag = if feedback.is_empty() {
                    (*base_tag).to_string()
                } else {
                    format!("{base_tag}, {feedback}")
                };
                let (raw, wms) = self.synthesize_raw_text(&format!("[{tag}] {neutral_text}"))?;
                let trimmed = trim_silence(&raw.samples, raw.sample_rate, -42.0, 35);
                let mut mastered = normalize_rms_db(&trimmed, -20.5, -1.0);
                apply_edge_fades(&mut mastered, raw.sample_rate, 6);
                let ac = measure_anchor_acoustics(&mastered, raw.sample_rate, neutral_text);
                let val = validate_neutral_anchor(&ac, env);
                let pen = envelope_penalty(&val);
                let buf = AudioBuffer::new(mastered, raw.sample_rate);
                if val.passed {
                    best = Some((buf, ac, 0.0, wms));
                    break;
                }
                tracing::warn!(
                    "Neutral anchor calibration retry {}/{}: {:?}",
                    attempt + 1,
                    base_prompts.len(),
                    val.issues
                );
                feedback = if ac.art_chars_per_sec > env.neutral_max_art_cps {
                    "articulate noticeably slower and calmer with unhurried literary poise"
                        .to_string()
                } else if ac.art_chars_per_sec < env.neutral_min_art_cps {
                    "articulate slightly crisper and more fluidly, medium conversational pace"
                        .to_string()
                } else {
                    String::new()
                };
                if best.as_ref().is_none_or(|(_, _, bp, _)| pen < *bp) {
                    best = Some((buf, ac, pen, wms));
                }
            }
            let (buf, ac, _, wms) = best.expect("at least 1 neutral prompt");
            buf.save(&neutral_wav)?;
            println!(
                "  [Anchor neutral] {:>5.2}s | art={:>5.1} car/s (gross={:>4.1}, pause={:>2.0}%) | F0={:>5.1}Hz ({:.0}ms) -> {}",
                ac.speech_duration_secs,
                ac.art_chars_per_sec,
                ac.chars_per_sec,
                ac.pause_ratio * 100.0,
                ac.median_f0_hz.unwrap_or(0.0),
                wms,
                neutral_wav.display()
            );
            ac
        };

        let mut results = vec![(
            EmotionBucket::Neutral,
            neutral_wav,
            neutral_text.to_string(),
        )];

        // Step 2: Closed-loop 2D calibration (Emotion x Tempo) on speech-only `art_cps` + pitch.
        // Separates slow heavy `Ominous` dread from urgent `Tense`, and preserves raw gasping
        // terror on `Fear` (`+2.0..+7.0 st` pitch lift, never penalizing dramatic gasps!).
        let emo_specs: &[(EmotionBucket, &[&str], &str)] = &[
            (
                EmotionBucket::Ominous,
                &[
                    "slow heavy ominous awe and creeping suspense, deliberate weighted literary pacing with dramatic beats, grounded solemn tone",
                    "slow measured dark suspenseful narration, unhurried eerie gravity, deliberate pauses between phrases",
                    "quiet ominous dread, slow weighty articulation, somber dramatic stillness",
                ],
                EmotionBucket::Ominous.french_anchor_sentence(),
            ),
            (
                EmotionBucket::Tense,
                &[
                    "tense focused dramatic storytelling, alert medium-brisk pace, heightened suspense without rushing",
                    "gripping dramatic urgency, clear energetic articulation, taut focused pitch",
                    "alert tense French narration, firm forward momentum and suspenseful edge",
                ],
                EmotionBucket::Tense.french_anchor_sentence(),
            ),
            (
                EmotionBucket::Fear,
                &[
                    "raw visceral panic and absolute terror, breathless gasping pauses between urgent shaken bursts, voice trembling higher in shock",
                    "terrified breathless alarm, panicked frantic bursts with sharp frightened inhalations, noticeably higher tense fearful pitch",
                    "overwhelmed by sudden horror and dread, frantic shaky urgent voice with frightened pauses and elevated alarmed pitch",
                    "intense genuine fear and shock, desperate urgent trembling voice pitched higher in alarm",
                ],
                EmotionBucket::Fear.french_anchor_sentence(),
            ),
            (
                EmotionBucket::Whisper,
                &[
                    "soft hushed intimate whisper close to microphone, gentle measured speaking pace",
                    "quiet urgent close-mic whisper, breathy hushed articulation, steady cadence",
                ],
                EmotionBucket::Whisper.french_anchor_sentence(),
            ),
            (
                EmotionBucket::Warm,
                &[
                    "warm animated relieved conversational French, natural lively moderate pace",
                    "friendly warm reassuring storytelling voice, relaxed expressive tempo",
                ],
                EmotionBucket::Warm.french_anchor_sentence(),
            ),
            (
                EmotionBucket::Sad,
                &[
                    "somber, heavy, reflective French literary narration, quiet melancholic weight, unhurried steady cadence",
                    "melancholic grave storytelling voice, subdued quiet sadness, measured literary tempo",
                    "weary somber French audiobook narration, gentle solemn gravity",
                ],
                EmotionBucket::Sad.french_anchor_sentence(),
            ),
        ];

        for &(emo, tags, text) in emo_specs {
            let wav_path = out_dir.join(format!("{}.wav", emo.as_str()));
            if resume
                && wav_path.exists()
                && fs::metadata(&wav_path)
                    .map(|m| m.len() > 44)
                    .unwrap_or(false)
            {
                let ac = measure_anchor_wav(&wav_path, text)?;
                let val = validate_anchor_against_neutral(emo, &ac, &neutral_ac);
                println!(
                    "  [Anchor {:<7}] CACHED art={:.1} car/s ({:.2}x, pause={:.0}%) F0={:.1}Hz ({:+.1}st) {}",
                    emo.as_str(),
                    ac.art_chars_per_sec,
                    val.rate_ratio_vs_neutral,
                    ac.pause_ratio * 100.0,
                    ac.median_f0_hz.unwrap_or(0.0),
                    val.pitch_delta_st.unwrap_or(0.0),
                    if val.passed { "PASS" } else { "WARN" }
                );
                results.push((emo, wav_path, text.to_string()));
                continue;
            }

            let target_db = if emo == EmotionBucket::Whisper {
                -23.0
            } else if emo == EmotionBucket::Fear {
                -18.8
            } else {
                -20.0
            };
            let mut best: Option<(AudioBuffer, AnchorAcoustics, f32, f64, bool)> = None;
            let mut feedback = String::new();
            for (attempt, base_tag) in tags.iter().enumerate() {
                let tag = if feedback.is_empty() {
                    (*base_tag).to_string()
                } else {
                    format!("{base_tag}, {feedback}")
                };
                let (raw, wms) = self.synthesize_raw_text(&format!("[{tag}] {text}"))?;
                let trimmed = trim_silence(&raw.samples, raw.sample_rate, -42.0, 35);
                let mut mastered = normalize_rms_db(&trimmed, target_db, -1.0);
                apply_edge_fades(&mut mastered, raw.sample_rate, 6);
                let ac = measure_anchor_acoustics(&mastered, raw.sample_rate, text);
                let val = validate_anchor_against_neutral(emo, &ac, &neutral_ac);
                let pen = envelope_penalty(&val);
                let buf = AudioBuffer::new(mastered, raw.sample_rate);
                if val.passed {
                    best = Some((buf, ac, 0.0, wms, true));
                    break;
                }
                tracing::warn!(
                    "Anchor {} calibration retry {}/{}: {:?}",
                    emo.as_str(),
                    attempt + 1,
                    tags.len(),
                    val.issues
                );
                let mut hints = Vec::new();
                if emo == EmotionBucket::Ominous {
                    if val.rate_ratio_vs_neutral > 0.98 {
                        hints.push("speak noticeably slower with heavy deliberate pauses");
                    }
                    if let Some(st) = val.pitch_delta_st {
                        if st > 1.2 {
                            hints.push("keep voice somber and grounded");
                        }
                    }
                } else if emo == EmotionBucket::Fear {
                    if val.rate_ratio_vs_neutral < 1.06 {
                        hints.push("articulate each panicked burst faster and more frantically while keeping breathless gasps");
                    }
                    if let Some(st) = val.pitch_delta_st {
                        if st < 2.0 {
                            hints.push("raise vocal pitch clearly higher with strained trembling panic and shock");
                        }
                    }
                } else {
                    if val.rate_ratio_vs_neutral < 0.94 {
                        hints.push("articulate slightly crisper and steadier");
                    } else if val.rate_ratio_vs_neutral > 1.20 {
                        hints.push("articulate slightly calmer and less rushed");
                    }
                    if let Some(st) = val.pitch_delta_st {
                        if st < 0.2 && emo != EmotionBucket::Whisper {
                            hints.push("keep bright alert vocal energy without dropping pitch");
                        } else if st > 3.0 {
                            hints.push("keep pitch grounded in natural chest voice");
                        }
                    }
                }
                feedback = hints.join(", ");
                if best.as_ref().is_none_or(|(_, _, bp, _, _)| pen < *bp) {
                    best = Some((buf, ac, pen, wms, false));
                }
            }
            let (buf, ac, _, wms, passed) = best.expect("at least 1 prompt");
            let val = validate_anchor_against_neutral(emo, &ac, &neutral_ac);
            buf.save(&wav_path)?;
            println!(
                "  [Anchor {:<7}] {:>5.2}s | art={:>5.1} car/s ({:.2}x, pause={:>2.0}%) | F0={:>5.1}Hz ({:+.1}st) | {} ({:.0}ms)",
                emo.as_str(),
                ac.speech_duration_secs,
                ac.art_chars_per_sec,
                val.rate_ratio_vs_neutral,
                ac.pause_ratio * 100.0,
                ac.median_f0_hz.unwrap_or(0.0),
                val.pitch_delta_st.unwrap_or(0.0),
                if passed { "PASS" } else { "BEST" },
                wms
            );
            results.push((emo, wav_path, text.to_string()));
        }

        Ok(results)
    }

    /// Synthesize a single clean clip using an explicit Gemini prebuilt voice name (e.g. `"Charon"`,
    /// `"Enceladus"`, `"Puck"`, `"Kore"`) or persistent custom voice ID (`"voice_..."`).
    pub fn synthesize_voice_clip(
        &self,
        voice_name: &str,
        text: &str,
    ) -> Result<(AudioBuffer, f64)> {
        self.synthesize_raw_text_with_voice(voice_name, text)
    }

    /// Create a persistent prompted custom voice via Gemini `POST /v1beta/voices`
    /// (`voice.type = "prompted"`, `store = true`, `language_code = "fr-FR"`), returning its
    /// reusable `"voice_..."` ID for bespoke age/timbre casting (e.g. elderly cracked voices).
    pub fn create_prompted_voice(
        &self,
        display_name: &str,
        gender: &str,
        description: &str,
        base_voice: Option<&str>,
    ) -> Result<String> {
        let url = "https://generativelanguage.googleapis.com/v1beta/voices";
        let mut prompted = json!({ "input": description });
        if let Some(bv) = base_voice {
            if !bv.trim().is_empty() {
                prompted["base_voice"] = json!(bv);
            }
        }
        let body = json!({
            "store": true,
            "voice": {
                "model": self.model,
                "type": "prompted",
                "display_name": display_name,
                "gender": gender,
                "language_code": "fr-FR",
                "prompted": prompted
            }
        });

        let mut resp_opt = None;
        for attempt in 0..3u32 {
            match self
                .agent
                .post(url)
                .set("x-goog-api-key", &self.api_key)
                .set("Content-Type", "application/json")
                .send_json(body.clone())
            {
                Ok(r) => {
                    resp_opt = Some(r);
                    break;
                }
                Err(ureq::Error::Status(429, r)) if attempt < 2 => {
                    let _ = r.into_string();
                    std::thread::sleep(Duration::from_secs(12 + attempt as u64 * 8));
                }
                Err(ureq::Error::Status(code, r)) => {
                    let msg = r.into_string().unwrap_or_default();
                    anyhow::bail!("Gemini /v1beta/voices HTTP {code}: {msg}");
                }
                Err(other) => {
                    anyhow::bail!("Gemini /v1beta/voices transport error: {other}");
                }
            }
        }
        let resp = resp_opt.context("Gemini /v1beta/voices exhausted retries")?;
        let raw: Value = resp
            .into_json()
            .context("Failed to decode Gemini /v1beta/voices JSON response")?;
        let voice_id = raw["name"]
            .as_str()
            .or_else(|| raw["voice"]["id"].as_str())
            .or_else(|| raw["voice"]["name"].as_str())
            .or_else(|| raw["id"].as_str())
            .with_context(|| format!("Missing voice ID in /v1beta/voices response: {raw}"))?;
        Ok(voice_id.to_string())
    }

    fn synthesize_raw_text(&self, text: &str) -> Result<(AudioBuffer, f64)> {
        self.synthesize_raw_text_with_voice(&self.voice_name, text)
    }

    fn synthesize_raw_text_with_voice(
        &self,
        voice_name: &str,
        text: &str,
    ) -> Result<(AudioBuffer, f64)> {
        let t0 = Instant::now();
        let url = format!(
            "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent",
            self.model
        );
        let voice_config = if voice_name.starts_with("voice_") {
            json!({ "voice": voice_name })
        } else {
            json!({
                "prebuiltVoiceConfig": {
                    "voiceName": voice_name
                }
            })
        };
        let body = json!({
            "contents": [
                {
                    "role": "user",
                    "parts": [{ "text": text }]
                }
            ],
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {
                    "voiceConfig": voice_config,
                    "languageCode": "fr-FR"
                }
            }
        });

        let mut resp_opt = None;
        for attempt in 0..4u32 {
            match self
                .agent
                .post(&url)
                .set("x-goog-api-key", &self.api_key)
                .set("Content-Type", "application/json")
                .send_json(body.clone())
            {
                Ok(r) => {
                    resp_opt = Some(r);
                    break;
                }
                Err(ureq::Error::Status(429, r)) if attempt < 3 => {
                    let _ = r.into_string();
                    let wait_s = 15 + attempt as u64 * 10;
                    tracing::warn!(
                        "Gemini TTS HTTP 429 rate-limit (attempt {}), sleeping {}s...",
                        attempt + 1,
                        wait_s
                    );
                    std::thread::sleep(Duration::from_secs(wait_s));
                }
                Err(ureq::Error::Status(code, r)) => {
                    let msg = r.into_string().unwrap_or_default();
                    anyhow::bail!("Gemini TTS HTTP {code} ({}): {msg}", self.model);
                }
                Err(other) => {
                    anyhow::bail!("Gemini TTS transport error: {other}");
                }
            }
        }
        let resp = resp_opt.context("Gemini TTS exhausted retries")?;

        let raw: Value = resp
            .into_json()
            .context("Failed to decode Gemini TTS JSON response")?;
        let part = &raw["candidates"][0]["content"]["parts"][0]["inlineData"];
        let b64 = part["data"]
            .as_str()
            .with_context(|| format!("Missing inlineData.data in Gemini TTS response: {raw}"))?;
        let mime = part["mimeType"].as_str().unwrap_or("audio/L16;rate=24000");

        let bytes = base64::engine::general_purpose::STANDARD
            .decode(b64)
            .context("Failed to base64-decode Gemini TTS audio")?;

        let buf = decode_gemini_audio_bytes(&bytes, mime)?;
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok((buf, wall_ms))
    }

    /// Render all fused single-narrator blocks through Gemini TTS with per-block WAV caching
    /// and identical mastering/pause assembly to Engines A and B.
    pub fn render_blocks(
        &self,
        blocks: &[SingleNarratorBlock],
        out_dir: &Path,
        out_wav_name: &str,
        resume: bool,
    ) -> Result<ChapterRenderManifest> {
        let t_total = Instant::now();
        let clips_dir = out_dir.join("blocks_c");
        fs::create_dir_all(&clips_dir)?;

        let mut stitched_samples: Vec<f32> = Vec::new();
        let mut entries: Vec<RenderedNodeEntry> = Vec::with_capacity(blocks.len());
        let mut sample_rate = 24_000u32;
        let mut cached_reused = 0usize;
        let mut live_wall_secs = 0.0f64;
        let mut live_audio_secs = 0.0f64;

        for (idx, blk) in blocks.iter().enumerate() {
            let clip_wav = clips_dir.join(format!("block_{:04}.wav", blk.block_id));
            let (raw_audio, cached, wall_ms, cue) = if resume
                && clip_wav.exists()
                && fs::metadata(&clip_wav)
                    .map(|m| m.len() > 44)
                    .unwrap_or(false)
            {
                cached_reused += 1;
                (
                    AudioBuffer::load(&clip_wav)?,
                    true,
                    0.0,
                    "cached".to_string(),
                )
            } else {
                let (buf, style, wms) = self.synthesize_block(blk)?;
                buf.save(&clip_wav)?;
                live_wall_secs += wms / 1000.0;
                live_audio_secs += buf.duration() as f64;
                (buf, false, wms, style)
            };

            sample_rate = raw_audio.sample_rate;
            let pre_zeros = ((sample_rate as u64 * blk.pause_before_ms as u64) / 1000) as usize;
            stitched_samples.resize(stitched_samples.len() + pre_zeros, 0.0);
            let timeline_start_ms =
                ((stitched_samples.len() as u64) * 1000) / (sample_rate as u64).max(1);

            let trimmed = trim_silence(&raw_audio.samples, sample_rate, -42.0, 35);
            let mut mastered = normalize_rms_db(&trimmed, blk.target_rms_db, -1.0);
            apply_edge_fades(&mut mastered, sample_rate, 8);
            let dur_secs = mastered.len() as f64 / sample_rate as f64;
            stitched_samples.extend_from_slice(&mastered);

            let timeline_end_ms =
                ((stitched_samples.len() as u64) * 1000) / (sample_rate as u64).max(1);
            let post_zeros = ((sample_rate as u64 * blk.pause_after_ms as u64) / 1000) as usize;
            stitched_samples.resize(stitched_samples.len() + post_zeros, 0.0);

            let rtf = if dur_secs > 1e-6 && !cached {
                (wall_ms / 1000.0) / dur_secs
            } else {
                0.0
            };

            println!(
                "  [C {:02}/{:02}] B{:02} {:<7} ({:.2}) | {:>5.2}s | {} | {}",
                idx + 1,
                blocks.len(),
                blk.block_id,
                blk.emotion.as_str(),
                blk.intensity,
                dur_secs,
                if cached {
                    "CACHED   ".to_string()
                } else {
                    format!("RTF={rtf:.2} ({wall_ms:.0}ms)")
                },
                blk.text.chars().take(55).collect::<String>()
            );

            entries.push(RenderedNodeEntry {
                node_id: blk.block_id,
                paragraph_id: blk.paragraph_id,
                speaker_id: format!("gemini:{}", self.voice_name),
                segment_kind: if blk.has_dialogue {
                    SegmentKind::Dialogue
                } else {
                    SegmentKind::Narration
                },
                emotion: blk.emotion,
                pacing: blk.pacing,
                sanitized_text: blk.text.clone(),
                instruct: cue,
                wav_path: clip_wav,
                cached,
                attempts: if cached { 0 } else { 1 },
                duration_secs: dur_secs,
                wall_ms,
                rtf,
                timeline_start_ms,
                timeline_end_ms,
                pause_before_ms: blk.pause_before_ms,
                pause_after_ms: blk.pause_after_ms,
            });
        }

        let out_wav = out_dir.join(out_wav_name);
        let final_buf = AudioBuffer::new(stitched_samples, sample_rate);
        final_buf.save(&out_wav)?;

        let manifest = ChapterRenderManifest {
            output_wav: out_wav,
            sample_rate,
            total_nodes_rendered: entries.len(),
            cached_nodes_reused: cached_reused,
            total_audio_secs: final_buf.duration() as f64,
            total_render_wall_secs: t_total.elapsed().as_secs_f64(),
            mean_live_rtf: if live_audio_secs > 1e-6 {
                live_wall_secs / live_audio_secs
            } else {
                0.0
            },
            nodes: entries,
        };
        fs::write(
            out_dir.join("manifest_C_gemini_tts.json"),
            serde_json::to_string_pretty(&manifest)?,
        )?;
        Ok(manifest)
    }
}

fn format_gemini_styled_text(blk: &SingleNarratorBlock, base_tag: &str) -> String {
    if let Some(ref aside) = blk.parenthetical_aside {
        let dash_pat = format!(" — {aside} — ");
        if blk.text.contains(&dash_pat) {
            return blk.text.replace(
                &dash_pat,
                &format!(
                    " — [lower pitch, slightly faster, understated parenthetical aside] {aside} [return to {base_tag}] — "
                ),
            );
        }
        let paren_pat = format!("({aside})");
        if blk.text.contains(&paren_pat) {
            return blk.text.replace(
                &paren_pat,
                &format!(
                    "([lower pitch, slightly faster, understated parenthetical aside] {aside} [return to {base_tag}])"
                ),
            );
        }
    }
    blk.text.clone()
}

fn english_bracket_tag(blk: &SingleNarratorBlock) -> String {
    let emo = match blk.emotion {
        EmotionBucket::Neutral => {
            if blk.has_dialogue {
                "calm, casual, nonchalant everyday tone"
            } else {
                "calm literary narration"
            }
        }
        EmotionBucket::Ominous => "slow heavy ominous awe and suspense, weighted pauses",
        EmotionBucket::Tense => "tense, dramatic, focused urgency",
        EmotionBucket::Fear => {
            if blk.en_f0_p90_st >= 10.0 || blk.intensity >= 0.88 {
                "raw breathless terror, panicked gasps, heightened trembling shock"
            } else {
                "breathless, out of breath, urgent anxious alarm"
            }
        }
        EmotionBucket::Anger => "angry, forceful, intense",
        EmotionBucket::Whisper => "soft, hushed whisper",
        EmotionBucket::Warm => "warm, casual, mildly amused",
        EmotionBucket::Sad => "somber, heavy, grave",
        EmotionBucket::Ironic => "dry, ironic",
        EmotionBucket::Cold => "cold, detached",
    };
    let pace = if blk.en_art_rate_ratio <= 0.88 {
        "very slow deliberate pace"
    } else if blk.en_art_rate_ratio <= 0.95 {
        "measured unhurried pace"
    } else if blk.en_art_rate_ratio >= 1.12 {
        "brisk urgent pace"
    } else {
        match blk.pacing {
            Pacing::Slow => "slow deliberate pace",
            Pacing::Normal => "steady natural pace",
            Pacing::Fast => "brisk pace",
            Pacing::Urgent => "hurried urgent pace",
        }
    };
    let incise_note = if blk.has_attribution {
        ", keep attribution tag quick and understated"
    } else {
        ""
    };
    let energy = if blk.en_z_rms >= 1.2 {
        ", projected forceful volume"
    } else if blk.en_z_rms <= -0.8 {
        ", quieter restrained volume"
    } else {
        ""
    };
    let char_prefix = match blk.character_vocal_cue {
        Some(ref cue) => format!("{cue}; "),
        None => String::new(),
    };
    format!("{char_prefix}{emo}, {pace}{incise_note}{energy}")
}

fn decode_gemini_audio_bytes(bytes: &[u8], mime: &str) -> Result<AudioBuffer> {
    // Gemini 3.8 TTS returns a standard RIFF WAV container (`audio/wav`); Gemini 2.5 TTS returns raw L16 PCM.
    if bytes.len() >= 44 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        let sample_rate = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
        // Find `data` chunk cleanly (handles optional extra chunks before `data`)
        let mut pos = 12usize;
        while pos + 8 <= bytes.len() {
            let chunk_id = &bytes[pos..pos + 4];
            let chunk_sz = u32::from_le_bytes([
                bytes[pos + 4],
                bytes[pos + 5],
                bytes[pos + 6],
                bytes[pos + 7],
            ]) as usize;
            let data_start = pos + 8;
            if chunk_id == b"data" {
                let data_end = (data_start + chunk_sz).min(bytes.len());
                let samples: Vec<f32> = bytes[data_start..data_end]
                    .chunks_exact(2)
                    .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
                    .collect();
                return Ok(AudioBuffer::new(samples, sample_rate.max(8_000)));
            }
            pos = data_start.saturating_add(chunk_sz + (chunk_sz & 1));
        }
        anyhow::bail!("RIFF WAV payload missing data chunk");
    }

    let sample_rate = parse_rate_from_mime(mime).unwrap_or(24_000);
    let samples: Vec<f32> = bytes
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
        .collect();
    Ok(AudioBuffer::new(samples, sample_rate))
}

fn parse_rate_from_mime(mime: &str) -> Option<u32> {
    for part in mime.split(';') {
        let p = part.trim();
        if let Some(val) = p.strip_prefix("rate=") {
            if let Ok(r) = val.parse::<u32>() {
                return Some(r);
            }
        }
    }
    None
}
