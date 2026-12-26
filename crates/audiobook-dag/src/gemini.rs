//! Surgical pure-Rust Gemini Layer-C dialogue annotator (structured JSON output via `ureq`).
//!
//! Feeds ONLY dialogue scenes (~20% of a novel, with <=3 surrounding narration sentences as
//! read-only scene context) plus a persistent cross-chapter `CharacterLedger` so Gemini resolves:
//! 1. Canonical character entities (including unnamed literary roles like `the curate`,
//!    `the artilleryman`, `my brother`, `my wife`, `protagonist`),
//! 2. Exact `speaker_id`, `addressee_id`, `segment_kind`, `emotion`, `intensity`, and `pacing_note`,
//! 3. One-shot French `Qwen3-TTS VoiceDesign` casting prompt per newly discovered character.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use audiobook_tts::SegmentKind;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::character_sheet::{CharacterSheet, MinedCharacterEvidence};
use crate::schema::ChapterDag;

/// Persistent cross-chapter character entry maintained across a full novel.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LedgerCharacter {
    pub id: String,
    pub canonical_name: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    pub gender: String,
    pub role_summary: String,
    pub voice_design_fr: String,
}

/// One dialogue/monologue node attribution returned by Gemini.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeminiNodeAttribution {
    pub node_id: usize,
    pub speaker_id: String,
    #[serde(default)]
    pub addressee_id: Option<String>,
    pub segment_kind: String,
    pub emotion: String,
    pub intensity: f32,
    #[serde(default)]
    pub pacing_note: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GeminiUsage {
    pub prompt_tokens: u64,
    pub output_tokens: u64,
    pub thoughts_tokens: u64,
    pub total_tokens: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeminiChapterReport {
    pub chapter: String,
    pub model: String,
    pub total_chapter_nodes: usize,
    pub target_dialogue_nodes: usize,
    pub context_nodes_sent: usize,
    pub api_calls: usize,
    pub elapsed_ms: f64,
    pub usage: GeminiUsage,
    pub new_or_updated_characters: Vec<LedgerCharacter>,
    pub attributions: Vec<GeminiNodeAttribution>,
}

/// Persistent character ledger shared across chapters of a book.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CharacterLedger {
    pub characters: BTreeMap<String, LedgerCharacter>,
}

impl CharacterLedger {
    pub fn merge(&mut self, incoming: &[LedgerCharacter]) {
        for ch in incoming {
            let key = ch.id.trim().to_ascii_lowercase();
            if key.is_empty() || key == "narrator" {
                continue;
            }
            if let Some(existing) = self.characters.get_mut(&key) {
                for alias in &ch.aliases {
                    if !existing
                        .aliases
                        .iter()
                        .any(|a| a.eq_ignore_ascii_case(alias))
                    {
                        existing.aliases.push(alias.clone());
                    }
                }
                if existing.voice_design_fr.is_empty() && !ch.voice_design_fr.is_empty() {
                    existing.voice_design_fr = ch.voice_design_fr.clone();
                }
                if existing.role_summary.is_empty() && !ch.role_summary.is_empty() {
                    existing.role_summary = ch.role_summary.clone();
                }
            } else {
                let mut clean = ch.clone();
                clean.id = key.clone();
                self.characters.insert(key, clean);
            }
        }
    }
}

/// Load `GEMINI_API_KEY` from process environment or an `.env.local` file without ever logging it.
pub fn load_gemini_api_key(env_file: Option<&Path>) -> Result<String> {
    if let Ok(val) = std::env::var("GEMINI_API_KEY") {
        let trimmed = val.trim().trim_matches('"').trim_matches('\'').to_string();
        if !trimmed.is_empty() {
            return Ok(trimmed);
        }
    }
    let path = env_file.context("GEMINI_API_KEY not in environment and no --env-file provided")?;
    let content = std::fs::read_to_string(path)
        .with_context(|| format!("Failed to read env file {}", path.display()))?;
    for line in content.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(rest) = line.strip_prefix("GEMINI_API_KEY=") {
            let trimmed = rest.trim().trim_matches('"').trim_matches('\'').to_string();
            if !trimmed.is_empty() {
                return Ok(trimmed);
            }
        }
    }
    anyhow::bail!("GEMINI_API_KEY not found in {}", path.display())
}

/// Pure-Rust surgical Gemini client using `ureq` + Structured JSON output.
pub struct GeminiDialogueClient {
    api_key: String,
    model: String,
    thinking_budget: Option<i32>,
    agent: ureq::Agent,
}

impl GeminiDialogueClient {
    pub fn new(api_key: String, model: impl Into<String>, thinking_budget: Option<i32>) -> Self {
        let agent = ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_secs(20))
            .timeout_read(Duration::from_secs(180))
            .timeout_write(Duration::from_secs(30))
            .build();
        Self {
            api_key,
            model: model.into(),
            thinking_budget,
            agent,
        }
    }

    /// Annotate ONLY the dialogue/monologue scenes of one chapter (skipping pure narration!),
    /// optionally incorporating Layer-B `ModernBookNLP` speaker priors (`modern_hints`:
    /// `node_id -> "Ogilvy(0.75)"`) and measured `audiobook-prosody` acoustic cues, updating
    /// `ledger` in place with newly discovered characters and French `VoiceDesign` specs.
    pub fn annotate_chapter_dialogue(
        &self,
        chapter_label: &str,
        dag: &ChapterDag,
        ledger: &mut CharacterLedger,
        modern_hints: Option<&HashMap<usize, String>>,
    ) -> Result<GeminiChapterReport> {
        let t0 = Instant::now();
        let target_ids: Vec<usize> = dag
            .nodes
            .iter()
            .filter(|n| {
                matches!(
                    n.segment_kind,
                    SegmentKind::Dialogue
                        | SegmentKind::InternalMonologue
                        | SegmentKind::FreeIndirect
                )
            })
            .map(|n| n.node_id)
            .collect();

        if target_ids.is_empty() {
            return Ok(GeminiChapterReport {
                chapter: chapter_label.to_string(),
                model: self.model.clone(),
                total_chapter_nodes: dag.nodes.len(),
                target_dialogue_nodes: 0,
                context_nodes_sent: 0,
                api_calls: 0,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                usage: GeminiUsage::default(),
                new_or_updated_characters: Vec::new(),
                attributions: Vec::new(),
            });
        }

        // Build compact dialogue-only scene windows (<=3 narration nodes before, <=1 after),
        // enriched with Layer-B ModernBookNLP speaker hints & Layer-A prosody telemetry.
        let (scene_lines, context_nodes_sent) = build_dialogue_context_lines(dag, modern_hints);

        // Chunk large dialogue-heavy chapters (>90 target nodes) into 2-3 chunks so structured
        // JSON output stays well within token limits and ultra-accurate.
        let chunks = chunk_scene_blocks(&scene_lines, 80);

        let mut total_usage = GeminiUsage::default();
        let mut all_chars: Vec<LedgerCharacter> = Vec::new();
        let mut all_attrs: Vec<GeminiNodeAttribution> = Vec::new();
        let mut api_calls = 0usize;

        for (c_idx, chunk_text) in chunks.iter().enumerate() {
            let prompt = build_prompt(chapter_label, c_idx + 1, chunks.len(), ledger, chunk_text);
            let (parsed, usage) = self.call_structured(&prompt)?;
            api_calls += 1;

            total_usage.prompt_tokens += usage.prompt_tokens;
            total_usage.output_tokens += usage.output_tokens;
            total_usage.thoughts_tokens += usage.thoughts_tokens;
            total_usage.total_tokens += usage.total_tokens;

            ledger.merge(&parsed.characters);
            all_chars.extend(parsed.characters);
            all_attrs.extend(parsed.attributions);
        }

        Ok(GeminiChapterReport {
            chapter: chapter_label.to_string(),
            model: self.model.clone(),
            total_chapter_nodes: dag.nodes.len(),
            target_dialogue_nodes: target_ids.len(),
            context_nodes_sent,
            api_calls,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            usage: total_usage,
            new_or_updated_characters: all_chars,
            attributions: all_attrs,
        })
    }

    /// Generic structured JSON generation call against the configured Gemini text model.
    pub fn generate_structured_json(
        &self,
        prompt: &str,
        schema: Value,
    ) -> Result<(Value, GeminiUsage)> {
        let url = format!(
            "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent",
            self.model
        );

        let mut gen_cfg = json!({
            "temperature": 0.15,
            "response_mime_type": "application/json",
            "response_schema": schema,
        });
        if let Some(budget) = self.thinking_budget {
            gen_cfg["thinkingConfig"] = json!({ "thinkingBudget": budget });
        }

        let body = json!({
            "contents": [
                {
                    "role": "user",
                    "parts": [{ "text": prompt }]
                }
            ],
            "generationConfig": gen_cfg,
        });

        let resp = self
            .agent
            .post(&url)
            .set("x-goog-api-key", &self.api_key)
            .set("Content-Type", "application/json")
            .send_json(body)
            .map_err(|e| match e {
                ureq::Error::Status(code, r) => {
                    let msg = r.into_string().unwrap_or_default();
                    anyhow::anyhow!("Gemini HTTP {code} for model {}: {msg}", self.model)
                }
                other => anyhow::anyhow!("Gemini transport error: {other}"),
            })?;

        let raw: Value = resp
            .into_json()
            .context("Failed to decode Gemini JSON response")?;
        let usage = extract_usage(&raw);
        let text = raw["candidates"][0]["content"]["parts"][0]["text"]
            .as_str()
            .with_context(|| format!("Missing candidate text in Gemini response: {raw}"))?;
        let parsed: Value = serde_json::from_str(text)
            .with_context(|| format!("Failed to parse Gemini JSON payload: {text}"))?;
        Ok((parsed, usage))
    }

    /// 1-shot grounded whole-book 4-layer CharacterSheet profiler fed ONLY with deterministically
    /// mined book evidence (zero full-book prompt cost, zero invented physical voice defects!).
    pub fn profile_book_character_sheets(
        &self,
        book_title: &str,
        evidence: &[MinedCharacterEvidence],
    ) -> Result<(Vec<CharacterSheet>, GeminiUsage)> {
        let ev_json = serde_json::to_string_pretty(evidence)?;
        let prompt = format!(
            "You are a senior audiobook casting director building a 4-layer Character Sheet bible \
for the novel \"{book_title}\" for a SINGLE French audiobook narrator.\n\
STRICT RULES:\n\
1. Layer 1 (`anatomy`): ONLY put physical voice defects (`physical_speech_traits`) or accents (`accent_or_sociolect`) \
that are EXPLICITLY supported by the mined evidence quotes below. Leave empty/null if not evidenced. NEVER invent accents or defects.\n\
   CRITICAL GRAMMATICAL OWNERSHIP CHECK: Verify that character X IS THE OWNER of that voice/trait in the quote — \
NEVER attribute another speaker's voice to X when X is only the listener/observer \
(e.g. 'Sa voix était rauque et puissante, si bien que mon frère put l'entendre' describes another man's voice, NOT 'mon frère'!).\n\
   Set `apply_to_internal_monologue` to false unless a defect explicitly persists in thought (Glokta rule).\n\
2. Layer 2 (`temperament.primary`): ONLY durable long-term personality dispositions \
(`choleric`, `biting_gruff`, `malicious`, `affable`, `phlegmatic`, `stoic`, `jovial`, `austere`, `sly`, `earnest`, `docile`, `neutral`). \
NEVER put transient local states like nervous/ironic/analytical here.\n\
3. Layer 3 (`arc_modifiers`): ONLY include an arc modifier if the mined evidence shows a genuine multi-chapter \
shift in how the character speaks (e.g., Curate collapsing into exhaustion/madness across chapters, or major timeline ageing). \
Leave `arc_modifiers` empty if no multi-chapter shift is evidenced.\n\
4. Merge any title/epithet roles (e.g., 'le commandant' -> 'Aldric') into the matching named character's `aliases` array whenever the evidence proves they are the same person, exclude non-speaking species/crowds, \
set `social_posture` (`commanding`, `menacing_calm`, `submissive_whiny`, `deferential`, `mocking`, `weary`, `neutral`) when clearly grounded in the character's hierarchy/dialogue, \
ignore French sound-effect idioms like 'bruit sourd'/'grincement sourd' (dull rumble, NOT deafness), \
and keep canonical `character_id` clean snake_case.\n\n\
5. `voice_design` (mutually-exclusive synthesis axes compiled deterministically to Chinese Qwen3-TTS VoiceDesign prompts): \
Pick EXACTLY ONE valid enum value per axis grounded in the evidence, maximizing DISTINCTNESS between co-occurring characters (never assign identical register+resonance+texture+cadence tuples to two different characters!). \
- `register`: `sub_bass`, `bass`, `baritone`, `midrange`, `contralto` (mature deep female), `high_light`, `shrill`. (Never give `sub_bass`/`bass` to females or whiny/shrill elderly characters!)\n\
- `primary_texture` & optional `secondary_texture`: `clean_smooth`, `smoky`, `gravelly`, `hoarse`, `cracked`, `vocal_fry`, `breathy`, `dry`, `guttural`, `impaired`. (Never combine `clean_smooth` with rough/gravelly textures!)\n\
- `resonance`: `chest`, `cavernous`, `warm_woody`, `nasal`, `throat_back`, `metallic`, `muffled`, `crystalline`, `balanced`.\n\
- `projection`: `booming`, `normal_studio`, `subdued`, `hushed`.\n\
- `melody`: `monotone`, `steady`, `melodic`, `quavering`, `sharp_angular`.\n\
- `cadence`: `unhurried`, `measured`, `brisk`.\n\
- `attitude`: `stoic`, `sardonic`, `cynical`, `icy`, `warm`, `submissive`, `commanding`, `eerie`.\n\
- `accent`: default `{{\"mode\": \"native_french\"}}`. Use `{{\"mode\": \"strong_override\", \"language\": \"Russian\"}}` (or `German`, `Italian`, `Spanish`, `Portuguese`, `Japanese`, `Korean`, `English`) or `{{\"mode\": \"regional_zh\", \"zh_tag\": \"苏格兰高地口音和强烈大舌颤音R\"}}` ONLY when explicitly evidenced by the text! NEVER invent an accent.\n\n\
MINED BOOK EVIDENCE:\n{ev_json}"
        );

        let schema = json!({
            "type": "OBJECT",
            "properties": {
                "characters": {
                    "type": "ARRAY",
                    "items": {
                        "type": "OBJECT",
                        "properties": {
                            "character_id": { "type": "STRING" },
                            "canonical_name": { "type": "STRING" },
                            "aliases": { "type": "ARRAY", "items": { "type": "STRING" } },
                            "social_role": { "type": "STRING", "nullable": true },
                            "social_posture": { "type": "STRING", "enum": ["neutral", "commanding", "menacing_calm", "submissive_whiny", "deferential", "mocking", "weary"] },
                            "anatomy": {
                                "type": "OBJECT",
                                "properties": {
                                    "gender": { "type": "STRING", "enum": ["unknown", "male", "female", "neutral_posthuman"] },
                                    "age_band": { "type": "STRING", "enum": ["child", "young_adult", "adult", "middle_aged", "elderly", "ageless", "unknown"] },
                                    "accent_or_sociolect": { "type": "STRING", "nullable": true },
                                    "physical_speech_traits": { "type": "ARRAY", "items": { "type": "STRING" } },
                                    "evidence_quotes": { "type": "ARRAY", "items": { "type": "STRING" } },
                                    "apply_to_internal_monologue": { "type": "BOOLEAN" }
                                },
                                "required": ["gender", "age_band", "physical_speech_traits", "evidence_quotes", "apply_to_internal_monologue"]
                            },
                            "temperament": {
                                "type": "OBJECT",
                                "properties": {
                                    "primary": { "type": "STRING", "enum": ["neutral", "choleric", "biting_gruff", "malicious", "affable", "phlegmatic", "stoic", "jovial", "austere", "sly", "earnest", "docile"] },
                                    "secondary_traits": { "type": "ARRAY", "items": { "type": "STRING" } }
                                },
                                "required": ["primary", "secondary_traits"]
                            },
                            "arc_modifiers": {
                                "type": "ARRAY",
                                "items": {
                                    "type": "OBJECT",
                                    "properties": {
                                        "start_chapter": { "type": "INTEGER" },
                                        "end_chapter": { "type": "INTEGER", "nullable": true },
                                        "temperament_override": { "type": "STRING", "nullable": true, "enum": ["neutral", "choleric", "biting_gruff", "malicious", "affable", "phlegmatic", "stoic", "jovial", "austere", "sly", "earnest", "docile"] },
                                        "condition": { "type": "STRING" },
                                        "delivery_shift": { "type": "STRING" }
                                    },
                                    "required": ["start_chapter", "condition", "delivery_shift"]
                                }
                            },
                            "voice_design": {
                                "type": "OBJECT",
                                "properties": {
                                    "register": { "type": "STRING", "enum": ["sub_bass", "bass", "baritone", "midrange", "contralto", "high_light", "shrill"] },
                                    "primary_texture": { "type": "STRING", "enum": ["clean_smooth", "smoky", "gravelly", "hoarse", "cracked", "vocal_fry", "breathy", "dry", "guttural", "impaired"] },
                                    "secondary_texture": { "type": "STRING", "nullable": true, "enum": ["clean_smooth", "smoky", "gravelly", "hoarse", "cracked", "vocal_fry", "breathy", "dry", "guttural", "impaired"] },
                                    "resonance": { "type": "STRING", "enum": ["chest", "cavernous", "warm_woody", "nasal", "throat_back", "metallic", "muffled", "crystalline", "balanced"] },
                                    "projection": { "type": "STRING", "enum": ["booming", "normal_studio", "subdued", "hushed"] },
                                    "melody": { "type": "STRING", "enum": ["monotone", "steady", "melodic", "quavering", "sharp_angular"] },
                                    "cadence": { "type": "STRING", "enum": ["unhurried", "measured", "brisk"] },
                                    "attitude": { "type": "STRING", "enum": ["stoic", "sardonic", "cynical", "icy", "warm", "submissive", "commanding", "eerie"] },
                                    "accent": {
                                        "type": "OBJECT",
                                        "properties": {
                                            "mode": { "type": "STRING", "enum": ["native_french", "strong_override", "regional_zh", "hybrid"] },
                                            "language": { "type": "STRING", "nullable": true },
                                            "zh_tag": { "type": "STRING", "nullable": true },
                                            "anchor_language": { "type": "STRING", "nullable": true },
                                            "target_language": { "type": "STRING", "nullable": true }
                                        },
                                        "required": ["mode"]
                                    }
                                },
                                "required": ["register", "primary_texture", "resonance", "projection", "melody", "cadence", "attitude", "accent"]
                            }
                        },
                        "required": ["character_id", "canonical_name", "aliases", "anatomy", "temperament", "arc_modifiers", "voice_design"]
                    }
                }
            },
            "required": ["characters"]
        });

        let (val, usage) = self.generate_structured_json(&prompt, schema)?;
        #[derive(Deserialize)]
        struct Resp {
            characters: Vec<CharacterSheet>,
        }
        let parsed: Resp = serde_json::from_value(val)
            .context("Failed to deserialize Gemini 4-layer CharacterSheet payload")?;
        Ok((parsed.characters, usage))
    }

    /// Infer directed interpersonal [`crate::character_sheet::CharacterRelation`] edges (`from_id -> to_id`)
    /// between already-profiled roster characters using chapter prose excerpts.
    pub fn infer_character_relations(
        &self,
        book_title: &str,
        characters: &[CharacterSheet],
        prose_excerpt: &str,
    ) -> Result<(Vec<crate::character_sheet::CharacterRelation>, GeminiUsage)> {
        if characters.len() < 2 {
            return Ok((Vec::new(), GeminiUsage::default()));
        }
        let roster: Vec<serde_json::Value> = characters
            .iter()
            .map(|c| {
                json!({
                    "character_id": c.character_id,
                    "canonical_name": c.canonical_name,
                    "aliases": c.aliases,
                    "social_role": c.social_role,
                    "social_posture": c.social_posture,
                })
            })
            .collect();
        let roster_json = serde_json::to_string_pretty(&roster)?;
        // Cap prompt prose cleanly to keep token spend bounded.
        let excerpt: String = prose_excerpt.chars().take(18_000).collect();
        let prompt = format!(
            "You are building the directed Character Relationship Graph for the French audiobook \"{book_title}\".\n\
Use ONLY the roster IDs below and ground every edge in the provided prose. Do not invent self-edges.\n\
Valid `kind` values (directed from `from_id` speaking TO `to_id`):\n\
- `affinity`: warm, friendly, trusting, protective\n\
- `intimacy`: tender, close, confiding, affectionate/softened tone toward `to_id`\n\
- `rivalry`: hostile, competitive friction, bickering, open shouting clash\n\
- `contempt`: open disgust, insults, verbal disdain, hatred\n\
- `hierarchy`: `from_id` defers to superior/boss/lord `to_id`\n\
- `mentor`: guiding, instructing, steadying elder toward junior `to_id`\n\
Keep `intensity` in [0.35, 1.0]. Include a short factual `note` citing the relationship dynamic.\n\n\
ROSTER:\n{roster_json}\n\n\
PROSE EXCERPT:\n{excerpt}"
        );
        let schema = json!({
            "type": "OBJECT",
            "properties": {
                "relations": {
                    "type": "ARRAY",
                    "items": {
                        "type": "OBJECT",
                        "properties": {
                            "from_id": { "type": "STRING" },
                            "to_id": { "type": "STRING" },
                            "kind": { "type": "STRING", "enum": ["affinity", "rivalry", "hierarchy", "intimacy", "contempt", "mentor"] },
                            "intensity": { "type": "NUMBER" },
                            "note": { "type": "STRING", "nullable": true }
                        },
                        "required": ["from_id", "to_id", "kind", "intensity"]
                    }
                }
            },
            "required": ["relations"]
        });
        let (val, usage) = self.generate_structured_json(&prompt, schema)?;
        #[derive(Deserialize)]
        struct RelResp {
            relations: Vec<crate::character_sheet::CharacterRelation>,
        }
        let parsed: RelResp = serde_json::from_value(val)
            .context("Failed to deserialize Gemini CharacterRelation graph payload")?;
        let valid_ids: std::collections::HashSet<String> = characters
            .iter()
            .map(|c| c.character_id.to_lowercase())
            .collect();
        let cleaned = parsed
            .relations
            .into_iter()
            .filter(|r| {
                let f = r.from_id.to_lowercase();
                let t = r.to_id.to_lowercase();
                f != t && valid_ids.contains(&f) && valid_ids.contains(&t)
            })
            .map(|mut r| {
                r.intensity = r.intensity.clamp(0.35, 1.0);
                r
            })
            .collect();
        Ok((cleaned, usage))
    }

    fn call_structured(&self, prompt: &str) -> Result<(GeminiParsedPayload, GeminiUsage)> {
        let url = format!(
            "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent",
            self.model
        );

        let mut gen_cfg = json!({
            "temperature": 0.1,
            "response_mime_type": "application/json",
            "response_schema": response_schema(),
        });
        if let Some(budget) = self.thinking_budget {
            gen_cfg["thinkingConfig"] = json!({ "thinkingBudget": budget });
        }

        let body = json!({
            "contents": [
                {
                    "role": "user",
                    "parts": [{ "text": prompt }]
                }
            ],
            "generationConfig": gen_cfg,
        });

        let resp = self
            .agent
            .post(&url)
            .set("x-goog-api-key", &self.api_key)
            .set("Content-Type", "application/json")
            .send_json(body)
            .map_err(|e| match e {
                ureq::Error::Status(code, r) => {
                    let msg = r.into_string().unwrap_or_default();
                    anyhow::anyhow!("Gemini HTTP {code} for model {}: {msg}", self.model)
                }
                other => anyhow::anyhow!("Gemini transport error: {other}"),
            })?;

        let raw: Value = resp
            .into_json()
            .context("Failed to decode Gemini JSON response")?;

        let usage = extract_usage(&raw);
        let text = raw["candidates"][0]["content"]["parts"][0]["text"]
            .as_str()
            .with_context(|| format!("Missing candidate text in Gemini response: {raw}"))?;

        let parsed: GeminiParsedPayload = serde_json::from_str(text)
            .with_context(|| format!("Failed to parse Gemini structured JSON payload: {text}"))?;

        Ok((parsed, usage))
    }
}

#[derive(Debug, Deserialize)]
struct GeminiParsedPayload {
    #[serde(default)]
    characters: Vec<LedgerCharacter>,
    #[serde(default)]
    attributions: Vec<GeminiNodeAttribution>,
}

fn extract_usage(raw: &Value) -> GeminiUsage {
    let u = &raw["usageMetadata"];
    GeminiUsage {
        prompt_tokens: u["promptTokenCount"].as_u64().unwrap_or(0),
        output_tokens: u["candidatesTokenCount"].as_u64().unwrap_or(0),
        thoughts_tokens: u["thoughtsTokenCount"].as_u64().unwrap_or(0),
        total_tokens: u["totalTokenCount"].as_u64().unwrap_or(0),
    }
}

fn response_schema() -> Value {
    json!({
        "type": "OBJECT",
        "properties": {
            "characters": {
                "type": "ARRAY",
                "description": "Newly introduced or updated speaking characters (NEVER include 'narrator'). Reuse existing snake_case IDs from the ledger.",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "id": { "type": "STRING", "description": "Stable snake_case ID, e.g. protagonist, ogilvy, henderson, curate, artilleryman, brother, wife, miss_elphinstone, woman_over_gate" },
                        "canonical_name": { "type": "STRING" },
                        "aliases": { "type": "ARRAY", "items": { "type": "STRING" } },
                        "gender": { "type": "STRING", "enum": ["male", "female", "unknown"] },
                        "role_summary": { "type": "STRING", "description": "Short 5-12 word personality/role description" },
                        "voice_design_fr": { "type": "STRING", "description": "Concise English Qwen3-TTS VoiceDesign instruction for a native French actor (age, timbre, register, zero English accent)" }
                    },
                    "required": ["id", "canonical_name", "aliases", "gender", "role_summary", "voice_design_fr"]
                }
            },
            "attributions": {
                "type": "ARRAY",
                "description": "EXACTLY one entry for every [TARGET] node_id listed in the excerpt.",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "node_id": { "type": "INTEGER" },
                        "speaker_id": { "type": "STRING", "description": "Canonical character ID from ledger/characters (use 'protagonist' for the 1st-person 'I'/'je' speaker; use 'narrator' ONLY if the line was misclassified narration)" },
                        "addressee_id": { "type": "STRING", "nullable": true },
                        "segment_kind": { "type": "STRING", "enum": ["dialogue", "internal_monologue", "free_indirect", "narration"] },
                        "emotion": { "type": "STRING", "enum": ["neutral", "fear", "tense", "anger", "sadness", "joy", "whisper", "warm", "ironic", "awe"] },
                        "intensity": { "type": "NUMBER" },
                        "pacing_note": { "type": "STRING", "nullable": true }
                    },
                    "required": ["node_id", "speaker_id", "segment_kind", "emotion", "intensity"]
                }
            }
        },
        "required": ["characters", "attributions"]
    })
}

/// Build compact dialogue-scene lines (marking `[TARGET]` for dialogue/monologue nodes and
/// `[CTX]` for <=3 surrounding narration/attribution nodes), attaching optional Layer-B
/// `ModernBookNLP` speaker priors and measured source-audiobook prosody cues.
fn build_dialogue_context_lines(
    dag: &ChapterDag,
    modern_hints: Option<&HashMap<usize, String>>,
) -> (Vec<(bool, String)>, usize) {
    let n = dag.nodes.len();
    let mut keep = vec![false; n];
    let mut is_target = vec![false; n];

    for (i, node) in dag.nodes.iter().enumerate() {
        let target = matches!(
            node.segment_kind,
            SegmentKind::Dialogue | SegmentKind::InternalMonologue | SegmentKind::FreeIndirect
        );
        if target {
            is_target[i] = true;
            keep[i] = true;
            // Include up to 3 preceding nodes and 1 following node for context + incises
            let start = i.saturating_sub(3);
            let end = (i + 1).min(n - 1);
            for slot in keep.iter_mut().take(end + 1).skip(start) {
                *slot = true;
            }
        } else if node.segment_kind == SegmentKind::Attribution {
            keep[i] = true;
        }
    }

    let mut lines = Vec::new();
    let mut ctx_count = 0usize;
    let mut prev_kept: Option<usize> = None;

    for (i, node) in dag.nodes.iter().enumerate() {
        if !keep[i] {
            continue;
        }
        if let Some(prev) = prev_kept {
            if i > prev + 1 {
                lines.push((
                    false,
                    format!("--- [skipped {} narration nodes] ---", i - prev - 1),
                ));
            }
        }
        prev_kept = Some(i);

        let tag = if is_target[i] {
            "[TARGET]"
        } else {
            ctx_count += 1;
            match node.segment_kind {
                SegmentKind::Attribution => "[INC]",
                _ => "[CTX]",
            }
        };

        let mut extra = String::new();
        if is_target[i] {
            if let Some(hint) = modern_hints.and_then(|m| m.get(&node.node_id)) {
                extra.push_str(&format!(" [MQ_HINT={hint}]"));
            }
            if let Some(ref p) = node.prosody {
                extra.push_str(&format!(
                    " [AUDIO: f0={:+.1}z rms={:+.1}z rate={:+.1}z energy={:?} pacing={:?}]",
                    p.z_f0, p.z_rms, p.z_rate, p.energy_hint, p.pacing_hint
                ));
            }
        }

        let line = format!(
            "{tag} id={} p={}{extra} FR: {} || EN: {}",
            node.node_id,
            node.paragraph_id,
            node.fr_text.replace('\n', " "),
            node.en_text.replace('\n', " ")
        );
        lines.push((is_target[i], line));
    }

    (lines, ctx_count)
}

fn chunk_scene_blocks(lines: &[(bool, String)], max_targets_per_chunk: usize) -> Vec<String> {
    let mut chunks = Vec::new();
    let mut cur: Vec<String> = Vec::new();
    let mut target_cnt = 0usize;

    for (is_tgt, line) in lines {
        if *is_tgt && target_cnt >= max_targets_per_chunk {
            chunks.push(cur.join("\n"));
            // Keep last 4 lines as read-only rolling [CTX] bridge (never re-emit [TARGET]!)
            let overlap: Vec<String> = cur
                .iter()
                .rev()
                .take(4)
                .rev()
                .map(|s| s.replacen("[TARGET]", "[CTX]", 1))
                .collect();
            cur = overlap;
            target_cnt = 0;
        }
        cur.push(line.clone());
        if *is_tgt {
            target_cnt += 1;
        }
    }
    if !cur.is_empty() {
        chunks.push(cur.join("\n"));
    }
    chunks
}

fn build_prompt(
    chapter_label: &str,
    chunk_num: usize,
    total_chunks: usize,
    ledger: &CharacterLedger,
    excerpt: &str,
) -> String {
    let ledger_json = if ledger.characters.is_empty() {
        "[]".to_string()
    } else {
        let list: Vec<&LedgerCharacter> = ledger.characters.values().collect();
        serde_json::to_string(&list).unwrap_or_else(|_| "[]".to_string())
    };

    format!(
        "You are an expert literary audiobook director annotating dialogue turns in an English+French parallel novel ({chapter_label}, part {chunk_num}/{total_chunks}).\n\
        RULES:\n\
        1. Produce EXACTLY ONE entry in `attributions` for every `[TARGET]` line (matching its integer `node_id`). Do NOT output entries for `[CTX]` or `[INC]` lines.\n\
        2. Use stable snake_case character IDs. ALWAYS reuse existing IDs from the Known Character Ledger below when the same character reappears.\n\
        3. When `[MQ_HINT=...]` is present, it comes from a full-chapter 2000-token neural quotation attribution model (`ModernBookNLP`). Treat it as a strong speaker prior, canonicalizing surface aliases (e.g. `a man` -> `artilleryman`, `the slender woman` -> `slender_lady`) and overriding only if clearly a non-person mention.\n\
        4. For the 1st-person narrator speaking in dialogue (`I said`, `demandai-je`, `dis-je`, `répondis-je`), ALWAYS use `speaker_id: \"protagonist\"`.\n\
        5. For unnamed recurring characters, create clean role IDs (e.g. `curate`, `artilleryman`, `brother`, `wife`, `woman_over_gate`, `slender_lady`, `cabman`, `soldier`, `men_crowd`). Never invent fake characters from places or exclamations.\n\
        6. If a `[TARGET]` line is actually misclassified narration (not spoken aloud), set `segment_kind: \"narration\"` and `speaker_id: \"narrator\"`.\n\
        7. For every NEW character added to `characters`, write `voice_design_fr`: a 1-sentence English voice casting prompt for Qwen3-TTS VoiceDesign that explicitly starts with \"Native Metropolitan French\" (from France, zero English or foreign accent), specifying age, gender, timbre, and vocal character.\n\
        8. When `[AUDIO: ...]` prosody telemetry from the English audiobook is present (z-scored pitch `f0`, loudness `rms`, speech rate), reconcile text + source audio to choose accurate `emotion`, `intensity` (0.35..0.95), and concise `pacing_note`.\n\n\
        KNOWN CHARACTER LEDGER:\n{ledger_json}\n\n\
        CHAPTER DIALOGUE EXCERPTS:\n{excerpt}"
    )
}
