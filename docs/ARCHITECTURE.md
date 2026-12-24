# Liseor — Technical Architecture

This document describes the internal architecture, crate boundaries, signal processing, arbitration logic, embedded Classic ML model, and synthesis mastering pipeline of **Liseor**.

---

## 1. Design Principles

1. **Triple-Source Ground Truth Over Guessing:** Text alone cannot tell whether a narrator whispered a threat or barked it in panic; audio alone cannot reliably translate French literary syntax. Liseor fuses **EN Ebook + FR Ebook + EN Audiobook** into a single structured representation before synthesizing a single sample.
2. **Zero-LLM-First, Surgical Escalation:** Deterministic parsers, acoustic DSP, embeddings, and small classic ML models handle >90% of structural work locally with zero API spend. Heavy neural or cloud models are strictly optional and scoped to ambiguous spans.
3. **Pure-Rust Runtime (`0 Python` at inference):** Every inference stage — prosody DSP, `LaBSE` alignment, narrative DAG, `BookCastBible`, `emotion2vec+` ONNX SER, Classic ML micro-pause injection, `Qwen3-TTS` Candle synthesis, and studio mastering — compiles into native Rust binaries.
4. **Sequential VRAM Discipline:** `liseor chapter` loads each GPU model inside an isolated stage scope and drops it before entering the next stage (and trims the CUDA stream-ordered memory pool in vendored `qwen3-tts-rs`) so peak VRAM never sums across stages.
5. **Single-Narrator Literary Realism:** Rather than jarring full-cast voice swaps between every line and attribution incise (*"cria-t-il"*), Liseor renders with **one locked narrator voice** modulated by emotion anchors, prosodic cadence, and minimal audible character contrast.

---

## 2. Crate Map & Data Flow

```text
External Stage 0: wav2vec2-rs (EN Ebook + EN Audio -> chXX_aligned.json)
                                   │
                                   ▼
┌────────────────────────────────────────────────────────────────────────┐
│ 1. audiobook-prosody                                                   │
│    - Word-level DSP: F0 (YIN-like), RMS dB, art_rate, pauses, tilt     │
│    - Chapter baseline (median + MAD) & z-scores                        │
│    - Mid-paragraph acoustic change-point detector                      │
│    - Rolling-median sustained F0 pitch-guard metric                    │
│    - Optional `ser-onnx` feature: emotion2vec+ Large ONNX classifier   │
│    Output: prosody.json (`ChapterProsodyReport`)                       │
└──────────────────────────────────┬─────────────────────────────────────┘
                                   ▼
┌────────────────────────────────────────────────────────────────────────┐
│ 2. audiobook-align                                                     │
│    - Sentence segmentation (EN & FR literary abbreviations aware)      │
│    - Candle multilingual embeddings (LaBSE / multilingual-e5)          │
│    - Vecalign/Bertalign-style DP bitext alignment (1:1, 1:2, 2:1...)   │
│    - Timestamp & prosody projection + mid-sentence change-point split  │
│    Output: triple.json (`TripleAlignmentReport`)                       │
└──────────────────────────────────┬─────────────────────────────────────┘
                                   ▼
┌────────────────────────────────────────────────────────────────────────┐
│ 3. audiobook-dag                                                       │
│    - Deterministic EN+FR dialogue, incise, monologue, FIS parser       │
│    - Optional ECAPA-TDNN audio voice clustering (Qwen3 speaker enc.)   │
│    - Optional Layer-B (ModernBookNLP) & Layer-C (Gemini) enrichment    │
│    - Whole-book 4-layer Character & Vocal Sheets (`BookCastBible`)     │
│    - 3-Source Valence x Arousal (+ Dominance) Emotion Arbitration      │
│    - Narratology tracker + anti-flicker smoothing + block fusion       │
│    - Embedded Pure-Rust Classic ML French Micro-Pause Predictor        │
│    - Unified CLI (`liseor`) + Cloud Gemini TTS reference client        │
│    Outputs: dag.json, cast_vocal_sheets.json, dag_arbitrated.json,     │
│             blocks.json                                                │
└──────────────────────────────────┬─────────────────────────────────────┘
                                   ▼
┌────────────────────────────────────────────────────────────────────────┐
│ 4. audiobook-tts (+ vendored vendor/qwen3-tts-rs)                      │
│    - Qwen3-TTS-12Hz-1.7B-Base ICL over calibrated emotion anchor bank  │
│    - Dual sustained-F0 pitch-spike QC & deterministic re-roll guard    │
│    - Pure-Rust Studio Mastering DSP (defizz LPF, soft expander, air)   │
│    Output: per-block WAV cache + studio-mastered chapter WAV           │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Core Subsystems

### 3.1 Acoustic Prosody & Change-Point Detection (`audiobook-prosody`)

- **Word-Level Features (`dsp.rs`):** For every aligned English word span `[start_ms, end_ms]`, computes RMS loudness (dBFS), voiced F0 median & P90 (Hz / semitones relative to chapter median), articulation rate (chars/s excluding internal silences), pre-word pause duration, internal pauses `>= 180 ms`, and spectral tilt.
- **Robust Normalization:** Uses chapter-wide **median and MAD** (Median Absolute Deviation) rather than mean/std so a single scream or quiet whisper never skews the chapter's z-score baseline.
- **Mid-Paragraph Change-Point Detection (`changepoint.rs`):** Sliding two-sided window (`window_words = 7`) detects sudden shifts in RMS, speaking rate, F0, or long pauses inside a single paragraph (e.g., calm description abruptly breaking into an accident/action beat) so long paragraphs split into distinct `DeliveryUnit`s.
- **Sustained-F0 Pitch Guard Metric (`segment_pitch_guard_metrics`):** Computes a 7-frame rolling median over voiced F0 contours (`max_sustained_f0_hz`) to detect multi-word robotic high-pitch glitches that slip beneath a long block's `p95` percentile while ignoring harmless single-frame consonant artifacts.
- **Optional Speech Emotion Recognition (`ser.rs`, feature `ser-onnx`):** Loads `emotion2vec_plus_large.onnx` via `ort` (CUDA/CPU), resamples each DAG node span to 16 kHz mono, and attaches 9-class posterior scores (`angry`, `disgusted`, `fearful`, `happy`, `neutral`, `other`, `sad`, `surprised`, `unknown`).

### 3.2 Triple-Source Bitext Alignment (`audiobook-align`)

- **Multilingual Encoder (`embedder.rs`):** Pure-Rust Candle implementation loading local `LaBSE` or `multilingual-e5` safetensors + `tokenizer.json`.
- **Dynamic Programming Alignment (`dp.rs`):** Aligns English and French sentence spans allowing 1:1, 1:2, 2:1, 1:3, and 3:1 literary translation beads using cosine similarity and length-ratio priors.
- **Projection (`triple.rs`):** Maps each French sentence bead to the exact English word index range `[start_word, end_word_exclusive]`, computes aggregated `SpanProsodySummary`, and splits French units when an acoustic change-point occurs mid-sentence.

### 3.3 Hierarchical Narrative DAG & 4-Layer Cast Bible (`audiobook-dag`)

- **Zero-LLM-First Parser (`parser.rs`, `characters.rs`):** Classifies every unit into `Narration`, `Dialogue`, `Attribution` (incise), `InternalMonologue`, or `FreeIndirectSpeech`, extracting explicit dialogue tags (EN & FR verbs of speech), turn-taking alternation, vocatives, and entity aliases.
- **Audio Voice Clustering (`voice_cluster.rs`):** Optionally mmaps only the ~45 MB `speaker_encoder.*` tensors from a local `Qwen3-TTS-*-Base` checkpoint to compute `ECAPA-TDNN` speaker embeddings on English dialogue spans and cluster recurring character voices.
- **Surgical Escalation (`enrich.rs`, `modern_qa.rs`, `gemini.rs`):** Unresolved dialogue nodes can optionally pass through Layer-B (`ModernBookNLP` `ModernBERT-large` T2000 span QA in Candle) and/or Layer-C (structured-JSON Gemini dialogue attribution with a persistent `CharacterLedger`).
- **4-Layer Whole-Book Character & Vocal Sheets (`character_sheet.rs`):**
  1. **Layer 1 — `PhysicalVocalAnatomy`:** Gender, age band, accent/sociolect, and persistent physical speech traits (*Glokta Rule*: anatomical vocal constraints apply to spoken `Dialogue` only unless `apply_to_internal_monologue` is enabled).
  2. **Layer 2 — `CoreTemperament` & `SocialPosture`:** Long-horizon personality baseline (`stoic`, `choleric`, `affable`, etc.) plus relational dominance/submission posture (`commanding`, `menacing_calm`, `submissive_whiny`, `deferential`, `mocking`, `weary`).
  3. **Layer 3 — `ArcModifier`:** Chapter-bounded transitional shifts (e.g., captivity, exhaustion, injury across chapters `[start_chapter..=end_chapter]`) altering delivery without replacing core voice identity.
  4. **Layer 4 — `LocalMentalState`:** Per-scene/per-node transient emotional state and rhetorical stance driven by the DAG & 3-source arbitrator.
  - Generic nominal incise discovery and syntactic apposition alias mining (`Name, the <role>` / `the <role> Name`) build the cast automatically without hardcoded book roles, compiled deterministically via the **Minimal Audible Contrast Rule** into `cast_vocal_sheets.json` with optional explicit overrides (`pitch_shift_override_st`, `pace_scale_override`, `rms_offset_override_db`, `anchor_bias`, custom ICL anchor WAV/text).

### 3.3.1 Hexagonal Review Ports & Liseor Studio (`review_port.rs`, `studio.rs`, `studio/`)

Editorial intelligence — whether deterministic (`0 LLM`), cloud/local LLM, headless JSON patches, or Human-in-the-Loop curation — targets one unified hexagonal boundary:

```text
  DeterministicReviewAdapter  ─┐
  GeminiReviewAdapter         ─┼──▶  CastReviewPort (Layers 1–3)     ──▶  BookCastBible
  FileReviewPatchAdapter      ─┤     ChapterReviewPort (Layer 4)     ──▶  ChapterDag
  Liseor Studio (HTTP + MUI)  ─┘     (shared validated mutations)    ──▶  SingleNarratorBlock preview
```

- **Domain Ports & Validated Mutations (`review_port.rs`):** `CastReviewPort` and `ChapterReviewPort` share invariant-preserving operations (`apply_cast_character_update`, `delete_cast_character`, `merge_characters`, `apply_node_patch`, `atomic_write_json`). Merging duplicate character entries consolidates aliases, quotes, and chapter arcs while rewriting all matching `speaker_id`, `addressee_id`, paragraph, scene, and edge references across the chapter DAG atomically. Every edit stamps `ReviewProvenance` (`deterministic` | `llm` | `human`).
- **Portable Patch Replay (`liseor apply-review`):** `FileReviewPatchAdapter` replays versionable `ReviewPatchFile` JSON bundles headlessly in CI or batch scripts without running the web UI or calling any LLM.
- **Local Studio HTTP Adapter & React/MUI UI (`studio.rs`, `studio/`):** Behind the default `studio` Cargo feature (`tiny_http`, synchronous, zero async runtime, zero VRAM by default), `liseor studio` serves both the REST API (`/api/session`, `/api/cast/*`, `/api/dag/node/*`, `/api/blocks/preview`, `/api/audio/slice`, `/api/audition`, `/api/audition/unload`, `/api/export-patch`) and the built `studio/dist/` React + TypeScript + Material UI bundle. Reviewers can inspect and tune all 4 layers, play aligned reference audio clips inline, toggle tonic-vowel word emphases, merge duplicates in one click, verify live compiled `SingleNarratorBlock`s, export portable patches, and optionally audition any character line or dialogue block live through **`AuditionPort` / `Qwen3AuditionAdapter`** (lazy-loaded on first click when `--base-model-dir` and `--anchors-dir` are provided, with one-click GPU VRAM release).

### 3.4 3-Source Valence × Arousal (+ Dominance) Emotion Arbitration (`arbitrate.rs`)

Acoustic DSP (`G_audio`) excels at **Arousal** (energy, pitch height, tempo) but cannot distinguish *joy* from *panic* at identical loudness. Conversely, `emotion2vec+` (`SER`) excels at **Valence** but hallucinates high-arousal classes on calm literary narration. `arbitrate_dag_emotions` reconciles all three sources deterministically with an auditable `EmotionArbitrationTrace` per node:

1. **OOD & Low-Confidence Abstention Gate:** `unknown` / `other` SER predictions abstain cleanly with zero penalty.
2. **Arousal Band Classification:** Derives `Low` / `Medium` / `High` arousal from `G_audio` (`z_rms`, `z_rate`, `f0_p90`), enforcing an immediate `Quiet -> Low` guard so brief quiet questions never misfire on single-word RMS blips.
3. **Arousal Coherence Gate:** Rejects high-arousal SER hallucinations (`angry`, `happy`, `fearful`, `surprised`) when `G_audio` arousal is strictly `Low`.
4. **Neutral SER Veto:** Strong `neutral` SER votes dampen spurious text-only over-dramatization.
5. **Narration `Sad` Corroboration Rule:** `SER=sad` on narration requires sombre textual corroboration (`TextValence::NegativeSomber`), preventing calm observational sentences from adopting a mournful, slowed anchor.
6. **Dominance Axis (`Anger` vs `Fear`) & Ambiguous Exclamation Disambiguation:** Uses text polarity, active panic state, and `BookCastBible` `CoreTemperament` to separate aggressive anger from terrified urgency, and warm banter from alarm.
7. **Anti-Flicker Smoothing (`reconcile.rs`):** Tracks scene narratology (`FirstPersonRetrospective`, `ThirdPersonLimited`, `Omniscient`) and applies transition hysteresis so the narrator never snaps abruptly from neutral to panic and back in a single clause.

### 3.5 Embedded Classic ML French Micro-Pause Predictor (`micropause_ml.rs`)

Forced-alignment forensics (`MMS_FA`) revealed that a major part of studio-grade French literary rhythm comes from subtle, unpunctuated clause-level breaths (`>= 220 ms`) on long French spans, coupled with rising pre-comma intonation.

- **Model:** 50/50 ensemble of **L2-regularized Logistic Regression** + **20 Depth-3 CART Gradient Boosted Decision Trees**, trained offline (`scripts/train_micropause_ml.py`) on 2,145 `MMS_FA`-aligned French audiobook words (`1,868` unpunctuated boundaries, validation chapter 100% held out).
- **Cross-Validation Performance:** `5-fold utterance-grouped CV AUC-ROC = 0.8279` (`0.8137` LogReg, `0.8238` GBDT) for true clause-scale breaths `>= 220 ms`.
- **Zero-Overhead Pure-Rust Runtime:** Exported as an `18 KB` JSON artifact (`crates/audiobook-dag/assets/micropause_ml_model.json`) compiled directly into the binary via `include_str!`. Runs in `< 0.05 ms/block` with `0 Python` and `0 VRAM`, conditioned on 28 4-word lexical/syntactic/positional features plus a small probability boost (`+0.05`) when the aligned English narrator actually paused `>= 250 ms` inside the span.
- **6 French Syntactic Safety Guards:**
  1. Never break immediately after a determiner, pronoun, or preposition.
  2. Never break inside tight nominal/adjectival coordinations (`"sa forme et sa couleur"`, `"gamins et d'oisifs"`, `"consolations et des promesses"`, `"une minute ou deux"`).
  3. Restrict comma injection to syntactic clause/phrase introducers (coordinating conjunctions, subordinators/relatives, or long-span strong prepositions) — never split verb+object or short subject+verb.
  4. Enforce minimum 3-word distance from surrounding punctuation (`ws >= 3 && wt >= 3`), minimum 5-word spacing between injections, and max 2 injections per block.
  5. Never split restrictive French negation `ne ... que`.
  6. Never insert an unbalanced opening comma before a subject relative `"qui"` followed by a long unpunctuated tail (`ws < 6 && wt > 7`).
  - *Dialogue Opener Rule:* Urgent dialogues (`arousal_level >= 2`) opening with a contrastive particle (`Mais`, `Non`, `Pourtant`, `Cependant`) receive an ellipsis (`"Mais..."`) when the English actor paused `>= 220 ms`.

### 3.6 Single-Narrator Rendering, Pitch Guard & Studio Mastering (`render.rs`, `audiobook-tts`)

- **Block Fusion & Pause Calibration (`render.rs`):** Fuses contiguous same-emotion/same-paragraph nodes (and dialogue + attribution incise pairs) into cohesive `SingleNarratorBlock`s while deduplicating inter-block silences (accounting for TTS intrinsic leading/trailing pad so dialogue turn gaps land in natural `340–660 ms` windows).
- **French Hard Sci-Fi Pre-TTS Normalizer (`normalize_fr.rs`):** Runs deterministically before synthesis (`sanitize_fr_for_tts`) to convert French cardinals/ordinals/decimals/fractions, scientific notation (`2,5×10^8 eV`, `10⁻⁹ s`), SI & computing units with singular/plural agreement, geographic/astronomical coordinates (`27° 7' 30"`), French enumerations (`1°`/`2°` -> *primo/secundo*), time expressions, chemical formulas (`CO₂`, `H₂O`), contextual Roman numerals (`XIXe`, `Chapitre XIV`), and abbreviations (`MM.`, `Dr`) into natural spoken French. Validated at `~46 ms` across Jules Verne's 383 KB *Autour de la Lune* with 0 residual normal numbers/units.
- **Pure-Rust "La Boîte" Parenthetical Aside DSP (`postprocess.rs`, `render.rs`):** When a narration block contains an inline parenthetical aside (`— ... —` or `(...)`), `apply_parenthetical_aside_window` snaps the character-proportional aside boundaries to the quietest 25 ms acoustic pauses within `±12%`, applies `-1.8 dB` gain dip + `165 Hz` HPF / `5.8 kHz` warmth LPF + `1.045x` WSOLA cadence tightening (`apply_parenthetical_aside_fx`), and rejoins with 30 ms raised-cosine crossfades — preserving continuous neural prosody with zero Python dependencies.
- **Poised Emotion Anchor Bank & Hardened QC (`VoiceCloneEngine`, `anchor_qc.rs`, `liseor check-anchors`):** Conditions `Qwen3-TTS-12Hz-1.7B-Base` ICL on calibrated 5–7s anchor WAVs (`neutral`, `ominous`, `tense`, `fear`, `whisper`, `warm`, `sad`). `anchor_qc.rs` enforces `neutral` articulation rate (`15.5..19.6 art_cps`), pause ratio (`>= 15%` hard floor, `>= 25%` poised literary target), relative emotion rate/pitch envelopes, clipping (`<= -0.25 dBFS`), and background noise floor (`p10 <= -46 dBFS`).
- **Whole-Book Ingestion & `.m4b` Packaging (`book.rs`):** Pure-Rust `zip` EPUB reader (`META-INF/container.xml` -> `.opf` manifest/spine -> XHTML paragraph extraction with automatic French/English & Roman-numeral chapter splitting), multi-chapter orchestrator (`liseor book`), and `FFMETADATA1` + `ffmpeg` chaptered AAC `.m4b` packager (`liseor package-m4b`).
- **Dual Sustained-F0 Pitch-Spike Guard (`render.rs`):** Every synthesized block is inspected immediately after generation. If either its 7-frame rolling-median F0 peak exceeds the anchor reference ceiling (`p95_hi_st`) OR jumps `> p95_hi_st + 2.2 st` above the block's own median F0, Liseor deterministically re-rolls the block with a fresh seed (up to configured attempts) and retains the cleanest candidate.
- **Pure-Rust Studio Mastering DSP (`crates/audiobook-tts/src/postprocess.rs`):**
  1. **Dual Mastering Presets (`MasteringPreset`):** `defizz-clean` (4th-order `8.4 kHz` Butterworth defizz LPF, `-33 dBFS` LR2 split-band de-esser at `3.9 kHz`, `-44 dBFS` amplitude-envelope soft noise expander, `-74 dBFS` room tone) for noisy/synthetic anchors; `studio-raw` (preserves full `8–12 kHz` natural studio vocal grain, gentle `-24 dBFS` safety de-esser above `4.8 kHz`, `-60 dBFS` room tone) for clean human studio voices.
  2. **Adaptive EOS Tail Decay (`apply_adaptive_eos_tail_decay`):** Detects abrupt neural EOS cutoffs (including zero-padded codec frames via `-38 -> -56 dBFS` slope), strips dead trailing zeros, extends unvoiced fricatives (`150 ms`), and warms voiced/syllabic endings (`195 ms` damped `2.2 kHz` vocal/room release).
  3. **Target RMS Matching & Soft Limiter:** Aligns each block's loudness gently toward the source narrator's dynamic contour (`target_rms_db`) while preserving dynamic range.
- **Orthogonal Reading Profiles (`ReadingProfile` / `ReadingStyle`):** Decouples delivery style (`neutral`, `literary`, `theatrical`, `faithful`) from voice identity (same 8 anchors, distinct per-anchor activation thresholds, pause ceilings, pause-triggered block splits, RMS range, tempo bounds, and pitch guards).
- **Local `CastBible` ICL Character Conditioning:** Applies quantized pitch/cadence shifts (`[-3.0, +3.0]` st via WSOLA + 4-point Catmull-Rom resampling) strictly to cached ICL reference prompts for spoken `Dialogue`, preserving the Glokta Rule on `InternalMonologue`.
- **Cross-Lingual Word Emphasis & Surgical TD-PSOLA Tonic Vowel Elongation (`word_align.rs`, `tonic_stress.rs`):** Tightens acoustic word boundaries against silence bleed (`tighten_aligned_words`), detects acoustically elongated English words (`z_duration`), projects them onto aligned French content words via `LaBSE` + positional matching, and applies pitch-synchronous TD-PSOLA vowel-nucleus-only elongation (`45–90 ms`) strictly to the French stressed vowel without smearing surrounding fricatives or consonants.

---

## 4. Vendored `qwen3-tts-rs` Patches

`vendor/qwen3-tts-rs` is a stripped vendored copy of `TrevorS/qwen3-tts-rs` (MIT, commit `711ceee07cad92673f86de8997bdf54c30caa49f`) with three focused patches (see `vendor/qwen3-tts-rs/VENDORED.md`):
- Explicit weight map dropping + CUDA default stream-ordered memory pool trimming (`trim_cuda_mempool`) to avoid Windows WDDM shared-VRAM creep across long multi-block chapters.
- Variant detection (`config.json`) skipping the unused ICL `speech_encoder` on `VoiceDesign`/`CustomVoice` models (~350–450 MB VRAM saved) and adding `CustomVoice` instruct prefill support.
- Stochastic GPU `subtalker` sampling (`SubtalkerSamplingConfig`, `sample_subtalker_step` with `dosample=true`, `temperature=0.9`, `top_k=50`, `top_p=1.0`) in `code_predictor.rs`, replacing greedy `argmax()` to preserve fine residual RVQ vocal texture.

---

## 5. JSON Checkpoint Schemas

Running `liseor chapter --out-dir <dir>` writes human-inspectable, resumable JSON checkpoints at every stage:

| File | Producer | Contents |
| :--- | :--- | :--- |
| `prosody.json` | Stage 1 (`align`) | `ChapterProsodyReport`: chapter baseline, per-word acoustic features, mid-paragraph change-points |
| `triple.json` | Stage 1 (`align`) | `TripleAlignmentReport`: EN/FR aligned `DeliveryUnit`s with timestamps, bitext similarity, and prosody summaries |
| `dag.json` | Stage 2 (`dag`) | `ChapterDag`: hierarchical paragraphs, typed nodes, speaker IDs, attribution provenance, audio clusters, character registry |
| `cast_vocal_sheets.json` | Stage 3 (`cast-bible`) | `BookCastBible`: whole-book 4-layer `CharacterSheet`s + single-narrator `VocalSheet`s (hand-editable!) |
| `dag_arbitrated.json` | Stage 4 (`arbitrate`) | `ChapterDag` enriched with optional `ser_emotion` scores and per-node `EmotionArbitrationTrace` |
| `blocks.json` | Stage 5 (`render`) | `Vec<SingleNarratorBlock>`: fused script, smoothed emotions, Classic ML `ml_micropauses`, Layer 1–3 vocal cues, target RMS & pause budgets |
