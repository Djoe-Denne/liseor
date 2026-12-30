# Liseor — Engineering Learnings & Design Decisions

This document captures durable, copyright-free technical findings from controlled ablations and end-to-end pipeline runs.

---

## 1. Stochastic Residual Codebook Sampling (`vendor/qwen3-tts-rs`)

**Problem:** Local Rust `Qwen3-TTS-12Hz-1.7B-Base` outputs sounded flatter and lacked fine vocal grain compared to the official Python runtime using the exact same model weights and anchor WAV.

**Root cause:** In Qwen3-TTS, codebook 0 (`Talker`) encodes linguistic alignment and macro prosody, while residual codebooks `1..15` (`CodePredictor` / `subtalker`) encode fine acoustic texture (vocal fry, rasp, breathiness, high-frequency air). The vendored `code_predictor.rs` originally used greedy `logits.argmax()` across all 15 residual codebooks to avoid GPU-to-CPU syncs. On an RVQ codec, greedy argmax selects the flattest centroid on every frame.

**Fix:** Implemented `SubtalkerSamplingConfig` and 100% on-device `sample_subtalker_step` (`dosample = true`, `temperature = 0.9`, `top_k = 50`, `top_p = 1.0`) matching official Qwen3-TTS defaults, with pre-allocated device position tensors (`sample_positions`, `sample_large`).

**Measured impact (controlled A/B on identical studio anchor and mastering):**
- `8–12 kHz` air/grain band improved by **`+1.9 dB`** (matching the reference anchor's own spectral tail).
- Median `F0` shifted upward by **`+5.6 Hz`**, locking within **`+0.14` semitones** of the target voice.
- Real-Time Factor remained unchanged (`RTF ≈ 0.75` on RTX 3090 BF16).

---

## 2. Discrete 12 Hz Codec Ceiling & Pure Base ICL vs Base LoRA

**Finding:** Two independent controlled ablations showed that **`Qwen3-TTS-12Hz-1.7B-Base` pure ICL with clean, same-session studio anchors** outperforms `x-vector`-trained Base LoRAs for timbre fidelity.

- **Train/inference mismatch:** `train_qwen3_lora.py` trains the Talker without ICL `ref_code` conditioning; running that adapter in ICL mode pulls voices toward a smoothed mean.
- **Session EQ sensitivity:** Anchors drawn from a darker recording session measurably shift median `F0` downward and recess the `300 Hz–1.5 kHz` midrange even without LoRA.
- **Codec ceiling:** A pure `encode -> decode` roundtrip through the 12.5 Hz discrete SpeechTokenizer already softens very gritty/textured human voices slightly before the Talker runs. For extreme vocal grit, future experiments should evaluate non-12 Hz flow-matching or continuous-codec backbones.

---

## 3. Orthogonal Mastering Presets & Reading Profiles

Voice mastering and narrative delivery style are decoupled so clean human studio voices and noisy synthetic voices share the same engine cleanly:

- **`MasteringPreset` (`--mastering`):**
  - `defizz-clean` (default): 4th-order `8.4 kHz` Butterworth defizz LPF, `-33 dBFS` LR2 split-band dynamic de-esser (`3.9 kHz`), `-44 dBFS` soft noise expander, and `-74 dBFS` room tone.
  - `studio-raw`: Removes the LPF and expander to preserve natural `8–12 kHz` studio grain and breath tails, retains only a gentle `-24 dBFS` safety de-esser above `4.8 kHz`, and uses `-60 dBFS` room tone.
- **`ReadingStyle` (`--style`):**
  - Reuses the same 8 WAV anchors while varying per-anchor activation thresholds, dialogue/sentence/paragraph pause ceilings, pause-triggered block split thresholds, RMS dynamic range, tempo bounds, and pitch guards across `neutral`, `literary` (default), `theatrical`, and `faithful`.

---

## 4. Pause Timing Fidelity & Intra-Block Silences

Three mechanisms previously caused rendered audio to run shorter than human narration:

1. **Tight inter-block clamps** (`660 / 780 / 920 ms` minus `170 ms` air-pad compensation) truncated long dramatic beats. Resolved by `ReadingProfile` caps (up to `1650 / 1550 / 2200 ms`) and pause-triggered block splitting (`split_pause_threshold_ms`).
2. **Intra-block pauses:** `Qwen3-TTS-1.7B-Base` has no native `<break>` tag; punctuation commas typically render near `~180 ms`, while the Classic ML micro-pause predictor targets unpunctuated spans (`>= 8` words).
3. **Relative tempo normalization:** `art_rate_ratio` tracks intra-chapter variation relative to the source chapter median rather than matching the target anchor's absolute `art_cps`.

---

## 5. Adaptive EOS Tail Decay (Including Zero-Padded Codec Cutoffs)

**Problem:** Raw `Qwen3-TTS` clips frequently terminate abruptly at EOS (`0–30 ms` of tail at `-27..-39 dBFS`), and some clips include `40–80 ms` of dead digital-zero codec padding directly after a hard syllable cutoff. A naive `last 40 ms RMS` check misses those zero-padded cutoffs and skips tail smoothing.

**Fix (`apply_adaptive_eos_tail_decay`):**
- Measures true natural decay slope between `-38 dBFS` and `-56 dBFS` (only skips extension when decay spans `>= 55 ms` with `>= 65 ms` remaining).
- Strips dead trailing codec zeros after an abrupt cutoff.
- **Unvoiced fricative endings (`ZCR > 0.24`):** overlap-adds the final `32 ms` grain (alternating forward/reversed to avoid comb ringing) over `150 ms` with exponential decay (`tau = 48 ms`).
- **Voiced / syllabic endings (`ZCR <= 0.24`):** appends a `195 ms` warm damped `2.2 kHz` LPF vocal/room release (`tau = 62 ms`, 2-tap early reflections at `11 ms` / `19 ms`).
- Pairs with `trim_silence_asymmetric(-60.0 dBFS, head=90 ms, tail=140 ms)` and a `22 ms` cosine fade-in inside the preserved air pad (`0 ms` fade-out chop).

---

## 6. Local `CastBible` ICL Conditioning & French Present-Tense Narration

- **Local character contrast:** `attach_cast_vocal_cues` now feeds `VocalPlacement` / `CharacterGender` / `AgeBand` / `BaseCadence` into Engine A via cached anchor pitch shifting (`0.5 st` tiers within `[-3.0, +3.0]` st using WSOLA + 4-point Catmull-Rom cubic resampling) and pace scaling (`0.94 / 1.00 / 1.06`). The Glokta Rule keeps `InternalMonologue` on the narrator's neutral baseline.
- **Single-chapter completeness:** `liseor chapter` auto-mines a deterministic `CastBible` whenever `--cast-bible` is omitted so Stage 3 is never silently skipped.
- **French present-tense literary verbs:** Extending `characters.rs`, `character_sheet.rs`, and `parser.rs` beyond past-simple verbs to cover present-tense French narration speech/action verbs unlocked character discovery and lifted deterministic zero-LLM DAG attribution coverage above `98%`.

---

## 7. Operational Pitfalls

- **Synthetic `--breath`:** Keep disabled (`false`) unless explicitly testing; `165 ms` pink-noise breaths can sound rushed when inserted into dialogue transitions.
- **Mid-paragraph anchor switching:** Switching `Neutral <-> Ironic` anchors mid-paragraph creates audible pitch/timbre stitch cliffs on Base ICL; keep dubitative overrides non-splitting on Base ICL.
- **Whisper ASR transcripts:** Always collapse spaces around French hyphens/apostrophes (`Peut -être` -> `Peut-être`), balance unclosed guillemets `«`, and normalize proper-noun variants before running `CastBible` and TTS.
- **EN↔FR `CastBible` ID alignment:** When running `EN->FR` triple-source alignment with a French-language `CastBible`, ensure speaker IDs / aliases resolve across both languages so vocal cues attach consistently.
- **Gemini model availability:** `gemini-2.5-flash` may return HTTP 404 for new accounts; use `gemini-3.8-flash` (or verify current active Flash models).

---

## 8. Base-Model Controllability Ceiling & Alternative Backbone Trade-Offs

- **`Qwen3-TTS-12Hz-1.7B-Base` has no `instruct` channel:** Editing free-text accent, sociolect, or physical-grain fields in a `CastBible` produces no direct audible change on Base ICL, which only receives cached reference WAVs (WSOLA tempo + Catmull-Rom pitch shift + RMS gain).
- **Cross-language `x-vector` accent transfer (experimental):** On `Qwen3-TTS-12Hz-1.7B-Base`, setting `x_vector_only_mode=True` with French target text and a foreign language token (observed on Italian and Russian; English produced no shift and Spanish degraded) yields foreign phonetic coloration (including rolled Rs) while preserving the cloned speaker identity.
- **Alternative open-weight / GGUF backbones (empirical trade-offs):**
  - **48 kHz flow-matching / controllable cloning (e.g. `VoxCPM2 Q8_0`):** Fast (`RTF ~0.20`) with `+11–14 dB` more `8–12 kHz` air than Qwen3, **but** watch for three pitfalls: (1) descriptive atmosphere words (`"atmospheric"`, `"ominous"`) in natural-language prompts can induce synthetic room reverb; (2) free-form VoiceDesign prompts for deep male archetypes frequently drift into high/female F0 ranges across seeds; (3) GGUF builds without `libsoxr` fall back to linear resampling.
  - **Inline-tag expressive models (e.g. `Higgs Audio v3 4B Q8_0`):** High acting intensity, **but** short (`1.5–2.2 s`) high-`/i/`-vowel utterances combined with `<|style:shouting|>`, `<|emotion:anger|>`, or `<|emotion:disgust|>` frequently flip pitch into a female range (`180–310 Hz`).
  - **Lightweight codec models (e.g. `ZONOS3-Mini`):** Very fast, but lose substantial vocal texture compared to larger backbones when speaker-steering adapters are unavailable.
- **Always validate via the full pipeline:** Ad-hoc excerpt scripts that bypass `CastBible`, `SER`, micro-pauses, pitch guard, mastering, and EOS decay produce misleading comparisons.

---

## 9. Relative Narrator-Anchored Pitch Guard Design

- **Never hardcode gendered absolute F0 caps** (e.g., `<= 118 Hz`): they break across voices, ages, and registers.
- **Never rely solely on low-band bass energy ratio**: low-frequency rumble or plosives can produce a positive bass ratio even when voiced pitch drifts far above target (`> 140 Hz`).
- **Always gate voiced YIN median F0 relative to the active narrator's `neutral_f0_hz`.**

---

## 10. Known Pipeline Defects Surfaced by End-to-End Validation

End-to-end validation of a full multi-stage chapter run highlighted several concrete issues to address in subsequent iterations:

1. **`MIN_CHARACTER_ICL_F0_HZ = 95.0` clamping (`crates/audiobook-dag/src/render.rs`):** On a narrator whose neutral median F0 sits near `98 Hz`, this floor clamps every negative character pitch shift down to `-0.5 st`, erasing downward character differentiation.
2. **`VocalPlacement::ChestDeep` ignores `AgeBand` and `Gender` (`crates/audiobook-dag/src/render.rs`):** Returns a fixed `-1.5 st` shift regardless of age or gender fields.
3. **`compile_vocal_sheets` trait override mismatch:** Specific combinations (e.g., `AgeBand::Elderly` + `TemperamentKind::Docile`) can map to `chest_deep` / `warm_gentle` despite higher/whiny vocal descriptors.
4. **Fused short dialogue incises:** Certain short attribution tags remain fused inside dialogue blocks while shouted lines split cleanly.
5. **Latency in `liseor dag` Layer-C enrichment:** `liseor dag` currently passes `thinking_budget: None` (far slower than `liseor cast-bible`'s `Some(0)`).
6. **`refresh_en_rhythm_prosody` logging mismatch:** Stage 5 can log `word_emphases=0` during refresh even when `dag_arbitrated.json` retains projected emphases that later drive TD-PSOLA `[TonicStress]` elongations.
7. **TD-PSOLA tonic-stress & conditioning audit:** Always A/B processed renders against raw cached block WAVs to distinguish true TTS defects from post-processing splices (tonic vowel elongation, high positive pitch shifts on secondary voices, or theatrical pause ceilings).

---

## 11. Content-Addressed DAG Caching & Time-Window Rendering

- **`--cache-dag` (default `true`) & `--dag-cache-dir` (`liseor dag`, `liseor chapter`):** Computes an FNV-1a 64-bit content hash over the DAG inputs and atomically caches the resulting `ChapterDag` JSON (default `<out_dir>/.liseor_cache` or `LISEOR_CACHE_DIR`), preventing repeated LLM enrichment charges on reruns.
- **`--start-time` & `--end-time` (`liseor render`, `liseor chapter`):** Accepts flexible timestamp formats (`MM:SS`, `HH:MM:SS`, `MM:SS.mmm`, `Xs`, `Xms`, raw ms), mutually exclusive with `--start-node` / `--end-node`. Only nodes overlapping the window are rendered, while preserving full-chapter `DAG`, `SER`, and `CastBible` context.

---

## 12. Synthetic Deep-Gravelly `VoiceDesign` via Chinese Priors & Controlled Accent Matrix

### Acoustic Signature Beyond Median F0
A deep, weathered, gravelly narrator voice requires **six co-occurring acoustic traits** — median F0 alone fails:
1. Low baseline F0 (`~78–86 Hz`) with substantial **vocal fry / creak** (`15–36%` of voiced frames `< 75 Hz`).
2. High **amplitude-modulation roughness** (`20–80 Hz` envelope band: `~34–39%`).
3. Low or negative **Harmonics-to-Noise Ratio (`HNR`)** (`-0.6` to `-1.6 dB`).
4. Low or negative **`H1 − H2`** (pressed glottal closure rather than soft/open or breathy phonation).
5. **Simultaneous chest bass and forward bite:** energy in both `50–150 Hz` (`~-5` to `-8.5 dB`) and `2–5 kHz` (`~-11` to `-15.5 dB`, spectral centroid `~2800–3100 Hz`). Dark bass without `2–5 kHz` presence sounds muffled rather than gravelly.
6. Calm, poised onset without caricature or shouting.

### Pure Codec Roundtrip Proof (Codec Is Not the Primary Bottleneck)
Controlled `encode -> decode` roundtrips (zero text, zero Talker) on a deep gravelly studio reference showed:
- **`Qwen3-TTS-Tokenizer-12Hz`** preserved `F0`, `p10`, vocal fry (`19.2%` vs `19.0%`), `HNR` (`-0.80` vs `-0.81 dB`), `H1 − H2` (`0.7 dB` exact), and `50–150 Hz` chest bass (`-4.9 dB` exact), with only mild attenuation in `8–12 kHz` (`-2.2 dB`).
- **`Fun-CosyVoice3` `25 Hz` (Flow-Matching DiT + HiFT)** preserved `2–12 kHz` presence/air closer to the source (`-0.5 dB` at `8–12 kHz`), while slightly smoothing vocal fry (`-4.8 pts`) and AM roughness (`-4.9 pts`).
- Pure DSP post-processing via `WORLD` (`harvest`/`stonemask`/`cheaptrick`/`d4c`) shifts pitch cleanly (`~118 -> 90 Hz` without grit), but synthetic aperiodicity, subharmonic fry, and `26–70 Hz` AM modulation sound artificial on sustained vowels.

### Why English/French `VoiceDesign` Prompts Stalled — And the Working Recipe
`Qwen3-TTS-12Hz-1.7B-VoiceDesign` hits a sharp Pareto frontier under French or conflicted English prompts: mentioning numeric targets (`80 Hz`, `2–5 kHz`), microphone brands, or combining `"ultra-deep"` with `"bright piercing"` produces either muffled low voices or higher-pitched rasp (`102–158 Hz`).

Following official Qwen3-TTS guidance — **pure Chinese or pure English `instruct` only, no mixing, concise non-conflicting descriptors** — unlocks dense native Chinese voice-acting priors (`低音炮` sub-bass, `烟嗓` smoky voice, `沙哑` hoarse, `颗粒感` grainy texture, `气泡音` vocal fry, `胸腔共鸣` chest resonance):

1. **Direct single-step native French:** `VoiceDesign` with a pure Chinese `instruct` and `language="French"` yields clean native French with far deeper pitch and fry than English/French prompts (distance score `11.11 -> 4.65`).
2. **Best 100%-synthetic native French (two-step, `score 1.63`, 6.8× closer):**
   - Generate a short native **Chinese** anchor with `VoiceDesign` scored against the 5-metric target profile (`F0`, `fry`, `rough_am`, `HNR`, `H1 − H2`, `50–150 Hz`, `2–5 kHz`, `centroid`).
   - Clone into `language="French"` via `Qwen3-TTS-12Hz-1.7B-Base` with **`x_vector_only_mode=True`**: transfers the full deep gravelly timbre while **stripping source-language phonetics completely** (zero foreign accent).
3. **Intentional foreign-accent character voices (toggle `ICL` vs `x_vector_only`):**
   - Passing the exact same synthetic non-French `VoiceDesign` anchor to `Base` in **`ICL` mode** (`x_vector_only_mode=False`, exact source-language `ref_text`) with `language="French"` intentionally infuses the source language's accent into French speech (verified live for **Chinese** and **English**).
   - **Supported language matrix:** Qwen3-TTS natively supports **10 languages** (`Chinese`, `English`, `Japanese`, `Korean`, `German`, `French`, `Russian`, `Portuguese`, `Spanish`, `Italian`) plus regional dialects inside `VoiceDesign` instructions. The remaining 7 non-French languages are structurally supported for synthetic cross-lingual `ICL` accent anchors (pending individual listening tests). Separately, `x_vector_only_mode=True` with French text and a foreign `language=` token (Section 8) produced rolled-R accents for `Italian` and `Russian`.

### Additional Findings
- **`VoxCPM2` (`audio.cpp` CLI) syntax trap:** Passing `--instruct` as a separate CLI flag with `--task vdes` caused random gender inversions; placing `(description)...` inline at the start of `--text` restored accurate gender selection (`48 kHz`, `RTF ~0.17`).
- **Explicit numeric voice-quality steering landscape:** `WhissleAI/steer-tts` (`~23M` params, `CC BY-NC 4.0` weights, `MIT` C/C++ runtime) directly exposes 12 z-score controls including `f0_med`, `f0_iqr`, `cpps`, `h1h2`, `tilt`, and `centroid`, but is **English-only** — useful strictly as an architectural blueprint for future French numeric conditioning.

### Complete 9-Language Accent Matrix & Exotic Hybrids (1-Hop Verified)
See [`ZH_VOICE_DESIGN_LEXICON.md`](ZH_VOICE_DESIGN_LEXICON.md) for the full trilingual `ZH ↔ EN ↔ FR` prompt tag reference.

Tested on the exact same deep gravelly Chinese `VoiceDesign` anchor:
- **1-hop `x_vector_only_mode=True` + `language=<target>` override (strong accent, gravel intact):** Verified across **`English`**, **`German`**, **`Russian`**, **`Italian`**, **`Spanish`**, **`Portuguese`**, **`Japanese`**, and **`Korean`** (`79.2–86.5 Hz`, `fry 11.5–29.6%`, `HNR -0.75..-1.46 dB`). Note that foreign G2P rules occasionally pronounce silent French trailing consonants, creating a strong fresh-learner accent.
- **2-hop `xvec -> native bridge -> ICL` (`language="French"`):** Produces subtler accents that retain French silent-letter rules, **but** the extra synthetic generation hop measurably smooths vocal fry (`29.5% -> 6.6–23.2%`), raises `F0` (`+2.3..+8.4 Hz`), and drops `2–5 kHz` presence (`-3..-5 dB`, centroid `~1700–2075 Hz`). Prefer **1-hop** `VoiceDesign -> Base` to keep full grit.
- **Chinese prompts beat English prompts for regional English accents too:** Describing a Scottish Highlander in pure Chinese (`苏格兰高地...大舌颤音R...低音炮...烟嗓`) outperformed two English prompts (`74.8 Hz`, `fry 50.1%`, `score 5.87` vs `6.52` / `21.78`) and transferred cleanly into deep gravelly Scottish-accented French (`79.7 Hz`, `centroid 3086 Hz`).
- **Exotic fantasy hybrids (`ICL` non-FR anchor + foreign `language=` token):** Verified **`Scottish × Russian`**, **`Chinese × Russian`** (`83.0 Hz`, `fry 19.7%`, `score 3.45`), and **`Chinese × Italian`** (`79.5 Hz`, `fry 30.5%`).
- **Negative result (`Indian`):** English `Indian-accent` `VoiceDesign` anchor drifted to `123.7 Hz` and sounded generic English-accented in French.
- **`subtalker_temperature` trade-off:** Raising `subtalker_temperature` from `0.9` to `1.0` restored `2–5 kHz` bite and centroid (`2605–3086 Hz`) across 1-hop accent runs, with occasional faint audio artifacts reported by listening review; `0.95` is a balanced candidate to evaluate before altering `vendor/qwen3-tts-rs` defaults (`0.9`).
- **Voice blending & accent mixing possibilities:** Beyond accent hybrids (`ICL` source + different `language=` token), `Base` speaker `x-vector` embeddings support linear/SLERP interpolation (`α·v1 + (1−α)·v2`) to derive continuous intermediate character voices anchored to a narrator.

---

## 13. Multi-Engine French Acting Showdown, `Qwen3-TTS` 0-DSP Redemption & Continuous-Scene Architecture

Controlled benchmarking on a 100%-synthetic multi-character French dramatic scene (dark atmospheric narration, gravelly furious veteran captain, trembling young scout, and frequent French dialogue incises) across six TTS engines (`Qwen3-TTS 1.7B Base ICL`, `MOSS-TTS v1.5 8B Q8_0`, `VoxCPM2 BF16 48 kHz`, `Higgs Audio v3 4B Q8_0`, `Orpheus-3B-French-FT Q8_0`, and cloud `Gemini 3.8 Flash TTS`) established five concrete engineering rules:

### 1. Zero-DSP ICL Anchoring Redeems `Qwen3-TTS 1.7B Base`
- Earlier "2000s vocoder" distortion in single-narrator multi-character `ICL` runs was caused by applying `±2.0..±2.5 st` DSP pitch shifts to cached reference anchors (`character_pitch_shift_st` + stacked `CharacterRelation` shifts), **not** by `Qwen3-TTS` itself.
- When given clean, native, zero-DSP (`0.0 st`) studio anchors per character/register (`7–14 s`, exact transcript) with stochastic `subtalker` sampling (`temperature=0.85`, `top_k=50`) and proper incise splitting, `Qwen3-TTS 1.7B Base ICL` preserved deep vocal grit and organic role separation (`Narrator 84.5 Hz`, `Gravelly Captain 79.1 Hz / 69.5% vocal fry`, `Young Scout 150.0 Hz` = `+11.1 st` separation) without audible stitch seams or vocoder artifacts.
- **Actionable pipeline rules:**
  1. Never stack large DSP pitch shifts onto `ICL` reference anchors when distinct native/synthetic character anchors are available.
  2. Never use hard linear peak scaling (`if peak > ceiling: y *= ceiling / peak`) to master shouted turns — a single plosive spike can attenuate the entire angry turn by `-4..5 dB` below narration level. Always apply a **soft-knee limiter** before peak capping.
  3. Enforce an **internal dead-silence reroll guard** (`max_internal_silence > 0.40–0.45 s`) on urgent/angry dialogue turns to catch rare mid-sentence pauses (`0.60–0.70 s`).

### 2. Cross-Engine Strengths & Structural Limits on French Acting
- **`MOSS-TTS v1.5 8B Q8_0` (Apache 2.0, `audio.cpp` CUDA, `RTF ~0.42`):** Clean French pronunciation and solid role separation (`Narrator 89.6 Hz`, `Captain 98.8 Hz / 25.8% fry`, `Scout 133.3 Hz`, `+5.2 st`) when incises are structurally separated and `--language French` is set. Note: sibling `MOSS-TTSD` exhibits multi-turn speaker F0 drift (`203 -> 102 Hz` across turns) and uses only 16/32 RVQ layers.
- **`VoxCPM2 BF16` (`48 kHz`, Apache 2.0):** Top raw timbre fidelity, **but** isolated per-turn inference suffers audible **prosodic resets** across turn boundaries that gentle silence trimming (`-52 dB`, `125 ms` tails), continuous room-tone beds (`-62 dB`), and `55 ms` overlap-add crossfades cannot fully mask.
- **`Higgs Audio v3 4B Q8_0` (NC):** Good contextual emotion detection, but `<|emotion:anger|>` / `<|style:shouting|>` systematically pushes male pitch upward (`145.0 Hz`, higher than the younger scout at `111.6 Hz`) even when conditioned on an `81 Hz` gravelly anchor and `<|prosody:pitch_low|>`.
- **`Orpheus-3B-French-FT Q8_0` (Apache 2.0, Llama-3B + SNAC 24 kHz):** Fast (`RTF ~0.53`), but the fine-tuned checkpoint only exposes fixed built-in voices (no zero-shot cloning) and narrow prosodic span (`7.4–8.7 st`).

### 3. Why Continuous-Scene Adaptation Beats Pure Scratch Speech-LLM Training
- Training a French theater/audiobook Speech-LLM from zero audio capability (even initialized from an open Apache-2.0 text LLM + open codec) requires an estimated `3,000–10,000+` hours of clean studio French (`$8k–$40k` compute, `4–9` months), whereas foundation models like `VoxCPM2` were pre-trained on `2.36M` hours of speech.
- **Recommended R&D path for zero-stitch continuous acting:** Repurpose an Apache-2.0 continuous-latent backbone (`VoxCPM2`, `max_length = 8192`, `48 kHz AudioVAE V2`, official LoRA over `LM + RALM + Local DiT + projections`) on **15–25 s continuous dramatic passages** containing `narration -> dialogue -> incise -> continuation` in a single waveform, conditioned on structured inline Liseor theater tags.
- **Compliance guardrail:** Never use commercial cloud TTS outputs (e.g., Gemini API — prohibited by its Additional Terms of Service for competing model development) or unauthorized copyrighted audiobooks to train distributable weights. Keep any local library PoCs strictly private/non-distributable, and source licensed/authorized/open-license French voice data for any releasable model.

---

## 14. Dedicated-Reader `Liseor-CFM v2` (48 kHz AudioVAE v2): Multi-Persona, Zero-Regex Transfer, Contextual Rendering & Studio Lessons

End-to-end training, inference, and interactive human-in-the-loop (HITL) evaluation on the `Liseor-CFM v2` (`160.45M` params, continuous 25 Hz / 48 kHz `AudioVAE v2` latents, zero-stitch prefix inpainting) stack established eight concrete engineering lessons:

### 1. Semi-Supervised Character-Grounded Personas Beat Unsupervised Clustering
- Running unsupervised K-Means across all utterances of a single-narrator audiobook corpus smears plain narration across every cluster and collapses distinct character voices into overlapping buckets.
- Locking `narration` and `attribution` tokens (`segment_kind in {0, 2}`) strictly to a dedicated neutral narrator persona (`archetype_id = 0`) and clustering **spoken dialogue spans only** against explicit-incise character acoustic profiles yields clean multi-semitone character separation (`3.5+ st` between deep gravelly and bright tense roles) with **zero narrator timbre drift** and **zero multi-actor patchwork**.

### 2. Partial Prosody Override Zero-Clamp Pitfall (`model.py::synthesize`)
- In sparse prosody-override architectures where a single scalar flag `has_override` gates `[f0, energy, roughness]`, initializing the override buffer to `0.0` causes any single-axis override (e.g., setting `energy_level_z` alone) to force `F0 = 0.0 st` and `roughness = 0.0`, silently erasing learned character vocal placement and pitch contour.
- **Invariant:** Whenever `has_any` is true on a token, populate unspecified axes from `prosody_predictor(h_enc)` (keeping all zeros only when `has_any` is false), and pair dialogue persona embeddings with measured training-centroid F0/roughness priors (`~65%` scale) to stay squarely inside the CFM training manifold.

### 3. ACX Audiobook Compression & Vocal-Mode Sensitivity
- Commercially mastered audiobooks exhibit tight loudness compression. Fixed dB thresholds (`mean_db < ref - 5 dB`, `p90_db > ref + 7.5 dB`) leave `whisper`, `shout`, and `breathy` near zero during training; recalibrating vocal-mode estimators to **per-book quantiles** revives non-zero training support without out-of-distribution collapse.
- Even after quantile recalibration, extreme modes (`breathy > 0.5`, `whisper > 0.5`, `shout > 0.5`) remain rare (`~0.1–0.2%` of tokens) in understated literary narration. At inference/Studio time, switching `vocal_mode` (`whisper`/`breathy`/`shout`) must **visibly couple** continuous `energy_z`, `f0_shift_st`, and `pace_scale` shifts (unlocking `~14 dB` real dynamic range and `10×` breathiness spectral flatness) rather than relying on the sparse discrete mode vector alone.

### 4. Zero-Regex Semantic Transfer & Relative Pause Mapping
- Replacing brittle keyword regexes with a local `LaBSE` (`[CLS] + 2_Dense Linear+Tanh + L2`) PCA + continuous acting-prototype embedder in `ENToFRProsodyTranslator` outperformed regex baselines on every acoustic target while preserving calibrated monotonic confidence bands (`Green < Orange < Red` MAE).
- Copying source-language audiobook pauses verbatim transfers source pacing idiosyncrasies; scaling pauses **relatively** (`en_pause / en_median` for speaker turns and dramatic beats, `0 ms` organic `DurationPredictor` pauses for ordinary beats, and `clause_pause_scale` for short internal comma spans) preserves natural French rhythm (`~150–155 wpm`).

### 5. Continuous Zero-Stitch vs Isolated Per-Block Synthesis (Contextual Rendering)
- Controlled A/B/C listening tests on rapid-fire short dialogue segments (`<= 6` words + incises) showed:
  - **Isolated per-block rendering** introduces audible clipped inspirations/breaths at splice seams and cold prosodic attacks on short lines.
  - **Contextual augmented per-block rendering (`±8+` words left & right, cropped via exact `out["durations"]`)** preserves phrase momentum and zero syllable loss (`4.0%` WER) for single-block Studio previews (`~1.7 s/block`).
  - **Continuous zero-stitch multi-block rendering** (`~44`-word windows chained via `0.80 s` `prefix_mel` inpainting into a single 48 kHz `AudioVAE v2` decode pass) delivers the highest fluency with zero clipped breaths and runs **`~9×` faster** — making it the mandatory path for chapter export.

### 6. Known Open Pitfalls & Design Leads
1. **Window-boundary pause truncation (`liseor_dag_bridge.py`):** `_strip_leading_trailing_sil_on_inner_windows` currently clamps any trailing `<sil> > 160 ms` on non-final windows down to `140 ms`, accidentally truncating explicit narrative/paragraph-break pauses (`600–1,300 ms`) that fall on a window boundary. Only default utterance-final auto-padding (`<= 240 ms`) should be trimmed.
2. **Bidirectional cold-start bleed & adjacent-register collisions:** Starting Window 0 with narration immediately followed by a nearby-register dialogue persona (`<= 0.5 st` apart) without a short narrator `prefix_mel` can slightly tint the opening narration; similarly, placing two high-pitched character personas in the same rapid-fire window reduces perceived separation (keep co-occurring scene characters `>= 1.5–2.0 st` apart when casting).
3. **French ligatures & multi-word IPA overrides in QC (`wer_judge.py` / `studio_server.py`):** Normalize both uppercase and lowercase ligatures (`Œ/œ -> oe`, `Æ/æ -> ae`) before phonemic QC tokenization, and never assign a multi-word QC span's full IPA string to only its first word in one-click IPA pre-fill buttons.
4. **Interactive Studio UX & Media Streaming:** Always serve Studio WAVs with `Accept-Ranges: bytes` (`206 Partial Content`) and `Cache-Control: no-store` on HTML/audio endpoints (plus automatic reload on stale-tab `404`), and favor a **2-column DAW/script layout** (compact scannable script list on the left + sticky single-block Essential/Advanced inspector on the right with keyboard shortcuts) over repeating full slider grids on every vertical card.

