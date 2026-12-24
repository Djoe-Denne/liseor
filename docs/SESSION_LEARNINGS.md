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
