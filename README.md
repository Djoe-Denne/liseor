# Liseor

> **Work in Progress (WIP):** Liseor is an active research & engineering prototype. Its core Triple-Source alignment, built-in Stage 0 `wav2vec2-rs` forced alignment (`--features forced-align`), narrative DAG, 3-source emotion arbitration, 4-layer character vocal sheets, French Hard Sci-Fi text normalizer, embedded Classic ML French micro-pause predictor, Pure-Rust "La Boîte" parenthetical aside DSP, acoustic anchor QC, EPUB ingestion, whole-book orchestrator, `.m4b` chapter packager, and Pure-Rust local Qwen3-TTS rendering pipeline are implemented and verified. See [Current Limitations & Why](#current-limitations--why) before running it on a full novel.

**Liseor** (*Old French*, attested in Frédéric Godefroy's *Dictionnaire de l'ancienne langue française*: *"he who reads / reads aloud"*, direct ancestor of modern French *liseur*) is a **local-first, Rust-first expressive French audiobook dubbing pipeline** designed for dense literary and Hard Sci-Fi novels (e.g., Neal Stephenson, Greg Egan, H. G. Wells).

Instead of naive voice-to-voice translation — which flattens narrative pacing, collapses acting nuance, and strips character identity — Liseor extracts a structured **Triple-Source Performance Graph** from:

1. **English Ebook** (source text structure, syntax, dialogue boundaries),
2. **French Ebook** (published literary translation),
3. **English Audiobook** (ground-truth human narrator acting: timing, pauses, pitch contours, energy dynamics, speech emotion, and speaker vocal clusters),

and projects that reconciled performance onto an expressive French single-narrator synthesis engine with zero Python required at inference time.

---

## Pipeline Overview

```mermaid
flowchart LR
    S0["Stage 0: liseor force-align<br/>wav2vec2-rs (--features forced-align)<br/>aligned.json"] --> S1
    S1["Stage 1: liseor align<br/>audiobook-prosody + LaBSE DP<br/>prosody.json + triple.json"] --> S2
    S2["Stage 2: liseor dag<br/>Zero-LLM Parser + opt. ECAPA/ModernBERT/Gemini<br/>dag.json"] --> S4
    S3["Stage 3 (Whole Book): liseor cast-bible<br/>4-Layer Character & Vocal Sheets<br/>cast_vocal_sheets.json"] --> S4
    S4["Stage 4: liseor arbitrate<br/>3-Source Valence x Arousal (+ opt. emotion2vec+ ONNX)<br/>dag_arbitrated.json"] --> S5
    S5["Stage 5: liseor render<br/>Smoothing + Classic ML Micro-Pauses +<br/>Qwen3-TTS Base ICL / Cloud Gemini + Studio DSP"]
```

All Rust stages (Stages 0–5) are stitched together in the unified **`liseor`** CLI (`liseor chapter` for resumable end-to-end execution, or individual subcommands `force-align`, `align`, `dag`, `cast-bible`, `arbitrate`, `render` for manual inspection and checkpoint editing).

---

## Audio Comparison Samples (Local Qwen3-TTS vs Cloud Gemini TTS)

Listen to the **exact same Public Domain dialogue excerpt** (*The War of the Worlds*, Book 1, Chapter 2, `N51..N67` — Ogilvy panicked vs Henderson calm & mildly amused) generated from the same Liseor DAG, 3-source emotion arbitration, and 4-layer Cast Vocal Sheets:

| Engine | Audio Sample | Runtime | Highlights |
| :--- | :--- | :--- | :--- |
| **Local Qwen3-TTS 1.7B Base ICL** | [`wotw_ch02_N51_N67_qwen3_local.wav`](examples/audio_samples/wotw_ch02_N51_N67_qwen3_local.wav) | 100% Local Pure Rust (Candle CUDA) | Locked narrator voice, Classic ML micro-pauses, sustained-F0 pitch guard, Pure-Rust Studio Mastering (`-76 dB` noise floor) |
| **Cloud Gemini 3.8 Flash TTS** | [`wotw_ch02_N51_N67_gemini_cloud.wav`](examples/audio_samples/wotw_ch02_N51_N67_gemini_cloud.wav) | Cloud API Reference (`Charon`) | Gold-standard studio reference showing the current gap in fine voice texture, subtle French liaisons, and character theatricality |

See [`examples/audio_samples/README.md`](examples/audio_samples/README.md) for the full French transcript and pipeline details.

---

## Key Capabilities

- **Pure-Rust Inference Core (`0 Python` at runtime):** Built as a 4-crate Rust workspace using Candle CUDA/CPU, `ort` (optional ONNX Runtime for `emotion2vec+`), and vendored `qwen3-tts-rs`.
- **Triple-Source Alignment (`audiobook-prosody` + `audiobook-align`):** Word-level acoustic DSP (F0, RMS dB, articulation rate, pauses, spectral tilt, mid-paragraph acoustic change-point splitting) projected onto French prose via multilingual sentence embeddings (`LaBSE` / `multilingual-e5`) and dynamic programming.
- **Zero-LLM-First Hierarchical Narrative DAG (`audiobook-dag`):** Deterministic EN+FR dialogue, incise, internal monologue, and free-indirect-speech parsing, optionally reinforced by `ECAPA-TDNN` audio voice clustering, local `ModernBookNLP` (`ModernBERT-large` T2000), and surgical Gemini escalation only for genuinely ambiguous lines.
- **4-Layer Whole-Book Character & Vocal Sheets (`cast-bible`) & Hexagonal Review Ports (`liseor studio` / `liseor apply-review`):** Deterministic whole-book evidence mining compiled into an editable `cast_vocal_sheets.json` covering physical vocal anatomy, core temperament, social posture, chapter arc modifiers, and explicit ICL vocal overrides. Both LLM adapters (`GeminiReviewAdapter`), headless JSON patch replay (`FileReviewPatchAdapter`), and the local **Liseor Studio** React/TypeScript/MUI web UI (`liseor studio`, zero cloud spend, inline reference audio slicing, live compiled block preview) target the exact same domain ports (`CastReviewPort` / `ChapterReviewPort`).
- **3-Source Valence × Arousal (+ Dominance) Emotion Arbitration:** Reconciles text semantics (`G_text`), English acoustic arousal (`G_audio`), optional `emotion2vec+ Large` ONNX Speech Emotion Recognition (`SER` valence), and character temperament priors — with OOD abstention, arousal coherence gating, and anti-flicker smoothing.
- **Embedded Classic ML French Micro-Pause Predictor (`0 VRAM`, `< 0.05 ms/block`):** Pure-Rust `L2 Logistic Regression + Depth-3 GBDT` ensemble (`18 KB` embedded JSON, 28 features, `5-fold CV AUC = 0.8279` on clause breaths `>= 220 ms`) paired with 6 French syntactic safety guards (protecting tight nominal coordinations, `ne ... que`, and unbalanced subject relatives).
- **French Hard Sci-Fi Text Normalizer (`normalize_fr` / `liseor normalize`):** Pure-Rust pre-TTS expansion of French cardinals/ordinals/decimals/fractions, scientific notation (`2,5×10^8 eV`, `10⁻⁹ s`), SI & computing units with singular/plural agreement, coordinates (`27° 7' 30"`), French enumerations (`1°`/`2°` -> *primo/secundo*), time expressions, chemical formulas (`CO₂`, `H₂O`), contextual Roman numerals (`XIXe`, `Chapitre XIV`), and abbreviations (`MM.`, `Dr`), plus a zero-VRAM residual hazard scanner.
- **Single-Narrator Expressive Synthesis, Low-VRAM Quantization, Pure-Rust "La Boîte" & Studio Mastering (`audiobook-tts`):** Locked-voice `Qwen3-TTS-12Hz-1.7B-Base` ICL over a calibrated 7-emotion anchor bank (`liseor check-anchors` enforces poised `pause_ratio`, `art_cps`, pitch envelope, noise floor & clipping), optional on-the-fly **`--quantize q8|q4`** compression (`+3.68 GiB` VRAM in `q8` via `QTensor::quantize_onto` + CPU `text_embedding` offload while keeping the 12 Hz audio codec in full F32), rolling-median sustained-F0 pitch-spike re-roll guard, Pure-Rust **"La Boîte"** parenthetical aside DSP (`apply_parenthetical_aside_window`: `-1.8 dB`, `1.045x` WSOLA tightening, valley-snapped 30 ms crossfades), and Pure-Rust studio mastering DSP (`8.4 kHz` Butterworth defizz LPF, `-44 dBFS` amplitude-envelope soft noise expander, `-74 dBFS` warm studio room tone).
- **Whole-Book Tooling (`liseor ingest-epub`, `liseor book`, `liseor package-m4b`):** Pure-Rust DRM-free EPUB chapter extraction, resumable multi-chapter orchestration sharing a whole-book `BookCastBible`, and chapter-marked AAC `.m4b` packaging (`FFMETADATA1` + `ffmpeg`).

---

## Workspace Layout

| Path | Role |
| :--- | :--- |
| `crates/audiobook-prosody` | Pure-Rust acoustic DSP, change-point detection, rolling-median F0 guard, optional `emotion2vec+` ONNX SER |
| `crates/audiobook-align` | Candle `LaBSE`/`multilingual-e5` embeddings, DP bitext alignment, Triple-Source timestamp/prosody projection |
| `crates/audiobook-dag` | Narrative DAG, character registry, 4-layer `BookCastBible`, 3-source arbitration, Classic ML micro-pause predictor, renderers, and unified **`liseor`** CLI |
| `crates/audiobook-tts` | `Qwen3-TTS` audiobook wrapper (`VoiceCloneEngine`, `VoiceDesignEngine`, `CustomVoiceEngine`), emotion anchor QC, Pure-Rust Studio Mastering DSP |
| `vendor/qwen3-tts-rs` | Vendored `TrevorS/qwen3-tts-rs` (MIT) with WDDM VRAM pool trimming and CustomVoice instruct patches (see `vendor/qwen3-tts-rs/VENDORED.md`) |
| `studio/` | Local React + TypeScript + MUI editorial UI for Human-in-the-Loop Cast Bible, Chapter Script, tonic-emphasis, and live block review (served directly by `liseor studio`) |
| `examples/wotw_ch02/` | Committed Public Domain *The War of the Worlds* Chapter 2 fixtures (`ch02_en.txt`, `ch02_fr.txt`, `ch02_aligned.json`, `cast_vocal_sheets.json`, precomputed dry-run checkpoints) |
| `examples/audio_samples/` | Matched A/B audio comparison samples of the same Chapter 2 excerpt (`N51..N67`): Local `Qwen3-TTS` vs Cloud `Gemini TTS` |
| `scripts/` | One-shot Chapter 2 bootstrapper (`run_wotw_ch02_oneshot.py`) + optional offline Python research/training/QA tools (`train_micropause_ml.py`, `compare_micro_prosody.py`, `pronunciation_qc.py`, `praat_psola_output_rhythm.py`, `eval_oracle.py`, `eval_segments.py`, paused LoRA scripts) |
| `research/` | 48 kHz expressive French audiobook TTS training pipelines (`liseor_voxcpm2`: multi-turn interleaved KV-cache LoRA on `VoxCPM 2` `AudioVAE v2` with open-vocabulary French semantic DAG tags; `liseor_cfm`: forced-alignment shard builder & APG/CFG-Zero\* Flow Matching baseline — see [`research/README.md`](research/README.md)) |
| `docs/ARCHITECTURE.md` | Detailed technical architecture, signal flow, data schemas, and algorithmic invariants |
| `docs/USER_GUIDE.md` | Installation, model acquisition, step-by-step usage, flags, and troubleshooting |

---

## Quickstart (Fresh Machine)

### 0. Instant Offline Smoke Test (0 Downloads, 0 GPU, ~5 seconds)

Clone the repository and immediately exercise arbitration, narratology, smoothing, block fusion, embedded Classic ML French micro-pauses (`18` injected breaths), and cast vocal sheets on the committed Public Domain *The War of the Worlds* Chapter 2 fixtures:

```bash
cargo run --release -p audiobook-dag --bin liseor --no-default-features --features cpu -- \
  render \
  --dag-json examples/wotw_ch02/ch02_dag_arbitrated.json \
  --prosody-json examples/wotw_ch02/ch02_prosody.json \
  --cast-bible examples/wotw_ch02/cast_vocal_sheets.json \
  --chapter-index 2 \
  --out-dir out/smoke_ch02
```

### 1. One-Shot End-to-End Audio Test (Public Domain Chapter 2)

To automatically download the Public Domain LibriVox Chapter 2 English MP3, Hugging Face open-source models (`LaBSE`, `Qwen3-TTS-12Hz-1.7B-Base`, optional `wav2vec2-base-960h` & `emotion2vec+`), and an open-source CC-BY-4.0 French narrator anchor (`ylacombe/cml-tts`), build `liseor`, and render a studio-mastered French audiobook preview (`N24..N27`, ~25s) in one command:

```bash
pip install -r scripts/requirements.txt datasets
python scripts/run_wotw_ch02_oneshot.py --mode preview
```

Add `--with-wav2vec2` to run Stage 0 forced alignment live via `wav2vec2-rs` (`--features forced-align-cuda`), `--with-ser` to include Stage 4 `emotion2vec+` ONNX SER (`--features ser-onnx`), `--mode full` for the entire Chapter 2, or `--cpu` for CPU-only machines.

### 2. Building `liseor` Manually

**Windows (MSVC + CUDA):** Candle CUDA kernels require the conforming C preprocessor (`/Zc:preprocessor`).

```powershell
$env:CL = '/Zc:preprocessor'
cargo build --release -p audiobook-dag --bin liseor

# Optional: include in-process Stage 0 `wav2vec2-rs` + Stage 4 `emotion2vec+` ONNX SER
cargo build --release -p audiobook-dag --bin liseor --features forced-align-cuda,ser-onnx
```

**CPU-only build (no CUDA toolkit required):**

```bash
cargo build --release -p audiobook-dag --bin liseor --no-default-features --features cpu
# Or with CPU Stage 0 `wav2vec2-rs`:
cargo build --release -p audiobook-dag --bin liseor --no-default-features --features cpu,forced-align
```

### 3. Run Individual Stages Manually

Every stage in `liseor chapter` can also be invoked independently:

```powershell
liseor force-align   ...   # Stage 0: aligned.json via wav2vec2-rs (--features forced-align)
liseor align         ...   # Stage 1: prosody.json + triple.json (accepts .wav/.mp3/.m4a/.m4b/.flac/.f32)
liseor dag           ...   # Stage 2: dag.json (Triple-Source)
liseor dag-fr        ...   # Stage 2 (FR-Only, 0 VRAM): dag_arbitrated.json from French text only
liseor cast-bible    ...   # Stage 3: cast_vocal_sheets.json (whole book)
liseor arbitrate     ...   # Stage 4: dag_arbitrated.json
liseor render        ...   # Stage 5: blocks.json + local/cloud WAV
liseor normalize     ...   # Utility (0 VRAM): French Hard Sci-Fi normalizer & hazard scanner
liseor check-anchors ...   # Utility (0 VRAM): Acoustic QC + WSOLA tempo calibration (--calibrate-out)
liseor ingest-epub   ...   # Book A  (0 VRAM): DRM-free EPUB -> paired chapter text files
liseor ingest-m4b    ...   # Book A2 (0 VRAM): Chaptered .m4b/.m4a or .mp3 folder -> 16 kHz chapter WAVs
liseor book          ...   # Book B: Resumable whole-book orchestrator (+ optional .m4b)
liseor package-m4b   ...   # Book C  (0 VRAM): Chapter WAVs -> FFMETADATA1 + chaptered .m4b
liseor studio        ...   # HITL UI (0 VRAM): Local HTTP + React/MUI Studio for CastBible & DAG review
liseor apply-review  ...   # Headless (0 VRAM): Replay portable ReviewPatch JSON on CastBible / DAG
```

Standalone component and benchmark CLIs (`audiobook-prosody`, `audiobook-align`, `audiobook-dag`, `audiobook-tts`, `cast-bible`, `ser-enrich`, `ab-test-narrator`, `book-audit`, `bench-attribution`, `render-chapter`) are also retained in the workspace. See [`docs/USER_GUIDE.md`](docs/USER_GUIDE.md) for complete flags and recipes.

---

## Current Limitations & Why

Because Liseor is an active **WIP**, several deliberate boundaries and known limitations remain:

1. **Stage 0 `wav2vec2-rs` Integration Is Opt-In (`--features forced-align` / `forced-align-cuda`):** Liseor pulls [`Djoe-Denne/wav2vec2-rs`](https://github.com/Djoe-Denne/wav2vec2-rs) directly via Cargo git dependency (manual crates.io publication pending). Enabling `--features forced-align` adds a second Candle major version (`0.10` alongside `0.9` used by `qwen3-tts-rs`), so it is kept behind an opt-in Cargo feature to keep default builds fast.
2. **Whole-Book Pipeline Verified on Multi-Chapter `.m4b` Preview (Full-Novel GPU Run Pending):** `liseor ingest-epub`, `liseor book`, and `liseor package-m4b` are verified end-to-end across 3 paired chapters (*The War of the Worlds* Ch. 1–3: in-process `wav2vec2-rs` Stage 0 + `LaBSE` + `CastBible` + `emotion2vec+` + `Qwen3-TTS` `--quantize q8` + `ffprobe`-verified AAC `.m4b` chapters); multi-hour full-novel BF16 rendering remains pending. `.m4b` muxing shells out to `ffmpeg` (`--ffmpeg-bin` / `LISEOR_FFMPEG`; metadata generation works standalone via `--dry-run`).
3. **Local TTS Backbone Ceiling (Voice Texture, Tonic Stress & French Liaisons):** Local `Qwen3-TTS-12Hz-1.7B-Base` (12 Hz RVQ vocoder) produces clean, expressive, zero-hiss French narration with strong prosodic adherence, but large proprietary multimodal TTS models (e.g., Gemini TTS) still outperform it on micro-level voice texture, subtle French liaisons, and syllable-level tonic stress. Liseor keeps the TTS brick strictly modular so newer open-source TTS backbones can drop in without changing upstream stages.
4. **Experimental LoRA Fine-Tuning Is Paused:** `scripts/build_lora_dataset.py` and `scripts/train_qwen3_lora.py` exist for offline PEFT distillation experiments, but LoRA v2 iteration is currently paused in favor of the deterministic 3-source arbitration + Classic ML micro-pause pipeline.
5. **Some Offline Research & QA Utilities Remain in Python (`scripts/`):** Retraining the Classic ML micro-pause predictor (`MMS_FA`), optional Praat TD-PSOLA output rhythm alignment, Whisper pronunciation CER checks, and objective DTW oracle evaluation live in `scripts/` and are not yet ported to Pure Rust. None of them are required to run `liseor`.
6. **GPU VRAM & Windows WDDM Contention:** `liseor chapter` loads and drops each GPU model sequentially (`LaBSE`, `ECAPA-TDNN`, `ModernBERT`, `emotion2vec+`, `Qwen3-TTS`), keeping peak BF16 VRAM around `~5.5–6.0 GiB` for local rendering. On busy GPUs with only `~4.5–5.5 GiB` free VRAM, pass **`--quantize q8`** (`+3.68 GiB` real VRAM, identical audio cleanliness/noise floor since the 12 Hz codec stays F32, with a documented mild reduction in emotion/acting tag expressiveness on dramatic dialogues — great for testing/validation; prefer `--quantize none` BF16 for final audiobook masters). On extreme VRAM contention, run with `--device cpu` or `--stop-after blocks`.
7. **Voice Ethics & Copyright:** Never clone, redistribute, or train LoRAs on commercial copyrighted audiobooks or voices of living narrators without explicit permission. Voice anchor WAVs, audio files, model weights, and `.env.local` secrets are intentionally excluded by `.gitignore`.

---

## Documentation

- **Technical Architecture & Design:** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- **User Guide & Stage-by-Stage Manual:** [`docs/USER_GUIDE.md`](docs/USER_GUIDE.md)
- **Vendored TTS Engine Notes:** [`vendor/qwen3-tts-rs/VENDORED.md`](vendor/qwen3-tts-rs/VENDORED.md)

---

## License

Workspace crates are licensed under **MPL-2.0** (see `Cargo.toml`). Vendored `vendor/qwen3-tts-rs` remains under its upstream **MIT** license.
