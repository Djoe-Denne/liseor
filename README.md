# Liseor

> **Work in Progress (WIP):** Liseor is an active research & engineering prototype. Its core Triple-Source alignment, narrative DAG, 3-source emotion arbitration, 4-layer character vocal sheets, embedded Classic ML French micro-pause predictor, and Pure-Rust local Qwen3-TTS rendering pipeline are functional and verified on literary chapters, but full-book packaging (`.m4b` assembly, EPUB ingestion) and Stage 0 forced alignment remain manual or external steps. See [Current Limitations & Why](#current-limitations--why) before running it on a full novel.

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
    S0["Stage 0 (External)<br/>wav2vec2-rs<br/>EN Forced Alignment"] --> S1
    S1["Stage 1: liseor align<br/>audiobook-prosody + LaBSE DP<br/>prosody.json + triple.json"] --> S2
    S2["Stage 2: liseor dag<br/>Zero-LLM Parser + opt. ECAPA/ModernBERT/Gemini<br/>dag.json"] --> S4
    S3["Stage 3 (Whole Book): liseor cast-bible<br/>4-Layer Character & Vocal Sheets<br/>cast_vocal_sheets.json"] --> S4
    S4["Stage 4: liseor arbitrate<br/>3-Source Valence x Arousal (+ opt. emotion2vec+ ONNX)<br/>dag_arbitrated.json"] --> S5
    S5["Stage 5: liseor render<br/>Smoothing + Classic ML Micro-Pauses +<br/>Qwen3-TTS Base ICL / Cloud Gemini + Studio DSP"]
```

All Rust stages (Stages 1–5) are stitched together in the unified **`liseor`** CLI (`liseor chapter` for resumable end-to-end execution, or individual subcommands `align`, `dag`, `cast-bible`, `arbitrate`, `render` for manual inspection and checkpoint editing).

---

## Key Capabilities

- **Pure-Rust Inference Core (`0 Python` at runtime):** Built as a 4-crate Rust workspace using Candle CUDA/CPU, `ort` (optional ONNX Runtime for `emotion2vec+`), and vendored `qwen3-tts-rs`.
- **Triple-Source Alignment (`audiobook-prosody` + `audiobook-align`):** Word-level acoustic DSP (F0, RMS dB, articulation rate, pauses, spectral tilt, mid-paragraph acoustic change-point splitting) projected onto French prose via multilingual sentence embeddings (`LaBSE` / `multilingual-e5`) and dynamic programming.
- **Zero-LLM-First Hierarchical Narrative DAG (`audiobook-dag`):** Deterministic EN+FR dialogue, incise, internal monologue, and free-indirect-speech parsing, optionally reinforced by `ECAPA-TDNN` audio voice clustering, local `ModernBookNLP` (`ModernBERT-large` T2000), and surgical Gemini escalation only for genuinely ambiguous lines.
- **4-Layer Whole-Book Character & Vocal Sheets (`cast-bible`):** Deterministic whole-book evidence mining compiled into an editable `cast_vocal_sheets.json` covering physical vocal anatomy (including speech impediments), core temperament, chapter arc modifiers, and single-narrator audible contrast cues.
- **3-Source Valence × Arousal (+ Dominance) Emotion Arbitration:** Reconciles text semantics (`G_text`), English acoustic arousal (`G_audio`), optional `emotion2vec+ Large` ONNX Speech Emotion Recognition (`SER` valence), and character temperament priors — with OOD abstention, arousal coherence gating, and anti-flicker smoothing.
- **Embedded Classic ML French Micro-Pause Predictor (`0 VRAM`, `< 0.05 ms/block`):** Pure-Rust `L2 Logistic Regression + Depth-3 GBDT` ensemble (`18 KB` embedded JSON, 28 features, `5-fold CV AUC = 0.8279` on clause breaths `>= 220 ms`) paired with 6 French syntactic safety guards (protecting tight nominal coordinations, `ne ... que`, and unbalanced subject relatives).
- **Single-Narrator Expressive Synthesis & Studio Mastering (`audiobook-tts`):** Locked-voice `Qwen3-TTS-12Hz-1.7B-Base` ICL over a calibrated 7-emotion anchor bank (`neutral`, `ominous`, `tense`, `fear`, `whisper`, `warm`, `sad`), protected by a rolling-median sustained-F0 pitch-spike re-roll guard and Pure-Rust studio mastering DSP (`8.4 kHz` Butterworth defizz LPF, `-44 dBFS` amplitude-envelope soft noise expander, `-74 dBFS` warm studio room tone). Includes an optional Cloud Gemini TTS reference engine.

---

## Workspace Layout

| Path | Role |
| :--- | :--- |
| `crates/audiobook-prosody` | Pure-Rust acoustic DSP, change-point detection, rolling-median F0 guard, optional `emotion2vec+` ONNX SER |
| `crates/audiobook-align` | Candle `LaBSE`/`multilingual-e5` embeddings, DP bitext alignment, Triple-Source timestamp/prosody projection |
| `crates/audiobook-dag` | Narrative DAG, character registry, 4-layer `BookCastBible`, 3-source arbitration, Classic ML micro-pause predictor, renderers, and unified **`liseor`** CLI |
| `crates/audiobook-tts` | `Qwen3-TTS` audiobook wrapper (`VoiceCloneEngine`, `VoiceDesignEngine`, `CustomVoiceEngine`), emotion anchor QC, Pure-Rust Studio Mastering DSP |
| `vendor/qwen3-tts-rs` | Vendored `TrevorS/qwen3-tts-rs` (MIT) with WDDM VRAM pool trimming and CustomVoice instruct patches (see `vendor/qwen3-tts-rs/VENDORED.md`) |
| `scripts/` | Optional offline Python research/training/QA tools (`train_micropause_ml.py`, `compare_micro_prosody.py`, `pronunciation_qc.py`, `praat_psola_output_rhythm.py`, `eval_oracle.py`, `eval_segments.py`, paused LoRA scripts) |
| `docs/ARCHITECTURE.md` | Detailed technical architecture, signal flow, data schemas, and algorithmic invariants |
| `docs/USER_GUIDE.md` | Installation, model acquisition, step-by-step usage, flags, and troubleshooting |

---

## Quickstart

### 1. Build `liseor`

**Windows (MSVC + CUDA):** Candle CUDA kernels require the conforming C preprocessor (`/Zc:preprocessor`).

```powershell
$env:CL = '/Zc:preprocessor'
cargo build --release -p audiobook-dag --bin liseor
```

**With `emotion2vec+` ONNX Speech Emotion Recognition (`ser-onnx`):**

```powershell
$env:CL = '/Zc:preprocessor'
cargo build --release -p audiobook-dag --bin liseor --features ser-onnx
```

**CPU-only build (no CUDA toolkit required):**

```bash
cargo build --release -p audiobook-dag --bin liseor --no-default-features --features cpu
```

### 2. Run a Chapter End-to-End (Resumable)

First generate the Stage 0 English word alignment JSON (`ch02_aligned.json`) using [`wav2vec2-rs`](https://github.com/Djoe-Denne/wav2vec2-rs), then run:

```powershell
# Optional: build whole-book 4-layer cast vocal sheets once per novel
.\target\release\liseor.exe cast-bible `
  --chapters-dir path\to\book_chapters `
  --suffix _fr.txt `
  --book-title "The War of the Worlds" `
  --out-dir out\cast_bible

# Run full chapter pipeline (align -> dag -> arbitrate -> ML micro-pauses -> local Qwen3-TTS render)
.\target\release\liseor.exe chapter `
  --chapter ch02 `
  --chapter-index 2 `
  --en path\to\ch02_en.txt `
  --fr path\to\ch02_fr.txt `
  --aligned path\to\ch02_aligned.json `
  --audio path\to\ch02_en.wav `
  --labse-dir path\to\models\LaBSE `
  --cast-bible out\cast_bible\cast_vocal_sheets.json `
  --base-model-dir path\to\models\Qwen3-TTS-12Hz-1.7B-Base `
  --anchors-dir path\to\narrator_anchors `
  --out-dir out\ch02
```

Use `--stop-after blocks` to execute everything up to `blocks.json` with **0 TTS synthesis**, inspect or edit any intermediate JSON (`dag_arbitrated.json`, `cast_vocal_sheets.json`), and re-run with `--resume=true` to synthesize only the audio stage.

### 3. Run Individual Stages Manually

Every stage in `liseor chapter` can also be invoked independently:

```powershell
liseor align      ...   # Stage 1: prosody.json + triple.json
liseor dag        ...   # Stage 2: dag.json
liseor cast-bible ...   # Stage 3: cast_vocal_sheets.json (whole book)
liseor arbitrate  ...   # Stage 4: dag_arbitrated.json
liseor render     ...   # Stage 5: blocks.json + local/cloud WAV
```

Standalone component and benchmark CLIs (`audiobook-prosody`, `audiobook-align`, `audiobook-dag`, `audiobook-tts`, `cast-bible`, `ser-enrich`, `ab-test-narrator`, `book-audit`, `bench-attribution`, `render-chapter`) are also retained in the workspace. See [`docs/USER_GUIDE.md`](docs/USER_GUIDE.md) for complete flags and recipes.

---

## Current Limitations & Why

Because Liseor is an active **WIP**, several deliberate boundaries and known limitations remain:

1. **Stage 0 Forced Alignment Is External:** Word-level English audio alignment (`chXX_aligned.json`) must be generated beforehand with [`wav2vec2-rs`](https://github.com/Djoe-Denne/wav2vec2-rs) (separate repository) so Liseor remains decoupled from ASR/alignment model packaging.
2. **Plain-Text Chapter Inputs & WAV Output (No EPUB/M4B Packaging Yet):** Chapters must currently be extracted as paired `chXX_en.txt` / `chXX_fr.txt` files and per-chapter WAV/PCM audio. Automated EPUB splitting and final `.m4b` chapter-marker muxing are not yet wired into `liseor`.
3. **Local TTS Backbone Ceiling (Voice Texture, Tonic Stress & French Liaisons):** Local `Qwen3-TTS-12Hz-1.7B-Base` (12 Hz RVQ vocoder) produces clean, expressive, zero-hiss French narration with strong prosodic adherence, but large proprietary multimodal TTS models (e.g., Gemini TTS) still outperform it on micro-level voice texture, subtle French liaisons, and syllable-level tonic stress. Liseor keeps the TTS brick strictly modular so newer open-source TTS backbones can drop in without changing upstream stages.
4. **Experimental LoRA Fine-Tuning Is Paused:** `scripts/build_lora_dataset.py` and `scripts/train_qwen3_lora.py` exist for offline PEFT distillation experiments, but LoRA v2 iteration is currently paused in favor of the deterministic 3-source arbitration + Classic ML micro-pause pipeline.
5. **Some Offline Research & QA Utilities Remain in Python (`scripts/`):** Retraining the Classic ML micro-pause predictor (`MMS_FA`), Praat TD-PSOLA output rhythm/aside dipping ("La Boîte" parenthetical dip), Whisper pronunciation CER checks, and objective DTW oracle evaluation live in `scripts/` and are not yet ported to Pure Rust. None of them are required to run `liseor`.
6. **GPU VRAM & Windows WDDM Contention:** `liseor chapter` loads and drops each GPU model sequentially (`LaBSE`, `ECAPA-TDNN`, `ModernBERT`, `emotion2vec+`, `Qwen3-TTS`), keeping peak VRAM around `~5–6 GiB` for local rendering. On Windows WDDM, running alongside other heavy GPU workloads (e.g. local LLM or embedding servers) can cause CUDA allocation failures; free GPU VRAM before rendering or run with `--device cpu` / `--stop-after blocks`.
7. **Voice Ethics & Copyright:** Never clone, redistribute, or train LoRAs on commercial copyrighted audiobooks or voices of living narrators without explicit permission. Voice anchor WAVs, audio files, model weights, and `.env.local` secrets are intentionally excluded by `.gitignore`.

---

## Documentation

- **Technical Architecture & Design:** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- **User Guide & Stage-by-Stage Manual:** [`docs/USER_GUIDE.md`](docs/USER_GUIDE.md)
- **Vendored TTS Engine Notes:** [`vendor/qwen3-tts-rs/VENDORED.md`](vendor/qwen3-tts-rs/VENDORED.md)

---

## License

Workspace crates are licensed under **MPL-2.0** (see `Cargo.toml`). Vendored `vendor/qwen3-tts-rs` remains under its upstream **MIT** license.
