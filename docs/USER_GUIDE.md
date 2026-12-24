# Liseor — User Guide

This guide walks through installing prerequisites, downloading external models, preparing Triple-Source chapter inputs, and running **Liseor** either via the unified `liseor chapter` command or manually stage by stage.

> **Status:** Liseor is a **Work in Progress (WIP)**. Stages 0–5, DRM-free EPUB chapter extraction (`liseor ingest-epub`), whole-book orchestration (`liseor book`), `.m4b` packaging (`liseor package-m4b`), and on-the-fly low-VRAM quantization (`--quantize q8|q4`) are stitched into `liseor`, and `examples/wotw_ch02/` + `scripts/run_wotw_ch02_oneshot.py` provide a reproducible Public Domain one-shot test.

---

## 1. Prerequisites

### Hardware
- **GPU (recommended for local TTS & LaBSE):** NVIDIA CUDA GPU with at least **8–12 GiB free VRAM** for full BF16 rendering (`Qwen3-TTS-12Hz-1.7B-Base` uses `~5.5–6.0 GiB` peak VRAM). When sharing a busy GPU (`~4.5–5.5 GiB` free), pass **`--quantize q8`** to run in **`+3.68 GiB`** real VRAM (see [Low-VRAM Quantization](#low-vram-quantization---quantize-q8q4)).
- **CPU / RAM:** Multi-core CPU with 16+ GiB RAM (32–64 GiB comfortable for whole-book processing). CPU-only mode works for all alignment/DAG/arbitration stages, though autoregressive Qwen3-TTS rendering on CPU is very slow.

### Software
- **Rust toolchain** (stable 1.80+ with `cargo`).
- **Windows CUDA builds:** Visual Studio Build Tools (MSVC) + NVIDIA CUDA Toolkit (`nvcc`). Candle CUDA kernels require the conforming MSVC preprocessor:
  ```powershell
  $env:CL = '/Zc:preprocessor'
  ```
- **Stage 0 Forced Aligner (Built-In Opt-In Feature):** Compile `liseor` with `--features forced-align` (CPU) or `--features forced-align-cuda` (CUDA) to pull [`Djoe-Denne/wav2vec2-rs`](https://github.com/Djoe-Denne/wav2vec2-rs) directly via Cargo and run `liseor force-align` (or `liseor chapter --wav2vec2-dir ...`). Alternatively, pass a precomputed `--aligned chXX_aligned.json`.
- **Optional ONNX Runtime (only for `--features ser-onnx`):** When compiling with `--features ser-onnx`, `ort` downloads/copies `onnxruntime.dll` (or `.so`). Point `ORT_DYLIB_PATH` to that library at runtime.
- **Optional Cloud API key (only for Gemini enrichment, LLM cast profiling, or Cloud Gemini TTS):** Copy `.env.example` to `.env.local` (gitignored) and set `GEMINI_API_KEY=...`. Local-only pipelines require **no API key**.

---

## 2. Building Liseor

```powershell
# Standard CUDA build (includes unified `liseor` CLI + all core stages)
$env:CL = '/Zc:preprocessor'
cargo build --release -p audiobook-dag --bin liseor

# CUDA build + Stage 0 `wav2vec2-rs` forced alignment + Stage 4 `emotion2vec+` ONNX SER
$env:CL = '/Zc:preprocessor'
cargo build --release -p audiobook-dag --bin liseor --features forced-align-cuda,ser-onnx

# CPU-only build (no CUDA toolkit required)
cargo build --release -p audiobook-dag --bin liseor --no-default-features --features cpu
```

To verify your build and run the full unit-test suite:

```powershell
cargo test --workspace
```

---

## 3. External Models to Download Locally

Liseor never commits model weights to Git. Download the local checkpoints you plan to use into a fast local directory (for example, `models/`):

| Model | Purpose | Required? | Source |
| :--- | :--- | :--- | :--- |
| **wav2vec2-base-960h** | Stage 0 EN word-level CTC forced alignment (`model.safetensors`, `config.json`, `vocab.json`) | Optional (`--features forced-align`) | Hugging Face: `facebook/wav2vec2-base-960h` |
| **LaBSE** (or `multilingual-e5`) | Stage 1 EN–FR bitext alignment (`model.safetensors`, `config.json`, `tokenizer.json`) | **Required** | Hugging Face: `sentence-transformers/LaBSE` |
| **Qwen3-TTS-12Hz-1.7B-Base** | Stage 5 local ICL narrator synthesis (and optional Stage 2 `ECAPA-TDNN` speaker encoder) | **Required for local render** | Hugging Face: `Qwen/Qwen3-TTS-12Hz-1.7B-Base` |
| **emotion2vec+ Large ONNX** | Stage 4 speech emotion valence (`emotion2vec_plus_large.onnx`) | Optional (`--features ser-onnx`) | Hugging Face: `Voldorn/emotion2vec-plus-large-onnx` |
| **ModernBookNLP T2000** | Stage 2 Layer-B neural dialogue attribution QA (`ModernBERT_T2000.safetensors`) | Optional | Local ModernBookNLP checkpoint |

---

## 4. Preparing Inputs

### 4.1 Per-Chapter Triple-Source Files
For each chapter `chXX`, prepare four local files:
1. `chXX_en.txt` — Plain-text English chapter (UTF-8, paragraphs separated by blank lines; exact text aligned by `wav2vec2-rs`).
2. `chXX_fr.txt` — Plain-text French published translation (UTF-8, paragraphs separated by blank lines).
3. `chXX_en.wav` — Source English audiobook chapter audio (mono/stereo WAV, or raw 16 kHz mono `.f32` PCM). Note any intro credit offset in milliseconds (`--audio-offset-ms`) if alignment timestamps start after an intro announcement.
4. `chXX_aligned.json` — Word-level forced alignment JSON generated beforehand with `wav2vec2-rs`.

### 4.2 Narrator Voice Anchor Bank (`--anchors-dir`)
Local Engine A (`Qwen3-TTS-12Hz-1.7B-Base` ICL) locks onto a **single French narrator voice** using short reference WAVs (`5–7 seconds`, 24 kHz mono clean speech) stored in a directory (never commit voices to Git!):

```text
narrator_anchors/
  neutral.wav   + neutral.txt    # Required baseline narrator anchor
  ominous.wav   + ominous.txt    # Optional low-pitched tense/foreboding delivery
  tense.wav     + tense.txt      # Optional elevated urgency
  fear.wav      + fear.txt       # Optional panicked/urgent delivery
  whisper.wav   + whisper.txt    # Optional quiet/intimate delivery
  warm.wav      + warm.txt       # Optional relaxed/conversational delivery
  sad.wav       + sad.txt        # Optional somber/melancholic delivery
```

> **Tip (Poised Neutral Anchor):** For literary French narration, choose a `neutral.wav` anchor spoken at a poised literary cadence (**~17–19 chars/s**, **>= 25% natural pause ratio**, containing 2–3 clauses/commas). Fast newsreader-style anchors degrade intra-sentence pauses and flatten rising comma intonation.
>
> **Voice Ethics:** Only use voices you own, open-source / permissively licensed voice datasets, or synthetic reference voices you are authorized to use. Never clone copyrighted commercial audiobooks of living narrators without consent.

---

## 5. Running Liseor

### Option 0 — One-Shot Reproducible Chapter 2 Test (Fresh Machine)

```bash
# Instant offline dry-run (0 downloads, 0 GPU, uses examples/wotw_ch02/)
python scripts/run_wotw_ch02_oneshot.py --mode smoke --cpu

# Full end-to-end audio preview (N24..N27, auto-downloads Public Domain LibriVox audio + HF models + CC-BY-4.0 French voice)
pip install -r scripts/requirements.txt datasets
python scripts/run_wotw_ch02_oneshot.py --mode preview

# Include live Stage 0 `wav2vec2-rs` forced alignment + Stage 4 `emotion2vec+` ONNX SER
python scripts/run_wotw_ch02_oneshot.py --mode preview --with-wav2vec2 --with-ser
```

---

### Option A — One-Command Resumable Chapter Pipeline (`liseor chapter`)

Run the entire stitched Rust pipeline (`align -> dag -> arbitrate -> ML micro-pauses -> render`) with automatic checkpoint reuse:

```powershell
# Optional: set ONNX Runtime DLL path if using --ser-model-onnx
$env:ORT_DYLIB_PATH = (Resolve-Path '.\target\release\onnxruntime.dll').Path

.\target\release\liseor.exe chapter `
  --chapter ch02 `
  --chapter-index 2 `
  --en work\ch02_en.txt `
  --fr work\ch02_fr.txt `
  --aligned work\ch02_aligned.json `
  --audio work\ch02_en.wav `
  --audio-offset-ms 0 `
  --labse-dir models\LaBSE `
  --ser-model-onnx models\emotion2vec-plus-large-onnx\emotion2vec_plus_large.onnx `
  --cast-bible work\cast_bible\cast_vocal_sheets.json `
  --base-model-dir models\Qwen3-TTS-12Hz-1.7B-Base `
  --anchors-dir work\narrator_anchors `
  --out-dir work\ch02_out
```

**Useful workflow flags on `liseor chapter`:**
- `--stop-after blocks`: Runs Stages 1–4 + Classic ML micro-pause injection and writes `blocks.json` without loading Qwen3-TTS (`0` TTS synthesis). Inspect `blocks.json`, then re-run without `--stop-after` to synthesize audio immediately from cached checkpoints.
- `--start-node 24 --end-node 27`: Render only a short scene preview before committing to a full chapter.
- `--quantize <none|q8|q4>`: On-the-fly weight quantization for local `Qwen3-TTS` (`none` = default BF16; `q8` = `+3.68 GiB` real VRAM via `Q8_0` transformer layers + CPU `text_embedding` offload while keeping the 12 Hz audio codec in full F32; `q4` = smallest footprint). Available on `liseor render`, `liseor chapter`, `liseor book`, and `ab-test-narrator`.
- `--style <neutral|literary|theatrical|faithful>`: Narrator delivery profile orthogonal to voice identity (same 8 audio anchors, different per-anchor activation thresholds, pause ceilings, pause-triggered block splits, pitch bounds, and loudness/tempo dynamic range). Default: `literary`. Available on `liseor render`, `liseor chapter`, and `liseor book`.
- `--mastering <defizz-clean|studio-raw>`: Voice mastering preset. Use `defizz-clean` (default) for synthetic/noisy reference voices to suppress high-frequency vocoder fizz, or `studio-raw` for clean human studio voices to preserve natural `8–12 kHz` vocal grain and organic breath tails. Available on `liseor render`, `liseor chapter`, and `liseor book`.
- `--start-time <TIME>` / `--end-time <TIME>`: Render only nodes overlapping a source audio time window (`MM:SS`, `HH:MM:SS`, `MM:SS.mmm`, `120s`, or ms) while preserving full-chapter `DAG`, `SER`, and `CastBible` context. Mutually exclusive with `--start-node` / `--end-node`. Available on `liseor render` and `liseor chapter`.
- `--cache-dag <true|false>` / `--dag-cache-dir <DIR>`: Content-addressed FNV-1a cache for Stage 2 `ChapterDag` outputs (enabled by default; defaults to `<out_dir>/.liseor_cache` or `LISEOR_CACHE_DIR`) so reruns skip repeated LLM enrichment calls. Available on `liseor dag` and `liseor chapter`.
- `--glossary <pronunciation.json>`: Optional per-book phonetic pronunciation override map (`{"term": "phonetic"}`) applied right before TTS rendering (`blocks.json`), keeping canonical literary text intact in `dag.json` and `CastBible`. Also available on `liseor render`, `liseor book`, and `liseor normalize`.
- `--ml-micropauses=false`: Disable the embedded Classic ML French micro-pause predictor for A/B comparison.
- `--force`: Recompute every stage even if checkpoint JSON files already exist in `--out-dir`.
- `--gemini-tts-model gemini-3.8-flash-tts --env-file .env.local`: Optionally render a Cloud Gemini TTS studio reference WAV alongside (or instead of) local Qwen3-TTS.

---

### Option B — Manual Stage-by-Stage Execution

Executing stages individually lets you inspect, audit, or hand-edit every JSON artifact between steps.

#### Stage 1: Acoustic Prosody & Triple-Source Alignment
```powershell
.\target\release\liseor.exe align `
  --en work\ch02_en.txt `
  --fr work\ch02_fr.txt `
  --aligned work\ch02_aligned.json `
  --audio work\ch02_en.wav `
  --labse-dir models\LaBSE `
  --out-prosody work\ch02\prosody.json `
  --out-triple work\ch02\triple.json
```

#### Stage 2: Hierarchical Narrative DAG
```powershell
# 100% offline deterministic + optional ECAPA-TDNN audio voice clustering
.\target\release\liseor.exe dag `
  --triple work\ch02\triple.json `
  --chapter ch02 `
  --audio work\ch02_en.wav `
  --speaker-model-dir models\Qwen3-TTS-12Hz-1.7B-Base `
  --out work\ch02\dag.json
```
*(Optional: add `--en work\ch02_en.txt --modern-qa-dir models\ModernBookNLP` for Layer-B QA and/or `--gemini-model gemini-3.8-flash --env-file .env.local` for Layer-C surgical dialogue attribution. Content-addressed caching is enabled by default via `--cache-dag=true`; override the cache folder with `--dag-cache-dir` or `LISEOR_CACHE_DIR`, or pass `--cache-dag=false` to force a fresh rebuild.)*

#### Stage 3: Whole-Book 4-Layer Cast Vocal Sheets (Once per Novel)
```powershell
# 100% offline deterministic (or add `--gemini-model gemini-3.8-flash --env-file .env.local` for 1-shot grounded profiling)
.\target\release\liseor.exe cast-bible `
  --chapters-dir work\book_chapters `
  --suffix _fr.txt `
  --book-title "The War of the Worlds" `
  --out-dir work\cast_bible
```
You can open and hand-edit `work\cast_bible\cast_vocal_sheets.json` before running Stages 4 and 5, launch the local React/MUI Studio UI (`liseor studio`), or replay a portable review patch JSON (`liseor apply-review`).

#### Stage 4: 3-Source Valence × Arousal (+ Dominance) Arbitration
```powershell
# With emotion2vec+ Large ONNX SER (requires `--features ser-onnx` build)
.\target\release\liseor.exe arbitrate `
  --dag-json work\ch02\dag.json `
  --prosody-json work\ch02\prosody.json `
  --audio work\ch02_en.wav `
  --ser-model-onnx models\emotion2vec-plus-large-onnx\emotion2vec_plus_large.onnx `
  --cast-bible work\cast_bible\cast_vocal_sheets.json `
  --chapter-index 2 `
  --out work\ch02\dag_arbitrated.json

# Or without ONNX SER (`--reconcile-only`, 0 VRAM)
.\target\release\liseor.exe arbitrate `
  --dag-json work\ch02\dag.json `
  --prosody-json work\ch02\prosody.json `
  --reconcile-only `
  --cast-bible work\cast_bible\cast_vocal_sheets.json `
  --chapter-index 2 `
  --out work\ch02\dag_arbitrated.json
```

#### Stage 5: Classic ML Micro-Pauses & Audio Synthesis
```powershell
# Dry-run script & ML micro-pause preview (0 VRAM, < 0.1s)
.\target\release\liseor.exe render `
  --dag-json work\ch02\dag_arbitrated.json `
  --prosody-json work\ch02\prosody.json `
  --cast-bible work\cast_bible\cast_vocal_sheets.json `
  --chapter-index 2 `
  --out-dir work\ch02_render

# Full local Qwen3-TTS Base ICL synthesis + Rolling F0 Pitch Guard + Studio Mastering DSP
.\target\release\liseor.exe render `
  --dag-json work\ch02\dag_arbitrated.json `
  --prosody-json work\ch02\prosody.json `
  --cast-bible work\cast_bible\cast_vocal_sheets.json `
  --chapter-index 2 `
  --base-model-dir models\Qwen3-TTS-12Hz-1.7B-Base `
  --anchors-dir work\narrator_anchors `
  --out-dir work\ch02_render
```

#### Low-VRAM Quantization (`--quantize q8|q4`)

When your GPU is shared with other workloads (`< 6 GiB` free VRAM), pass `--quantize q8` (or `--quantize q4`) to `liseor render`, `liseor chapter`, `liseor book`, or `ab-test-narrator`:

- **How it works:** Loads `model.safetensors` on CPU RAM first, quantizes the 28 Talker + 5 CodePredictor transformer linear projections tensor-by-tensor directly onto CUDA (`QTensor::quantize_onto`), keeps the 622 MB `text_embedding` table on CPU, and preserves the entire 12 Hz audio decoder/encoder in full F32 precision.
- **Measured trade-off (empirically verified on Chapter 2):**
  - **VRAM & speed:** `+3.68 GiB` real VRAM (`RTF ~0.87–1.00`, virtually identical throughput to BF16).
  - **Audio quality:** Identical vocal timbre, spectral balance, and `-76 dB` studio noise floor (thanks to the intact F32 codec).
  - **Acting expressiveness:** Mild reduction in emotion/acting tag dynamic range on high-drama dialogue shifts (e.g., softer pitch excursion on `tense`/`fear` blocks). Use `--quantize q8` for low-VRAM development, regression checks, and A/B testing; switch back to `--quantize none` (BF16) when rendering final audiobook masters.

---

## 5.5 Zero-VRAM Utilities & Whole-Book Commands

All of the following commands run **100% on CPU (`0 VRAM`)**:

```powershell
# Audit & normalize a French Hard Sci-Fi chapter or full novel before TTS
.\target\release\liseor.exe normalize `
  --input path\to\book_fr.txt `
  --out work\book_fr_norm.txt `
  --audit-json work\hazard_audit.json

# Run acoustic QC on a narrator emotion anchor bank before spending GPU time
.\target\release\liseor.exe check-anchors --anchors-dir path\to\narrator_anchors --strict

# Auto-calibrate out-of-band anchor tempos via pitch-preserving Pure-Rust WSOLA + anti-clipping (0 VRAM)
.\target\release\liseor.exe check-anchors `
  --anchors-dir path\to\narrator_anchors `
  --calibrate-out work\anchors_calibrated

# Extract paired chapters from DRM-free EN & FR EPUB files
.\target\release\liseor.exe ingest-epub --epub path\to\novel_fr.epub --lang fr --out-dir work\chapters
.\target\release\liseor.exe ingest-epub --epub path\to\novel_en.epub --lang en --out-dir work\chapters

# Extract per-chapter 16 kHz WAVs from a chaptered .m4b/.m4a audiobook OR an .mp3 folder (also supports direct .mp3/.m4a/.m4b input in align/chapter/book!)
.\target\release\liseor.exe ingest-m4b --input path\to\audiobook_en.m4b --lang en --out-dir work\audio_en

# French-only mode (0 EN ebook / 0 EN audio required — runs French DAG + Cast Bible + ML micro-pauses + Hard SF normalizer + La Boîte + Qwen3-TTS)
.\target\release\liseor.exe chapter --fr-only --fr work\chapters\ch01_fr.txt --cast-bible work\cast_bible\cast_vocal_sheets.json --base-model-dir models\Qwen3-TTS-12Hz-1.7B-Base --anchors-dir work\anchors_calibrated --out-dir work\ch01_fr_only

# Run whole-book multi-chapter pipeline (shares one Cast Bible, resumable, optional --chapters subset & .m4b output)
.\target\release\liseor.exe book `
  --chapters-dir work\chapters `
  --chapters ch01,ch02,ch03 `
  --audio-dir work\audio_en `
  --aligned-dir work\aligned `
  --book-title "My Novel" `
  --author "Author Name" `
  --labse-dir models\LaBSE `
  --base-model-dir models\Qwen3-TTS-12Hz-1.7B-Base `
  --anchors-dir work\anchors_calibrated `
  --out-dir work\book_out `
  --package-m4b work\book_out\my_novel_fr.m4b

# Package rendered chapter WAVs into a chapter-marked AAC .m4b audiobook (optional --ffmpeg-bin / LISEOR_FFMPEG or --dry-run)
.\target\release\liseor.exe package-m4b `
  --chapters-wav-dir work\rendered_wavs `
  --manifest-json work\chapters\book_manifest_fr.json `
  --title "My Novel" `
  --author "Author Name" `
  --out-m4b work\my_novel_fr.m4b
```

---

## 6. Optional Offline Python Utilities (`scripts/`)

None of these scripts are needed for normal `liseor` execution, but they support offline ML training, objective acoustic auditing, and experimental workflows:

| Script | Purpose |
| :--- | :--- |
| `scripts/train_micropause_ml.py` | Retrain the `L2 LogReg + Depth-3 GBDT` French micro-pause predictor from `MMS_FA`-aligned audio and export `crates/audiobook-dag/assets/micropause_ml_model.json` |
| `scripts/compare_micro_prosody.py` | 100%-coverage `MMS_FA` CTC forced-alignment comparison of pauses, rising comma intonation slopes, and RMS between a reference WAV and local WAV |
| `scripts/pronunciation_qc.py` | Optional local Whisper French pronunciation CER gate over cached per-block WAVs |
| `scripts/praat_psola_output_rhythm.py` | Optional Praat TD-PSOLA output rhythm alignment & parenthetical aside dip ("La Boîte") post-processor |
| `scripts/eval_oracle.py`, `scripts/eval_segments.py` | Objective WORLD/DTW/log-mel acoustic distance evaluators against a reference WAV |
| `scripts/build_lora_dataset.py`, `scripts/train_qwen3_lora.py` | Experimental / paused PEFT LoRA distillation dataset builder and trainer for `Qwen3-TTS-12Hz-1.7B-Base` |

---

## 7. Troubleshooting

- **`nvcc` / Candle preprocessor compile errors on Windows:** Set `$env:CL = '/Zc:preprocessor'` in the same PowerShell session before running `cargo build`.
- **CUDA allocation error / `CUDA_ERROR_ILLEGAL_ADDRESS` on Windows WDDM:** Check `nvidia-smi` for free VRAM. Full BF16 rendering needs `~6–7 GiB` free VRAM; if your GPU only has `~4.5–5.5 GiB` free, add **`--quantize q8`** (`+3.68 GiB` VRAM, test mode) or close competing GPU workloads before rendering final masters.
- **`ser-onnx` fails to locate `onnxruntime.dll`:** Set `$env:ORT_DYLIB_PATH = "path\to\target\release\onnxruntime.dll"`.
- **Cloud Gemini HTTP 429 quota limits:** Per-model daily quotas apply to Gemini TTS endpoints. Use local `--anchors-dir` so local rendering makes **zero** cloud requests.
- **Inspecting ML micro-pauses before rendering:** Run `liseor render ...` without `--base-model-dir` (or `liseor chapter --stop-after blocks`) and inspect `ml_micropauses` inside `blocks.json`.
