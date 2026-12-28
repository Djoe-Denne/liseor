# Liseor TTS Research (`research/`)

Expressive 48 kHz French audiobook & theatrical TTS training pipelines paired natively with Liseor's deterministic narrative DAG (`crates/audiobook-dag`).

> **Data & Copyright Boundary:** No training datasets, voice anchors, commercial audiobooks, ebooks, transcripts, or trained model weights are tracked in this repository. All `.wav`, `.mka`, `.m4b`, `.epub`, `.npz`, `.safetensors`, `.pt`, and `work/` directories are strictly excluded via `.gitignore`.

---

## Sub-Packages

### 1. `research/liseor_voxcpm2` — **Liseor-Director × VoxCPM 2 (48 kHz Multi-Turn LoRA)** *(Primary)*

Adapts the open-source [`openbmb/VoxCPM2`](https://huggingface.co/openbmb/VoxCPM2) (`Apache-2.0`, 2B `MiniCPM4` + `Local DiT` + continuous 25 Hz 64-d `AudioVAE v2` at 48 kHz) into a **continuous, zero-stitch theatrical audiobook reader** steered by Liseor's narrative DAG:

- **2-Stage Voice Casting + Zero-Shot Multi-Speaker Lock:** Generates synthetic character/narrator voice anchors from natural-language tags (via `VoxCPM 2` Voice Design) or clones any authorized 6-second 48 kHz reference clip while keeping `AudioVAE`, `VoxCPMLocEnc` (`feat_encoder`), and `embed_tokens` **100% frozen** during LoRA training so zero-shot cloning never drifts.
- **Interleaved Multi-Turn Continuous KV-Cache Engine (`multiturn_engine.py`):**
  - Packs multi-turn scenes (`Narration` → `Dialogue` → `Attribution` → `InternalMonologue`) into a single continuous causal sequence `[103, ref_patches, 104, (instruction_0) text_0, 101, A_0, 102, (instruction_1) text_1, 101, A_1, 102, ...]`.
  - Places every French acting instruction inside `VoxCPM 2`'s native turn-head control slot `(...)`, guaranteeing **zero spoken tag leakage** while preserving emotional contamination across turns in the live KV-cache, continuous `Local DiT` boundary conditioning (`cond = A_{k-1}[-1]`), rolling KV-cache continuation for arbitrary chapter lengths, and **single-pass / streaming 48 kHz `AudioVAE v2` decoding** (zero waveform stitching).
  - Supports deterministic latent pause clock enforcement (`160 ms` patch / `40 ms` frame resolution) right after `101` (`audio_start_token`), matching causal training dynamics bit-for-bit.
- **Open-Vocabulary French Semantic Tag Compiler (`tag_grammar.py`):**
  - Synthesizes varied natural-language French directions covering literary role, narrator emotional contamination, 7-axis emotion, vocal modes (*chuchotement*, *voix rauque qui aboie*, *voix chevrotante et haletante*), measured final F0 cadence (*chute grave finale* vs *question montante*), calibrated pauses (`pause de 600ms`), and focal word vowel stretching (`en étirant longuement le mot « vaste »`), while enforcing the Internal-Monologue Rule (physical vocal projection applies to spoken `Dialogue`, never `InternalMonologue`).
- **Zero-GPU Pre-Encoded Dataset Builder & Memory-Optimal BF16 LoRA Trainer (`dataset_builder.py`, `train_lora.py`):**
  - Reconstructs exact word-level orthographic spans, phoneme stretch ratios, and pause clocks from pre-encoded 25 Hz `AudioVAE v2` shards + EARS expressive studio clips.
  - `forward_efficient` skips running the 12-layer `Local DiT` on `loss_mask == 0` tokens, cutting DiT activation VRAM and FLOPs by ~50% at identical mathematical loss.

#### Quick CPU Verification (0 GPU Required)

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH=research/liseor_voxcpm2/tests \
  python -m unittest discover -s research/liseor_voxcpm2/tests -v
```

---

### 2. `research/liseor_cfm` — **Liseor-CFM v2 (65M Phoneme-Clocked AudioVAE 48 kHz Flow Matching)** *(Experimental Baseline & Alignment Harness)*

Provides our standalone phoneme-aligned corpus preparation & forced-alignment toolkit (`MMS_FA` + `wav2vec2` CTC + `emotion2vec+` ONNX + `VoxCPM2 AudioVAE v2` pre-encoding) alongside a lightweight 65M Conditional Flow Matching model featuring **Adaptive Projected Guidance (APG)**, **CFG-Zero\***, and **Unconditional Prefix Purification**.

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH=research/liseor_cfm \
  python -m unittest discover -s research/liseor_cfm/tests -v
```
