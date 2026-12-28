# Liseor-CFM v1 — Technical Specification

## Purpose

`Liseor-CFM` is a compact (`~35-45M` acoustic parameters + frozen `13M` `Vocos 24 kHz` vocoder), MIT-licensed, non-autoregressive Optimal-Transport Conditional Flow Matching (OT-CFM) acoustic synthesizer designed exclusively as an **obedient execution engine** downstream of the deterministic `Liseor` narrative DAG (and its optional upstream LLM dialogue-enrichment pass).

The model is intentionally **not** trained to guess literary semantics, character attribution, or dramatic pauses from raw prose. All structural intelligence remains inspectable and editable in the DAG; `Liseor-CFM` executes the resulting score with strict temporal accuracy (`<= 11 ms` frame resolution, well inside the `<= 100 ms` budget) and organic continuity.

---

## Core Two-Track Architecture

### Track A — Phoneme & Explicit Timing Track
- Input tokens: French IPA phonemes + explicit structural/non-verbal tokens (`<sil>`, `<breath>`, `<sigh>`, `<gasp>`, `<word_sep>`, `<clause_sep>`).
- Frame rate: `24,000 Hz`, `hop_length = 256` -> **`10.6667 ms / frame`**.
- **Exact duration overrides**:
  - Default mode: the `DurationPredictor` estimates natural frame counts conditioned on Track B.
  - Surgical override mode: any token carrying `duration_ms` (e.g. `<sil:600ms>` -> `56` frames) or `stretch_factor` (e.g. stretching phoneme index `1` of `/v/ /a/ /s/ /t/` by `2.4x`) overrides the predictor **before** the `LengthRegulator`.
  - Guarantee: pause and phoneme-stretch timing is exact to `+-10.67 ms` by construction.

### Track B — 4-Channel Disentangled Direction Bus (Zero Spoken-Tag Leakage)
Track B enters strictly via AdaLN / FiLM conditioning and never shares vocabulary with Track A, making spoken control tags physically impossible.

1. **Channel 1 — Timbre (`Speaker ID` derived from `Archetype ID`)**:
   - `192-d` speaker embedding (`ECAPA-TDNN` extracted from a **different random clip** of the same speaker during training to prevent emotion leakage) and/or a learnable `Archetype` embedding (`16` archetypes) plus per-book speaker instance offset.
   - Supports both single-narrator mode (one timbre + style modulation) and full-cast mode (distinct timbres per speaker) identically.
2. **Channel 2 — Character Idiolect (`4-d` continuous vector)**:
   - `[base_pace_ratio, f0_rel_median_st, vowel_stretch_bias, rms_dynamic_norm]`.
   - Enables zero-retraining transfer of character delivery traits extracted from an English audiobook onto a French speaker.
3. **Channel 3 — Instantaneous Acting & Narrator Contamination (`6 + 6 = 12-d` continuous vectors per phoneme)**:
   - `emotion_vec[6]`: continuous weights over `(neutral, anger, fear, sad, tense, ironic)`.
   - `vocal_mode_vec[6]`: continuous multi-label weights over `(normal, whisper, shout, gravel, tremor, breathy)`.
   - Continuous vectors natively support **orthogonal combinations** (`fear=1.0` + `shout=0.9` vs `fear=1.0` + `whisper=0.8, tremor=0.7, breathy=0.7`) and **smooth narrator emotional contamination** (`Timbre = Narrator` locked while `fear` decays `0.55 -> 0.25 -> 0.0` across adjacent incises and narration).
   - Upstream lexical normalization (`LexicalDirector`) projects rich French/English acting verbs and adjectives (`hurle`, `aboie`, `chevrotante`, `haletante`) onto these canonical axes.
4. **Channel 4 — Local Acoustic Contours (overridable per phoneme)**:
   - Relative `F0` (semitones vs speaker median), relative energy (`z-score`), and roughness/voicing cues.
   - Predicted by `ProsodyPredictor` by default and optionally overridden per phoneme by the DAG.

### Zero-Stitch Window Chaining (Prefix Inpainting)
- During OT-CFM training, `50%` of batches expose an unmasked `0.5-2.5 s` target mel prefix (`loss_mask = 0` on prefix, `1` on suffix).
- At inference, consecutive `12-20 s` dramatic windows condition on the last `1.5 s` of the previous generated mel, ensuring continuous timbre, breath decay, and room tone without boundary clicks or prosodic resets.

---

## Five Go/No-Go Acceptance Tests (Run on Unseen Synthetic French Script)

1. **Clock Test**: `<sil:600ms>` yields measured silence within `+-25 ms` (hard threshold `<= 100 ms`).
2. **Surgical Phoneme Stretch**: stretching vowel phoneme `/a/` in `/v/ /a/ /s/ /t/` by `2.4x` elongates `/a/` cleanly without distorting `/v/`, `/s/`, `/t/`.
3. **Narrator Contamination**: locked `Timbre = Narrator` sweeping `fear = 0.0 -> 0.55 -> 0.15` shifts tension without voice/timbre jump.
4. **Zero-Tag-Leak**: Track B overrides (`fear + shout`, `fear + whisper + tremor`) never inject extra phonemes.
5. **Zero-Stitch Inpainting**: two chained windows show minimal mel boundary jump across the `1.5 s` overlap transition.

---

## Licensing & Data Governance

- All code under `research/liseor_cfm/` is copyright-free and MIT-compatible.
- Private commercial audiobooks used during early local/RunPod R&D PoCs must remain strictly in gitignored `work/liseor_cfm_data/` (or ephemeral RunPod Secure Cloud pods purged immediately after checkpoint retrieval) and **must never be distributed or committed**.
- Any distributable checkpoint must be trained exclusively on permissive (`CC-BY`, `CC0`, Public Domain) or explicitly licensed studio datasets.
