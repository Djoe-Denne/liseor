# Liseor Studio

Local, zero-cloud editorial UI for Human-in-the-Loop review of Liseor's 4-layer Cast Bible (`cast_vocal_sheets.json`) and per-chapter Narrative DAG (`dag.json`).

Built with **React 19 + TypeScript + Material UI (MUI v7)** and served directly by `liseor studio` (`crates/audiobook-dag/src/studio.rs`) over Liseor's hexagonal review ports (`CastReviewPort` / `ChapterReviewPort`).

## Capabilities

- **Cast Bible & Arcs (Layers 1–3)**: edit canonical names, EN/FR aliases, physical vocal anatomy, accent/sociolect, Glokta Rule (`apply_to_internal_monologue`), `SocialPosture`, `TemperamentKind`, chapter-scoped `ArcModifier` ranges, explicit ICL vocal overrides (`pitch_shift_override_st`, `pace_scale_override`, `rms_offset_override_db`, `anchor_bias`, custom WAV anchor), and merge duplicate character extractions atomically across both Cast Bible and Chapter DAG.
- **Chapter Script (Layer 4)**: filter by dialogues, flagged review nodes, speaker, or text; inspect/edit per-node speaker attribution, emotion, rhetorical stance, pacing, intensity, pauses, French text, and clickable tonic-vowel word emphases; play the aligned reference audiobook clip inline.
- **Compiled Blocks Preview**: inspect the live compiled `SingleNarratorBlock` stream (`pitch_st`, `pace`, `target_rms_db`, `emotion`, vocal cue, word emphases) after every save.
- **Live Voice Auditioning (`AuditionPort`):** Optionally pass `--base-model-dir` + `--anchors-dir` to `liseor studio` to synthesize any character dialogue line (even using unsaved slider drafts!), script node, or compiled block on demand through local `Qwen3-TTS-12Hz-1.7B-Base` ICL (lazy-loaded on first click, with 1-click GPU VRAM unload in the header).
- **Portable Review Patches**: export all human edits as a deterministic `ReviewPatchFile` JSON replayable headlessly via `liseor apply-review`.

## Build (for embedded serving by `liseor studio`)

```bash
cd studio
npm install
npm run build
```

Then serve directly from Rust (zero Node runtime needed once `studio/dist/` is built):

```bash
liseor studio \
  --cast-bible work/my_book/cast_vocal_sheets.json \
  --dag-json work/my_book/ch01/dag.json \
  --audio work/my_book/ch01/ref_16k.wav \
  --base-model-dir H:/models/qwen3-tts/Qwen3-TTS-12Hz-1.7B-Base \
  --anchors-dir work/my_book/anchors \
  --mastering studio-raw \
  --chapter-index 1 \
  --style theatrical
```

Open `http://127.0.0.1:3410`.

## Development (Hot Reload)

Run `liseor studio` on port `3410` and start Vite in another terminal:

```bash
cd studio
npm run dev
```

Vite proxies `/api/*` requests to `http://127.0.0.1:3410`.
