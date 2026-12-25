# Liseor agent instructions

## Architecture

- Liseor is a local-first, Pure-Rust (`0 Python` at inference) expressive French audiobook dubbing pipeline organized as a 4-crate workspace (`audiobook-prosody`, `audiobook-align`, `audiobook-dag`, `audiobook-tts`) plus vendored `vendor/qwen3-tts-rs`.
- Preserve the **Zero-LLM-first** principle: deterministic parsers, acoustic DSP, embeddings (`LaBSE` / `multilingual-e5`), optional local ONNX SER (`emotion2vec+`), and the embedded Classic ML micro-pause predictor handle structural work locally before any optional escalation.
- Keep **voice identity** (`MasteringPreset`: `defizz-clean` | `studio-raw` + 8-anchor WAV bank) orthogonal to **delivery style** (`ReadingStyle`: `neutral` | `literary` | `theatrical` | `faithful` -> `ReadingProfile` + per-anchor `AnchorProfileRule`).
- Preserve the **Glokta Rule** in `CastBible` local ICL conditioning: physical vocal shifts (`character_pitch_shift_st`, `character_pace_scale`) apply to spoken `Dialogue` only and remain neutral on `InternalMonologue`.
- Apply anchor conditioning (WSOLA tempo scaling, Catmull-Rom pitch shift) **strictly to cached ICL reference prompts** — never time-stretch or pitch-shift synthesized output waveforms.
- Do not add mid-paragraph `Neutral <-> Ironic` anchor swaps on `Qwen3-TTS-1.7B-Base` ICL; swapping between anchors with different baseline pitches introduces audible timbre cliffs.
- Document every patch to `vendor/qwen3-tts-rs` cleanly (see `vendor/qwen3-tts-rs/VENDORED.md`). The vendored `CodePredictor` must keep stochastic `subtalker` sampling (`dosample=true`, `temperature=0.9`, `top_k=50`, `top_p=1.0`) rather than greedy `argmax`, which strips fine residual RVQ vocal texture.
- Keep `--breath` disabled (`false`) by default; synthetic pink-noise breaths can sound abrupt in natural pauses.
- For synthetic `Qwen3-TTS-12Hz-1.7B-VoiceDesign` anchors, write `instruct` strictly in pure Chinese or pure English (never mixed French, fake Hz targets, or conflicting low+bright descriptors). Native Chinese descriptors (`低音炮`/`烟嗓`/`沙哑`/`颗粒感`/`气泡音`) unlock deep gravelly voices; transfer them to pure native French via `Base` **`x_vector_only_mode=True`**, or toggle **`ICL` (`x_vector_only_mode=False`)** with the source transcript only when an intentional foreign accent is desired (verified ZH/EN; `Italian`/`Russian` rolled-R via `x_vector_only=True` + `language=` override).

## Explore and verify

- **Rust Code MCP (`rust-code-mcp`)** is primary for workspace impact analysis and HIR graph queries (`build_hypergraph`, `who_uses`, `who_calls`, `calls_from`). Always pass explicit `directory: "C:\\Users\\djden\\source\\repos\\audiobook-dub"` and refresh the hypergraph after significant Rust or Cargo edits.
- **Serena**: never call `activate_project` on a shared 1MCP connection bound to another repository. Only use Serena symbol tools when the connection is confirmed to be rooted at `audiobook-dub`.
- **QMD (`liseor-wiki`)**: search the local gitignored Obsidian wiki (`obsidian-wiki/`) via `qmd` before re-investigating settled experiments or historical benchmarks.
- **Context Mode**: use `context-mode` for large build/test/audio logs and multi-file analysis.
- **Native grep / file reads**: use exact search for literal identifiers, error strings, and configuration keys.
- On Windows, run Cargo **natively, one invocation per workspace at a time**.
- Always run formatting, unit tests, lints, and release builds as **separate commands**:
  1. `cargo fmt --all --check`
  2. `cargo test --workspace`
  3. `cargo clippy --workspace --all-targets -- -D warnings`
  4. `cargo clippy --package audiobook-dag --all-targets --features forced-align,ser-onnx -- -D warnings`
  5. For CUDA builds on Windows MSVC, set `$env:CL = '/Zc:preprocessor'` before `cargo build --release --bin liseor --features cuda,forced-align,ser-onnx`.
- For `vendor/qwen3-tts-rs` changes, also run `cargo test --lib` inside `vendor/qwen3-tts-rs`.
- **Always run the full pipeline (`liseor chapter` or `liseor book`)** when validating user-facing audio quality. Avoid ad-hoc excerpt scripts that skip Stage 3 (`CastBible`), Stage 4 (`SER`), or deterministic block fusion, as they bias representative quality.
- Respect sequential VRAM discipline: load and drop each GPU model in its own stage scope and avoid killing user processes or adding RAM/VRAM-threshold job aborts.

## Copyright, ethics, and data boundaries

- **NEVER commit, push, or send externally** copyrighted book text, commercial audiobooks, narrator voice clones, proper nouns from copyrighted test novels, or verbatim excerpts.
- Keep all local experiments, test corpora, Whisper transcriptions, and session-specific notes strictly inside gitignored directories: `work/`, `obsidian-wiki/`, `.obsidian/`, and external model stores (e.g. `H:\models\`).
- Scrub all unit test fixtures and committed documentation (`README.md`, `docs/`, `AGENTS.md`) to 100% synthetic generic prose or verified Public Domain material (`examples/wotw_ch02/`).
- Never commit secrets or `.env.local` files. Only use synthetic, owned, or authorized voices.

## Documentation language and wiki workflow

- Write all new and revised documentation prose, comments, and commit messages in English; communicate with the user in their preferred language.
- Keep `obsidian-wiki/` (indexed by QMD collection `liseor-wiki`) updated with local experiment logs and session syntheses; promote only generic, copyright-free engineering decisions into `docs/` and `AGENTS.md`.
- Always check `git diff` for copyrighted names/excerpts before committing and pushing to `main`.
