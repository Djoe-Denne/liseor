# Vendored `qwen3-tts-rs`

- **Upstream repository**: <https://github.com/TrevorS/qwen3-tts-rs>
- **License**: MIT (see `Cargo.toml`)
- **Base commit**: `711ceee07cad92673f86de8997bdf54c30caa49f`

## Local Modifications in `liseor`

This vendored copy removes upstream `.git/`, `target/`, and sample audio/image assets, and carries two targeted patches required for expressive French audiobook rendering on Windows CUDA GPUs:

1. **`src/lib.rs`**:
   - Parse `config.json` inside `Qwen3TTS::from_paths` to accurately detect `Base` / `CustomVoice` / `VoiceDesign` variants.
   - Skip loading the ICL `speech_encoder` on `VoiceDesign` and `CustomVoice` checkpoints (saving ~350–450 MB VRAM).
   - Add `synthesize_custom_voice_with_instruct_timing` for 1.7B CustomVoice style/emotion instruction framing.
   - Drop temporary weight maps immediately after model assembly and expose `trim_cuda_mempool` + observational `cuda_memory_info` to prevent Windows WDDM shared-VRAM spilling across multi-clause audiobook loops.
2. **`src/models/talker.rs`**:
   - Add `prefill_custom_voice_with_instruct` matching official Qwen3-TTS `<|im_start|>user\n{instruct}<|im_end|>\n` embedding prefixing while preserving discrete speaker tokens.
