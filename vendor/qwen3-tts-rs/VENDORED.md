# Vendored `qwen3-tts-rs`

- **Upstream repository**: <https://github.com/TrevorS/qwen3-tts-rs>
- **License**: MIT (see `Cargo.toml`)
- **Base commit**: `711ceee07cad92673f86de8997bdf54c30caa49f`

## Local Modifications in `liseor`

This vendored copy removes upstream `.git/`, `target/`, and sample audio/image assets, and carries targeted patches required for expressive French audiobook rendering on Windows CUDA GPUs:

1. **`src/lib.rs`**:
   - Parse `config.json` inside `Qwen3TTS::from_paths` to accurately detect `Base` / `CustomVoice` / `VoiceDesign` variants.
   - Skip loading the ICL `speech_encoder` on `VoiceDesign` and `CustomVoice` checkpoints (saving ~350–450 MB VRAM).
   - Add `synthesize_custom_voice_with_instruct_timing` for 1.7B CustomVoice style/emotion instruction framing.
   - Drop temporary weight maps immediately after model assembly and expose `trim_cuda_mempool` + observational `cuda_memory_info` to prevent Windows WDDM shared-VRAM spilling across multi-clause audiobook loops.
   - Add `QuantizeMode` (`None`, `Q8_0`, `Q4K`) and `Qwen3TTS::from_pretrained_quantized`, loading `model.safetensors` on CPU first so GPU VRAM never spikes to BF16 size while keeping the 12 Hz audio codec in full F32 precision.
2. **`src/models/transformer.rs` & `src/models/code_predictor.rs`**:
   - Add `QuantizeSource` and `LinearLayer` (`Dense` / `Quantized(QMatMul)`) compressing Talker (28 layers) and CodePredictor (5 layers) linear projections tensor-by-tensor directly from CPU onto the target device via `QTensor::quantize_onto` (zero temporary GPU F32 round-trip).
3. **`src/models/talker.rs`**:
   - Add `prefill_custom_voice_with_instruct` matching official Qwen3-TTS `<|im_start|>user\n{instruct}<|im_end|>\n` embedding prefixing while preserving discrete speaker tokens.
   - Add `from_weights_with_config_dtype_quantized` and keep the 622 MB `[151936, 2048]` `text_embedding` table resident on CPU in quantized mode (`0 MB` VRAM, ~0.05 ms prefill lookup, zero precision loss).

### Empirical Quantization Trade-Off (`--quantize q8`)

- **VRAM & Speed:** Real CUDA footprint drops from `~5.5–6.0 GiB` (BF16) to **`+3.68 GiB`** (`Q8_0`), fitting alongside other GPU workloads with `< 5 GiB` free VRAM at unchanged inference speed (`RTF ~0.87–1.00`).
- **Audio Quality vs Acting:** Because the 12 Hz audio codec stays full F32, voice timbre, spectral cleanliness, and `-76 dB` noise floor match BF16 identically. However, `Q8_0` exhibits a mild reduction in emotion/acting tag expressiveness on high-drama dialogue shifts (`-0.6` to `-1.9` st F0 excursion on tense/fear blocks). Use `--quantize q8` for low-VRAM validation and iteration; prefer `--quantize none` (BF16) for final audiobook masters.
