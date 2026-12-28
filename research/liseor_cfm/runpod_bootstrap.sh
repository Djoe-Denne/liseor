#!/usr/bin/env bash
# Ephemeral RunPod RTX 5090 / H100 bootstrap script for Liseor-CFM v2 (AudioVAE 48 kHz + EARS).
# Preserves the container's preinstalled CUDA 12.8 torch/torchaudio stack (Blackwell sm_120).
set -euo pipefail

# Fast 8-second outbound speed check to HuggingFace CDN before burning GPU time on a choked host
HF_SPEED_BPS=$(curl -sS -L --max-time 10 -r 0-10485759 -o /dev/null -w '%{speed_download}' "https://huggingface.co/openbmb/VoxCPM2/resolve/main/audiovae.pth" 2>/dev/null || echo "0")
HF_SPEED_MBPS=$(python3 -c "print(f'{float(\"${HF_SPEED_BPS:-0}\") / (1024*1024):.2f}')")
echo "[liseor-cfm] Pod HF outbound speed: ${HF_SPEED_MBPS} MB/s"
python3 -c "import sys; s=float('${HF_SPEED_MBPS}'); sys.exit(0 if s >= 3.0 else 1)" || {
  echo "[liseor-cfm] ERROR: Choked pod outbound network (${HF_SPEED_MBPS} MB/s < 3.0 MB/s) — aborting early!"
  exit 42
}

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq espeak-ng ffmpeg libsndfile1 gcc > /dev/null

# Compile C/OpenMP Monotonic Alignment Search kernel (kept for legacy Mel tests)
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
gcc -O3 -fopenmp -shared -fPIC "$SCRIPT_DIR/liseor_cfm/mas_kernel.c" -o "$SCRIPT_DIR/liseor_cfm/libmas.so"

# Install lightweight missing packages without touching container torch/torchaudio.
# pydantic is required by standalone Apache-2.0 VoxCPM2 AudioVAE v2 (`audio_vae_v2.py`).
# IMPORTANT: faster-whisper depends on CPU `onnxruntime`, which overwrites `onnxruntime-gpu`
# if installed in the same pip invocation! Install base deps first, then uninstall CPU
# `onnxruntime` and force-reinstall `onnxruntime-gpu==1.24.4` (CUDA 12 + cuDNN 9) cleanly.
python3 -m pip install -q --break-system-packages pydantic vocos soundfile librosa einops safetensors tqdm transformers huggingface-hub faster-whisper 2>/dev/null \
  || python3 -m pip install -q pydantic vocos soundfile librosa einops safetensors tqdm transformers huggingface-hub faster-whisper
python3 -m pip uninstall -y -q onnxruntime 2>/dev/null || true
python3 -m pip install -q --break-system-packages --force-reinstall --no-deps "onnxruntime-gpu==1.24.4" 2>/dev/null \
  || python3 -m pip install -q --force-reinstall --no-deps "onnxruntime-gpu==1.24.4"

echo "[liseor-cfm] Environment ready:"
python3 -c "import torch, torchaudio, pydantic, transformers, faster_whisper, onnxruntime; prov = onnxruntime.get_available_providers(); print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'pydantic:', pydantic.__version__, 'ort:', onnxruntime.__version__, 'ort_providers:', prov, 'gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'); assert (not torch.cuda.is_available()) or ('CUDAExecutionProvider' in prov), f'Missing CUDAExecutionProvider: {prov}'"
espeak-ng --version | head -n 1
ls -lh "$SCRIPT_DIR/liseor_cfm/libmas.so"
