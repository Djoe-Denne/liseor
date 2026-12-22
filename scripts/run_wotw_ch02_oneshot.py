"""One-shot reproducible runner for *The War of the Worlds* Chapter 2 (Public Domain).

Run on a freshly cloned `liseor` repository to execute either:
  - `--mode smoke`   : Instant 0-download, 0-GPU offline test over committed `examples/wotw_ch02/` fixtures.
  - `--mode preview` : End-to-end local French audiobook preview (`N24..N27`, ~25s audio) — automatically
                       downloads LibriVox Public Domain EN audio, open-source Hugging Face models (`LaBSE`,
                       `Qwen3-TTS-12Hz-1.7B-Base`, optional `wav2vec2-base-960h` & `emotion2vec+`), and
                       an open-source CC-BY-4.0 French narrator anchor (or uses `--anchors-dir` / `--ref-neutral-wav`).
  - `--mode full`    : Full Chapter 2 (`N0..N85`, 86 nodes / 56 fused blocks) end-to-end.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request

LIBRIVOX_CH02_URL = (
    "https://archive.org/download/war_worlds_solo_librivox/warofworlds_b1_ch02_wells.mp3"
)
LIBRIVOX_CH02_OFFSET_MS = 19_750

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = REPO_ROOT / "examples" / "wotw_ch02"


def run_cmd(cmd: list[str], env: dict[str, str] | None = None, cwd: Path | None = None) -> None:
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, env=env, cwd=str(cwd or REPO_ROOT))


def liseor_bin_path() -> Path:
    exe = "liseor.exe" if os.name == "nt" else "liseor"
    return REPO_ROOT / "target" / "release" / exe


def build_liseor(cpu_only: bool, with_wav2vec2: bool, with_ser: bool) -> Path:
    env = os.environ.copy()
    cmd = ["cargo", "build", "--release", "-p", "audiobook-dag", "--bin", "liseor"]
    features: list[str] = []
    if cpu_only:
        cmd.append("--no-default-features")
        features.append("cpu")
        if with_wav2vec2:
            features.append("forced-align")
    else:
        if os.name == "nt":
            env.setdefault("CL", "/Zc:preprocessor")
        if with_wav2vec2:
            features.append("forced-align-cuda")
    if with_ser:
        features.append("ser-onnx")
    if features:
        cmd.extend(["--features", ",".join(features)])
    run_cmd(cmd, env=env)
    return liseor_bin_path()


def ensure_hf_model(repo_id: str, local_dir: Path, allow_patterns: list[str] | None = None) -> Path:
    if local_dir.exists() and any(local_dir.iterdir()):
        print(f"[cache] Reusing model directory: {local_dir}")
        return local_dir
    local_dir.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import snapshot_download

        print(f"[download] Hugging Face {repo_id} -> {local_dir} ...", flush=True)
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(local_dir),
            allow_patterns=allow_patterns,
        )
        return local_dir
    except ImportError:
        hf_cli = shutil.which("hf") or shutil.which("huggingface-cli")
        if not hf_cli:
            raise RuntimeError(
                f"Install `huggingface_hub` (`pip install -r scripts/requirements.txt`) or `hf` CLI to download {repo_id}."
            )
        cmd = [hf_cli, "download", repo_id, "--local-dir", str(local_dir)]
        run_cmd(cmd)
        return local_dir


def ensure_librivox_ch02_wav(work_dir: Path) -> Path:
    wav_path = work_dir / "ch02_en_16k.wav"
    if wav_path.exists() and wav_path.stat().st_size > 1_000_000:
        print(f"[cache] Reusing LibriVox Chapter 2 WAV: {wav_path}")
        return wav_path

    work_dir.mkdir(parents=True, exist_ok=True)
    mp3_path = work_dir / "warofworlds_b1_ch02_wells.mp3"
    if not mp3_path.exists() or mp3_path.stat().st_size < 1_000_000:
        print(f"[download] Public Domain LibriVox Ch. 2 MP3 -> {mp3_path} ...", flush=True)
        urllib.request.urlretrieve(LIBRIVOX_CH02_URL, mp3_path)

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        run_cmd(
            [
                ffmpeg,
                "-y",
                "-i",
                str(mp3_path),
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "pcm_s16le",
                str(wav_path),
            ]
        )
        return wav_path

    # Pure-Python fallback via torchaudio + soundfile if ffmpeg is absent
    try:
        import soundfile as sf
        import torchaudio

        wav, sr = torchaudio.load(str(mp3_path))
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        if sr != 16_000:
            wav = torchaudio.functional.resample(wav, sr, 16_000)
        sf.write(str(wav_path), wav.squeeze(0).numpy(), 16_000, subtype="PCM_16")
        return wav_path
    except Exception as exc:
        raise RuntimeError(
            "Could not decode LibriVox MP3 to 16 kHz mono WAV. Install `ffmpeg` (recommended) "
            f"or `torchaudio` + `soundfile`. Underlying error: {exc}"
        ) from exc


def ensure_open_french_anchor(work_dir: Path) -> tuple[Path, str]:
    """Fetch 1 CC-BY-4.0 French deep-male narrator clip from `ylacombe/cml-tts` (speaker 4482)."""
    anchor_dir = work_dir / "open_anchor_cml_fr"
    wav_path = anchor_dir / "neutral.wav"
    txt_path = anchor_dir / "neutral.txt"
    if wav_path.exists() and txt_path.exists() and wav_path.stat().st_size > 10_000:
        print(f"[cache] Reusing open-source CC-BY-4.0 French anchor: {wav_path}")
        return wav_path, txt_path.read_text(encoding="utf-8").strip()

    try:
        from datasets import load_dataset
        import numpy as np
        import soundfile as sf
    except ImportError as exc:
        raise RuntimeError(
            "No `--anchors-dir` or `--ref-neutral-wav` provided, and `datasets` + `soundfile` "
            "are not installed to auto-fetch the CC-BY-4.0 French voice (`ylacombe/cml-tts`).\n"
            "Either run `pip install datasets soundfile` OR pass `--ref-neutral-wav <your_voice.wav> --ref-neutral-text \"...\"`."
        ) from exc

    anchor_dir.mkdir(parents=True, exist_ok=True)
    print(
        "[download] Streaming 1 CC-BY-4.0 French narrator clip from `ylacombe/cml-tts` (french/test) ...",
        flush=True,
    )
    ds = load_dataset("ylacombe/cml-tts", "french", split="test", streaming=True)
    chosen = None
    fallback = None
    for row in ds:
        text = (row.get("text") or "").strip()
        audio = row["audio"]
        sr = int(audio["sampling_rate"])
        arr = np.asarray(audio["array"], dtype=np.float32)
        dur = len(arr) / max(sr, 1)
        if not (5.5 <= dur <= 13.5) or len(text) < 60:
            continue
        if str(row.get("speaker_id", "")) == "4482":
            chosen = (arr, sr, text)
            break
        if fallback is None:
            fallback = (arr, sr, text)
    pick = chosen or fallback
    if pick is None:
        raise RuntimeError("Failed to stream a suitable French reference clip from ylacombe/cml-tts.")

    arr, sr, text = pick
    # Keep ~6.5-10s clean mono float PCM for stable Qwen3-TTS ICL conditioning
    max_samples = int(10.0 * sr)
    arr = arr[:max_samples]
    sf.write(str(wav_path), arr, sr, subtype="PCM_16")
    txt_path.write_text(text + "\n", encoding="utf-8")
    print(f"[ready] Saved open-source French anchor ({len(arr)/sr:.1f}s @ {sr} Hz) -> {wav_path}")
    return wav_path, text


def main() -> None:
    ap = argparse.ArgumentParser(
        description="One-shot reproducible runner for Liseor on Public Domain War of the Worlds Chapter 2."
    )
    ap.add_argument(
        "--mode",
        choices=("smoke", "preview", "full"),
        default="preview",
        help="`smoke` = 0-download dry-run; `preview` = N24..N27 (~25s audio); `full` = full Ch. 2 (86 nodes)",
    )
    ap.add_argument("--models-dir", type=Path, default=REPO_ROOT / "models")
    ap.add_argument("--work-dir", type=Path, default=REPO_ROOT / "work" / "oneshot_ch02")
    ap.add_argument("--anchors-dir", type=Path, default=None, help="Optional local emotion anchor bank directory")
    ap.add_argument("--ref-neutral-wav", type=Path, default=None, help="Optional single French narrator reference WAV")
    ap.add_argument("--ref-neutral-text", type=str, default=None, help="Exact French transcript of --ref-neutral-wav")
    ap.add_argument(
        "--with-wav2vec2",
        action="store_true",
        help="Run Stage 0 live via integrated `wav2vec2-rs` (`facebook/wav2vec2-base-960h`) instead of committed ch02_aligned.json",
    )
    ap.add_argument(
        "--with-ser",
        action="store_true",
        help="Enable Stage 4 `emotion2vec+ Large` ONNX SER (`--features ser-onnx`)",
    )
    ap.add_argument("--cpu", action="store_true", help="Build and run strictly on CPU (no CUDA toolkit required)")
    ap.add_argument("--skip-build", action="store_true", help="Reuse existing target/release/liseor binary")
    args = ap.parse_args()

    bin_path = liseor_bin_path()
    if not args.skip_build or not bin_path.exists():
        bin_path = build_liseor(args.cpu, args.with_wav2vec2, args.with_ser)

    if args.mode == "smoke":
        out_dir = args.work_dir / "smoke_out"
        run_cmd(
            [
                str(bin_path),
                "render",
                "--dag-json",
                str(FIXTURES_DIR / "ch02_dag_arbitrated.json"),
                "--prosody-json",
                str(FIXTURES_DIR / "ch02_prosody.json"),
                "--cast-bible",
                str(FIXTURES_DIR / "cast_vocal_sheets.json"),
                "--chapter-index",
                "2",
                "--out-dir",
                str(out_dir),
            ]
        )
        print(f"\n[OK] Offline smoke test succeeded! Inspect: {out_dir / 'blocks.json'}")
        return

    # 1. Public-domain English Chapter 2 audio
    en_wav = ensure_librivox_ch02_wav(args.work_dir)

    # 2. Local Hugging Face models
    labse_dir = ensure_hf_model(
        "sentence-transformers/LaBSE",
        args.models_dir / "LaBSE",
        allow_patterns=["*.json", "*.txt", "model.safetensors", "tokenizer*"],
    )
    qwen_base_dir = ensure_hf_model(
        "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        args.models_dir / "Qwen3-TTS-12Hz-1.7B-Base",
    )
    wav2vec2_dir: Path | None = None
    if args.with_wav2vec2:
        wav2vec2_dir = ensure_hf_model(
            "facebook/wav2vec2-base-960h",
            args.models_dir / "wav2vec2-base-960h",
            allow_patterns=["config.json", "vocab.json", "model.safetensors"],
        )
    ser_onnx: Path | None = None
    if args.with_ser:
        ser_dir = ensure_hf_model(
            "Voldorn/emotion2vec-plus-large-onnx",
            args.models_dir / "emotion2vec-plus-large-onnx",
            allow_patterns=["*.onnx", "*.onnx.data"],
        )
        ser_onnx = ser_dir / "emotion2vec_plus_large.onnx"

    # 3. French narrator voice anchor
    anchors_dir = args.anchors_dir
    ref_wav = args.ref_neutral_wav
    ref_txt = args.ref_neutral_text
    if anchors_dir is None and ref_wav is None:
        ref_wav, ref_txt = ensure_open_french_anchor(args.work_dir)

    # 4. Run stitched `liseor chapter` end-to-end
    out_dir = args.work_dir / ("chapter_preview" if args.mode == "preview" else "chapter_full")
    env = os.environ.copy()
    if args.with_ser and os.name == "nt":
        dll = REPO_ROOT / "target" / "release" / "onnxruntime.dll"
        if dll.exists():
            env.setdefault("ORT_DYLIB_PATH", str(dll))

    cmd = [
        str(bin_path),
        "chapter",
        "--chapter",
        "ch02",
        "--chapter-index",
        "2",
        "--en",
        str(FIXTURES_DIR / "ch02_en.txt"),
        "--fr",
        str(FIXTURES_DIR / "ch02_fr.txt"),
        "--audio",
        str(en_wav),
        "--audio-offset-ms",
        str(LIBRIVOX_CH02_OFFSET_MS),
        "--labse-dir",
        str(labse_dir),
        "--cast-bible",
        str(FIXTURES_DIR / "cast_vocal_sheets.json"),
        "--base-model-dir",
        str(qwen_base_dir),
        "--device",
        "cpu" if args.cpu else "cuda",
        "--out-dir",
        str(out_dir),
    ]
    if wav2vec2_dir is not None:
        cmd.extend(["--wav2vec2-dir", str(wav2vec2_dir)])
    else:
        cmd.extend(["--aligned", str(FIXTURES_DIR / "ch02_aligned.json")])
    if ser_onnx is not None:
        cmd.extend(["--ser-model-onnx", str(ser_onnx)])
    if anchors_dir is not None:
        cmd.extend(["--anchors-dir", str(anchors_dir)])
    elif ref_wav is not None:
        cmd.extend(["--ref-neutral-wav", str(ref_wav)])
        if ref_txt:
            cmd.extend(["--ref-neutral-text", ref_txt])
    if args.mode == "preview":
        cmd.extend(["--start-node", "24", "--end-node", "27"])

    run_cmd(cmd, env=env)
    print(f"\n[OK] One-shot Liseor run finished! Audio: {out_dir / 'ch02_liseor_local.wav'}")


if __name__ == "__main__":
    main()
