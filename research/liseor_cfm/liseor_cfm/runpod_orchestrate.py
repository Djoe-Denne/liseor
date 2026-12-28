"""RunPod REST API v2 orchestrator for Liseor-CFM v2 (AudioVAE 48 kHz + EARS).

Hardened after 3-agent review (closing T-4):
- Moves `try_provision_pod` strictly INSIDE `try: finally:` so ANY provisioning/post-create error
  triggers verified pod deletion (0 orphan billing).
- Computes server-side `stopAt` from `max_hourly_usd` (never a hardcoded rate).
- Validates ALL local input paths (`--vocos-only-cfm-dir`, `--resume-ckpt`,
  `--existing-transcripts-dir`, `--data-dir`, `--multi-books-manifest`) in preflight BEFORE spending.
- Runs full on-pod QA gates (`G2 + G3 + G4` + `val.jsonl` stratification) on EVERY mode
  (`--align-only`, `--data-dir`, `--multi-books-manifest`) and pulls `qa_gate_report.json`
  locally BEFORE raising/terminating on failure.
- NEVER deletes `ckpt_step_*.pt` unless `ckpt_best.pt` or `ckpt_final.pt` is confirmed present.
- Supports `--existing-transcripts-dir` (reuses cached Whisper transcripts -> saves ~25 min GPU),
  `--ears-speakers` + `--ears-max-hours`, and `--resume-ckpt` for Gate-1 -> Final seamless resume!
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

import requests

API_BASE = "https://api.runpod.io/v2"
RESEARCH_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
ENV_LOCAL = REPO_ROOT / ".env.local"
ACTIVE_POD_FILE = REPO_ROOT / ".tmp" / "runpod-liseor-active-pod.json"
DEFAULT_IMAGE = "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404"

# High-VRAM SECURE Cloud GPUs first (guaranteed Direct SSH + fits 110M AudioVAE v2 cleanly).
GPU_PREFERENCE: List[Tuple[str, str, float]] = [
    ("NVIDIA GeForce RTX 5090", "SECURE", 1.65),
    ("NVIDIA A100 80GB PCIe", "SECURE", 2.15),
    ("NVIDIA GeForce RTX 4090", "SECURE", 1.15),
    ("NVIDIA L40S", "SECURE", 1.35),
    ("NVIDIA A100-SXM4-80GB", "SECURE", 2.45),
]


def read_env_key(name: str) -> str:
    val = os.environ.get(name, "").strip()
    if val:
        return val
    if ENV_LOCAL.is_file():
        for line in ENV_LOCAL.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == name:
                return v.strip().strip('"').strip("'")
    return ""


def api_headers(api_key: str) -> Dict[str, str]:
    return {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}


def fetch_balance(api_key: str) -> Dict:
    r = requests.get(f"{API_BASE}/billing/balance", headers=api_headers(api_key), timeout=30)
    r.raise_for_status()
    return r.json()


def get_pod(api_key: str, pod_id: str) -> Dict:
    r = requests.get(f"{API_BASE}/pods/{pod_id}", headers=api_headers(api_key), timeout=30)
    if r.status_code == 404:
        return {}
    r.raise_for_status()
    return r.json()


def list_pods(api_key: str) -> List[Dict]:
    r = requests.get(f"{API_BASE}/pods", headers=api_headers(api_key), timeout=30)
    r.raise_for_status()
    data = r.json()
    if isinstance(data, list):
        return data
    for key in ("pods", "items", "data"):
        if isinstance(data.get(key), list):
            return data[key]
    return []


def terminate_pod(api_key: str, pod_id: str) -> None:
    if not pod_id:
        return
    try:
        r = requests.delete(f"{API_BASE}/pods/{pod_id}", headers=api_headers(api_key), timeout=30)
        if r.status_code not in (200, 202, 204, 404):
            print(f"[WARN] DELETE /v2/pods/{pod_id} returned HTTP {r.status_code}: {r.text[:300]}", flush=True)
    except Exception as exc:
        print(f"[WARN] DELETE /v2/pods/{pod_id} error: {exc}", flush=True)
    for _ in range(12):
        try:
            if not get_pod(api_key, pod_id):
                print(f"[CLEANUP] Confirmed pod {pod_id} deleted (0 running cost).", flush=True)
                return
        except Exception:
            pass
        time.sleep(5)
    print(f"[WARN] Pod {pod_id} still visible after 60s — check RunPod dashboard immediately!", flush=True)


EU_DATA_CENTERS: List[str] = [
    "EU-FR-1",
    "EU-NL-1",
    "EU-CZ-1",
    "EU-SE-1",
    "EU-RO-1",
    "EUR-IS-1",
    "EUR-IS-2",
    "EUR-IS-3",
    "EUR-NO-1",
]


def create_pod(
    api_key: str,
    gpu_id: str,
    cloud: str,
    pubkey: str,
    disk_gb: int,
    name: str,
    stop_at_rfc3339: str,
    min_cuda: str = "12.8",
    data_center_ids: Optional[List[str]] = None,
) -> Dict:
    payload: Dict = {
        "name": name,
        "image": DEFAULT_IMAGE,
        "cloud": cloud,
        "gpu": {"id": gpu_id, "count": 1, "minCudaVersion": min_cuda},
        "disk": disk_gb,
        "ports": ["22/tcp"],
        "startSsh": True,
        "env": {"PUBLIC_KEY": pubkey},
        "stopAt": stop_at_rfc3339,
    }
    if data_center_ids:
        payload["dataCenterIds"] = list(data_center_ids)
    r = requests.post(f"{API_BASE}/pods", headers=api_headers(api_key), json=payload, timeout=60)
    if r.status_code >= 400:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:400]}")
    return r.json()


def compute_stop_at_rfc3339(eff_budget_usd: float, max_hourly_usd: float, now_utc: Optional[dt.datetime] = None) -> str:
    """T-4 fix: compute conservative server-side stopAt strictly from `max_hourly_usd` (never hardcoded)."""
    now = now_utc or dt.datetime.now(dt.timezone.utc)
    rate_est = max(0.50, float(max_hourly_usd))
    stop_s = max(900, int((eff_budget_usd / rate_est) * 3600.0))
    return (now + dt.timedelta(seconds=stop_s)).strftime("%Y-%m-%dT%H:%M:%SZ")


def try_provision_pod(
    api_key: str,
    pubkey: str,
    disk_gb: int,
    name: str,
    stop_at: str,
    max_hourly_usd: float,
    forced_gpu: str,
    forced_cloud: str,
) -> Tuple[Dict, str, str, float]:
    if forced_gpu:
        attempts = [(forced_gpu, forced_cloud or "SECURE", max_hourly_usd)]
    else:
        attempts = [(g, c, min(cap, max_hourly_usd)) for g, c, cap in GPU_PREFERENCE if cap <= max_hourly_usd + 0.5]

    last_err = ""
    # Prefer EU datacenters first for ~40-50 MB/s SSH ingress from Europe, then fall back to global!
    dc_passes: List[Tuple[str, Optional[List[str]]]] = [("EU", EU_DATA_CENTERS), ("ANY", None)]
    for dc_label, dc_ids in dc_passes:
        for gpu_id, cloud, cap in attempts:
            eff_cap = min(cap, max_hourly_usd)
            try:
                print(f"[CREATE] Trying {gpu_id} ({cloud}/{dc_label}, cap=${eff_cap:.2f}/h, disk={disk_gb}GB)...", flush=True)
                pod = create_pod(api_key, gpu_id, cloud, pubkey, disk_gb, name, stop_at, data_center_ids=dc_ids)
            except Exception as exc:
                last_err = str(exc)
                print(f"[CREATE] Skipped {gpu_id} ({cloud}/{dc_label}): {last_err[:200]}", flush=True)
                continue
            pod_id = str(pod["id"])
            cost = float(pod.get("cost") or 0.0)
            if cost <= 0.0 or cost > eff_cap:
                print(f"[SAFETY] Pod {pod_id} rate ${cost:.2f}/h exceeds cap ${eff_cap:.2f}/h — deleting!", flush=True)
                terminate_pod(api_key, pod_id)
                last_err = f"{gpu_id} rate ${cost:.2f}/h > ${eff_cap:.2f}/h"
                continue
            return pod, gpu_id, cloud, cost
    raise RuntimeError(f"No GPU provisioned within ${max_hourly_usd:.2f}/h. Last error: {last_err}")


def extract_direct_ssh(pod: Dict) -> Optional[Tuple[str, int, str]]:
    if str(pod.get("status") or "").upper() != "RUNNING":
        return None
    ssh = pod.get("ssh") or {}
    direct = ssh.get("direct")
    if isinstance(direct, dict) and direct.get("host") and direct.get("port"):
        return str(direct["host"]), int(direct["port"]), str(direct.get("username") or "root")
    return None


def ssh_cmd(host: str, port: int, user: str, remote_cmd: str, key_path: Path) -> List[str]:
    return [
        "ssh",
        "-i", str(key_path),
        "-o", "LogLevel=ERROR",
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "ConnectTimeout=15",
        "-o", "ServerAliveInterval=30",
        "-o", "ServerAliveCountMax=6",
        "-p", str(port),
        f"{user}@{host}",
        remote_cmd,
    ]


def tar_upload_dir(host: str, port: int, user: str, local_dir: Path, remote_dir: str, key_path: Path) -> None:
    t0 = time.time()
    tar_cmd = ["tar", "--exclude=__pycache__", "--exclude=*.pyc", "-cf", "-", "-C", str(local_dir), "."]
    remote_cmd = ssh_cmd(host, port, user, f"mkdir -p {remote_dir} && tar -xf - -C {remote_dir} && echo TAR_OK", key_path)
    p_tar = subprocess.Popen(tar_cmd, stdout=subprocess.PIPE)
    p_ssh = subprocess.Popen(remote_cmd, stdin=p_tar.stdout, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert p_tar.stdout is not None
    p_tar.stdout.close()
    out, _ = p_ssh.communicate()
    rc_tar = p_tar.wait()
    if rc_tar != 0 or p_ssh.returncode != 0 or "TAR_OK" not in out:
        raise RuntimeError(f"tar upload failed (tar={rc_tar}, ssh={p_ssh.returncode}): {out[-400:]}")
    print(f"[UPLOAD] Streamed {local_dir.name} -> {remote_dir} in {time.time() - t0:.1f}s", flush=True)


def tar_upload_files(host: str, port: int, user: str, files: List[Path], remote_dir: str, key_path: Path) -> None:
    t0 = time.time()
    parent = files[0].parent
    names = [f.name for f in files]
    tar_cmd = ["tar", "-cf", "-", "-C", str(parent)] + names
    remote_cmd = ssh_cmd(host, port, user, f"mkdir -p {remote_dir} && tar -xf - -C {remote_dir} && echo TAR_OK", key_path)
    p_tar = subprocess.Popen(tar_cmd, stdout=subprocess.PIPE)
    p_ssh = subprocess.Popen(remote_cmd, stdin=p_tar.stdout, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert p_tar.stdout is not None
    p_tar.stdout.close()
    out, _ = p_ssh.communicate()
    rc_tar = p_tar.wait()
    if rc_tar != 0 or p_ssh.returncode != 0 or "TAR_OK" not in out:
        raise RuntimeError(f"tar file upload failed (tar={rc_tar}, ssh={p_ssh.returncode}): {out[-400:]}")
    total_mb = sum(f.stat().st_size for f in files) / (1024.0 * 1024.0)
    print(f"[UPLOAD] Streamed {len(files)} files ({total_mb:.1f} MB) -> {remote_dir} in {time.time() - t0:.1f}s", flush=True)


def measure_ssh_upload_mbps(host: str, port: int, user: str, key_path: Path, test_mb: int = 16, workers: int = 4) -> float:
    per_w = max(2, test_mb // max(1, workers))
    chunk = os.urandom(per_w * 1024 * 1024)

    def _one() -> bool:
        cmd = ssh_cmd(host, port, user, "cat > /dev/null && echo PROBE_OK", key_path)
        p = subprocess.run(cmd, input=chunk, capture_output=True)
        return p.returncode == 0 and b"PROBE_OK" in p.stdout

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        ok = all(f.result() for f in [pool.submit(_one) for _ in range(workers)])
    dt_s = max(time.time() - t0, 1e-3)
    return (float(per_w * workers) / dt_s) if ok else 0.0


def tar_upload_files_parallel(
    host: str,
    port: int,
    user: str,
    files: List[Path],
    remote_dir: str,
    key_path: Path,
    max_workers: int = 4,
) -> None:
    t0 = time.time()
    subprocess.run(ssh_cmd(host, port, user, f"mkdir -p {remote_dir}", key_path), check=True)

    def _upload_one(fp: Path) -> Tuple[str, float, float]:
        t1 = time.time()
        tar_cmd = ["tar", "-cf", "-", "-C", str(fp.parent), fp.name]
        remote_cmd = ssh_cmd(host, port, user, f"tar -xf - -C {remote_dir} && echo TAR_OK", key_path)
        p_tar = subprocess.Popen(tar_cmd, stdout=subprocess.PIPE)
        p_ssh = subprocess.Popen(remote_cmd, stdin=p_tar.stdout, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert p_tar.stdout is not None
        p_tar.stdout.close()
        out, _ = p_ssh.communicate()
        rc_tar = p_tar.wait()
        if rc_tar != 0 or p_ssh.returncode != 0 or "TAR_OK" not in out:
            raise RuntimeError(f"parallel upload failed for {fp.name} (tar={rc_tar}, ssh={p_ssh.returncode}): {out[-300:]}")
        mb = fp.stat().st_size / (1024.0 * 1024.0)
        return fp.name, mb, max(time.time() - t1, 1e-3)

    ordered = sorted(files, key=lambda f: f.stat().st_size, reverse=True)
    total_mb = sum(f.stat().st_size for f in ordered) / (1024.0 * 1024.0)
    with ThreadPoolExecutor(max_workers=min(max_workers, max(1, len(ordered)))) as pool:
        futs = [pool.submit(_upload_one, fp) for fp in ordered]
        for fut in as_completed(futs):
            name, mb, dt_f = fut.result()
            print(f"[UPLOAD]   {name:42s} ({mb:6.1f} MB in {dt_f:5.1f}s = {mb/dt_f:4.2f} MB/s)", flush=True)
    tot_dt = max(time.time() - t0, 1e-3)
    print(f"[UPLOAD] Parallel streamed {len(ordered)} files ({total_mb:.1f} MB) -> {remote_dir} in {tot_dt:.1f}s ({total_mb/tot_dt:.2f} MB/s agg)", flush=True)


def tar_download_dir(host: str, port: int, user: str, remote_dir: str, local_dir: Path, key_path: Path) -> None:
    local_dir.mkdir(parents=True, exist_ok=True)
    remote_cmd = ssh_cmd(host, port, user, f"tar -cf - -C {remote_dir} .", key_path)
    p_ssh = subprocess.Popen(remote_cmd, stdout=subprocess.PIPE)
    p_tar = subprocess.Popen(["tar", "-xf", "-", "-C", str(local_dir)], stdin=p_ssh.stdout)
    assert p_ssh.stdout is not None
    p_ssh.stdout.close()
    rc_tar = p_tar.wait()
    rc_ssh = p_ssh.wait()
    if rc_tar != 0 or rc_ssh != 0:
        raise RuntimeError(f"tar download failed (ssh={rc_ssh}, tar={rc_tar})")


def dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / (1024.0 * 1024.0)


def build_safe_ckpt_prune_cmd(remote_out_dir: str = "/workspace/run_out") -> str:
    """T-4 fix: delete intermediate step checkpoints ONLY if ckpt_best.pt or ckpt_final.pt exists."""
    return (
        f"if [ -f {remote_out_dir}/ckpt_best.pt ] || [ -f {remote_out_dir}/ckpt_final.pt ]; "
        f"then rm -f {remote_out_dir}/ckpt_step_*.pt; "
        f"else echo '[KEEP] Preserving ckpt_step_*.pt (no ckpt_best/ckpt_final found)'; fi"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="RunPod REST v2 orchestrator for Liseor-CFM v2.")
    ap.add_argument("--data-dir", type=Path, required=False)
    ap.add_argument("--raw-book-m4b", type=Path, default=None)
    ap.add_argument("--raw-book-epub", type=Path, default=None)
    ap.add_argument("--multi-books-manifest", type=Path, default=None)
    ap.add_argument("--existing-transcripts-dir", type=Path, default=None, help="Cached Whisper chapter transcripts dir to upload & reuse (0s Whisper GPU!).")
    ap.add_argument("--ears-speakers", type=int, default=0, help="Number of native-English EARS speakers to merge on pod (e.g. 24).")
    ap.add_argument("--ears-max-hours", type=float, default=4.5)
    ap.add_argument("--target-type", choices=("audiovae_48k", "mel_24k"), default="audiovae_48k")
    ap.add_argument("--emotion-onnx", type=str, default=None)
    ap.add_argument("--min-upload-mbps", type=float, default=1.5)
    ap.add_argument("--max-hours-per-book", type=float, default=7.5)
    ap.add_argument("--align-only", action="store_true", default=False)
    ap.add_argument("--pull-shards-dir", type=Path, default=None)
    ap.add_argument("--phoneme-aligner", choices=("wav2vec2-espeak", "heuristic"), default="wav2vec2-espeak")
    ap.add_argument("--whisper-model", default="large-v3-turbo")
    ap.add_argument("--use-mas", action="store_true", default=False)
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "work" / "liseor_cfm_runs" / "runpod_out")
    ap.add_argument("--preset", choices=("audiovae_v2", "tiny_audiovae_test", "small_m1", "default", "unet_hifi"), default="audiovae_v2")
    ap.add_argument("--resume-ckpt", type=Path, default=None, help="Local checkpoint (.pt) to upload and resume training from.")
    ap.add_argument("--finetune-vocos", action="store_true", default=False)
    ap.add_argument("--vocos-shards", type=int, default=2400)
    ap.add_argument("--vocos-steps", type=int, default=8000)
    ap.add_argument("--vocos-only-cfm-dir", type=Path, default=None)
    ap.add_argument("--max-steps", type=int, default=120_000)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--dropout", type=float, default=None)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--prefix-inpaint-prob", type=float, default=0.5)
    ap.add_argument("--warmup-steps", type=int, default=2_000)
    ap.add_argument("--val-every", type=int, default=2_000)
    ap.add_argument("--save-every", type=int, default=5_000)
    ap.add_argument("--preload-ram", action="store_true", default=True)
    ap.add_argument("--compile", action="store_true", default=True)
    ap.add_argument("--gpu-id", default="")
    ap.add_argument("--cloud", default="")
    ap.add_argument("--max-hourly-usd", type=float, default=2.20)
    ap.add_argument("--max-budget-usd", type=float, default=10.0)
    ap.add_argument("--disk-gb", type=int, default=80)
    ap.add_argument("--ssh-key", type=Path, default=Path.home() / ".ssh" / "id_rsa")
    ap.add_argument("--confirm-spend", action="store_true")
    ap.add_argument("--reuse-pod-id", default="")
    ap.add_argument("--skip-qa-gate", action="store_true", default=False)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--terminate", default="")
    args = ap.parse_args()

    api_key = read_env_key("RUNPOD_API_KEY")
    if args.status:
        if not api_key:
            sys.exit("ERROR: RUNPOD_API_KEY not found in .env.local.")
        pods = list_pods(api_key)
        print(f"Active RunPod pods: {len(pods)}")
        for p in pods:
            print(f"  id={p.get('id')} name={p.get('name')} status={p.get('status')} cost={p.get('cost')}")
        return

    if args.terminate:
        if not api_key:
            sys.exit("ERROR: RUNPOD_API_KEY not found in .env.local.")
        terminate_pod(api_key, args.terminate)
        return

    # T-4 preflight validation of ALL optional local paths BEFORE spending $0.01!
    if args.resume_ckpt is not None and not args.resume_ckpt.is_file():
        sys.exit(f"ERROR: --resume-ckpt not found: {args.resume_ckpt}")
    if args.existing_transcripts_dir is not None and not args.existing_transcripts_dir.is_dir():
        sys.exit(f"ERROR: --existing-transcripts-dir not found: {args.existing_transcripts_dir}")
    if args.vocos_only_cfm_dir is not None:
        if not (args.vocos_only_cfm_dir / "ckpt_best.pt").is_file() or not (args.vocos_only_cfm_dir / "model_config.json").is_file():
            sys.exit(f"ERROR: --vocos-only-cfm-dir must contain ckpt_best.pt and model_config.json: {args.vocos_only_cfm_dir}")

    on_pod_align = args.raw_book_m4b is not None
    on_pod_multi = args.multi_books_manifest is not None
    multi_specs: List[Dict] = []
    if on_pod_multi:
        if not args.multi_books_manifest.is_file():
            sys.exit(f"ERROR: --multi-books-manifest not found: {args.multi_books_manifest}")
        multi_specs = json.loads(args.multi_books_manifest.read_text(encoding="utf-8"))
        if not multi_specs:
            sys.exit("ERROR: --multi-books-manifest is empty.")
        total_bytes = 0
        n_whisper_books = 0
        for sp in multi_specs:
            mp = Path(sp["m4b"])
            if not mp.is_file():
                sys.exit(f"ERROR: Missing m4b for {sp.get('speaker_id')}: {mp}")
            total_bytes += mp.stat().st_size
            ep_raw = sp.get("epub")
            if ep_raw and str(ep_raw).strip():
                ep = Path(ep_raw)
                if not ep.is_file():
                    sys.exit(f"ERROR: Missing epub for {sp.get('speaker_id')}: {ep}")
                total_bytes += ep.stat().st_size
            else:
                n_whisper_books += 1
        payload_mb = total_bytes / (1024.0 * 1024.0)
        ears_desc = f" + EARS({args.ears_speakers} spk / {args.ears_max_hours}h)" if args.ears_speakers > 0 else ""
        data_desc = f"ON-POD MULTI-VOICE ALIGN ({len(multi_specs)} books, {payload_mb:.1f} MB, target={args.target_type}{ears_desc})"
        print(f"[PREFLIGHT] Verified {len(multi_specs)} studio books locally ({payload_mb:.1f} MB).", flush=True)
    elif on_pod_align:
        if not args.raw_book_m4b.is_file() or not args.raw_book_epub or not args.raw_book_epub.is_file():
            sys.exit("ERROR: --raw-book-m4b and --raw-book-epub must both exist on disk.")
        payload_mb = (args.raw_book_m4b.stat().st_size + args.raw_book_epub.stat().st_size) / (1024.0 * 1024.0)
        data_desc = f"ON-POD GPU ALIGN ({args.raw_book_m4b.name}, {payload_mb:.1f} MB, target={args.target_type})"
    else:
        if not args.data_dir or not (args.data_dir / "train.jsonl").is_file():
            sys.exit(f"ERROR: --data-dir must contain train.jsonl (got: {args.data_dir}).")
        from .config import AudioConfig
        from .dataset import LiseorCFMDataset

        acfg = AudioConfig.audiovae_48k() if args.target_type == "audiovae_48k" else AudioConfig()
        preflight_train = LiseorCFMDataset(args.data_dir / "train.jsonl", audio_cfg=acfg, is_train=False, preload_ram=False)
        if len(preflight_train) == 0:
            sys.exit(f"ERROR: 0 valid train shards in {args.data_dir / 'train.jsonl'}")
        _ = preflight_train[0]
        if (args.data_dir / "val.jsonl").is_file():
            preflight_val = LiseorCFMDataset(args.data_dir / "val.jsonl", audio_cfg=acfg, is_train=False, preload_ram=False)
            if len(preflight_val) > 0:
                _ = preflight_val[0]
        payload_mb = dir_size_mb(args.data_dir)
        data_desc = f"{args.data_dir} ({len(preflight_train)} train shards, {payload_mb:.1f} MB)"
        print(f"[PREFLIGHT] Verified {len(preflight_train)} train shards locally ({payload_mb:.1f} MB).", flush=True)
        if not args.skip_qa_gate:
            from .qa_gates import audit_dataset_contract

            val_p = (args.data_dir / "val.jsonl") if (args.data_dir / "val.jsonl").is_file() else None
            g2_local = audit_dataset_contract(args.data_dir / "train.jsonl", val_manifest=val_p, sample_limit=800)
            print(g2_local.summary_text(), flush=True)
            if not g2_local.passed:
                sys.exit("REFUSED [PREFLIGHT G2_DATA_CONTRACT]: Fix dataset issues before renting a GPU.")

    align_est_h = (0.07 * len(multi_specs) + (0.12 if args.ears_speakers > 0 else 0.0)) if on_pod_multi else (0.20 if on_pod_align else 0.02)
    step_rate = 32_000.0 if args.preset == "audiovae_v2" else (13_000.0 if args.preset == "small_m1" else 8_000.0)
    train_est_h = 0.0 if (args.align_only or args.vocos_only_cfm_dir is not None) else (args.max_steps / step_rate)
    est_h = align_est_h + train_est_h + (0.85 if args.finetune_vocos else 0.0)
    est_usd = est_h * min(args.max_hourly_usd, 1.55)

    print("=== RunPod Liseor-CFM v2 Training Plan ===")
    print(f"  Preset / target:  {args.preset} / {args.target_type} | steps={args.max_steps:,} (bs={args.batch_size}x{args.grad_accum})")
    print(f"  Data source:      {data_desc}")
    if args.resume_ckpt:
        print(f"  Resume ckpt:      {args.resume_ckpt}")
    if args.existing_transcripts_dir:
        print(f"  Cached Whisper:   {args.existing_transcripts_dir}")
    print(f"  Est. GPU time:    ~{max(0.20, est_h):.2f} h (est. ~${max(0.4, est_usd):.2f})")
    print(f"  Hard caps:        budget <= ${args.max_budget_usd:.2f} | hourly <= ${args.max_hourly_usd:.2f}/h")
    print(f"  RUNPOD_API_KEY:   {'SET' if api_key else 'MISSING'}")

    if not args.confirm_spend:
        print("\n[DRY-RUN] No pod rented, $0 spent. Re-run with --confirm-spend to execute.")
        return

    if not api_key:
        sys.exit("ERROR: RUNPOD_API_KEY missing in .env.local.")
    bal = fetch_balance(api_key)
    balance_usd = float(bal.get("balanceAmount") or 0.0)
    eff_budget = min(args.max_budget_usd, round(balance_usd * 0.92, 2))
    if eff_budget < 2.0:
        sys.exit(f"REFUSED: Effective budget ${eff_budget:.2f} too low (balance=${balance_usd:.2f}).")

    pubkey_path = args.ssh_key.with_suffix(".pub")
    if not pubkey_path.is_file():
        sys.exit(f"ERROR: SSH public key missing: {pubkey_path}")
    pubkey = pubkey_path.read_text(encoding="utf-8").strip()

    # T-4 fix: pod_id initialized BEFORE try:, and try_provision_pod runs INSIDE try: finally:!
    pod_id = ""
    t_start = time.time()
    try:
        if args.reuse_pod_id:
            pod = get_pod(api_key, args.reuse_pod_id)
            if str(pod.get("status") or "").upper() != "RUNNING":
                raise RuntimeError(f"--reuse-pod-id {args.reuse_pod_id} is not RUNNING (status={pod.get('status')}).")
            pod_id = str(pod["id"])
            rate = float(pod.get("cost") or args.max_hourly_usd)
            gpu_id = str((pod.get("gpu") or {}).get("displayName") or "reused-gpu")
            stop_at = str(pod.get("stopAt") or "")
            print(f"[REUSE] Attached to existing warm pod {pod_id} ({gpu_id}, ${rate:.2f}/h)", flush=True)
        else:
            stop_at = compute_stop_at_rfc3339(eff_budget, args.max_hourly_usd)
            pod, gpu_id, cloud, rate = try_provision_pod(
                api_key, pubkey, args.disk_gb, f"liseor-v2-{int(time.time())}", stop_at, args.max_hourly_usd, args.gpu_id, args.cloud
            )
            pod_id = str(pod["id"])
        max_runtime_s = int((eff_budget / max(0.01, rate)) * 3600)
        ACTIVE_POD_FILE.parent.mkdir(parents=True, exist_ok=True)
        ACTIVE_POD_FILE.write_text(json.dumps({"pod_id": pod_id, "gpu_id": gpu_id, "rate": rate, "stop_at": stop_at}, indent=2), encoding="utf-8")

        endpoint = None
        for _ in range(36):
            endpoint = extract_direct_ssh(get_pod(api_key, pod_id))
            if endpoint:
                break
            time.sleep(5)
        if not endpoint:
            raise RuntimeError("Direct SSH not ready within 3 min.")
        host, port, user = endpoint

        gpu_vram_mib = 32768
        for _ in range(25):
            r = subprocess.run(ssh_cmd(host, port, user, "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader && echo OK", args.ssh_key), capture_output=True, text=True)
            if r.returncode == 0 and "OK" in r.stdout:
                print(f"[GPU_CHECK] {r.stdout.strip()}", flush=True)
                try:
                    gpu_vram_mib = int(r.stdout.splitlines()[0].split(",")[1].strip().split()[0])
                except Exception:
                    pass
                break
            time.sleep(4)
        else:
            raise RuntimeError("SSH handshake timed out.")

        # Auto-fit batch size cleanly to GPU VRAM
        eff_bs = args.batch_size
        eff_ga = args.grad_accum
        if args.preset == "audiovae_v2" and gpu_vram_mib < 26000 and eff_bs > 32:
            eff_ga = max(eff_ga, max(1, eff_bs // 32))
            eff_bs = 32
            print(f"[VRAM_FIT] audiovae_v2 on {gpu_vram_mib} MiB -> bs={eff_bs} x ga={eff_ga}", flush=True)
        elif args.preset == "unet_hifi" and gpu_vram_mib < 36000 and eff_bs > 32:
            eff_ga = max(eff_ga, max(1, eff_bs // 32))
            eff_bs = 32

        # 0. Speed probe FIRST (5 seconds) unless reusing a warm pod with existing books!
        have_remote_books = False
        if args.reuse_pod_id and on_pod_multi:
            chk = subprocess.run(
                ssh_cmd(host, port, user, "test -f /workspace/raw_books/manifest.json && echo HAVE_RAW", args.ssh_key),
                capture_output=True, text=True,
            )
            have_remote_books = (chk.returncode == 0 and "HAVE_RAW" in chk.stdout)
            if have_remote_books:
                print("[REUSE] Found warm /workspace/raw_books/manifest.json on pod — skipping 3.2 GB re-upload!", flush=True)
                subprocess.run(
                    ssh_cmd(host, port, user, "pkill -f 'liseor_cfm.align_book' || true; rm -rf /workspace/data /workspace/run_out", args.ssh_key),
                    check=False,
                )

        if (on_pod_multi or on_pod_align) and (not have_remote_books) and args.min_upload_mbps > 0.0:
            probe_mbps = measure_ssh_upload_mbps(host, port, user, args.ssh_key, test_mb=16, workers=4)
            print(f"[NET_PROBE] 4-stream parallel SSH upload speed: {probe_mbps:.2f} MB/s (min={args.min_upload_mbps:.2f} MB/s)", flush=True)
            if probe_mbps < args.min_upload_mbps:
                raise RuntimeError(f"Pod {pod_id} SSH ingress throttled ({probe_mbps:.2f} MB/s < {args.min_upload_mbps:.2f} MB/s)")

        # 1. Upload code + bootstrap (skip apt/pip if reusing warm pod) + self-test!
        tar_upload_dir(host, port, user, RESEARCH_ROOT, "/workspace/liseor_cfm_src", args.ssh_key)
        if not have_remote_books:
            subprocess.run(ssh_cmd(host, port, user, "bash /workspace/liseor_cfm_src/runpod_bootstrap.sh", args.ssh_key), check=True)
            subprocess.run(
                ssh_cmd(
                    host, port, user,
                    f"cd /workspace/liseor_cfm_src && OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "
                    f"python3 -m liseor_cfm.align_book --self-test --target-type {args.target_type} --device cuda",
                    args.ssh_key,
                ),
                check=True,
            )

        # 2. Prepare /workspace/data
        emo_flag = ""
        if args.emotion_onnx:
            emo_str = str(args.emotion_onnx).strip()
            if emo_str.startswith("hf:"):
                emo_flag = f" --emotion-onnx {emo_str}"
            elif Path(emo_str).is_file():
                tar_upload_files(host, port, user, [Path(emo_str)], "/workspace/models", args.ssh_key)
                emo_flag = f" --emotion-onnx /workspace/models/{Path(emo_str).name}"

        tr_flag = ""
        if args.existing_transcripts_dir is not None:
            tar_upload_dir(host, port, user, args.existing_transcripts_dir, "/workspace/cached_transcripts", args.ssh_key)
            tr_flag = " --existing-transcripts-dir /workspace/cached_transcripts"

        subprocess.run(ssh_cmd(host, port, user, "mkdir -p /workspace/run_out", args.ssh_key), check=True)

        if on_pod_multi:
            remote_manifest = []
            upload_list: List[Path] = []
            for sp in multi_specs:
                mp = Path(sp["m4b"])
                upload_list.append(mp)
                ep_raw = sp.get("epub")
                remote_ep = None
                if ep_raw and str(ep_raw).strip():
                    ep = Path(ep_raw)
                    upload_list.append(ep)
                    remote_ep = f"/workspace/raw_books/{ep.name}"
                remote_manifest.append(
                    {
                        "speaker_id": sp["speaker_id"],
                        "archetype": sp.get("archetype", "narrator_neutral"),
                        "m4b": f"/workspace/raw_books/{mp.name}",
                        "epub": remote_ep,
                        "max_hours": sp.get("max_hours", args.max_hours_per_book),
                        "exclude_chapters": sp.get("exclude_chapters", []),
                    }
                )
            if not have_remote_books:
                uniq_files = list(dict.fromkeys(upload_list))
                tar_upload_files_parallel(host, port, user, uniq_files, "/workspace/raw_books", args.ssh_key, max_workers=4)
                write_mf = ssh_cmd(host, port, user, "cat > /workspace/raw_books/manifest.json", args.ssh_key)
                subprocess.run(write_mf, input=json.dumps(remote_manifest, indent=2), text=True, check=True)
            ears_flag = f" --ears-speakers {args.ears_speakers} --ears-max-hours {args.ears_max_hours} --ears-cache-dir /workspace/ears_cache" if args.ears_speakers > 0 else ""
            remote_align = (
                f"cd /workspace/liseor_cfm_src && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "
                f"python3 -u -m liseor_cfm.align_book "
                f"--multi-manifest /workspace/raw_books/manifest.json "
                f"--out-dir /workspace/data --target-type {args.target_type} --max-hours {args.max_hours_per_book} "
                f"--device cuda --g2p-backend espeak --phoneme-aligner {args.phoneme_aligner} "
                f"--speaker-emb wavlm --require-studio-hd{emo_flag}{tr_flag}{ears_flag} && "
                f"cp /workspace/data/audit_report.json /workspace/run_out/align_audit_report.json && "
                f"cp /workspace/data/speaker_bank.json /workspace/run_out/speaker_bank.json && "
                f"rm -rf /workspace/raw_books /workspace/ears_cache"
            )
            subprocess.run(ssh_cmd(host, port, user, remote_align, args.ssh_key), check=True)
            has_val = True
        elif on_pod_align:
            assert args.raw_book_m4b is not None and args.raw_book_epub is not None
            tar_upload_files(host, port, user, [args.raw_book_m4b, args.raw_book_epub], "/workspace/raw_book", args.ssh_key)
            remote_align = (
                f"cd /workspace/liseor_cfm_src && OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "
                f"python3 -u -m liseor_cfm.align_book "
                f"--m4b /workspace/raw_book/{args.raw_book_m4b.name} "
                f"--epub /workspace/raw_book/{args.raw_book_epub.name} "
                f"--out-dir /workspace/data --target-type {args.target_type} --device cuda --g2p-backend espeak "
                f"--phoneme-aligner {args.phoneme_aligner}{emo_flag}{tr_flag} && "
                f"cp /workspace/data/audit_report.json /workspace/run_out/align_audit_report.json && "
                f"rm -rf /workspace/raw_book"
            )
            subprocess.run(ssh_cmd(host, port, user, remote_align, args.ssh_key), check=True)
            has_val = True
        else:
            assert args.data_dir is not None
            tar_upload_dir(host, port, user, args.data_dir, "/workspace/data", args.ssh_key)
            has_val = (args.data_dir / "val.jsonl").is_file()
            subprocess.run(
                ssh_cmd(host, port, user, "test -f /workspace/data/speaker_bank.json && cp /workspace/data/speaker_bank.json /workspace/run_out/speaker_bank.json || true", args.ssh_key),
                check=False,
            )

        # SAFETY INVARIANT: archive GPU-aligned shards locally BEFORE QA/training!
        if args.pull_shards_dir is not None:
            print(f"[SHARDS_SYNC] Archiving GPU-aligned shards locally BEFORE training -> {args.pull_shards_dir}...", flush=True)
            tar_download_dir(host, port, user, "/workspace/data", args.pull_shards_dir, args.ssh_key)
            print(f"[SHARDS_SYNC] Shards safely archived to {args.pull_shards_dir}.", flush=True)

        # T-4 fix: run FULL G2 + G3 + G4 QA gate on EVERY mode (including --align-only & --data-dir!)
        # and ALWAYS pull qa_gate_report.json locally BEFORE failing!
        if not args.skip_qa_gate and args.vocos_only_cfm_dir is None:
            ms_flag = " --require-multi-speaker" if (on_pod_multi or args.ears_speakers > 0) else ""
            val_qa_flag = " --val-manifest /workspace/data/val.jsonl" if has_val else ""
            remote_qa = (
                f"cd /workspace/liseor_cfm_src && python3 -u -m liseor_cfm.qa_gates "
                f"--train-manifest /workspace/data/train.jsonl{val_qa_flag} --sample-limit 1500 "
                f"--check-default-plans --check-model-preset {args.preset} --device cuda{ms_flag} "
                f"--out-json /workspace/run_out/qa_gate_report.json"
            )
            qa_proc = subprocess.run(ssh_cmd(host, port, user, remote_qa, args.ssh_key), check=False)
            try:
                args.out_dir.mkdir(parents=True, exist_ok=True)
                tar_download_dir(host, port, user, "/workspace/run_out", args.out_dir, args.ssh_key)
            except Exception:
                pass
            if qa_proc.returncode != 0:
                raise RuntimeError(
                    f"QA GATE G2/G3/G4 FAILED on pod — aborting BEFORE burning training hours! "
                    f"Diagnostic report pulled to {args.out_dir / 'qa_gate_report.json'}."
                )

        if args.align_only:
            spent = ((time.time() - t_start) / 3600.0) * rate
            print(f"[SUCCESS] Alignment-only + QA run complete | Est. spend: ${spent:.2f}", flush=True)
            return

        # Optional resume checkpoint upload (e.g. Gate-1 -> Final 120k resume)
        resume_flag = ""
        if args.resume_ckpt is not None:
            tar_upload_files(host, port, user, [args.resume_ckpt], "/workspace/resume", args.ssh_key)
            resume_flag = f" --resume /workspace/resume/{args.resume_ckpt.name}"

        # 3. Train inside budget ceiling
        val_flag = " --val-manifest /workspace/data/val.jsonl" if has_val else ""
        preload_flag = " --preload-ram" if args.preload_ram else ""
        compile_flag = " --compile" if args.compile else ""
        mas_flag = " --use-mas" if args.use_mas else ""
        reserve_s = 900
        train_timeout_s = max(600, max_runtime_s - int(time.time() - t_start) - reserve_s)
        drop_flag = f" --dropout {args.dropout}" if args.dropout is not None else ""
        remote_train = (
            f"cd /workspace/liseor_cfm_src && OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 "
            f"timeout {train_timeout_s} python3 -u -m liseor_cfm.train "
            f"--train-manifest /workspace/data/train.jsonl{val_flag} "
            f"--out-dir /workspace/run_out --preset {args.preset} "
            f"--batch-size {eff_bs} --grad-accum {eff_ga} "
            f"--max-steps {args.max_steps} --warmup-steps {args.warmup_steps} --lr {args.lr} "
            f"--weight-decay {args.weight_decay} --ema-decay {args.ema_decay} "
            f"--prefix-inpaint-prob {args.prefix_inpaint_prob}{drop_flag} "
            f"--val-every {args.val_every} --save-every {args.save_every} "
            f"--log-every 100{preload_flag}{compile_flag}{mas_flag}{resume_flag} --device cuda"
        )
        tr_proc = subprocess.run(ssh_cmd(host, port, user, remote_train, args.ssh_key), check=False)
        if tr_proc.returncode not in (0, 124):
            raise subprocess.CalledProcessError(tr_proc.returncode, tr_proc.args)
        if tr_proc.returncode == 124:
            print("[WARN] Training reached safety timeout — proceeding to checkpoint sync & WER eval.", flush=True)

        # 3b. SAFETY INVARIANT: prune step ckpts ONLY if ckpt_best or ckpt_final exists, then sync locally BEFORE eval!
        subprocess.run(ssh_cmd(host, port, user, build_safe_ckpt_prune_cmd("/workspace/run_out"), args.ssh_key), check=False)
        print("[CHECKPOINT_SYNC] Pulling trained checkpoints locally BEFORE running eval...", flush=True)
        tar_download_dir(host, port, user, "/workspace/run_out", args.out_dir, args.ssh_key)
        print(f"[CHECKPOINT_SYNC] Trained weights safely saved to {args.out_dir}.", flush=True)

        # 3c. Run automated inference sweep + blind French Whisper WER judge + D0/D1/D2 probes + compiled_prompts.json
        val_arg = " --val-manifest /workspace/data/val.jsonl" if has_val else ""
        remote_eval = (
            f"cd /workspace/liseor_cfm_src && OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "
            f"python3 -u -m liseor_cfm.wer_judge "
            f"--run-dir /workspace/run_out{val_arg} --device cuda --whisper-model {args.whisper_model}"
        )
        eval_proc = subprocess.run(ssh_cmd(host, port, user, remote_eval, args.ssh_key), check=False)
        if eval_proc.returncode != 0:
            print(f"[WARN] wer_judge exited with code {eval_proc.returncode} (checkpoints are ALREADY saved locally!).", flush=True)
        else:
            remote_pull_eval = ssh_cmd(host, port, user, "tar --exclude='*.pt' -cf - -C /workspace/run_out .", args.ssh_key)
            p_ssh = subprocess.Popen(remote_pull_eval, stdout=subprocess.PIPE)
            p_tar = subprocess.Popen(["tar", "-xf", "-", "-C", str(args.out_dir)], stdin=p_ssh.stdout)
            assert p_ssh.stdout is not None
            p_ssh.stdout.close()
            if p_tar.wait() != 0 or p_ssh.wait() != 0:
                print("[WARN] Eval tar download failed (checkpoints are already safe locally).", flush=True)

        spent = ((time.time() - t_start) / 3600.0) * rate
        print(f"[SUCCESS] Pulled run outputs to {args.out_dir} | Est. spend: ${spent:.2f}", flush=True)
    finally:
        if pod_id:
            terminate_pod(api_key, pod_id)
        ACTIVE_POD_FILE.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
