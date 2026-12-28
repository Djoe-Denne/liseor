"""Monotonic Alignment Search (MAS) with automatic C/OpenMP acceleration & NumPy fallback.

Matches Matcha-TTS / VITS acoustic alignment: snaps every phoneme and `<sil>`/`<breath>`
token onto its exact acoustic mel frames (`+-10.67 ms`) during training.
"""

from __future__ import annotations

import ctypes
import math
from pathlib import Path
import shutil
import subprocess
from typing import Optional

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
_C_SRC = _THIS_DIR / "mas_kernel.c"
_SO_PATH = _THIS_DIR / "libmas.so"

_C_LIB: Optional[ctypes.CDLL] = None
_TRIED_COMPILE = False


def _load_c_mas() -> Optional[ctypes.CDLL]:
    global _C_LIB, _TRIED_COMPILE
    if _C_LIB is not None:
        return _C_LIB
    if _TRIED_COMPILE:
        return None
    _TRIED_COMPILE = True

    if not _SO_PATH.is_file() and _C_SRC.is_file():
        gcc = shutil.which("gcc")
        if gcc:
            try:
                subprocess.run(
                    [gcc, "-O3", "-fopenmp", "-shared", "-fPIC", str(_C_SRC), "-o", str(_SO_PATH)],
                    check=True,
                    capture_output=True,
                )
            except Exception:
                return None

    if _SO_PATH.is_file():
        try:
            lib = ctypes.CDLL(str(_SO_PATH))
            lib.maximum_path_batch.argtypes = [
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_float),
            ]
            lib.maximum_path_batch.restype = None
            _C_LIB = lib
            return _C_LIB
        except Exception:
            return None
    return None


def _maximum_path_numpy(values: np.ndarray, t_ys: np.ndarray, t_xs: np.ndarray) -> np.ndarray:
    """Pure-NumPy fallback used on Windows CPU unit tests when `gcc` is absent."""
    B, L_max, T_max = values.shape
    paths = np.zeros((B, L_max, T_max), dtype=np.int32)
    neg_inf = -1e9
    for b in range(B):
        L = int(t_ys[b])
        T = int(t_xs[b])
        if L <= 0 or T <= 0 or L > T:
            continue
        val = values[b]
        Q = np.full((L, T), neg_inf, dtype=np.float32)
        for y in range(L):
            t_min = y
            t_max = T - L + y
            for x in range(t_min, t_max + 1):
                if x == 0 and y == 0:
                    best = 0.0
                else:
                    v_cur = Q[y, x - 1] if x > y else neg_inf
                    v_prev = Q[y - 1, x - 1] if (y > 0 and x > 0) else neg_inf
                    best = v_cur if v_cur >= v_prev else v_prev
                Q[y, x] = val[y, x] + best
        idx = L - 1
        for x in range(T - 1, -1, -1):
            paths[b, idx, x] = 1
            if x == 0:
                break
            if idx > 0:
                if idx == x or Q[idx - 1, x - 1] > Q[idx, x - 1]:
                    idx -= 1
    return paths


@torch.no_grad()
def monotonic_alignment_search(
    mu_prior: torch.Tensor,
    mel: torch.Tensor,
    token_mask: torch.Tensor,
    mel_mask: torch.Tensor,
    fallback_durations: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute exact acoustic phoneme durations `[B, L]` aligning `mu_prior` to `mel`.

    Args:
        mu_prior: `[B, L, D]` predicted per-phoneme Gaussian mel mean.
        mel: `[B, T, D]` ground-truth normalized log-mel spectrogram.
        token_mask: `[B, L]` boolean valid phoneme mask.
        mel_mask: `[B, T]` boolean valid mel frame mask.
        fallback_durations: optional `[B, L]` durations used only if `L_b > T_b`.

    Returns:
        `durations`: `[B, L]` int64 exact frame count per phoneme (`sum == T_b`).
    """
    device = mu_prior.device
    B, L_max, D = mu_prior.shape
    T_max = mel.size(1)

    # Unit-variance Gaussian log-likelihood: -0.5 * (||mel||^2 + ||mu||^2 - 2 mu @ mel^T + D log 2pi)
    mu_f = mu_prior.float()
    mel_f = mel.float()
    const = -0.5 * D * math.log(2.0 * math.pi)
    mu_sq = (mu_f * mu_f).sum(dim=-1, keepdim=True)                # [B, L, 1]
    mel_sq = (mel_f * mel_f).sum(dim=-1).unsqueeze(1)              # [B, 1, T]
    cross = torch.bmm(mu_f, mel_f.transpose(1, 2))                 # [B, L, T]
    log_prob = -0.5 * (mu_sq + mel_sq - 2.0 * cross) + const       # [B, L, T]

    val_np = np.ascontiguousarray(log_prob.detach().cpu().numpy(), dtype=np.float32)
    t_ys = np.ascontiguousarray(token_mask.sum(dim=1).cpu().numpy(), dtype=np.int32)
    t_xs = np.ascontiguousarray(mel_mask.sum(dim=1).cpu().numpy(), dtype=np.int32)

    c_lib = _load_c_mas()
    if c_lib is not None:
        paths = np.zeros((B, L_max, T_max), dtype=np.int32)
        q_buf = np.empty((B, L_max, T_max), dtype=np.float32)
        c_lib.maximum_path_batch(
            paths.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            val_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            t_ys.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            t_xs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int32(B),
            ctypes.c_int32(L_max),
            ctypes.c_int32(T_max),
            q_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
    else:
        paths = _maximum_path_numpy(val_np, t_ys, t_xs)

    durs = torch.from_numpy(paths.sum(axis=-1)).to(device=device, dtype=torch.long)
    if fallback_durations is not None:
        invalid = torch.from_numpy((t_ys <= 0) | (t_xs <= 0) | (t_ys > t_xs)).to(device)
        if invalid.any():
            durs = torch.where(invalid.unsqueeze(-1), fallback_durations, durs)
    return durs
