"""Continuous Mono-Reader KV-Cache Packer & 48 kHz Inference Engine for VoxCPM2.

Guarantees bit-exact training/inference parity across `K >= 1` interleaved turns:

    [103, ref_patches, 104,
     T_0, 101, A_0, 102,
     T_1, 101, A_1, 102,
     ...
     T_{K-1}, 101, A_{K-1}, 102]

Locked product invariants (Mono-Lecteur Théâtral Pur Continu):
1. **Single reader anchor per scene**: ONE `[103, ref_patches, 104]` prefix, zero mid-scene
   voice switches, zero `hard_break` / `energy_break` waveform splices.
2. **Single unbroken AudioVAE v2 48 kHz decode pass**: All generated turns (plus 40 ms causal
   room-tone latent frames inserted/trimmed for exact pause timing) are assembled into ONE
   continuous 25 Hz `[1, 64, T_frames]` latent stream and decoded in ONE pass.
3. **40 ms Subtractive Pause Clock (`< 100 ms` error)**: Never steps fake silence patches into
   `base_lm` / `residual_lm` after `101` and never double-counts `(pause de Xms)` prompts.
   Measures actual trailing silence of Turn `k-1` + leading silence of Turn `k`, then inserts
   or trims verified room-tone latent frames at 40 ms resolution (`±20 ms` quantization) while
   protecting `>= 1` safety frame (`40 ms`) on both sides of speech.
4. **Adaptive Continuous Post-VAE Dynamic Envelope + C1 Soft-Knee Limiter**: Gently restores
   whisper-to-shout dynamic contrast via smooth raised-cosine gain ramps centered in inter-turn
   pauses, with a thresholded C1 soft-knee ceiling (zero distortion below `0.72`).
5. **Safe Rolling KV-Cache & Turn-Boundary-Safe Batch Collation**: `max_kv_turns >= 14` with
   calm-narration boundary preference, `StaticKVCache.max_length` overflow prevention, bounded
   GPU history memory, post-shout stagnation guard, and turn-boundary-safe `collate_multiturn_batch`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .tag_grammar import SceneTurnSpec, sanitize_spoken_text

AUDIO_START_ID = 101
AUDIO_END_ID = 102
REF_START_ID = 103
REF_END_ID = 104

# Adaptive post-VAE relative RMS targets (dB relative to scene narration baseline)
_DYNAMIC_TARGET_REL_DB: Dict[str, float] = {
    "whisper": -5.5,
    "soft": -1.5,
    "normal": 0.0,
    "firm": 1.0,
    "intense": 2.0,
    "shout": 3.5,
}


@dataclass
class PackedTurnTrainInput:
    """One turn's tokenized prompt, `[M_k, P=4, D=64]` AudioVAE patches, and optional boundary `cond`."""

    text_ids: List[int]
    audio_patches: np.ndarray  # shape [M_k, P, D], float16 or float32
    # Optional `[1, P, D]` or `[P, D]` latent patch placed at `audio_feats[pos_101]` for Turn `k > 0`
    # when a real pause separated Turn `k-1` and Turn `k` (matches inference `prefix_feat_cond = sil_patch`).
    cond_patch_override: Optional[np.ndarray] = None


def pack_multiturn_sequence(
    ref_patches: Optional[np.ndarray],
    turns: Sequence[PackedTurnTrainInput],
    *,
    patch_size: int = 4,
    feat_dim: int = 64,
    device: torch.device | str = "cpu",
) -> Dict[str, torch.Tensor]:
    """Pack `ref_patches` + `K >= 1` turns into tensors matching `VoxCPM2Model.forward`."""
    if not turns:
        raise ValueError("pack_multiturn_sequence requires at least 1 turn.")
    dev = torch.device(device)
    z1 = torch.zeros((1, patch_size, feat_dim), dtype=torch.float32, device=dev)

    text_parts: List[torch.Tensor] = []
    feat_parts: List[torch.Tensor] = []
    t_mask_parts: List[torch.Tensor] = []
    a_mask_parts: List[torch.Tensor] = []
    l_mask_parts: List[torch.Tensor] = []
    label_parts: List[torch.Tensor] = []

    def _tok(ids: Sequence[int]) -> torch.Tensor:
        return torch.tensor(list(ids), dtype=torch.long, device=dev)

    if ref_patches is not None and len(ref_patches) > 0:
        ref_t = torch.as_tensor(ref_patches, dtype=torch.float32, device=dev)
        if ref_t.ndim != 3 or ref_t.shape[1:] != (patch_size, feat_dim):
            raise ValueError(f"Expected ref_patches [R, {patch_size}, {feat_dim}], got {tuple(ref_t.shape)}")
        r_len = int(ref_t.shape[0])
        text_parts.extend([_tok([REF_START_ID]), torch.zeros(r_len, dtype=torch.long, device=dev), _tok([REF_END_ID])])
        feat_parts.extend([z1, ref_t, z1])
        t_mask_parts.extend([torch.ones(1, device=dev), torch.zeros(r_len, device=dev), torch.ones(1, device=dev)])
        a_mask_parts.extend([torch.zeros(1, device=dev), torch.ones(r_len, device=dev), torch.zeros(1, device=dev)])
        l_mask_parts.extend([torch.zeros(1 + r_len + 1, device=dev)])
        label_parts.extend([torch.zeros(1 + r_len + 1, dtype=torch.long, device=dev)])

    prev_last_patch: torch.Tensor = z1
    for k, turn in enumerate(turns):
        t_ids = list(turn.text_ids)
        if not t_ids:
            raise ValueError(f"Turn {k} has empty text_ids.")
        a_t = torch.as_tensor(turn.audio_patches, dtype=torch.float32, device=dev)
        if a_t.ndim != 3 or a_t.shape[1:] != (patch_size, feat_dim) or a_t.shape[0] < 1:
            raise ValueError(f"Turn {k} invalid audio_patches shape: {tuple(a_t.shape)}")

        txt_len = len(t_ids)
        aud_len = int(a_t.shape[0])
        z_txt = torch.zeros((txt_len, patch_size, feat_dim), dtype=torch.float32, device=dev)
        if k == 0:
            cond_at_101 = z1
        elif turn.cond_patch_override is not None:
            cp = torch.as_tensor(turn.cond_patch_override, dtype=torch.float32, device=dev)
            if cp.ndim == 2:
                cp = cp.unsqueeze(0)
            if cp.shape != (1, patch_size, feat_dim):
                raise ValueError(f"Turn {k} invalid cond_patch_override shape: {tuple(cp.shape)}")
            cond_at_101 = cp
        else:
            cond_at_101 = prev_last_patch

        # [T_k, 101, A_k, 102]
        text_parts.extend(
            [
                _tok(t_ids),
                _tok([AUDIO_START_ID]),
                torch.zeros(aud_len, dtype=torch.long, device=dev),
                _tok([AUDIO_END_ID]),
            ]
        )
        feat_parts.extend([z_txt, cond_at_101, a_t, z1])
        t_mask_parts.extend(
            [
                torch.ones(txt_len, device=dev),
                torch.ones(1, device=dev),
                torch.zeros(aud_len, device=dev),
                torch.ones(1, device=dev),
            ]
        )
        a_mask_parts.extend(
            [
                torch.zeros(txt_len, device=dev),
                torch.zeros(1, device=dev),
                torch.ones(aud_len, device=dev),
                torch.zeros(1, device=dev),
            ]
        )
        l_mask_parts.extend(
            [
                torch.zeros(txt_len + 1, device=dev),
                torch.ones(aud_len, device=dev),
                torch.zeros(1, device=dev),
            ]
        )
        turn_lbl = torch.zeros(txt_len + 1 + aud_len + 1, dtype=torch.long, device=dev)
        turn_lbl[txt_len + 1 + aud_len - 1] = 1  # stop_flag = 1 on the last audio patch of Turn k
        label_parts.append(turn_lbl)

        prev_last_patch = a_t[-1:, :, :].clone()

    text_tokens = torch.cat(text_parts, dim=0)
    audio_feats = torch.cat(feat_parts, dim=0)
    text_mask = torch.cat(t_mask_parts, dim=0).to(torch.int32)
    audio_mask = torch.cat(a_mask_parts, dim=0).to(torch.int32)
    loss_mask = torch.cat(l_mask_parts, dim=0).to(torch.int32)
    labels = torch.cat(label_parts, dim=0)
    position_ids = torch.arange(0, text_tokens.size(0), dtype=torch.long, device=dev)

    return {
        "text_tokens": text_tokens,
        "text_mask": text_mask,
        "audio_feats": audio_feats,
        "audio_mask": audio_mask,
        "loss_mask": loss_mask,
        "position_ids": position_ids,
        "labels": labels,
    }


def _safe_turn_boundary_cut(sample: Dict[str, torch.Tensor], max_len: int) -> int:
    """Return the largest prefix length `<= max_len` ending cleanly on a complete turn (`[102]`).

    Guarantees that truncation NEVER severs a turn's `label == 1` (`stop_flag`) token while
    leaving dangling `loss_mask == 1` audio patches with `labels == 0` (fixes CRIT-04).
    """
    n = int(sample["text_tokens"].size(0))
    if n <= max_len:
        return n
    if max_len <= 0:
        return 0

    tt = sample["text_tokens"]
    tm = sample["text_mask"]
    lm = sample["loss_mask"]
    lbl = sample["labels"]

    # Walk backwards from max_len - 1 to find the last complete AUDIO_END_ID (102) whose
    # immediately preceding patch has loss_mask == 1 and labels == 1.
    for end_pos in range(max_len - 1, 0, -1):
        if (
            int(tt[end_pos].item()) == AUDIO_END_ID
            and int(tm[end_pos].item()) == 1
            and int(lm[end_pos - 1].item()) == 1
            and int(lbl[end_pos - 1].item()) == 1
        ):
            return end_pos + 1

    # Even Turn 0 does not fit inside max_len -> return 0 so caller zeroes masks cleanly.
    return 0


def collate_multiturn_batch(samples: Sequence[Dict[str, torch.Tensor]], max_len: int = 4096) -> Dict[str, torch.Tensor]:
    """Pad a list of `pack_multiturn_sequence` dicts into a `[B, T, ...]` batch with turn-boundary-safe truncation."""
    if not samples:
        raise ValueError("Empty batch in collate_multiturn_batch.")
    dev = samples[0]["text_tokens"].device

    trimmed: List[Dict[str, torch.Tensor]] = []
    max_kept = 1
    for s in samples:
        n = int(s["text_tokens"].size(0))
        if n <= max_len:
            trimmed.append(s)
            max_kept = max(max_kept, n)
        else:
            cut = _safe_turn_boundary_cut(s, max_len)
            if cut > 0:
                trimmed.append({k: v[:cut] for k, v in s.items()})
                max_kept = max(max_kept, cut)
            else:
                # Preserve non-empty shape with zeroed masks/labels so no unstopped turn enters loss
                keep_n = min(max_len, n)
                trimmed.append(
                    {
                        "text_tokens": s["text_tokens"][:keep_n],
                        "text_mask": s["text_mask"][:keep_n],
                        "audio_feats": s["audio_feats"][:keep_n],
                        "audio_mask": s["audio_mask"][:keep_n],
                        "loss_mask": torch.zeros(keep_n, dtype=s["loss_mask"].dtype, device=dev),
                        "position_ids": torch.arange(0, keep_n, dtype=torch.long, device=dev),
                        "labels": torch.zeros(keep_n, dtype=s["labels"].dtype, device=dev),
                    }
                )
                max_kept = max(max_kept, keep_n)

    eff_max = min(max_len, max_kept)

    def _pad1d(x: torch.Tensor, val: int = 0) -> torch.Tensor:
        if x.size(0) >= eff_max:
            return x[:eff_max]
        return torch.cat([x, torch.full((eff_max - x.size(0),), val, dtype=x.dtype, device=dev)], dim=0)

    def _pad3d(x: torch.Tensor) -> torch.Tensor:
        if x.size(0) >= eff_max:
            return x[:eff_max]
        pad = torch.zeros((eff_max - x.size(0),) + x.shape[1:], dtype=x.dtype, device=dev)
        return torch.cat([x, pad], dim=0)

    pos_list: List[torch.Tensor] = []
    for s in trimmed:
        n = min(eff_max, int(s["text_tokens"].size(0)))
        p = torch.arange(0, n, dtype=torch.long, device=dev)
        if n < eff_max:
            p = torch.cat([p, torch.zeros(eff_max - n, dtype=torch.long, device=dev)], dim=0)
        pos_list.append(p)

    return {
        "text_tokens": torch.stack([_pad1d(s["text_tokens"], 0) for s in trimmed], dim=0),
        "text_mask": torch.stack([_pad1d(s["text_mask"], 0) for s in trimmed], dim=0),
        "audio_feats": torch.stack([_pad3d(s["audio_feats"]) for s in trimmed], dim=0),
        "audio_mask": torch.stack([_pad1d(s["audio_mask"], 0) for s in trimmed], dim=0),
        "loss_mask": torch.stack([_pad1d(s["loss_mask"], 0) for s in trimmed], dim=0),
        "position_ids": torch.stack(pos_list, dim=0),
        "labels": torch.stack([_pad1d(s["labels"], 0) for s in trimmed], dim=0),
    }


def cast_model_for_inference_preserving_vae_fp32(tts_model: Any, device: str | torch.device) -> torch.dtype:
    """Cast LM/DiT/LoRA to inference dtype (`bf16` on CUDA, `fp32` on CPU) WITHOUT ever truncating FP32 `audio_vae` weights.

    Fixes CRIT-01: detaches `audio_vae` before calling `model.to(dev, inf_dtype)` so AudioVAE
    decoder weights and `Snake1d.alpha` parameters keep full 32-bit mantissa precision.
    """
    dev = torch.device(device)
    inf_dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    tts_model.config.dtype = "bfloat16" if dev.type == "cuda" else "float32"
    tts_model.device = str(dev)
    tts_model.config.device = str(dev)

    vae = getattr(tts_model, "audio_vae", None)
    if vae is not None:
        tts_model.audio_vae = None
    try:
        tts_model.to(device=dev, dtype=inf_dtype)
    finally:
        if vae is not None:
            tts_model.audio_vae = vae.to(device=dev, dtype=torch.float32).eval()

    tts_model.eval()
    tts_model.base_lm.setup_cache(1, tts_model.config.max_length, tts_model.device, inf_dtype)
    tts_model.residual_lm.setup_cache(1, tts_model.config.max_length, tts_model.device, inf_dtype)
    return inf_dtype


def _get_lora_scales(tts_model: Any) -> List[float]:
    if hasattr(tts_model, "_iter_lora_modules"):
        return [float(mod.scaling.item()) for mod in tts_model._iter_lora_modules()]
    return []


def _restore_lora_scales(tts_model: Any, saved: Sequence[float]) -> None:
    if saved and hasattr(tts_model, "_iter_lora_modules"):
        for mod, val in zip(tts_model._iter_lora_modules(), saved):
            mod.scaling.fill_(float(val))


def set_lora_scale(tts_model: Any, scale: float) -> None:
    """Dynamically scale all LoRA adapters in-place (`1.0` = full LoRA, `0.0` = raw base VoxCPM2).

    Modifies `LoRALinear.scaling` buffer in-place so `torch.compile` graphs never recompile.
    Must only be changed BETWEEN scenes (never mid-KV-cache).
    """
    s = float(scale)
    if hasattr(tts_model, "_iter_lora_modules"):
        for mod in tts_model._iter_lora_modules():
            base_s = float(getattr(mod, "_base_scaling", 0.0))
            mod.scaling.fill_(base_s * s)


def _step_text_token(
    tts_model: Any,
    token_id: int,
    scale_emb: float,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Step a single text/control token (`text_mask=1, audio_mask=0`) into `base_lm` & `residual_lm` KV-caches."""
    dev = tts_model.device
    tok_t = torch.tensor([token_id], dtype=torch.long, device=dev)
    t_emb = (tts_model.base_lm.embed_tokens(tok_t) * scale_emb).to(dtype)  # [1, H]
    pos_b = torch.tensor([tts_model.base_lm.kv_cache.step()], device=dev)
    lm_h = tts_model.base_lm.forward_step(t_emb, pos_b).clone().to(dtype)
    # In forward(), fsq_layer is ONLY applied where audio_mask == 1; text_mask == 1 stays unquantized!
    z_feat = torch.zeros_like(lm_h)
    res_in = tts_model.fusion_concat_proj(torch.cat((lm_h, z_feat), dim=-1))
    pos_r = torch.tensor([tts_model.residual_lm.kv_cache.step()], device=dev)
    res_h = tts_model.residual_lm.forward_step(res_in, pos_r).clone().to(dtype)
    return lm_h, res_h


def _step_audio_patch(
    tts_model: Any,
    patch_feat: torch.Tensor,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Step a single `[1, P, D]` audio patch (`text_mask=0, audio_mask=1`) into `base_lm` & `residual_lm` KV-caches."""
    dev = tts_model.device
    prefill_enc = getattr(tts_model, "_feat_encoder_raw", tts_model.feat_encoder)
    f_emb = tts_model.enc_to_lm_proj(prefill_enc(patch_feat.unsqueeze(1).to(dtype)))[:, 0, :].to(dtype)  # [1, H]
    pos_b = torch.tensor([tts_model.base_lm.kv_cache.step()], device=dev)
    lm_h = tts_model.base_lm.forward_step(f_emb, pos_b).clone().to(dtype)
    lm_h = tts_model.fsq_layer(lm_h).to(dtype)
    res_in = tts_model.fusion_concat_proj(torch.cat((lm_h, f_emb), dim=-1))
    pos_r = torch.tensor([tts_model.residual_lm.kv_cache.step()], device=dev)
    res_h = tts_model.residual_lm.forward_step(res_in, pos_r).clone().to(dtype)
    return lm_h, res_h


def _decode_latent_frames_48k(tts_model: Any, frames_1td: torch.Tensor) -> np.ndarray:
    """Decode `[1, T_frames, D]` 25 Hz AudioVAE v2 frames into ONE unbroken 48 kHz float32 waveform.

    Uses stateful `streaming_decode()` in 64-frame chunks when `T_frames > 240` (bit-exact vs
    single-shot decode) and merges any `< 4`-frame tail into the penultimate chunk so causal
    transposed convolutions never receive tiny degenerate chunks.
    """
    n_f = int(frames_1td.size(1))
    if n_f == 0:
        return np.zeros((0,), dtype=np.float32)

    z_1dt = frames_1td.transpose(1, 2).contiguous().to(torch.float32)  # [1, D, T_frames]
    if hasattr(tts_model.audio_vae, "streaming_decode") and n_f > 240:
        chunk_sz = 64
        slices: List[Tuple[int, int]] = []
        pos = 0
        while pos < n_f:
            nxt = min(n_f, pos + chunk_sz)
            if 0 < (n_f - nxt) < 4:
                nxt = n_f
            slices.append((pos, nxt))
            pos = nxt
        wav_parts: List[np.ndarray] = []
        with tts_model.audio_vae.streaming_decode() as vae_dec:
            for a, b in slices:
                w_c = vae_dec.decode_chunk(z_1dt[:, :, a:b]).squeeze().detach().cpu().numpy().astype(np.float32)
                wav_parts.append(np.atleast_1d(w_c))
        return np.concatenate(wav_parts, axis=0)

    wav = tts_model.audio_vae.decode(z_1dt).squeeze().detach().cpu().numpy().astype(np.float32)
    return np.atleast_1d(wav)


def _decode_patch_stream_48k(tts_model: Any, patches_1tpd: torch.Tensor, patch_size: int) -> np.ndarray:
    """Backward-compatible helper decoding `[1, T_patches, P, D]` via `_decode_latent_frames_48k`."""
    n_p = int(patches_1tpd.size(1))
    if n_p == 0:
        return np.zeros((0,), dtype=np.float32)
    frames_1td = patches_1tpd.reshape(1, n_p * patch_size, int(patches_1tpd.size(-1)))
    return _decode_latent_frames_48k(tts_model, frames_1td)


def _rms_db(wav: np.ndarray) -> float:
    if wav.size == 0:
        return -100.0
    r = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2) + 1e-12))
    return 20.0 * float(np.log10(max(r, 1e-7)))


def _active_rms_db(wav: np.ndarray, sr: int = 48000) -> float:
    if wav.size == 0 or sr <= 0:
        return -80.0
    hop = max(1, int(0.020 * sr))
    vals: List[float] = []
    for i in range(0, max(1, wav.size - hop + 1), hop):
        seg = wav[i : i + hop]
        r = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2) + 1e-12))
        if r > 1e-3:
            vals.append(r)
    if not vals:
        return _rms_db(wav)
    p75 = float(np.percentile(vals, 75))
    return 20.0 * float(np.log10(max(p75, 1e-7)))


def build_verified_silence_patch(
    tts_model: Any,
    ref_feat: Optional[torch.Tensor],
    patch_size: int,
    feat_dim: int,
    device: torch.device,
    dtype: torch.dtype,
    *,
    max_silence_db: float = -44.0,
) -> torch.Tensor:
    """Obtain a guaranteed true-silence `[1, P, D]` studio room-tone latent patch.

    Fixes HIGH-07:
    1. Candidate lowest-energy patch from `ref_feat` is decoded and verified `< -44 dBFS`
       so VAD-trimmed anchors never donate a voiced vowel drone as "silence".
    2. Otherwise encodes `320 ms` of `-62 dBFS` deterministic studio room noise via
       `audio_vae.encode` once at scene startup and takes the second patch (avoiding
       causal encoder startup transient).
    3. Falls back cleanly to zeros when running with lightweight mock VAEs lacking `encode`.
    """
    vae = getattr(tts_model, "audio_vae", None)
    if ref_feat is not None and ref_feat.size(0) >= 2:
        rf = ref_feat.to(device=device, dtype=torch.float32)
        energies = rf.var(dim=1).mean(dim=-1) + 0.15 * rf.pow(2).mean(dim=(1, 2))
        idx = int(torch.argmin(energies).item())
        cand = rf[idx : idx + 1]  # [1, P, D]
        if vae is not None and hasattr(vae, "decode"):
            z_1dt = cand.reshape(1, patch_size, feat_dim).transpose(1, 2).contiguous()
            w = vae.decode(z_1dt).squeeze().detach().cpu().numpy().astype(np.float32)
            if _rms_db(np.atleast_1d(w)) <= max_silence_db:
                return cand.to(dtype)

    if vae is not None and hasattr(vae, "encode"):
        enc_sr = int(getattr(tts_model, "_encode_sample_rate", getattr(vae, "sample_rate", 16000)))
        chunk_sz = int(getattr(tts_model, "chunk_size", getattr(vae, "chunk_size", 640)))
        # Encode 2 patches (8 latent frames = 320 ms) of deterministic -62 dBFS studio floor
        n_samp = 2 * patch_size * chunk_sz
        rng = np.random.default_rng(20260401)
        amp = float(10.0 ** (-62.0 / 20.0))
        noise = torch.from_numpy((rng.standard_normal((1, n_samp)) * amp).astype(np.float32)).to(device)
        z = vae.encode(noise, enc_sr)  # [1, D, 2*P] or [D, 2*P]
        if z.ndim == 2:
            z = z.unsqueeze(0)
        if z.size(-1) >= 2 * patch_size:
            p2 = z[0, :, patch_size : 2 * patch_size].transpose(0, 1).unsqueeze(0).contiguous()  # [1, P, D]
            return p2.to(device=device, dtype=dtype)

    return torch.zeros((1, patch_size, feat_dim), device=device, dtype=dtype)


def _measure_edge_silence_ms(
    wav: np.ndarray,
    sr: int,
    *,
    from_end: bool,
    thresh_db: float = -40.0,
    max_ms: int = 800,
) -> int:
    """Measure leading or trailing quiet frames (10 ms resolution) in a decoded probe waveform."""
    if wav.size == 0 or sr <= 0:
        return 0
    hop = max(1, int(round(0.010 * sr)))
    n_hops = wav.size // hop
    if n_hops == 0:
        return 0
    # Use adaptive floor relative to local active peak (never looser than thresh_db)
    peak_db = _active_rms_db(wav, sr)
    eff_thresh_db = min(thresh_db, peak_db - 24.0) if peak_db > -34.0 else thresh_db
    thresh_lin = float(10.0 ** (eff_thresh_db / 20.0))

    n_sil = 0
    indices = range(n_hops - 1, -1, -1) if from_end else range(n_hops)
    for h_i in indices:
        seg = wav[h_i * hop : (h_i + 1) * hop]
        rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2) + 1e-12))
        if rms < thresh_lin:
            n_sil += 1
        else:
            break
    return min(max_ms, n_sil * 10)


def apply_c1_soft_knee_limiter(wav: np.ndarray, *, knee: float = 0.72, ceiling: float = 0.94) -> np.ndarray:
    """C1-smooth thresholded soft-knee limiter (strictly linear below `knee`, bounded `<= ceiling`).

    Unlike global `tanh(x / 0.93)`, normal speech below `0.72` (-2.85 dBFS) suffers zero
    harmonic saturation while explosive shouts compress smoothly without flat-top clipping.
    """
    x = np.asarray(wav, dtype=np.float32)
    if x.size == 0:
        return x
    headroom = max(1e-4, float(ceiling) - float(knee))
    ax = np.abs(x)
    over = ax > knee
    if not np.any(over):
        return x.copy()
    out = x.astype(np.float64)
    excess = ax[over].astype(np.float64) - float(knee)
    out[over] = np.sign(x[over].astype(np.float64)) * (float(knee) + headroom * np.tanh(excess / headroom))
    lim_f32 = float(np.nextafter(np.float32(ceiling), np.float32(0.0)))
    return np.clip(out.astype(np.float32), -lim_f32, lim_f32)


def apply_continuous_dynamic_envelope(
    wav_48k: np.ndarray,
    turn_spans: Sequence[Dict[str, Any]],
    turns: Sequence[SceneTurnSpec],
    sr: int,
    *,
    ramp_ms: float = 60.0,
    min_gain_db: float = -4.0,
    max_gain_db: float = 3.5,
) -> Tuple[np.ndarray, List[float]]:
    """Apply an adaptive, smooth raised-cosine post-VAE gain envelope across ONE unbroken waveform.

    - Measures scene narration baseline RMS `R_narr_db`.
    - Computes bounded per-turn nudge `g_k = clip(target_rel_db - (R_k - R_narr), min_gain_db, max_gain_db)`
      so already-loud shouts are not over-boosted and already-quiet whispers are not buried.
    - Crossfades gain smoothly over `ramp_ms` centered on turn boundaries (never clicking!).
    - Finishes with `apply_c1_soft_knee_limiter`.
    """
    n = wav_48k.size
    if n == 0 or not turn_spans or len(turn_spans) != len(turns):
        return apply_c1_soft_knee_limiter(wav_48k), [0.0] * len(turn_spans)

    turn_dbs: List[float] = []
    narr_dbs: List[float] = []
    for sp, tr in zip(turn_spans, turns):
        s0 = max(0, min(n, int(sp["start_sample"])))
        s1 = max(s0, min(n, int(sp["end_sample"])))
        db = _active_rms_db(wav_48k[s0:s1], sr) if s1 > s0 else -80.0
        turn_dbs.append(db)
        if tr.segment_kind == "narration" and tr.dynamic_level in ("normal", "soft") and db > -50.0:
            narr_dbs.append(db)

    valid_dbs = [d for d in turn_dbs if d > -50.0]
    if not valid_dbs:
        return apply_c1_soft_knee_limiter(wav_48k), [0.0] * len(turn_spans)

    ref_narr_db = float(np.median(narr_dbs)) if narr_dbs else float(np.median(valid_dbs))
    applied_gains_db: List[float] = []
    for db, tr in zip(turn_dbs, turns):
        if db <= -55.0:
            applied_gains_db.append(0.0)
            continue
        target_rel = _DYNAMIC_TARGET_REL_DB.get(tr.dynamic_level, 0.0)
        if tr.segment_kind in ("attribution", "internal_monologue") and tr.dynamic_level == "normal":
            target_rel = -1.5
        cur_rel = db - ref_narr_db
        g_db = float(np.clip(target_rel - cur_rel, min_gain_db, max_gain_db))
        applied_gains_db.append(round(g_db, 2))

    # Skip envelope work if all gains are negligible (< 0.15 dB)
    if all(abs(g) < 0.15 for g in applied_gains_db):
        return apply_c1_soft_knee_limiter(wav_48k), applied_gains_db

    # Build continuous sample-level linear gain curve with raised-cosine transitions at turn boundaries
    gain_curve = np.ones((n,), dtype=np.float32)
    half_ramp = max(1, int(round(0.5 * ramp_ms * sr / 1000.0)))
    lin_gains = [float(10.0 ** (g / 20.0)) for g in applied_gains_db]

    for k, sp in enumerate(turn_spans):
        s0 = max(0, min(n, int(sp["start_sample"])))
        s1 = max(s0, min(n, int(sp["end_sample"])))
        gain_curve[s0:s1] = lin_gains[k]

    # Smooth every inter-turn boundary (including any pause gap between end_sample[k-1] and start_sample[k])
    for k in range(1, len(turn_spans)):
        g_prev = lin_gains[k - 1]
        g_cur = lin_gains[k]
        prev_end = max(0, min(n, int(turn_spans[k - 1]["end_sample"])))
        cur_start = max(prev_end, min(n, int(turn_spans[k]["start_sample"])))
        if cur_start > prev_end:
            # Interpolate smoothly across the entire inter-turn silence gap!
            t = np.linspace(0.0, np.pi, cur_start - prev_end, dtype=np.float32)
            w = 0.5 - 0.5 * np.cos(t)
            gain_curve[prev_end:cur_start] = g_prev + (g_cur - g_prev) * w
        elif abs(g_cur - g_prev) > 1e-4:
            # Legato boundary -> centered raised-cosine ramp
            mid = cur_start
            r0 = max(0, mid - half_ramp)
            r1 = min(n, mid + half_ramp)
            if r1 > r0:
                t = np.linspace(0.0, np.pi, r1 - r0, dtype=np.float32)
                w = 0.5 - 0.5 * np.cos(t)
                gain_curve[r0:r1] = g_prev + (g_cur - g_prev) * w

    shaped = wav_48k.astype(np.float32) * gain_curve
    return apply_c1_soft_knee_limiter(shaped), applied_gains_db


def _prefill_turns_into_kv_cache(
    tts_model: Any,
    ref_feat: Optional[torch.Tensor],
    history_turns: Sequence[Tuple[List[int], torch.Tensor]],
    next_turn_ids: Sequence[int],
    *,
    scale_emb: float,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Prefill `[103, ref, 104] + history_turns[(T_j, 101, A_j, 102)...] + [T_next, 101]` cleanly into KV-caches."""
    dev = torch.device(tts_model.device)
    patch_size = int(tts_model.patch_size)
    feat_dim = int(tts_model.feat_dim)
    z1 = torch.zeros((1, patch_size, feat_dim), dtype=dtype, device=dev)

    tok_parts: List[torch.Tensor] = []
    feat_parts: List[torch.Tensor] = []
    tm_parts: List[torch.Tensor] = []
    am_parts: List[torch.Tensor] = []

    if ref_feat is not None and ref_feat.size(0) > 0:
        ref_tokens, ref_feats, ref_t_mask, ref_a_mask = tts_model._make_ref_prefix(ref_feat.float(), dev)
        tok_parts.append(ref_tokens.long())
        feat_parts.append(ref_feats.to(dtype))
        tm_parts.append(ref_t_mask.to(torch.int32))
        am_parts.append(ref_a_mask.to(torch.int32))

    for t_ids, a_patches in history_turns:
        t_seq = list(t_ids) + [AUDIO_START_ID]
        t_len = len(t_seq)
        a_len = int(a_patches.size(0))
        tok_parts.extend(
            [
                torch.tensor(t_seq, dtype=torch.long, device=dev),
                torch.zeros(a_len, dtype=torch.long, device=dev),
                torch.tensor([AUDIO_END_ID], dtype=torch.long, device=dev),
            ]
        )
        feat_parts.extend(
            [
                torch.zeros((t_len, patch_size, feat_dim), dtype=dtype, device=dev),
                a_patches.to(device=dev, dtype=dtype),
                z1,
            ]
        )
        tm_parts.extend(
            [
                torch.ones(t_len, dtype=torch.int32, device=dev),
                torch.zeros(a_len, dtype=torch.int32, device=dev),
                torch.ones(1, dtype=torch.int32, device=dev),
            ]
        )
        am_parts.extend(
            [
                torch.zeros(t_len, dtype=torch.int32, device=dev),
                torch.ones(a_len, dtype=torch.int32, device=dev),
                torch.zeros(1, dtype=torch.int32, device=dev),
            ]
        )

    nxt_seq = list(next_turn_ids) + [AUDIO_START_ID]
    nxt_len = len(nxt_seq)
    tok_parts.append(torch.tensor(nxt_seq, dtype=torch.long, device=dev))
    feat_parts.append(torch.zeros((nxt_len, patch_size, feat_dim), dtype=dtype, device=dev))
    tm_parts.append(torch.ones(nxt_len, dtype=torch.int32, device=dev))
    am_parts.append(torch.zeros(nxt_len, dtype=torch.int32, device=dev))

    init_tok = torch.cat(tok_parts, dim=0).unsqueeze(0)
    init_feat = torch.cat(feat_parts, dim=0).unsqueeze(0)
    init_t_mask = torch.cat(tm_parts, dim=0).unsqueeze(0)
    init_a_mask = torch.cat(am_parts, dim=0).unsqueeze(0)

    prefill_enc = getattr(tts_model, "_feat_encoder_raw", tts_model.feat_encoder)
    feat_embed = tts_model.enc_to_lm_proj(prefill_enc(init_feat))
    text_embed = tts_model.base_lm.embed_tokens(init_tok) * scale_emb
    combined_embed = init_t_mask.to(dtype).unsqueeze(-1) * text_embed.to(dtype) + init_a_mask.to(dtype).unsqueeze(-1) * feat_embed.to(dtype)

    enc_outputs, kv_tuple = tts_model.base_lm(inputs_embeds=combined_embed, is_causal=True)
    tts_model.base_lm.kv_cache.fill_caches(kv_tuple)
    enc_outputs = enc_outputs.to(dtype)
    enc_outputs = tts_model.fsq_layer(enc_outputs).to(dtype) * init_a_mask.to(dtype).unsqueeze(-1) + enc_outputs * init_t_mask.to(dtype).unsqueeze(-1)
    lm_hidden = enc_outputs[:, -1, :]

    res_inputs = tts_model.fusion_concat_proj(torch.cat((enc_outputs, init_a_mask.to(dtype).unsqueeze(-1) * feat_embed.to(dtype)), dim=-1))
    res_outputs, res_kv_tuple = tts_model.residual_lm(inputs_embeds=res_inputs, is_causal=True)
    tts_model.residual_lm.kv_cache.fill_caches(res_kv_tuple)
    residual_hidden = res_outputs[:, -1, :].to(dtype)
    return lm_hidden, residual_hidden


def compute_safe_max_patches(
    text: str,
    spoken_tok_len: int,
    *,
    max_patches_per_turn: int = 500,
    ratio_cap: float = 6.5,
    stretched_word: Optional[str] = None,
) -> int:
    """Anti-gibberish upper bound on AudioVAE patches (`160 ms/patch`) for one spoken turn.

    Prevents `stop_head` misses on short 5-10 char turns from babbling for 6-15 seconds while
    preserving ample headroom for slow dramatic French delivery (`>= 4.8 chars/s` + `1.3 s` margin,
    or `+2.2 s` when `stretched_word` is active).
    """
    clean_len = max(1, len(sanitize_spoken_text(text)))
    margin_s = 2.2 if stretched_word else 1.3
    char_max_p = max(8, int(math.ceil(((clean_len / 4.8) + margin_s) / 0.160)))
    tok_max_p = max(8, int(spoken_tok_len * ratio_cap + 12))
    return min(int(max_patches_per_turn), tok_max_p, char_max_p)


@torch.inference_mode()
def generate_multiturn_scene(
    tts_model: Any,
    turns: Sequence[SceneTurnSpec],
    *,
    reference_wav_path: Optional[str] = None,
    ref_patches_override: Optional[torch.Tensor] = None,
    anchor_patches_pool: Optional[Dict[str, torch.Tensor]] = None,
    default_lora_scale: Optional[float] = None,
    hybrid_lora_scales: Optional[Dict[str, float]] = None,
    cfg_value: float = 2.0,
    inference_timesteps: int = 12,
    min_patches_per_turn: int = 2,
    max_patches_per_turn: int = 500,
    ratio_cap: float = 6.5,
    enforce_exact_pause_clock: bool = True,
    apply_dynamic_envelope: bool = True,
    max_kv_turns: int = 14,
    kv_overlap_turns: int = 4,
    retry_on_runaway: bool = True,
    teacher_force_patches: Optional[Sequence[torch.Tensor]] = None,
    teacher_force_cond_overrides: Optional[Sequence[Optional[torch.Tensor]]] = None,
) -> Dict[str, Any]:
    """Generate a continuous Mono-Reader 48 kHz scene in ONE unbroken AudioVAE v2 pass.

    - Preserves current LoRA scaling when `default_lora_scale is None` and `hybrid_lora_scales is None`.
    - Supports optional same-mic derived character/dynamic anchors (`anchor_patches_pool`) and
      optional per-dynamic `hybrid_lora_scales` (switching cleanly ONLY on a fresh KV prefill,
      while STILL assembling all turns + 40 ms room-tone frames into ONE AudioVAE v2 48 kHz decode pass!).
    - Enforces `compute_safe_max_patches` + optional 1-shot fresh-KV runaway retry to eliminate gibberish.
    - Uses 40 ms causal AudioVAE latent-frame insertion/trimming for `< 100 ms` pause accuracy.
    - Enforces `StaticKVCache.max_length` safety + calm-narration rolling eviction + anti-repetition.
    """
    if not turns:
        raise ValueError("generate_multiturn_scene requires at least 1 turn.")

    dev = torch.device(tts_model.device)
    dtype = tts_model._dtype()
    patch_size = int(tts_model.patch_size)
    feat_dim = int(tts_model.feat_dim)
    sr = int(tts_model.sample_rate)
    frame_samples = int(getattr(tts_model, "_decode_chunk_size", int(round(sr * 0.040))))
    scale_emb = float(tts_model.config.lm_config.scale_emb) if tts_model.config.lm_config.use_mup else 1.0
    kv_max = min(int(tts_model.base_lm.kv_cache.max_length), int(tts_model.residual_lm.kv_cache.max_length))
    eff_overlap = max(1, min(int(kv_overlap_turns), max(1, int(max_kv_turns) - 1))) if max_kv_turns > 1 else 1

    saved_lora_scales = _get_lora_scales(tts_model)
    lora_was_modified = False

    def _resolve_turn_lora_scale(tr: SceneTurnSpec) -> Optional[float]:
        if tr.lora_scale_override is not None:
            return float(tr.lora_scale_override)
        if hybrid_lora_scales is not None:
            if tr.dynamic_level in hybrid_lora_scales:
                return float(hybrid_lora_scales[tr.dynamic_level])
            if "default" in hybrid_lora_scales:
                return float(hybrid_lora_scales["default"])
        if default_lora_scale is not None:
            return float(default_lora_scale)
        return None

    # Normalize optional same-mic derived anchor pool on target device/dtype
    norm_pool: Dict[str, torch.Tensor] = {}
    if anchor_patches_pool:
        for ak, ap in anchor_patches_pool.items():
            norm_pool[str(ak)] = ap.to(device=dev, dtype=dtype)

    try:
        # 1. Encode or accept base speaker reference anchor `[R, P, D]`
        base_ref_feat: Optional[torch.Tensor] = None
        if ref_patches_override is not None:
            base_ref_feat = ref_patches_override.to(device=dev, dtype=dtype)
        elif reference_wav_path:
            base_ref_feat = tts_model._encode_wav(reference_wav_path, padding_mode="right", trim_silence_vad=False).to(
                device=dev, dtype=dtype
            )
        elif "narr" in norm_pool:
            base_ref_feat = norm_pool["narr"]

        def _resolve_turn_anchor(tr: SceneTurnSpec) -> Tuple[str, Optional[torch.Tensor]]:
            if norm_pool and tr.anchor_key and tr.anchor_key in norm_pool:
                return str(tr.anchor_key), norm_pool[tr.anchor_key]
            if norm_pool and "narr" in norm_pool and base_ref_feat is None:
                return "narr", norm_pool["narr"]
            return str(tr.anchor_key or "base"), base_ref_feat

        # Build verified true-silence studio latent patch ONLY when needed for live pause clock / decoupling
        sil_patch: Optional[torch.Tensor] = None
        need_sil = teacher_force_patches is None and (
            any((t.exact_pause_before_ms or 0) > 0 for t in turns[1:])
            or bool(norm_pool)
            or bool(hybrid_lora_scales)
        )
        if need_sil:
            sil_patch = build_verified_silence_patch(tts_model, base_ref_feat, patch_size, feat_dim, dev, dtype)

        # 2. Initial prefill for Turn 0
        active_anchor_key, active_ref_feat = _resolve_turn_anchor(turns[0])
        active_lora_scale = _resolve_turn_lora_scale(turns[0])
        if active_lora_scale is not None:
            set_lora_scale(tts_model, active_lora_scale)
            lora_was_modified = True

        t0_ids = list(tts_model.text_tokenizer(turns[0].formatted_prompt()))
        lm_hidden, residual_hidden = _prefill_turns_into_kv_cache(
            tts_model, active_ref_feat, [], t0_ids, scale_emb=scale_emb, dtype=dtype
        )

        prefix_feat_cond = torch.zeros((1, patch_size, feat_dim), device=dev, dtype=dtype)
        completed_turns_history: List[Tuple[List[int], torch.Tensor]] = []
        active_kv_turns = 0
        kv_evictions: List[Dict[str, Any]] = []
        runaway_retries = 0

        per_turn_patches: List[torch.Tensor] = []  # each [M_k, P, D] on dev/dtype
        dit_hiddens_per_turn: List[torch.Tensor] = []
        stop_logits_per_turn: List[torch.Tensor] = []
        turn_cfgs: List[float] = []
        turn_anchors_used: List[str] = []
        turn_lora_scales_used: List[Optional[float]] = []

        def _decode_single_turn_loop(
            *,
            k_idx: int,
            turn_max_p_val: int,
            spoken_tok_len_val: int,
            turn_cfg_val: float,
            lm_h_in: torch.Tensor,
            res_h_in: torch.Tensor,
            prefix_cond_in: torch.Tensor,
            is_last_turn: bool,
        ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, bool]:
            t_dit_h: List[torch.Tensor] = []
            t_stop_l: List[torch.Tensor] = []
            t_patches: List[torch.Tensor] = []
            stagnant_streak = 0
            prev_patch_flat: Optional[torch.Tensor] = None
            lm_h_cur = lm_h_in
            res_h_cur = res_h_in
            pref_cur = prefix_cond_in
            stopped_cleanly = False

            for i in range(turn_max_p_val):
                dit_h = torch.cat((tts_model.lm_to_dit_proj(lm_h_cur), tts_model.res_to_dit_proj(res_h_cur)), dim=-1)
                stop_logit = tts_model.stop_head(tts_model.stop_actn(tts_model.stop_proj(lm_h_cur)))

                if teacher_force_patches is not None:
                    t_dit_h.append(dit_h.detach().float().cpu())
                    t_stop_l.append(stop_logit.detach().float().cpu())
                    pred_feat = teacher_force_patches[k_idx][i : i + 1].to(device=dev, dtype=dtype)
                else:
                    pred_feat = tts_model.feat_decoder(
                        mu=dit_h,
                        patch_size=patch_size,
                        cond=pref_cur.transpose(1, 2).contiguous(),
                        n_timesteps=inference_timesteps,
                        cfg_value=turn_cfg_val,
                    ).transpose(1, 2)  # [1, P, D]

                t_patches.append(pred_feat)
                pref_cur = pred_feat

                stop_flag = int(stop_logit.argmax(dim=-1)[0].item())

                # Post-shout stagnation / repetition guard (Bug #7): detect stuck identical latent loops
                if teacher_force_patches is None:
                    cur_flat = pred_feat.detach().float().reshape(-1)
                    if prev_patch_flat is not None:
                        denom = float(cur_flat.norm().item() * prev_patch_flat.norm().item())
                        cos = float(torch.dot(cur_flat, prev_patch_flat).item() / max(denom, 1e-8))
                        if cos >= 0.996 and denom > 1e-6:
                            stagnant_streak += 1
                        else:
                            stagnant_streak = 0
                    prev_patch_flat = cur_flat

                should_stop = False
                if teacher_force_patches is None:
                    if (i + 1) >= min_patches_per_turn and stop_flag == 1:
                        should_stop = True
                        stopped_cleanly = True
                    elif stagnant_streak >= 6 and (i + 1) >= max(min_patches_per_turn + 2, spoken_tok_len_val):
                        should_stop = True

                # CRITICAL PARITY: ALWAYS step `pred_feat` into KV-cache whenever another turn follows
                # (or under teacher forcing), unless KV cache is strictly at capacity guard.
                is_very_last_step = (teacher_force_patches is None) and is_last_turn and (should_stop or i == turn_max_p_val - 1)
                kv_cur_now = max(
                    int(tts_model.base_lm.kv_cache.current_length),
                    int(tts_model.residual_lm.kv_cache.current_length),
                )
                if not is_very_last_step and kv_cur_now < kv_max - 1:
                    lm_h_cur, res_h_cur = _step_audio_patch(tts_model, pred_feat, dtype)
                elif kv_cur_now >= kv_max - 1:
                    should_stop = True

                if should_stop:
                    break

            return torch.cat(t_patches, dim=0), t_dit_h, t_stop_l, lm_h_cur, res_h_cur, pref_cur, stopped_cleanly

        for k, turn in enumerate(turns):
            turn_cfg = float(turn.cfg_override if turn.cfg_override is not None else cfg_value)
            turn_cfgs.append(turn_cfg)
            tk_ids = list(tts_model.text_tokenizer(turn.formatted_prompt()))
            spoken_tok_len = max(4, len(tts_model.text_tokenizer(turn.text)))
            turn_max_p = compute_safe_max_patches(
                turn.text,
                spoken_tok_len,
                max_patches_per_turn=max_patches_per_turn,
                ratio_cap=ratio_cap,
                stretched_word=turn.stretched_word,
            )
            if teacher_force_patches is not None:
                tf_k = teacher_force_patches[k].to(device=dev, dtype=dtype)
                turn_max_p = int(tf_k.size(0))

            want_anchor_key, want_ref_feat = _resolve_turn_anchor(turn)
            want_lora_scale = _resolve_turn_lora_scale(turn)
            ref_prefix_len = (int(want_ref_feat.size(0)) + 2) if (want_ref_feat is not None and want_ref_feat.size(0) > 0) else 0

            if k > 0:
                cur_kv_len = max(
                    int(tts_model.base_lm.kv_cache.current_length),
                    int(tts_model.residual_lm.kv_cache.current_length),
                )
                needed_steps = 1 + len(tk_ids) + 1 + turn_max_p
                prev_turn = turns[k - 1]
                prev_was_short_shout = (
                    prev_turn.dynamic_level in ("shout", "intense")
                    and len(prev_turn.text.split()) <= 3
                )
                is_calm_narration = turn.segment_kind == "narration" and turn.dynamic_level in ("soft", "normal")

                evict_reason: Optional[str] = None
                fresh_kv_only = False
                if teacher_force_patches is None:
                    if norm_pool and want_anchor_key != active_anchor_key:
                        evict_reason = f"derived_anchor_switch({active_anchor_key}->{want_anchor_key})"
                        fresh_kv_only = True
                    elif want_lora_scale != active_lora_scale:
                        evict_reason = f"hybrid_lora_switch({active_lora_scale}->{want_lora_scale})"
                        fresh_kv_only = True
                    elif cur_kv_len + needed_steps >= kv_max - 16:
                        evict_reason = "kv_budget_guard"
                    elif max_kv_turns > 0:
                        if active_kv_turns >= max_kv_turns + 6:
                            evict_reason = "hard_turn_cap"
                        elif (
                            active_kv_turns >= max_kv_turns
                            and is_calm_narration
                            and not prev_was_short_shout
                        ):
                            evict_reason = "calm_narration_boundary"
                        elif (
                            active_kv_turns >= max(4, max_kv_turns - 2)
                            and is_calm_narration
                            and turn.is_paragraph_start
                            and not prev_was_short_shout
                        ):
                            evict_reason = "calm_paragraph_boundary"

                if evict_reason is not None:
                    if want_lora_scale is not None and want_lora_scale != active_lora_scale:
                        set_lora_scale(tts_model, want_lora_scale)
                        active_lora_scale = want_lora_scale
                        lora_was_modified = True
                    active_anchor_key = want_anchor_key
                    active_ref_feat = want_ref_feat

                    keep_hist = [] if fresh_kv_only else list(completed_turns_history[-eff_overlap:])
                    while keep_hist:
                        hist_len = sum(len(h_t) + 2 + int(h_a.size(0)) for h_t, h_a in keep_hist)
                        if ref_prefix_len + hist_len + len(tk_ids) + 1 + turn_max_p < kv_max - 16:
                            break
                        keep_hist.pop(0)

                    prefill_len = ref_prefix_len + sum(len(h_t) + 2 + int(h_a.size(0)) for h_t, h_a in keep_hist) + len(tk_ids) + 1
                    avail_for_turn = max(min_patches_per_turn, kv_max - prefill_len - 4)
                    turn_max_p = min(turn_max_p, avail_for_turn)

                    lm_hidden, residual_hidden = _prefill_turns_into_kv_cache(
                        tts_model, active_ref_feat, keep_hist, tk_ids, scale_emb=scale_emb, dtype=dtype
                    )
                    if fresh_kv_only:
                        completed_turns_history = []
                        prefix_feat_cond = sil_patch if sil_patch is not None else torch.zeros((1, patch_size, feat_dim), device=dev, dtype=dtype)
                    active_kv_turns = len(keep_hist)
                    kv_evictions.append(
                        {
                            "before_turn": k,
                            "reason": evict_reason,
                            "prev_kv_len": cur_kv_len,
                            "kept_turns": len(keep_hist),
                        }
                    )
                else:
                    # Step `[102] + T_k + [101]` into live KV-caches (bit-exact with training!)
                    for tid in [AUDIO_END_ID] + tk_ids + [AUDIO_START_ID]:
                        lm_hidden, residual_hidden = _step_text_token(tts_model, int(tid), scale_emb, dtype)

                if teacher_force_patches is not None:
                    if teacher_force_cond_overrides is not None and teacher_force_cond_overrides[k] is not None:
                        cp = teacher_force_cond_overrides[k].to(device=dev, dtype=dtype)
                        prefix_feat_cond = cp.unsqueeze(0) if cp.ndim == 2 else cp
                elif sil_patch is not None and (turn.exact_pause_before_ms or 0) >= 200:
                    prefix_feat_cond = sil_patch

            turn_anchors_used.append(active_anchor_key)
            turn_lora_scales_used.append(active_lora_scale)

            t_cat, turn_dit_h, turn_stop_l, lm_hidden, residual_hidden, prefix_feat_cond, stopped_cleanly = _decode_single_turn_loop(
                k_idx=k,
                turn_max_p_val=turn_max_p,
                spoken_tok_len_val=spoken_tok_len,
                turn_cfg_val=turn_cfg,
                lm_h_in=lm_hidden,
                res_h_in=residual_hidden,
                prefix_cond_in=prefix_feat_cond,
                is_last_turn=(k == len(turns) - 1),
            )

            # Anti-gibberish 1-shot clean-KV retry when a real live turn (>= 12 patches = 1.92s)
            # hit turn_max_p without stop_flag==1
            if (
                teacher_force_patches is None
                and retry_on_runaway
                and turn_max_p >= 12
                and (not stopped_cleanly)
                and int(t_cat.size(0)) >= turn_max_p
            ):
                retry_cfg = min(3.0, turn_cfg + 0.25)
                lm_r, res_r = _prefill_turns_into_kv_cache(
                    tts_model, active_ref_feat, [], tk_ids, scale_emb=scale_emb, dtype=dtype
                )
                pref_r = sil_patch if sil_patch is not None else torch.zeros((1, patch_size, feat_dim), device=dev, dtype=dtype)
                t_cat_r, _, _, lm_r, res_r, pref_r, stopped_r = _decode_single_turn_loop(
                    k_idx=k,
                    turn_max_p_val=turn_max_p,
                    spoken_tok_len_val=spoken_tok_len,
                    turn_cfg_val=retry_cfg,
                    lm_h_in=lm_r,
                    res_h_in=res_r,
                    prefix_cond_in=pref_r,
                    is_last_turn=(k == len(turns) - 1),
                )
                runaway_retries += 1
                kv_evictions.append(
                    {
                        "before_turn": k,
                        "reason": "runaway_retry_reset",
                        "prev_kv_len": max(
                            int(tts_model.base_lm.kv_cache.current_length),
                            int(tts_model.residual_lm.kv_cache.current_length),
                        ),
                        "kept_turns": 0,
                    }
                )
                if stopped_r or int(t_cat_r.size(0)) < int(t_cat.size(0)):
                    t_cat = t_cat_r
                    turn_cfgs[-1] = retry_cfg
                lm_hidden, residual_hidden, prefix_feat_cond = lm_r, res_r, pref_r
                completed_turns_history = []
                active_kv_turns = 0

            per_turn_patches.append(t_cat)

            # Keep bounded O(1) GPU history (`eff_overlap` turns max)
            completed_turns_history.append((tk_ids, t_cat))
            if len(completed_turns_history) > eff_overlap:
                completed_turns_history = completed_turns_history[-eff_overlap:]
            active_kv_turns += 1

            if teacher_force_patches is not None:
                dit_hiddens_per_turn.append(torch.cat(turn_dit_h, dim=0))
                stop_logits_per_turn.append(torch.cat(turn_stop_l, dim=0))

        if teacher_force_patches is not None:
            spans_tf: List[Dict[str, Any]] = []
            cur_p = 0
            for k, (tr, tp) in enumerate(zip(turns, per_turn_patches)):
                mp = int(tp.size(0))
                spans_tf.append(
                    {
                        "turn_index": k,
                        "speaker_id": tr.speaker_id,
                        "segment_kind": tr.segment_kind,
                        "dynamic_level": tr.dynamic_level,
                        "instruction": tr.instruction,
                        "text": tr.text,
                        "display_text": tr.display_text or tr.text,
                        "exact_pause_before_ms": tr.exact_pause_before_ms,
                        "cfg_value": turn_cfgs[k],
                        "patches": mp,
                        "start_s": round(cur_p * 0.160, 3),
                        "end_s": round((cur_p + mp) * 0.160, 3),
                    }
                )
                cur_p += mp
            return {
                "dit_hiddens_per_turn": dit_hiddens_per_turn,
                "stop_logits_per_turn": stop_logits_per_turn,
                "turn_spans": spans_tf,
                "kv_evictions": kv_evictions,
            }

        # 3. Assemble ONE continuous 25 Hz latent-frame stream `[T_total_frames, D]` with
        #    40 ms subtractive pause clock calibration (Bug #4: `< 100 ms` error, 0 waveform splices!)
        turn_frames: List[torch.Tensor] = [
            tp.reshape(int(tp.size(0)) * patch_size, feat_dim).to(torch.float32) for tp in per_turn_patches
        ]
        sil_frames_4d: Optional[torch.Tensor] = (
            sil_patch.reshape(patch_size, feat_dim).to(torch.float32) if sil_patch is not None else None
        )

        # Track pause frames inserted BEFORE each Turn k (length K, index 0 always 0)
        inserted_pause_frames: List[int] = [0] * len(turns)
        pause_clock_telemetry: List[Dict[str, Any]] = []
        jitter_rng = np.random.default_rng(12345)

        if enforce_exact_pause_clock and sil_frames_4d is not None:
            for k in range(1, len(turns)):
                target_ms = turns[k].exact_pause_before_ms
                if target_ms is None or target_ms <= 0:
                    continue
                prev_f = turn_frames[k - 1]
                cur_f = turn_frames[k]

                # Probe actual trailing silence of Turn k-1 & leading silence of Turn k
                n_tail_probe = min(24, int(prev_f.size(0)))
                n_head_probe = min(16, int(cur_f.size(0)))
                tail_wav = _decode_latent_frames_48k(tts_model, prev_f[-n_tail_probe:].unsqueeze(0))
                head_wav = _decode_latent_frames_48k(tts_model, cur_f[:n_head_probe].unsqueeze(0))
                tail_sil_ms = _measure_edge_silence_ms(tail_wav, sr, from_end=True)
                head_sil_ms = _measure_edge_silence_ms(head_wav, sr, from_end=False)
                natural_ms = tail_sil_ms + head_sil_ms
                delta_ms = int(target_ms) - natural_ms

                delta_frames = 0
                if delta_ms > 20:
                    n_ins = max(1, int(round(delta_ms / 40.0)))
                    inserted_pause_frames[k] = n_ins
                    delta_frames = n_ins
                elif delta_ms < -20:
                    n_want_trim = int(round(-delta_ms / 40.0))
                    # Always preserve >= 1 safety frame (40 ms) of tail and >= 1 safety frame of head
                    # AND never reduce a turn below 4 frames (160 ms)
                    avail_tail = max(0, min(int(tail_sil_ms // 40) - 1, int(prev_f.size(0)) - 4))
                    avail_head = max(0, min(int(head_sil_ms // 40) - 1, int(cur_f.size(0)) - 4))
                    trim_tail = min(avail_tail, n_want_trim)
                    rem_trim = n_want_trim - trim_tail
                    trim_head = min(avail_head, rem_trim)
                    if trim_tail > 0:
                        turn_frames[k - 1] = prev_f[:-trim_tail]
                    if trim_head > 0:
                        turn_frames[k] = cur_f[trim_head:]
                    delta_frames = -(trim_tail + trim_head)

                est_delivered_ms = max(0, natural_ms + delta_frames * 40)
                pause_clock_telemetry.append(
                    {
                        "before_turn": k,
                        "requested_ms": int(target_ms),
                        "measured_tail_ms": int(tail_sil_ms),
                        "measured_head_ms": int(head_sil_ms),
                        "delta_frames": int(delta_frames),
                        "delivered_est_ms": int(est_delivered_ms),
                        "est_error_ms": int(est_delivered_ms - int(target_ms)),
                    }
                )

        # Concatenate all turns + inserted 40 ms room-tone frames into ONE continuous latent stream
        assembled_chunks: List[torch.Tensor] = []
        turn_frame_bounds: List[Tuple[int, int]] = []
        frame_cursor = 0

        for k, f_k in enumerate(turn_frames):
            n_ins = inserted_pause_frames[k]
            if n_ins > 0 and sil_frames_4d is not None:
                idxs = [j % patch_size for j in range(n_ins)]
                p_frames = sil_frames_4d[idxs].clone()
                eps = torch.from_numpy((jitter_rng.standard_normal(p_frames.shape) * 0.005).astype(np.float32)).to(dev)
                assembled_chunks.append(p_frames + eps)
                frame_cursor += n_ins
            f_start = frame_cursor
            assembled_chunks.append(f_k)
            frame_cursor += int(f_k.size(0))
            turn_frame_bounds.append((f_start, frame_cursor))

        full_frames_1td = (
            torch.cat(assembled_chunks, dim=0).unsqueeze(0)
            if assembled_chunks
            else torch.empty((1, 0, feat_dim), device=dev, dtype=torch.float32)
        )

        # 4. ONE SINGLE UNBROKEN 48 kHz AudioVAE v2 DECODE PASS (0 waveform splices!)
        wav_48k = _decode_latent_frames_48k(tts_model, full_frames_1td)

        # Build exact turn_spans aligned to sample positions
        evict_turns = {ev["before_turn"] for ev in kv_evictions}
        pause_tel_by_turn = {pt["before_turn"]: pt for pt in pause_clock_telemetry}
        turn_spans_s: List[Dict[str, Any]] = []
        for k, (tr, (f0, f1), tp) in enumerate(zip(turns, turn_frame_bounds, per_turn_patches)):
            s0 = min(wav_48k.size, f0 * frame_samples)
            s1 = min(wav_48k.size, f1 * frame_samples)
            pt_info = pause_tel_by_turn.get(k)
            turn_spans_s.append(
                {
                    "turn_index": k,
                    "speaker_id": tr.speaker_id,
                    "segment_kind": tr.segment_kind,
                    "dynamic_level": tr.dynamic_level,
                    "instruction": tr.instruction,
                    "text": tr.text,
                    "display_text": tr.display_text or tr.text,
                    "prompt_verbatim": tr.formatted_prompt(),
                    "exact_pause_before_ms": tr.exact_pause_before_ms,
                    "pause_clock": pt_info,
                    "stretched_word": tr.stretched_word,
                    "anchor_key": turn_anchors_used[k],
                    "lora_scale": turn_lora_scales_used[k],
                    "cfg_value": turn_cfgs[k],
                    "kv_evicted_before": k in evict_turns,
                    "patches": int(tp.size(0)),
                    "frames_25hz": int(f1 - f0),
                    "start_sample": int(s0),
                    "end_sample": int(s1),
                    "start_s": round(s0 / float(sr), 3) if sr > 0 else 0.0,
                    "end_s": round(s1 / float(sr), 3) if sr > 0 else 0.0,
                }
            )

        # 5. Adaptive continuous post-VAE smooth gain envelope + C1 soft-knee limiter
        if apply_dynamic_envelope:
            wav_48k, applied_gains_db = apply_continuous_dynamic_envelope(wav_48k, turn_spans_s, turns, sr)
        else:
            wav_48k = apply_c1_soft_knee_limiter(wav_48k)
            applied_gains_db = [0.0] * len(turn_spans_s)

        for sp, g_db in zip(turn_spans_s, applied_gains_db):
            s0, s1 = sp["start_sample"], sp["end_sample"]
            sp["post_gain_db"] = float(g_db)
            sp["active_rms_dbfs"] = round(_active_rms_db(wav_48k[s0:s1], sr), 1) if s1 > s0 else -80.0

        full_patches_cat = (
            torch.cat([tp.unsqueeze(0) for tp in per_turn_patches], dim=1)
            if per_turn_patches
            else torch.empty((1, 0, patch_size, feat_dim), device=dev, dtype=dtype)
        )
        return {
            "wav": wav_48k,
            "patches": full_patches_cat.squeeze(0).detach().cpu(),
            "frames_25hz": full_frames_1td.squeeze(0).detach().cpu(),
            "sample_rate": sr,
            "total_patches": int(full_patches_cat.size(1)),
            "total_frames_25hz": int(full_frames_1td.size(1)),
            "vae_scene_decode_passes": 1,
            "hard_breaks": 0,
            "kv_evictions": kv_evictions,
            "runaway_retries": runaway_retries,
            "pause_clock_telemetry": pause_clock_telemetry,
            "turn_spans": turn_spans_s,
        }
    finally:
        if lora_was_modified:
            _restore_lora_scales(tts_model, saved_lora_scales)
