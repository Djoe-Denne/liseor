"""Liseor-CFM v2 PyTorch model: Two-Track Sub-Frame Duration + AdaLN-Zero OT-CFM Decoder.

Supports both:
- **V2 (`audiovae_48k`)**: 64-d continuous VoxCPM2 AudioVAE v2 latents (`25 Hz / 40 ms/f`,
  `48 kHz` studio output) with `100 Hz (10 ms)` 4x-folded `SubFrameLengthRegulator`,
  cumulative Bresenham duration rounding, logit-normal OT-CFM (`0.7 MSE + 0.3 Huber`),
  prosody-override dropout (eliminating MSE prosody exposure bias), and clean `temperature=1.0`,
  `cfg_scale=2.0`.
- **Legacy (`mel_24k`)**: backward-compatible 100-bin 24 kHz Vocos Mel path for unit tests.

Highlights:
- **Exact Track A timing**: `DurationPredictor` + `LengthRegulator` support surgical
  per-token overrides (`dur_overrides` in exact 10 ms sub-frames, `stretch_factors`
  for specific phoneme indices) with `0 ms` punctuation tokens (`<p:*>`).
- **Disentangled Track B direction bus**: fuses `archetype_id` + `speaker_emb` +
  `segment_kind_id` + `lang_id` + `idiolect[1:]` (pace kept strictly external so it never
  double-applies) + `emotion[7]` + `vocal_mode[6]`.
- **Zero-stitch prefix inpainting (C-1 parity)**: train and inference clamp prefix latents
  identically (`mu_cond[pre]=0`, `x_t[pre]=target[pre]`, `prefix_mask` dropped with CFG).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig
from .mas import monotonic_alignment_search


class SinusoidalTimestepEmbedding(nn.Module):
    """Continuous flow-matching timestep embedding `t in [0, 1]` -> `[B, dim]`."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10_000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / max(half - 1, 1)
        )
        args = (t.unsqueeze(-1) * 1000.0) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return self.mlp(emb)


def _apply_rope(x: torch.Tensor) -> torch.Tensor:
    """Apply standard rotary position embeddings to `[B, H, T, D]`."""
    _, _, T, D = x.shape
    half = D // 2
    freqs = torch.exp(
        -math.log(10_000.0) * torch.arange(0, half, device=x.device, dtype=torch.float32) / max(half, 1)
    )
    pos = torch.arange(T, device=x.device, dtype=torch.float32)
    angles = pos[:, None] * freqs[None, :]
    cos = torch.cos(angles).to(x.dtype)[None, None, :, :]
    sin = torch.sin(angles).to(x.dtype)[None, None, :, :]
    x1, x2 = x[..., :half], x[..., half : half * 2]
    rotated = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    if D > half * 2:
        rotated = torch.cat([rotated, x[..., half * 2 :]], dim=-1)
    return rotated


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps).to(x.dtype)
        return x * norm * self.weight


class SnakeBeta1D(nn.Module):
    """BigVGAN / Matcha-TTS periodic activation `x + sin^2(exp(a)*x) / (exp(b) + eps)` for speech harmonics."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        a = torch.exp(self.alpha.float().clamp(-4.0, 4.0))
        b = torch.exp(self.beta.float().clamp(-4.0, 4.0))
        out = xf + (torch.sin(xf * a) ** 2) / (b + 1e-6)
        return out.to(x.dtype)


class ConvNeXtBlock1D(nn.Module):
    """Depthwise 1D ConvNeXt residual block for crisp local phonetic/spectral transitions."""

    def __init__(self, dim: int, kernel_size: int = 7, use_snake_beta: bool = False, dropout: float = 0.0) -> None:
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim)
        self.norm = RMSNorm(dim)
        self.pw1 = nn.Linear(dim, dim * 2)
        self.act: nn.Module = SnakeBeta1D(dim * 2) if use_snake_beta else nn.SiLU()
        self.pw2 = nn.Linear(dim * 2, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        residual = x
        h = self.dwconv(x.transpose(1, 2)).transpose(1, 2)
        h = self.drop(self.pw2(self.act(self.pw1(self.norm(h)))))
        out = residual + h
        if mask is not None:
            out = out * mask.unsqueeze(-1).to(out.dtype)
        return out


class AdaLNTransformerBlock(nn.Module):
    """RoPE Transformer block with per-step AdaLN-Zero modulation from Track B + timestep."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        cond_dim: int,
        ff_mult: int = 3,
        conv_kernel: int = 7,
        dropout: float = 0.0,
        use_snake_beta: bool = False,
        full_ada_bottleneck: bool = False,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        assert dim % num_heads == 0, "dim must be divisible by num_heads"

        self.local_conv = ConvNeXtBlock1D(dim, kernel_size=conv_kernel, use_snake_beta=use_snake_beta, dropout=dropout)
        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = RMSNorm(dim)
        hidden = dim * ff_mult
        self.ff_gate = nn.Linear(dim, hidden, bias=False)
        self.ff_up = nn.Linear(dim, hidden, bias=False)
        self.ff_down = nn.Linear(hidden, dim, bias=False)
        self.dropout = dropout
        self.res_drop = nn.Dropout(dropout)

        bn = min(384, cond_dim) if full_ada_bottleneck else min(192, cond_dim)
        self.ada = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, bn),
            nn.SiLU(),
            nn.Linear(bn, dim * 6),
        )
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, D = x.shape
        x = self.local_conv(x, mask=mask)

        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada(cond).chunk(6, dim=-1)

        h = self.norm1(x) * (1.0 + scale1) + shift1
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = _apply_rope(q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2))
        k = _apply_rope(k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2))
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        attn_mask = None
        if mask is not None:
            attn_mask = mask[:, None, None, :]

        attn_out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0
        )
        attn_out = self.proj(attn_out.transpose(1, 2).contiguous().view(B, T, D))
        x = x + gate1 * self.res_drop(attn_out)

        h2 = self.norm2(x) * (1.0 + scale2) + shift2
        ff_out = self.ff_down(F.silu(self.ff_gate(h2)) * self.ff_up(h2))
        x = x + gate2 * self.res_drop(ff_out)

        if mask is not None:
            x = x * mask.unsqueeze(-1).to(x.dtype)
        return x


class DirectionBus(nn.Module):
    """Fuses disentangled Track B channels into a unified per-phoneme direction vector.

    H-3 fix: `idiolect[..., 0]` (speaking pace) is excluded from `idiolect_proj` because
    pace is applied directly and deterministically to `DurationPredictor` output (`dur / pace`),
    preventing pace double-application.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        c = cfg.cond
        d = cfg.d_model
        self.exclude_pace_from_bus = bool(cfg.use_subframe_lr)
        idio_in = (c.idiolect_dim - 1) if self.exclude_pace_from_bus else c.idiolect_dim

        self.archetype_emb = nn.Embedding(c.num_archetypes, d)
        self.segment_kind_emb = nn.Embedding(c.num_segment_kinds, d)
        self.lang_emb = nn.Embedding(c.num_languages, d)
        self.speaker_proj = nn.Linear(c.speaker_emb_dim, d, bias=False)
        self.idiolect_proj = nn.Sequential(
            nn.Linear(idio_in, d // 2, bias=False),
            nn.SiLU(),
            nn.Linear(d // 2, d, bias=False),
        )
        self.emotion_proj = nn.Linear(c.emotion_dim, d, bias=False)
        self.mode_proj = nn.Linear(c.vocal_mode_dim, d, bias=False)
        self.out_norm = RMSNorm(d)

        if cfg.zero_init_speaker_proj:
            # Legacy mono-speaker zero-init behavior
            nn.init.zeros_(self.speaker_proj.weight)
            nn.init.zeros_(self.emotion_proj.weight)
            nn.init.zeros_(self.mode_proj.weight)
            nn.init.zeros_(self.segment_kind_emb.weight)
            nn.init.zeros_(self.lang_emb.weight)
        else:
            # V2 balanced small-scale initialization: every Track B channel starts balanced
            # with immediate gradient flow & forward sensitivity while zero inputs stay exact 0.0.
            nn.init.normal_(self.archetype_emb.weight, std=0.20)
            nn.init.normal_(self.segment_kind_emb.weight, std=0.15)
            nn.init.normal_(self.lang_emb.weight, std=0.15)
            nn.init.normal_(self.speaker_proj.weight, std=0.08)
            nn.init.normal_(self.idiolect_proj[0].weight, std=0.15)
            nn.init.normal_(self.idiolect_proj[2].weight, std=0.15)
            nn.init.normal_(self.emotion_proj.weight, std=0.20)
            nn.init.normal_(self.mode_proj.weight, std=0.20)

    def forward(
        self,
        archetype_ids: torch.Tensor,
        speaker_embs: torch.Tensor,
        idiolects: torch.Tensor,
        emotions: torch.Tensor,
        vocal_modes: torch.Tensor,
        has_speaker_emb: Optional[torch.Tensor] = None,
        segment_kind_ids: Optional[torch.Tensor] = None,
        lang_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        arch_vec = self.archetype_emb(archetype_ids)
        spk_vec = self.speaker_proj(speaker_embs)
        if has_speaker_emb is not None:
            spk_vec = spk_vec * has_speaker_emb.unsqueeze(-1).to(spk_vec.dtype)
        idio_in = idiolects[..., 1:] if self.exclude_pace_from_bus else idiolects
        fused = (
            arch_vec
            + spk_vec
            + self.idiolect_proj(idio_in)
            + self.emotion_proj(emotions)
            + self.mode_proj(vocal_modes)
        )
        if segment_kind_ids is not None:
            fused = fused + self.segment_kind_emb(segment_kind_ids)
        if lang_ids is not None:
            fused = fused + self.lang_emb(lang_ids)
        return self.out_norm(fused)


class VariancePredictor(nn.Module):
    """Lightweight Conv1D predictor for phoneme durations (log-units) or acoustic prosody."""

    def __init__(self, d_model: int, out_dim: int, kernel_size: int = 3, dropout: float = 0.1) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(d_model, d_model, kernel_size, padding=kernel_size // 2)
        self.norm1 = RMSNorm(d_model)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size, padding=kernel_size // 2)
        self.norm2 = RMSNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.out_proj = nn.Linear(d_model, out_dim)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.drop(F.silu(self.norm1(self.conv1(x.transpose(1, 2)).transpose(1, 2))))
        if mask is not None:
            h = h * mask.unsqueeze(-1).to(h.dtype)
        h = self.drop(F.silu(self.norm2(self.conv2(h.transpose(1, 2)).transpose(1, 2))))
        if mask is not None:
            h = h * mask.unsqueeze(-1).to(h.dtype)
        return self.out_proj(h)


def regulate_length(
    x: torch.Tensor,
    durations: torch.Tensor,
    max_len: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Expand `[B, L, D]` phoneme states to `[B, T, D]` frame states using exact integer durations."""
    out, mask, _ = regulate_length_with_pos(x, durations, max_len=max_len)
    return out, mask


def regulate_length_with_pos(
    x: torch.Tensor,
    durations: torch.Tensor,
    max_len: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Expand `[B, L, D]` -> `[B, T, D]` AND emit intra-phoneme progress `[B, T, 3]`.

    Supports `dur == 0` tokens cleanly (e.g. `0 ms` `<p:*>` punctuation tokens in V2).
    """
    B, _, D = x.shape
    device = x.device
    lengths = durations.clamp(min=0).sum(dim=1)
    T = int(lengths.max().item()) if max_len is None else int(max_len)
    T = max(T, 1)

    out = torch.zeros(B, T, D, device=device, dtype=x.dtype)
    mask = torch.zeros(B, T, device=device, dtype=torch.bool)
    pos_feats = torch.zeros(B, T, 3, device=device, dtype=torch.float32)

    for b in range(B):
        d_b = durations[b].clamp(min=0)
        expanded = torch.repeat_interleave(x[b], d_b, dim=0)
        t_b = min(expanded.size(0), T)
        if t_b <= 0:
            continue
        out[b, :t_b] = expanded[:t_b]
        mask[b, :t_b] = True

        d_nz = d_b[d_b > 0]
        if d_nz.numel() == 0:
            continue
        cum = torch.cumsum(d_nz, dim=0)
        starts = torch.cat([torch.zeros(1, device=device, dtype=cum.dtype), cum[:-1]])
        frame_idx = torch.arange(t_b, device=device, dtype=torch.long)
        rep_starts = torch.repeat_interleave(starts, d_nz)[:t_b]
        rep_durs = torch.repeat_interleave(d_nz, d_nz)[:t_b].float()
        local_k = (frame_idx - rep_starts).float()
        rel = local_k / torch.clamp(rep_durs - 1.0, min=1.0)
        bell = torch.sin(math.pi * rel)
        log_d = torch.log1p(rep_durs) / 4.0
        pos_feats[b, :t_b, 0] = rel
        pos_feats[b, :t_b, 1] = bell
        pos_feats[b, :t_b, 2] = log_d

    return out, mask, pos_feats.to(x.dtype)


def bresenham_round_durations(
    pred_dur_f: torch.Tensor,
    dur_overrides: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Cumulative Bresenham rounding with exact override support (including `ovr == 0` for `<p:*>`).

    Eliminates per-phoneme rounding bias across long utterances while honoring surgical
    overrides (`>= 0`) with zero fractional leakage across overridden tokens.
    """
    B, L = pred_dur_f.shape
    out = torch.zeros(B, L, device=pred_dur_f.device, dtype=torch.long)
    pred_cpu = pred_dur_f.detach().float().cpu().tolist()
    ovr_cpu = dur_overrides.detach().long().cpu().tolist() if dur_overrides is not None else None

    for b in range(B):
        acc = 0.0
        emitted = 0
        row = [0] * L
        for i in range(L):
            if ovr_cpu is not None and ovr_cpu[b][i] >= 0:
                d_i = int(ovr_cpu[b][i])
                row[i] = d_i
                acc = 0.0
                emitted = 0
            else:
                acc += float(pred_cpu[b][i])
                target_cum = int(round(acc))
                d_i = max(1, target_cum - emitted)
                row[i] = d_i
                emitted += d_i
        out[b] = torch.tensor(row, device=pred_dur_f.device, dtype=torch.long)
    return out


class LiseorCFM(nn.Module):
    """Complete Two-Track Sub-Frame Duration + Masked Prefix-Inpainting OT-CFM Synthesizer."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        cd = cfg.cfm_dim
        out_dim = cfg.audio.target_dim
        self.out_dim = out_dim
        self.use_subframe_lr = bool(cfg.use_subframe_lr and cfg.audio.is_audiovae)
        self.subframe_fold = int(cfg.audio.subframe_fold) if self.use_subframe_lr else 1
        self.use_prosody_override_mode = bool(cfg.audio.is_audiovae)

        # Track A embedding & Track B direction bus
        self.phoneme_emb = nn.Embedding(cfg.vocab_size, d, padding_idx=0)
        self.direction_bus = DirectionBus(cfg)

        # Phoneme Encoder
        self.encoder_blocks = nn.ModuleList(
            [
                AdaLNTransformerBlock(
                    dim=d,
                    num_heads=cfg.enc_heads,
                    cond_dim=d,
                    ff_mult=cfg.enc_ff_mult,
                    conv_kernel=cfg.conv_kernel,
                    dropout=cfg.dropout,
                    full_ada_bottleneck=self.use_subframe_lr,
                )
                for _ in range(cfg.enc_layers)
            ]
        )
        self.encoder_norm = RMSNorm(d)

        # Predictors (all surgically overridable at inference by the DAG)
        var_drop = max(cfg.dropout, 0.25) if cfg.dropout > 0.0 else 0.0
        self.prior_proj: Optional[nn.Linear] = nn.Linear(d, out_dim) if cfg.use_prior_loss else None
        self.duration_predictor = VariancePredictor(d, out_dim=1, dropout=var_drop)
        if self.use_subframe_lr:
            nn.init.constant_(self.duration_predictor.out_proj.bias, math.log1p(6.0))
        self.prosody_predictor = VariancePredictor(d, out_dim=cfg.cond.prosody_dim, dropout=var_drop)
        if self.use_prosody_override_mode:
            # `[f0_norm, energy_z, roughness, has_override]`; bias=False -> zero input = exact 0.0
            self.prosody_embed = nn.Linear(cfg.cond.prosody_dim + 1, d, bias=False)
            nn.init.normal_(self.prosody_embed.weight, std=0.15)
        else:
            self.prosody_embed = nn.Linear(cfg.cond.prosody_dim, d)

        # Bridge phoneme+direction+intra-phoneme-pos -> CFM conditioning
        self.to_cfm_cond = nn.Linear(d * 2, cd)
        self.prior_to_cfm: Optional[nn.Linear] = nn.Linear(out_dim, cd) if cfg.use_prior_loss else None
        self.pos_enc_proj = nn.Linear(3, cd)
        self.subframe_fold_conv: Optional[nn.Conv1d] = (
            nn.Conv1d(cd, cd, kernel_size=self.subframe_fold, stride=self.subframe_fold)
            if self.use_subframe_lr
            else None
        )
        self.time_embed = SinusoidalTimestepEmbedding(cd)

        # Vector field input: [x_t (out_dim), prefix_target (out_dim), prefix_mask (1), mu_cond (cd)]
        self.cfm_in_proj = nn.Linear(out_dim * 2 + 1 + cd, cd)
        self.cfm_blocks = nn.ModuleList(
            [
                AdaLNTransformerBlock(
                    dim=cd,
                    num_heads=cfg.cfm_heads,
                    cond_dim=cd,
                    ff_mult=cfg.cfm_ff_mult,
                    conv_kernel=cfg.conv_kernel,
                    dropout=cfg.dropout,
                    use_snake_beta=cfg.use_snake_beta,
                    full_ada_bottleneck=self.use_subframe_lr,
                )
                for _ in range(cfg.cfm_layers)
            ]
        )
        self.unet_skip_projs: Optional[nn.ModuleList] = None
        if cfg.use_unet_skips and cfg.cfm_layers >= 4:
            n_skips = cfg.cfm_layers // 2
            self.unet_skip_projs = nn.ModuleList([nn.Linear(cd * 2, cd) for _ in range(n_skips)])
        self.cfm_out_norm = RMSNorm(cd)
        self.cfm_out_proj = nn.Linear(cd, out_dim)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def encode_phonemes(
        self,
        token_ids: torch.Tensor,
        token_mask: torch.Tensor,
        archetype_ids: torch.Tensor,
        speaker_embs: torch.Tensor,
        idiolects: torch.Tensor,
        emotions: torch.Tensor,
        vocal_modes: torch.Tensor,
        has_speaker_emb: Optional[torch.Tensor] = None,
        segment_kind_ids: Optional[torch.Tensor] = None,
        lang_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dir_vec = self.direction_bus(
            archetype_ids=archetype_ids,
            speaker_embs=speaker_embs,
            idiolects=idiolects,
            emotions=emotions,
            vocal_modes=vocal_modes,
            has_speaker_emb=has_speaker_emb,
            segment_kind_ids=segment_kind_ids,
            lang_ids=lang_ids,
        )
        x = self.phoneme_emb(token_ids)
        for blk in self.encoder_blocks:
            x = blk(x, dir_vec, mask=token_mask)
        return self.encoder_norm(x), dir_vec

    def _expand_to_latent_grid(
        self,
        frame_cond_raw: torch.Tensor,
        durations: torch.Tensor,
        target_T: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Expand `[B, L, cd]` via 100 Hz 4x-folded sub-frames (v2) or native frames (legacy)."""
        if self.use_subframe_lr and self.subframe_fold_conv is not None:
            fold = self.subframe_fold
            if target_T is None:
                raw_sub = int(durations.clamp(min=0).sum(dim=1).max().item())
                T_lat = max(1, (raw_sub + fold - 1) // fold)
            else:
                T_lat = int(target_T)
            max_sub = T_lat * fold
            sub_cond, sub_mask, sub_pos = regulate_length_with_pos(
                frame_cond_raw, durations, max_len=max_sub
            )
            sub_cond = (sub_cond + self.pos_enc_proj(sub_pos)) * sub_mask.unsqueeze(-1).to(sub_cond.dtype)
            # Ordered 4-subframe folding `[B, cd, T_lat * 4] -> [B, T_lat, cd]`
            mu = self.subframe_fold_conv(sub_cond.transpose(1, 2)).transpose(1, 2)
            lat_mask = sub_mask.view(sub_mask.size(0), T_lat, fold).any(dim=-1)
            mu = mu * lat_mask.unsqueeze(-1).to(mu.dtype)
            return mu, lat_mask

        mu, mask, intra_pos = regulate_length_with_pos(frame_cond_raw, durations, max_len=target_T)
        mu = (mu + self.pos_enc_proj(intra_pos)) * mask.unsqueeze(-1).to(mu.dtype)
        return mu, mask

    def estimate_vector_field(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        mu_cond: torch.Tensor,
        prefix_mel: torch.Tensor,
        prefix_mask: torch.Tensor,
        mel_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Predict OT-CFM velocity `v(x_t, t | mu_cond, prefix)` with shape `[B, T, out_dim]`."""
        t_emb = self.time_embed(t).unsqueeze(1)  # [B, 1, cd]
        cond = mu_cond + t_emb
        p_mask_f = prefix_mask.unsqueeze(-1).to(x_t.dtype)
        m_mask_f = mel_mask.unsqueeze(-1).to(x_t.dtype)
        masked_prefix = prefix_mel * p_mask_f
        # H-4 fix: mask right after cfm_in_proj and after every unet_skip_proj so bias never leaks into pads
        h = self.cfm_in_proj(torch.cat([x_t, masked_prefix, p_mask_f, mu_cond], dim=-1)) * m_mask_f
        if self.unet_skip_projs is not None:
            half = len(self.unet_skip_projs)
            skips = []
            for idx, blk in enumerate(self.cfm_blocks):
                if idx < half:
                    h = blk(h, cond, mask=mel_mask)
                    skips.append(h)
                else:
                    skip_idx = idx - half
                    if skip_idx < len(skips):
                        h = self.unet_skip_projs[skip_idx](
                            torch.cat([h, skips[half - 1 - skip_idx]], dim=-1)
                        ) * m_mask_f
                    h = blk(h, cond, mask=mel_mask)
        else:
            for blk in self.cfm_blocks:
                h = blk(h, cond, mask=mel_mask)
        return self.cfm_out_proj(self.cfm_out_norm(h)) * m_mask_f

    def _build_training_prosody_override(
        self,
        prosody_gt: torch.Tensor,
        token_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Build 4-d `[f0, energy, roughness, has_override]` with mixed utterance/span dropout.

        - ~40% full-utterance drop -> `(0,0,0,0)` (pure natural synthesis without DAG overrides)
        - ~35% random contiguous word/span kept (`10-40%` of tokens) -> surgical `<emphase>`
        - ~25% full-utterance kept (with small Gaussian jitter) -> full EN->FR prosody transfer
        During eval (`not self.training`), drops to `(0,0,0,0)` to measure pure natural generation loss.
        """
        B, L, _ = prosody_gt.shape
        device = prosody_gt.device
        dtype = prosody_gt.dtype
        keep = torch.zeros(B, L, device=device, dtype=torch.bool)
        if self.training:
            drop_p = float(self.cfg.cond.prosody_override_drop_prob)
            full_keep_p = max(0.10, (1.0 - drop_p) * 0.55)
            span_keep_p = max(0.15, (1.0 - drop_p) * 0.85)
            for b in range(B):
                L_b = int(token_mask[b].sum().item())
                if L_b <= 0:
                    continue
                r = float(torch.rand(1, device=device).item())
                if r < full_keep_p:
                    keep[b, :L_b] = True
                elif r < full_keep_p + span_keep_p and L_b >= 4:
                    span_len = max(1, int(L_b * (0.10 + 0.30 * float(torch.rand(1, device=device).item()))))
                    start = int(torch.randint(0, max(1, L_b - span_len + 1), (1,), device=device).item())
                    keep[b, start : start + span_len] = True
            noisy_gt = prosody_gt + 0.05 * torch.randn_like(prosody_gt)
        else:
            noisy_gt = prosody_gt
        keep_f = keep.unsqueeze(-1).to(dtype)
        return torch.cat([noisy_gt * keep_f, keep_f], dim=-1)

    def compute_loss(
        self,
        batch: Dict[str, torch.Tensor],
        *,
        duration_loss_weight: float = 1.0,
        prosody_loss_weight: float = 0.25,
        prior_loss_weight: float = 1.0,
        prefix_inpaint_prob: float = 0.5,
        prefix_min_frames: int = 48,
        prefix_max_frames: int = 234,
        use_mas: bool = False,
        prosody_pred_mix_prob: float = 0.35,
    ) -> Dict[str, torch.Tensor]:
        mel = batch["mel"]
        mel_mask = batch["mel_mask"]
        token_ids = batch["token_ids"]
        token_mask = batch["token_mask"]
        durations = batch["durations"]
        prosody_gt = batch["prosody"]

        B, T, _ = mel.shape
        device = mel.device

        # Encode Track A conditioned on Track B
        h_enc, dir_vec = self.encode_phonemes(
            token_ids=token_ids,
            token_mask=token_mask,
            archetype_ids=batch["archetype_ids"],
            speaker_embs=batch["speaker_embs"],
            idiolects=batch["idiolects"],
            emotions=batch["emotions"],
            vocal_modes=batch["vocal_modes"],
            has_speaker_emb=batch.get("has_speaker_emb"),
            segment_kind_ids=batch.get("segment_kind_ids"),
            lang_ids=batch.get("lang_ids"),
        )

        # 0. Optional Gaussian prior + MAS (legacy Mel path only; disabled in AudioVAE v2)
        mel_denom = mel_mask.float().sum().clamp(min=1.0)
        loss_prior = torch.zeros((), device=device, dtype=torch.float32)
        mu_prior_exp: Optional[torch.Tensor] = None
        if self.prior_proj is not None and not self.use_subframe_lr:
            mu_prior = self.prior_proj(h_enc)
            if use_mas:
                align_durs = monotonic_alignment_search(
                    mu_prior=mu_prior,
                    mel=mel,
                    token_mask=token_mask,
                    mel_mask=mel_mask,
                    fallback_durations=durations,
                )
            else:
                align_durs = durations
            mu_prior_exp, _, _ = regulate_length_with_pos(mu_prior, align_durs, max_len=T)
            loss_prior = (
                0.5 * F.mse_loss(mu_prior_exp, mel, reduction="none").mean(dim=-1) * mel_mask.float()
            ).sum() / mel_denom
        else:
            align_durs = durations

        # 1. Duration loss in log(1 + d) space (sub-frames in v2, mel frames in legacy)
        log_dur_pred = self.duration_predictor(h_enc.detach(), mask=token_mask).squeeze(-1)
        log_dur_gt = torch.log1p(align_durs.detach().float().clamp(min=0.0))
        tok_denom = token_mask.float().sum().clamp(min=1.0)
        loss_dur = (F.mse_loss(log_dur_pred, log_dur_gt, reduction="none") * token_mask.float()).sum() / tok_denom

        # 2. Phoneme prosody auxiliary supervision ([f0_norm, energy_z, roughness])
        prosody_pred = self.prosody_predictor(h_enc, mask=token_mask)
        loss_pros = (
            F.mse_loss(prosody_pred, prosody_gt, reduction="none").mean(dim=-1) * token_mask.float()
        ).sum() / tok_denom

        # 3. Inject prosody (V2: sparse override dropout; legacy: GT/pred mix) and expand to target grid
        if self.use_prosody_override_mode:
            prosody_in = self._build_training_prosody_override(prosody_gt, token_mask)
        else:
            if self.training and prosody_pred_mix_prob > 0.0:
                use_pred = torch.rand(B, 1, 1, device=device) < prosody_pred_mix_prob
                noisy_gt = prosody_gt + 0.08 * torch.randn_like(prosody_gt)
                prosody_in = torch.where(use_pred, prosody_pred.detach(), noisy_gt)
            else:
                prosody_in = prosody_gt

        h_with_pros = h_enc + self.prosody_embed(prosody_in)
        frame_cond_raw = self.to_cfm_cond(torch.cat([h_with_pros, dir_vec], dim=-1))
        mu_cond, _ = self._expand_to_latent_grid(frame_cond_raw, align_durs, target_T=T)
        if mu_prior_exp is not None and self.prior_to_cfm is not None:
            mu_cond = mu_cond + self.prior_to_cfm(mu_prior_exp.detach())

        # Prefix inpainting mask for zero-stitch window chaining (C-1 parity!)
        p_min = max(4, prefix_min_frames // self.subframe_fold) if self.use_subframe_lr else prefix_min_frames
        p_max = max(p_min + 4, prefix_max_frames // self.subframe_fold) if self.use_subframe_lr else prefix_max_frames
        prefix_mask = torch.zeros(B, T, device=device, dtype=torch.bool)
        if self.training and prefix_inpaint_prob > 0.0:
            for b in range(B):
                t_b = int(mel_mask[b].sum().item())
                if t_b > p_min * 2 and torch.rand(1, device=device).item() < prefix_inpaint_prob:
                    hi = min(p_max, t_b // 2)
                    p_len = int(torch.randint(p_min, hi + 1, (1,), device=device).item())
                    prefix_mask[b, :p_len] = True

        # C-1 fix: zero mu_cond on prefix frames (mirrors mu_pre=0 at inference)
        if prefix_mask.any():
            mu_cond = torch.where(prefix_mask.unsqueeze(-1), torch.zeros_like(mu_cond), mu_cond)

        # Classifier-Free Guidance dropout: drops BOTH mu_cond and prefix_mask jointly!
        if self.training and self.cfg.cond.cond_drop_prob > 0.0:
            drop_mask = torch.rand(B, 1, 1, device=device) < self.cfg.cond.cond_drop_prob
            mu_cond = torch.where(drop_mask, torch.zeros_like(mu_cond), mu_cond)
            prefix_mask = prefix_mask & (~drop_mask.squeeze(-1))

        # 4. Optimal-Transport Conditional Flow Matching loss on non-prefix active frames
        if self.cfg.t_scheduler == "logit_normal":
            t = torch.sigmoid(torch.randn(B, device=device, dtype=torch.float32)).clamp(1e-4, 1.0 - 1e-4).to(mel.dtype)
        else:
            t = torch.rand(B, device=device, dtype=mel.dtype)

        x0 = torch.randn_like(mel)
        sigma_min = self.cfg.sigma_min
        t_view = t[:, None, None]
        x_t = (1.0 - (1.0 - sigma_min) * t_view) * x0 + t_view * mel
        target_v = mel - (1.0 - sigma_min) * x0

        # C-1 fix: clamp x_t on prefix frames to clean target (exact train/inference parity!)
        if prefix_mask.any():
            x_t = torch.where(prefix_mask.unsqueeze(-1), mel, x_t)

        pred_v = self.estimate_vector_field(
            x_t=x_t,
            t=t,
            mu_cond=mu_cond,
            prefix_mel=mel,
            prefix_mask=prefix_mask,
            mel_mask=mel_mask,
        )

        loss_mask = (mel_mask & (~prefix_mask)).float()
        cfm_denom = loss_mask.sum().clamp(min=1.0)
        if self.cfg.audio.is_audiovae:
            mse_v = F.mse_loss(pred_v, target_v, reduction="none").mean(dim=-1)
            hub_v = F.smooth_l1_loss(pred_v, target_v, beta=0.5, reduction="none").mean(dim=-1)
            loss_cfm = ((0.7 * mse_v + 0.3 * hub_v) * loss_mask).sum() / cfm_denom
        else:
            loss_cfm = (F.mse_loss(pred_v, target_v, reduction="none").mean(dim=-1) * loss_mask).sum() / cfm_denom

        # 5. Optional Spectral-Temporal Contrast Loss (legacy Mel path only; off in AudioVAE v2)
        loss_spec = torch.zeros((), device=device, dtype=loss_cfm.dtype)
        if self.cfg.spectral_grad_weight > 0.0 and not self.cfg.audio.is_audiovae:
            pred_mel = x_t + (1.0 - t_view) * pred_v
            t_w = t[:, None] * loss_mask  # Linearly weighted by t (0 at t=0, 1 at t=1)
            tw_denom = t_w.sum().clamp(min=1.0)
            df_pred = pred_mel[:, :, 1:] - pred_mel[:, :, :-1]
            df_gt = mel[:, :, 1:] - mel[:, :, :-1]
            loss_df = (F.l1_loss(df_pred, df_gt, reduction="none").mean(dim=-1) * t_w).sum() / tw_denom
            if T > 1:
                dt_pred = pred_mel[:, 1:, :] - pred_mel[:, :-1, :]
                dt_gt = mel[:, 1:, :] - mel[:, :-1, :]
                t_w_pair = t_w[:, 1:] * loss_mask[:, :-1]
                loss_dt = (
                    F.l1_loss(dt_pred, dt_gt, reduction="none").mean(dim=-1) * t_w_pair
                ).sum() / t_w_pair.sum().clamp(min=1.0)
            else:
                loss_dt = torch.zeros((), device=device, dtype=loss_cfm.dtype)
            loss_spec = loss_df + 0.5 * loss_dt

        eff_prior_w = prior_loss_weight if (self.prior_proj is not None and not self.use_subframe_lr) else 0.0
        eff_pros_w = min(prosody_loss_weight, 0.15) if self.use_prosody_override_mode else prosody_loss_weight
        total_loss = (
            loss_cfm
            + self.cfg.spectral_grad_weight * loss_spec
            + eff_prior_w * loss_prior
            + duration_loss_weight * loss_dur
            + eff_pros_w * loss_pros
        )
        return {
            "loss": total_loss,
            "loss_cfm": loss_cfm.detach(),
            "loss_spec": loss_spec.detach(),
            "loss_prior": loss_prior.detach(),
            "loss_dur": loss_dur.detach(),
            "loss_prosody": loss_pros.detach(),
        }

    @torch.inference_mode()
    def synthesize(
        self,
        inputs: Dict[str, torch.Tensor],
        *,
        nfe: Optional[int] = None,
        cfg_scale: Optional[float] = None,
        temperature: Optional[float] = None,
        sway_coef: float = -0.5,
        solver: str = "rk2",
        prefix_mel: Optional[torch.Tensor] = None,
        seed: Optional[int] = None,
        guidance_mode: str = "cfg",
        apg_eta: float = 0.0,
        apg_norm_threshold: float = 2.5,
        purify_uncond_prefix: bool = False,
        base_pace_for_dur: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        """Generate normalized target frames (`[1, T, 64]` AudioVAE v2 OR `[1, T, 100]` Mel).

        If `prefix_mel` (`[1, T_pre, out_dim]`) is provided, the decoder runs in zero-stitch
        prefix-inpainting mode with exact train/inference parity and returns ONLY the newly
        synthesized suffix frames `[1, T_new, out_dim]`.
        """
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        nfe = nfe or self.cfg.default_nfe
        cfg_scale = self.cfg.default_cfg_scale if cfg_scale is None else cfg_scale
        temperature = self.cfg.default_temperature if temperature is None else temperature

        token_ids = inputs["token_ids"].to(device)
        if token_ids.ndim == 1:
            token_ids = token_ids.unsqueeze(0)
        B, L = token_ids.shape
        token_mask = torch.ones(B, L, device=device, dtype=torch.bool)

        def _batchify(key: str, default: torch.Tensor) -> torch.Tensor:
            v = inputs.get(key)
            if v is None:
                return default.to(device)
            t = v.to(device)
            return t.unsqueeze(0) if t.ndim == default.ndim - 1 else t

        archetype_ids = _batchify("archetype_ids", torch.zeros(B, L, dtype=torch.long))
        segment_kind_ids = _batchify("segment_kind_ids", torch.zeros(B, L, dtype=torch.long))
        lang_ids = _batchify("lang_ids", torch.zeros(B, L, dtype=torch.long))
        speaker_embs = _batchify(
            "speaker_embs", torch.zeros(B, L, self.cfg.cond.speaker_emb_dim, dtype=dtype)
        ).to(dtype)
        has_spk = _batchify("has_speaker_emb", torch.zeros(B, L, dtype=dtype)).to(dtype)
        idiolects = _batchify(
            "idiolects", torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=dtype).view(1, 1, 4).expand(B, L, 4)
        ).to(dtype)
        emotions = _batchify(
            "emotions", torch.zeros(B, L, self.cfg.cond.emotion_dim, dtype=dtype)
        ).to(dtype)
        vocal_modes = _batchify(
            "vocal_modes", torch.zeros(B, L, self.cfg.cond.vocal_mode_dim, dtype=dtype)
        ).to(dtype)

        h_enc, dir_vec = self.encode_phonemes(
            token_ids=token_ids,
            token_mask=token_mask,
            archetype_ids=archetype_ids,
            speaker_embs=speaker_embs,
            idiolects=idiolects,
            emotions=emotions,
            vocal_modes=vocal_modes,
            has_speaker_emb=has_spk,
            segment_kind_ids=segment_kind_ids,
            lang_ids=lang_ids,
        )

        # 1. Predict durations, then apply surgical DAG pace, stretch_factors, and exact dur_overrides.
        # Every non-overridden predicted speech phoneme is >= 1 unit; `<p:*>` uses dur_overrides == 0.
        max_dur = 1000.0 if self.use_subframe_lr else 250.0
        pred_dur_f = torch.expm1(
            self.duration_predictor(h_enc, mask=token_mask).squeeze(-1)
        ).clamp(min=1.0, max=max_dur)

        pace = idiolects[..., 0].clamp(min=0.65, max=1.45)
        if base_pace_for_dur is not None and float(base_pace_for_dur) > 0.1:
            # Avoid double-counting the speaker's learned training baseline pace (which is already
            # baked into `h_enc` via `direction_bus`): only apply relative speed modulation!
            rel_pace = (pace / float(base_pace_for_dur)).clamp(min=0.70, max=1.35)
            pred_dur_f = pred_dur_f / rel_pace
        else:
            pred_dur_f = pred_dur_f / pace

        if "stretch_factors" in inputs and inputs["stretch_factors"] is not None:
            sf = inputs["stretch_factors"].to(device=device, dtype=pred_dur_f.dtype)
            if sf.ndim == 1:
                sf = sf.unsqueeze(0)
            pred_dur_f = pred_dur_f * sf.clamp(min=0.4, max=4.5)

        ovr_t: Optional[torch.Tensor] = None
        if "dur_overrides" in inputs and inputs["dur_overrides"] is not None:
            ovr_t = inputs["dur_overrides"].to(device=device, dtype=torch.long)
            if ovr_t.ndim == 1:
                ovr_t = ovr_t.unsqueeze(0)

        if self.use_subframe_lr:
            durations = bresenham_round_durations(pred_dur_f, dur_overrides=ovr_t)
        else:
            durations = torch.round(pred_dur_f).long().clamp(min=1)
            if ovr_t is not None:
                has_ovr = ovr_t >= 0
                durations = torch.where(has_ovr, ovr_t.clamp(min=1), durations)

        # 2. Prosody handling: V2 uses sparse DAG overrides only (zero MSE exposure bias);
        # when any subset of axes is overridden (`has_any=True`), fill unspecified axes from
        # `prosody_pred` rather than `0.0` so an energy override never clamps persona F0/roughness to 0.
        prosody_pred = self.prosody_predictor(h_enc, mask=token_mask)
        if self.use_prosody_override_mode:
            pros_vals = prosody_pred.to(dtype).clone()
            has_any = torch.zeros(B, L, device=device, dtype=torch.bool)
            if "f0_overrides" in inputs and inputs["f0_overrides"] is not None:
                f0_o = inputs["f0_overrides"].to(device=device, dtype=dtype) / float(self.cfg.audio.f0_st_scale)
                if f0_o.ndim == 1:
                    f0_o = f0_o.unsqueeze(0)
                m_f0 = torch.isfinite(f0_o)
                pros_vals[..., 0] = torch.where(m_f0, f0_o, pros_vals[..., 0])
                has_any = has_any | m_f0
            if "energy_overrides" in inputs and inputs["energy_overrides"] is not None:
                en_o = inputs["energy_overrides"].to(device=device, dtype=dtype)
                if en_o.ndim == 1:
                    en_o = en_o.unsqueeze(0)
                m_en = torch.isfinite(en_o)
                pros_vals[..., 1] = torch.where(m_en, en_o, pros_vals[..., 1])
                has_any = has_any | m_en
            if "roughness_overrides" in inputs and inputs["roughness_overrides"] is not None:
                rg_o = inputs["roughness_overrides"].to(device=device, dtype=dtype)
                if rg_o.ndim == 1:
                    rg_o = rg_o.unsqueeze(0)
                m_rg = torch.isfinite(rg_o)
                pros_vals[..., 2] = torch.where(m_rg, rg_o, pros_vals[..., 2])
                has_any = has_any | m_rg
            has_f = has_any.unsqueeze(-1).to(dtype)
            pros_vals = pros_vals * has_f
            prosody_in = torch.cat([pros_vals, has_f], dim=-1)
            prosody_out = pros_vals
        else:
            prosody = prosody_pred.clone()
            if "f0_overrides" in inputs and inputs["f0_overrides"] is not None:
                f0_o = inputs["f0_overrides"].to(device=device, dtype=prosody.dtype) / float(self.cfg.audio.f0_st_scale)
                if f0_o.ndim == 1:
                    f0_o = f0_o.unsqueeze(0)
                prosody[..., 0] = torch.where(torch.isfinite(f0_o), f0_o, prosody[..., 0])
            if "energy_overrides" in inputs and inputs["energy_overrides"] is not None:
                en_o = inputs["energy_overrides"].to(device=device, dtype=prosody.dtype)
                if en_o.ndim == 1:
                    en_o = en_o.unsqueeze(0)
                prosody[..., 1] = torch.where(torch.isfinite(en_o), en_o, prosody[..., 1])
            prosody_in = prosody
            prosody_out = prosody

        # 3. Expand to target grid (100 Hz 4x-folded -> 25 Hz in v2, or native Mel frames in legacy)
        h_with_pros = h_enc + self.prosody_embed(prosody_in)
        frame_cond_raw = self.to_cfm_cond(torch.cat([h_with_pros, dir_vec], dim=-1))
        mu_new, mel_mask_new = self._expand_to_latent_grid(frame_cond_raw, durations)
        if self.prior_proj is not None and self.prior_to_cfm is not None and not self.use_subframe_lr:
            mu_prior = self.prior_proj(h_enc)
            mu_prior_exp, _ = regulate_length(mu_prior, durations, max_len=mu_new.size(1))
            mu_new = mu_new + self.prior_to_cfm(mu_prior_exp)
        T_new = mu_new.size(1)

        # Optional zero-stitch prefix continuation (C-1 exact train/inference parity!)
        T_pre = 0
        p_mel: Optional[torch.Tensor] = None
        if prefix_mel is not None and prefix_mel.size(1) > 0:
            p_mel = prefix_mel.to(device=device, dtype=dtype)
            if p_mel.ndim == 2:
                p_mel = p_mel.unsqueeze(0)
            T_pre = p_mel.size(1)
            mu_pre = torch.zeros(B, T_pre, self.cfg.cfm_dim, device=device, dtype=dtype)
            mu_cond = torch.cat([mu_pre, mu_new], dim=1)
            full_prefix_mel = torch.cat(
                [p_mel, torch.zeros(B, T_new, self.out_dim, device=device, dtype=dtype)], dim=1
            )
            prefix_mask = torch.cat(
                [
                    torch.ones(B, T_pre, device=device, dtype=torch.bool),
                    torch.zeros(B, T_new, device=device, dtype=torch.bool),
                ],
                dim=1,
            )
            mel_mask = torch.cat(
                [torch.ones(B, T_pre, device=device, dtype=torch.bool), mel_mask_new], dim=1
            )
        else:
            mu_cond = mu_new
            full_prefix_mel = torch.zeros(B, T_new, self.out_dim, device=device, dtype=dtype)
            prefix_mask = torch.zeros(B, T_new, device=device, dtype=torch.bool)
            mel_mask = mel_mask_new

        T_total = mu_cond.size(1)
        gen = torch.Generator(device=device)
        if seed is not None:
            gen.manual_seed(seed)
        else:
            # M-1 fix: true non-deterministic seed when seed=None
            gen.seed()

        x = torch.randn((B, T_total, self.out_dim), generator=gen, device=device, dtype=dtype) * float(temperature)
        x0_pre: Optional[torch.Tensor] = None
        if p_mel is not None and T_pre > 0:
            x0_pre = x[:, :T_pre].clone()
            x[:, :T_pre] = p_mel

        # ODE integration from t=0 -> 1 with sway timestep spacing + CFG/APG (RK2 midpoint or Euler)
        u = torch.linspace(0.0, 1.0, nfe + 1, device=device, dtype=dtype)
        if sway_coef != 0.0:
            t_span = (u + float(sway_coef) * (torch.cos(0.5 * math.pi * u) - 1.0 + u)).clamp(0.0, 1.0)
            t_span[0] = 0.0
            t_span[-1] = 1.0
        else:
            t_span = u
        zero_cond = torch.zeros_like(mu_cond)
        zero_prefix = torch.zeros_like(full_prefix_mel)
        zero_prefix_mask = torch.zeros_like(prefix_mask)
        sigma_min = float(self.cfg.sigma_min)

        def _velocity(x_state: torch.Tensor, t_val: torch.Tensor) -> torch.Tensor:
            if p_mel is not None and T_pre > 0:
                x_cond = torch.cat([p_mel, x_state[:, T_pre:]], dim=1)
            else:
                x_cond = x_state
            v_cond = self.estimate_vector_field(
                x_cond, t_val, mu_cond, full_prefix_mel, prefix_mask, mel_mask
            )
            t_scalar = float(t_val.mean().item())
            use_zero_early = guidance_mode == "apg_zero" and t_scalar < 0.08
            if cfg_scale > 1.0 and not use_zero_early:
                if purify_uncond_prefix and p_mel is not None and x0_pre is not None and T_pre > 0:
                    # Exact training parity for unconditional branch (LongCat-AudioDiT purification):
                    # when `prefix_mask` is dropped during CFG dropout, prefix frames follow the
                    # noisy OT-CFM trajectory `(1 - (1 - sigma_min)*t)*x0 + t*mel`, NOT clean `mel`.
                    tv = t_val[:, None, None].to(x0_pre.dtype)
                    pre_noisy = (1.0 - (1.0 - sigma_min) * tv) * x0_pre + tv * p_mel
                    x_uncond = torch.cat([pre_noisy, x_state[:, T_pre:]], dim=1)
                else:
                    x_uncond = x_cond
                v_uncond = self.estimate_vector_field(
                    x_uncond, t_val, zero_cond, zero_prefix, zero_prefix_mask, mel_mask
                )
                delta = v_cond - v_uncond
                if guidance_mode in ("apg", "apg_zero"):
                    # Adaptive Projected Guidance (APG): suppress parallel oversaturation along `v_cond`
                    # while keeping orthogonal structure/detail sharpening intact.
                    vc_f = v_cond.float()
                    dl_f = delta.float()
                    vc_norm2 = (vc_f * vc_f).sum(dim=-1, keepdim=True).clamp(min=1e-8)
                    dl_par = ((dl_f * vc_f).sum(dim=-1, keepdim=True) / vc_norm2) * vc_f
                    dl_orth = dl_f - dl_par
                    dl_apg = dl_orth + float(apg_eta) * dl_par
                    if apg_norm_threshold > 0.0:
                        dl_norm = dl_apg.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                        dl_apg = dl_apg * (float(apg_norm_threshold) / dl_norm).clamp(max=1.0)
                    v = v_cond + (cfg_scale - 1.0) * dl_apg.to(v_cond.dtype)
                else:
                    v = v_uncond + cfg_scale * delta
            else:
                v = v_cond
            if T_pre > 0:
                v = torch.cat([torch.zeros_like(v[:, :T_pre]), v[:, T_pre:]], dim=1)
            return v

        for step_idx in range(nfe):
            t_cur = t_span[step_idx]
            dt = t_span[step_idx + 1] - t_cur
            v0 = _velocity(x, t_cur.expand(B))
            if solver == "rk2":
                x_mid = x + 0.5 * dt * v0
                v_mid = _velocity(x_mid, (t_cur + 0.5 * dt).expand(B))
                x = x + dt * v_mid
            else:
                x = x + dt * v0
            if p_mel is not None and T_pre > 0:
                x[:, :T_pre] = p_mel

        target_out = x[:, T_pre:, :]
        res: Dict[str, torch.Tensor] = {
            "mel": target_out,
            "durations": durations,
            "prosody": prosody_out,
        }
        if self.cfg.audio.is_audiovae:
            res["latent"] = target_out
        return res


def decode_target_to_wav(
    norm_target: torch.Tensor | "np.ndarray",
    cfg: ModelConfig,
    *,
    vocos_model: Optional[object] = None,
    audiovae_model: Optional[object] = None,
    streaming: bool = False,
) -> Tuple["np.ndarray", int]:
    """Decode normalized AudioVAE v2 latents (`48 kHz`) OR legacy Vocos log-mel (`24 kHz`)."""
    import numpy as np

    if cfg.audio.is_audiovae:
        if isinstance(norm_target, torch.Tensor):
            z = norm_target.detach().float().cpu().numpy()
        else:
            z = np.asarray(norm_target, dtype=np.float32)
        if z.ndim == 3:
            z = z[0]
        if cfg.audio.latent_mean is not None and cfg.audio.latent_std is not None:
            mu = np.asarray(cfg.audio.latent_mean, dtype=np.float32)[None, :]
            sd = np.asarray(cfg.audio.latent_std, dtype=np.float32)[None, :]
            z = z * sd + mu
        if audiovae_model is None:
            raise ValueError("audiovae_model is required to decode audiovae_48k latents")
        wav = audiovae_model.streaming_decode_48k(z) if streaming else audiovae_model.decode_48k(z)
        return wav.astype(np.float32), cfg.audio.sample_rate

    return decode_mel_to_wav(norm_target, cfg, vocos_model=vocos_model)


def decode_mel_to_wav(
    norm_mel: torch.Tensor | "np.ndarray",
    cfg: ModelConfig,
    vocos_model: Optional[object] = None,
    audiovae_model: Optional[object] = None,
) -> Tuple["np.ndarray", int]:
    """Decode normalized log-mel (`24 kHz`) or delegate cleanly to AudioVAE (`48 kHz`)."""
    if cfg.audio.is_audiovae and audiovae_model is not None:
        return decode_target_to_wav(norm_mel, cfg, audiovae_model=audiovae_model)

    import numpy as np

    if isinstance(norm_mel, torch.Tensor):
        m = norm_mel.detach().float().cpu()
    else:
        m = torch.from_numpy(np.asarray(norm_mel, dtype=np.float32))
    if m.ndim == 2:
        m = m.unsqueeze(0)
    log_mel = m * cfg.audio.mel_std + cfg.audio.mel_mean  # [1, T, n_mels]

    if vocos_model is not None:
        voc_dev = next(vocos_model.parameters()).device
        wav = vocos_model.decode(log_mel.transpose(1, 2).to(voc_dev))
        return wav.squeeze(0).detach().float().cpu().numpy(), cfg.audio.sample_rate

    import librosa

    linear_mel = torch.exp(log_mel.squeeze(0).transpose(0, 1)).numpy()
    wav_np = librosa.feature.inverse.mel_to_audio(
        linear_mel,
        sr=cfg.audio.sample_rate,
        n_fft=cfg.audio.n_fft,
        hop_length=cfg.audio.hop_length,
        win_length=cfg.audio.win_length,
        fmin=cfg.audio.fmin,
        fmax=cfg.audio.fmax,
        power=1.0,
        htk=True,
        n_iter=16,
    )
    return wav_np.astype(np.float32), cfg.audio.sample_rate
