"""Vocos 24 kHz Fine-Tuner v2 on Liseor-CFM Predicted Mels (`MPD` + `MRD` + Multi-Res STFT).

Closes the train/test domain gap between pretrained `charactr/vocos-mel-24khz` and CFM-predicted
mels across single- or multi-speaker studio datasets using the full Vocos/HiFi-GAN adversarial
suite:
1. Multi-Resolution Fourier STFT Loss (`n_fft = 512, 1024, 2048`: spectral convergence + log-mag L1),
2. Exact 100-band Vocos Mel L1 Loss (`lambda_mel = 45.0`),
3. 5-Period Waveform Multi-Period Discriminator (`MPD`, periods `2, 3, 5, 7, 11`) — specifically
   eliminates periodic glottal-pulse metallic/robotic "vocoder" buzz,
4. 3-Scale 2D Fourier Multi-Resolution Discriminator (`MRD`, `512, 1024, 2048`) — sharpens
   high-frequency harmonic clarity & crisp sibilants.

When raw 24 kHz studio target WAVs (`raw_wav` in manifest) are present, trains directly against
100% genuine human studio waveforms; otherwise falls back cleanly to frozen `teacher_vocos(gt_mel)`.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm

from .config import ModelConfig
from .dataset import LiseorCFMDataset
from .model import LiseorCFM


class MultiResolutionSTFTLoss(nn.Module):
    """Multi-scale Fourier STFT magnitude & spectral-convergence loss (`512 / 1024 / 2048`)."""

    def __init__(
        self,
        fft_sizes: Sequence[int] = (512, 1024, 2048),
        hop_sizes: Sequence[int] = (128, 256, 512),
        win_lengths: Sequence[int] = (512, 1024, 2048),
    ) -> None:
        super().__init__()
        self.fft_sizes = tuple(fft_sizes)
        self.hop_sizes = tuple(hop_sizes)
        self.win_lengths = tuple(win_lengths)
        for i, wl in enumerate(self.win_lengths):
            self.register_buffer(f"win_{i}", torch.hann_window(wl), persistent=False)

    def _mag(self, wav: torch.Tensor, idx: int) -> torch.Tensor:
        win = getattr(self, f"win_{idx}").to(device=wav.device, dtype=torch.float32)
        stft = torch.stft(
            wav.float(),
            n_fft=self.fft_sizes[idx],
            hop_length=self.hop_sizes[idx],
            win_length=self.win_lengths[idx],
            window=win,
            return_complex=True,
            center=True,
        )
        return torch.sqrt(stft.real.pow(2) + stft.imag.pow(2) + 1e-7)

    def forward(self, wav_pred: torch.Tensor, wav_gt: torch.Tensor) -> torch.Tensor:
        T = min(wav_pred.size(-1), wav_gt.size(-1))
        wp = wav_pred[..., :T]
        wg = wav_gt[..., :T]
        loss = torch.zeros((), device=wp.device, dtype=torch.float32)
        for i in range(len(self.fft_sizes)):
            mp = self._mag(wp, i)
            mg = self._mag(wg, i)
            sc = torch.norm(mg - mp, p="fro") / (torch.norm(mg, p="fro") + 1e-6)
            lm = F.l1_loss(torch.log(mp + 1e-5), torch.log(mg + 1e-5))
            loss = loss + sc + lm
        return loss / float(len(self.fft_sizes))


class PeriodSubDiscriminator(nn.Module):
    """HiFi-GAN / Vocos 2D periodic waveform discriminator for one prime period `p`."""

    def __init__(self, period: int) -> None:
        super().__init__()
        self.period = period
        self.convs = nn.ModuleList(
            [
                weight_norm(nn.Conv2d(1, 32, (5, 1), stride=(3, 1), padding=(2, 0))),
                weight_norm(nn.Conv2d(32, 128, (5, 1), stride=(3, 1), padding=(2, 0))),
                weight_norm(nn.Conv2d(128, 256, (5, 1), stride=(3, 1), padding=(2, 0))),
                weight_norm(nn.Conv2d(256, 512, (5, 1), stride=(3, 1), padding=(2, 0))),
                weight_norm(nn.Conv2d(512, 512, (5, 1), stride=(1, 1), padding=(2, 0))),
            ]
        )
        self.out = weight_norm(nn.Conv2d(512, 1, (3, 1), stride=(1, 1), padding=(1, 0)))

    def forward(self, wav: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        # wav: [B, N] -> [B, 1, N_pad // p, p]
        x = wav.float().unsqueeze(1)
        B, C, N = x.shape
        if N % self.period != 0:
            n_pad = self.period - (N % self.period)
            x = F.pad(x, (0, n_pad), mode="reflect")
            N = N + n_pad
        x = x.view(B, C, N // self.period, self.period)
        fmaps: List[torch.Tensor] = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            fmaps.append(x)
        x = self.out(x)
        fmaps.append(x)
        return x, fmaps


class MultiPeriodDiscriminator(nn.Module):
    """5-period time-domain discriminator (`2, 3, 5, 7, 11`) targeting glottal/phase vocoder buzz."""

    def __init__(self, periods: Sequence[int] = (2, 3, 5, 7, 11)) -> None:
        super().__init__()
        self.discs = nn.ModuleList([PeriodSubDiscriminator(p) for p in periods])

    def forward(
        self, wav_real: torch.Tensor, wav_fake: torch.Tensor
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[List[torch.Tensor]], List[List[torch.Tensor]]]:
        r_outs, f_outs, r_fmaps, f_fmaps = [], [], [], []
        for d in self.discs:
            ro, rf = d(wav_real)
            fo, ff = d(wav_fake)
            r_outs.append(ro)
            f_outs.append(fo)
            r_fmaps.append(rf)
            f_fmaps.append(ff)
        return r_outs, f_outs, r_fmaps, f_fmaps


class FourierSubDiscriminator(nn.Module):
    """2D Conv PatchGAN discriminator operating on one STFT resolution (Vocos MRD style)."""

    def __init__(self, n_fft: int, hop_length: int, win_length: int) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.register_buffer("window", torch.hann_window(win_length), persistent=False)
        self.convs = nn.ModuleList(
            [
                weight_norm(nn.Conv2d(1, 32, (3, 9), stride=(1, 1), padding=(1, 4))),
                weight_norm(nn.Conv2d(32, 32, (3, 9), stride=(1, 2), padding=(1, 4))),
                weight_norm(nn.Conv2d(32, 32, (3, 9), stride=(1, 2), padding=(1, 4))),
                weight_norm(nn.Conv2d(32, 32, (3, 9), stride=(1, 2), padding=(1, 4))),
                weight_norm(nn.Conv2d(32, 32, (3, 3), stride=(1, 1), padding=(1, 1))),
            ]
        )
        self.out = weight_norm(nn.Conv2d(32, 1, (3, 3), stride=(1, 1), padding=(1, 1)))

    def forward(self, wav: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        win = self.window.to(device=wav.device, dtype=torch.float32)
        spec = torch.stft(
            wav.float(),
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=win,
            return_complex=True,
            center=True,
        )
        x = torch.log(torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-7) + 1e-5).unsqueeze(1)
        fmaps: List[torch.Tensor] = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            fmaps.append(x)
        x = self.out(x)
        fmaps.append(x)
        return x, fmaps


class MultiResolutionFourierDiscriminator(nn.Module):
    """3-scale 2D Fourier discriminator (`512, 1024, 2048`) targeting harmonic & sibilant clarity."""

    def __init__(self) -> None:
        super().__init__()
        self.discs = nn.ModuleList(
            [
                FourierSubDiscriminator(512, 128, 512),
                FourierSubDiscriminator(1024, 256, 1024),
                FourierSubDiscriminator(2048, 512, 2048),
            ]
        )

    def forward(
        self, wav_real: torch.Tensor, wav_fake: torch.Tensor
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[List[torch.Tensor]], List[List[torch.Tensor]]]:
        r_outs, f_outs, r_fmaps, f_fmaps = [], [], [], []
        for d in self.discs:
            ro, rf = d(wav_real)
            fo, ff = d(wav_fake)
            r_outs.append(ro)
            f_outs.append(fo)
            r_fmaps.append(rf)
            f_fmaps.append(ff)
        return r_outs, f_outs, r_fmaps, f_fmaps


class VocosDualDiscriminator(nn.Module):
    """Combined Vocos/HiFi-GAN discriminator suite: 5-period `MPD` + 3-scale `MRD` (8 sub-discs)."""

    def __init__(self) -> None:
        super().__init__()
        self.mpd = MultiPeriodDiscriminator()
        self.mrd = MultiResolutionFourierDiscriminator()

    def forward(
        self, wav_real: torch.Tensor, wav_fake: torch.Tensor
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[List[torch.Tensor]], List[List[torch.Tensor]]]:
        r1, f1, rf1, ff1 = self.mpd(wav_real, wav_fake)
        r2, f2, rf2, ff2 = self.mrd(wav_real, wav_fake)
        return r1 + r2, f1 + f2, rf1 + rf2, ff1 + ff2


@torch.inference_mode()
def generate_mel_pairs(
    cfm_model: LiseorCFM,
    train_manifest: Path,
    *,
    num_shards: int = 2400,
    nfe: int = 24,
    cfg_scale: float = 1.15,
    temperature: float = 0.80,
    sway_coef: float = -0.5,
    solver: str = "rk2",
    seed: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]]:
    """Generate speaker-balanced `(pred_log_mel, gt_log_mel, optional_raw_wav_i16)` pairs."""
    dev = next(cfm_model.parameters()).device
    cfg = cfm_model.cfg
    ds = LiseorCFMDataset(train_manifest, cond_cfg=cfg.cond, is_train=False, preload_ram=False)
    rng = np.random.default_rng(seed)

    # Prefer entries that have genuine 24 kHz raw studio WAVs when available, balanced across speakers
    spk_keys = sorted(ds.by_speaker.keys())
    per_spk_quota = max(1, int(np.ceil(num_shards / max(len(spk_keys), 1))))
    indices: List[int] = []
    for spk in spk_keys:
        pool = list(ds.by_speaker[spk])
        with_raw = [i for i in pool if ds.entries[i].get("raw_wav") and Path(ds.entries[i]["raw_wav"]).is_file()]
        use_pool = with_raw if len(with_raw) >= min(per_spk_quota, len(pool)) else pool
        rng.shuffle(use_pool)
        indices.extend(use_pool[:per_spk_quota])
    rng.shuffle(indices)
    indices = indices[: min(num_shards, len(indices))]

    pairs: List[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]] = []
    raw_hits = 0
    t0 = time.time()
    for k, idx in enumerate(indices):
        item = ds[idx]
        if int(item["mel"].shape[0]) < 110:
            continue
        has_spk = item.get("has_speaker_emb")
        if has_spk is None:
            has_spk = torch.zeros_like(item["token_ids"], dtype=torch.float32)
        inp = {
            "token_ids": item["token_ids"],
            "archetype_ids": item["archetype_ids"],
            "speaker_embs": item["speaker_embs"],
            "has_speaker_emb": has_spk,
            "idiolects": item["idiolects"],
            "emotions": item["emotions"],
            "vocal_modes": item["vocal_modes"],
            "dur_overrides": item["durations"],
        }
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            out = cfm_model.synthesize(
                inp,
                nfe=nfe,
                cfg_scale=cfg_scale,
                temperature=temperature,
                sway_coef=sway_coef,
                solver=solver,
                seed=seed + k,
            )
        pred_norm = out["mel"][0].detach().float().cpu().numpy()
        gt_norm = item["mel"].numpy()
        T = min(pred_norm.shape[0], gt_norm.shape[0])
        pred_log = (pred_norm[:T] * cfg.audio.mel_std + cfg.audio.mel_mean).astype(np.float16)
        gt_log = (gt_norm[:T] * cfg.audio.mel_std + cfg.audio.mel_mean).astype(np.float16)

        raw_i16: Optional[np.ndarray] = None
        rw_ref = ds.entries[idx].get("raw_wav")
        if rw_ref and Path(rw_ref).is_file():
            try:
                y_raw, sr_raw = sf.read(str(rw_ref), dtype="int16")
                if sr_raw == cfg.audio.sample_rate and y_raw.ndim == 1 and len(y_raw) >= T * cfg.audio.hop_length:
                    raw_i16 = y_raw[: T * cfg.audio.hop_length].copy()
                    raw_hits += 1
            except Exception:
                raw_i16 = None

        pairs.append((pred_log, gt_log, raw_i16))
        if (k + 1) % 200 == 0 or (k + 1) == len(indices):
            rate = (k + 1) / max(time.time() - t0, 1e-3)
            print(
                f"[VOCOS_PAIRS] {k + 1}/{len(indices)} shards ({rate:.1f} shards/s | speakers={len(spk_keys)} | raw_24k={raw_hits})",
                flush=True,
            )
    return pairs


def load_finetuned_vocos(vocos_ckpt: str | Path, device: str | torch.device = "cpu") -> object:
    """Load `charactr/vocos-mel-24khz` with fine-tuned weights from `vocos_ft.pt`."""
    from vocos import Vocos

    dev = torch.device(device)
    voc = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(dev).eval()
    ck = torch.load(vocos_ckpt, map_location=dev, weights_only=False)
    sd = ck["ema_vocos"] if "ema_vocos" in ck else ck["vocos"]
    voc.load_state_dict(sd)
    return voc.eval()


def finetune_vocos(
    cfm_ckpt_dir: Path,
    train_manifest: Path,
    out_path: Path,
    *,
    num_shards: int = 2400,
    max_steps: int = 8000,
    batch_size: int = 16,
    crop_frames: int = 96,
    lr_g: float = 1.5e-4,
    lr_d: float = 2.0e-4,
    gan_warmup_steps: int = 300,
    identity_mix_prob: float = 0.15,
    device_str: str = "auto",
    nfe: int = 24,
    cfg_scale: float = 1.15,
    temperature: float = 0.80,
    sway_coef: float = -0.5,
    solver: str = "rk2",
) -> Path:
    """Fine-tune `Vocos 24 kHz` with `MPD + MRD` on CFM-predicted mels vs human studio waveforms."""
    from vocos import Vocos
    import torchaudio

    dev = torch.device("cuda" if (device_str == "auto" and torch.cuda.is_available()) else device_str)
    if dev.type == "cuda":
        torch.set_num_threads(min(4, max(1, torch.get_num_threads())))
        torch.backends.cuda.matmul.allow_tf32 = True

    # 1. Load trained LiseorCFM and generate aligned `(pred_mel, gt_mel, optional_raw_wav)` pairs
    m_cfg = ModelConfig.load_json(cfm_ckpt_dir / "model_config.json")
    ckpt_file = cfm_ckpt_dir / "ckpt_best.pt" if (cfm_ckpt_dir / "ckpt_best.pt").is_file() else cfm_ckpt_dir / "ckpt_final.pt"
    cfm = LiseorCFM(m_cfg).to(dev)
    ck = torch.load(ckpt_file, map_location=dev, weights_only=False)
    cfm.load_state_dict(ck["ema_model"])
    cfm.eval()
    print(f"[VOCOS_FT] Loaded CFM {ckpt_file.name} (step={ck.get('step')}) -> generating {num_shards} pairs...", flush=True)

    pairs = generate_mel_pairs(
        cfm,
        train_manifest,
        num_shards=num_shards,
        nfe=nfe,
        cfg_scale=cfg_scale,
        temperature=temperature,
        sway_coef=sway_coef,
        solver=solver,
    )
    del cfm
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    if not pairs:
        raise RuntimeError("No valid mel pairs generated for Vocos fine-tuning.")

    # 2. Initialize teacher fallback (frozen pretrained Vocos -> D0) & student (trainable Vocos_FT)
    teacher_vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(dev).eval()
    for p in teacher_vocos.parameters():
        p.requires_grad_(False)

    student_vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(dev).train()
    ema_vocos = copy.deepcopy(student_vocos).eval()
    disc = VocosDualDiscriminator().to(dev).train()
    stft_loss_fn = MultiResolutionSTFTLoss().to(dev)

    ac = m_cfg.audio
    crop_samples = crop_frames * ac.hop_length
    mel_tf = torchaudio.transforms.MelSpectrogram(
        sample_rate=ac.sample_rate,
        n_fft=ac.n_fft,
        win_length=ac.win_length,
        hop_length=ac.hop_length,
        f_min=ac.fmin,
        f_max=ac.fmax,
        n_mels=ac.n_mels,
        center=True,
        power=1.0,
        norm=None,
        mel_scale="htk",
    ).to(dev)

    opt_g = torch.optim.AdamW(student_vocos.parameters(), lr=lr_g, betas=(0.8, 0.99), weight_decay=1e-2)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=lr_d, betas=(0.8, 0.99), weight_decay=1e-2)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=max_steps, eta_min=1e-5)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=max_steps, eta_min=1e-5)

    n_raw = sum(1 for _, _, rw in pairs if rw is not None)
    rng = np.random.default_rng(123)
    t0 = time.time()
    print(
        f"[VOCOS_FT] Training Vocos 24 kHz (MPD+MRD) on {dev} | pairs={len(pairs)} (raw_24k={n_raw}) | "
        f"steps={max_steps} | bs={batch_size} | crop={crop_frames}f | lr_g={lr_g:.1e} lr_d={lr_d:.1e}",
        flush=True,
    )

    for step in range(1, max_steps + 1):
        in_mels = np.empty((batch_size, ac.n_mels, crop_frames), dtype=np.float32)
        gt_mels = np.empty((batch_size, ac.n_mels, crop_frames), dtype=np.float32)
        raw_wavs: List[Optional[np.ndarray]] = [None] * batch_size
        all_have_raw = True

        for b in range(batch_size):
            p_m, g_m, rw_i16 = pairs[int(rng.integers(0, len(pairs)))]
            T = p_m.shape[0]
            if T > crop_frames:
                s0 = int(rng.integers(0, T - crop_frames))
                p_sl = p_m[s0 : s0 + crop_frames]
                g_sl = g_m[s0 : s0 + crop_frames]
                if rw_i16 is not None:
                    w0 = s0 * ac.hop_length
                    w_sl = rw_i16[w0 : w0 + crop_samples].astype(np.float32) / 32768.0
                    if w_sl.size == crop_samples:
                        raw_wavs[b] = w_sl
            else:
                s0 = 0
                p_sl = np.pad(p_m, ((0, crop_frames - T), (0, 0)), mode="edge")
                g_sl = np.pad(g_m, ((0, crop_frames - T), (0, 0)), mode="edge")
                if rw_i16 is not None:
                    w_sl = rw_i16.astype(np.float32) / 32768.0
                    raw_wavs[b] = np.pad(w_sl[:crop_samples], (0, max(0, crop_samples - len(w_sl))))
            if raw_wavs[b] is None:
                all_have_raw = False
            src = g_sl if (rng.random() < identity_mix_prob) else p_sl
            in_mels[b] = src.T
            gt_mels[b] = g_sl.T

        in_t = torch.from_numpy(in_mels).to(dev, non_blocking=True)
        gt_t = torch.from_numpy(gt_mels).to(dev, non_blocking=True)

        if all_have_raw:
            wav_gt = torch.from_numpy(np.stack([w for w in raw_wavs if w is not None], axis=0)).to(dev, non_blocking=True)
        else:
            with torch.no_grad():
                wav_gt_t = teacher_vocos.decode(gt_t).float()
            # Mix any genuine raw 24 kHz targets into the batch seamlessly
            wav_gt = wav_gt_t
            for b, rw in enumerate(raw_wavs):
                if rw is not None:
                    nb = min(wav_gt.size(-1), len(rw))
                    wav_gt[b, :nb] = torch.from_numpy(rw[:nb]).to(dev)

        use_gan = step > gan_warmup_steps
        # Call backbone + head directly because `Vocos.decode()` is decorated with `@torch.inference_mode()`.
        wav_pred = student_vocos.head(student_vocos.backbone(in_t)).float()
        N = min(wav_pred.size(-1), wav_gt.size(-1))
        wav_pred = wav_pred[..., :N]
        wav_gt = wav_gt[..., :N]

        # 1. Dual Discriminator update (5-period MPD + 3-scale 2D Fourier MRD, Hinge GAN)
        loss_d_val = 0.0
        if use_gan:
            opt_d.zero_grad(set_to_none=True)
            r_outs, f_outs, _, _ = disc(wav_gt, wav_pred.detach())
            loss_d = sum(F.relu(1.0 - r).mean() + F.relu(1.0 + f).mean() for r, f in zip(r_outs, f_outs)) / float(len(r_outs))
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 2.0)
            opt_d.step()
            sched_d.step()
            loss_d_val = float(loss_d.item())

        # 2. Generator update: Multi-Res STFT + Exact 100-band Mel L1 + MPD/MRD GAN + Feature Matching
        opt_g.zero_grad(set_to_none=True)
        loss_stft = stft_loss_fn(wav_pred, wav_gt)
        mel_pred_rec = torch.log(torch.clamp(mel_tf(wav_pred), min=ac.mel_clamp_min))
        mel_gt_rec = torch.log(torch.clamp(mel_tf(wav_gt), min=ac.mel_clamp_min))
        loss_mel = F.l1_loss(mel_pred_rec, mel_gt_rec)

        loss_g = 2.0 * loss_stft + 45.0 * loss_mel
        loss_adv_val = 0.0
        if use_gan:
            _, f_outs, r_fmaps, f_fmaps = disc(wav_gt, wav_pred)
            loss_adv = sum(F.relu(1.0 - f).mean() for f in f_outs) / float(len(f_outs))
            loss_fm = sum(
                F.l1_loss(ff, rf.detach())
                for rf_list, ff_list in zip(r_fmaps, f_fmaps)
                for rf, ff in zip(rf_list, ff_list)
            ) / float(len(f_outs))
            loss_g = loss_g + 1.0 * loss_adv + 2.0 * loss_fm
            loss_adv_val = float(loss_adv.item())

        loss_g.backward()
        torch.nn.utils.clip_grad_norm_(student_vocos.parameters(), 2.0)
        opt_g.step()
        sched_g.step()

        # EMA update (smooth generator weights -> zero metallic shimmer)
        with torch.no_grad():
            for pe, ps in zip(ema_vocos.parameters(), student_vocos.parameters()):
                pe.data.mul_(0.995).add_(ps.data, alpha=0.005)

        if step % 250 == 0 or step == max_steps:
            ips = step / max(time.time() - t0, 1e-3)
            print(
                f"[VOCOS_FT] step {step:5d}/{max_steps} ({ips:.2f} it/s) | "
                f"stft={float(loss_stft.item()):.4f} mel={float(loss_mel.item()):.4f} "
                f"adv={loss_adv_val:.3f} d={loss_d_val:.3f}",
                flush=True,
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "step": max_steps,
            "vocos": student_vocos.state_dict(),
            "ema_vocos": ema_vocos.state_dict(),
            "disc_suite": "mpd5_mrd3",
            "raw_24k_pairs": n_raw,
            "cfm_cfg": {"nfe": nfe, "cfg_scale": cfg_scale, "temperature": temperature, "sway_coef": sway_coef, "solver": solver},
        },
        out_path,
    )
    print(f"[VOCOS_FT] Saved fine-tuned Vocos 24 kHz (MPD+MRD) -> {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)", flush=True)
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Fine-tune Vocos 24 kHz (MPD+MRD) on Liseor-CFM predicted mels.")
    ap.add_argument("--cfm-dir", type=Path, required=True)
    ap.add_argument("--train-manifest", type=Path, required=True)
    ap.add_argument("--out-ckpt", type=Path, required=True)
    ap.add_argument("--num-shards", type=int, default=2400)
    ap.add_argument("--max-steps", type=int, default=8000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr-g", type=float, default=1.5e-4)
    ap.add_argument("--lr-d", type=float, default=2.0e-4)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    finetune_vocos(
        args.cfm_dir,
        args.train_manifest,
        args.out_ckpt,
        num_shards=args.num_shards,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        lr_g=args.lr_g,
        lr_d=args.lr_d,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
