"""Configuration dataclasses and canonical conditioning axes for Liseor-CFM v1."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, Tuple

# Canonical 7-axis emotion simplex (supports continuous narrator contamination blending).
# `warm` (7th axis) preserves `emotion2vec+` `happy` / tenderness / amusement instead of folding it into neutral.
EMOTION_AXES: Tuple[str, ...] = (
    "neutral",
    "anger",
    "fear",
    "sad",
    "tense",
    "ironic",
    "warm",
)

# Canonical 6-axis vocal delivery mechanics (multi-label continuous: e.g., fear + shout OR fear + whisper + tremor).
VOCAL_MODE_AXES: Tuple[str, ...] = (
    "normal",
    "whisper",
    "shout",
    "gravel",
    "tremor",
    "breathy",
)

# Canonical narrative segment kinds (Channel 1b — explicit DAG role conditioning).
SEGMENT_KINDS: Tuple[str, ...] = (
    "narration",
    "dialogue",
    "attribution",
    "internal_monologue",
)

# Language IDs for cross-lingual style transfer (0=French primary, 1=English EARS expressive corpus).
LANGUAGES: Tuple[str, ...] = ("fr", "en")

# Channel 2 character idiolect vector: [base_pace_ratio, f0_rel_median_st, vowel_stretch_bias, rms_dyn_norm].
IDIOLECT_DIM: int = 4

# Per-phoneme continuous acoustic targets predicted by ProsodyPredictor and overridable by DAG.
PROSODY_DIM: int = 3  # [f0_rel_st, energy_z, roughness_or_unvoiced]

# Named base vocal archetypes (Channel 1 class table; Speaker ID derives from Archetype or audio embedding).
ARCHETYPE_NAMES: Tuple[str, ...] = (
    "narrator_neutral",
    "narrator_deep_gravel",
    "narrator_warm_literary",
    "male_veteran_gravel",
    "male_young_tense",
    "male_noble_cold",
    "male_elderly_raspy",
    "male_giant_booming",
    "female_contralto_smoky",
    "female_young_bright",
    "female_elderly_cracked",
    "female_cold_commanding",
    "child_soft",
    "neutral_posthuman",
    "whisper_shadow",
    "custom_unassigned",
)


@dataclass(frozen=True)
class AudioConfig:
    """Acoustic target configuration (`mel_24k` legacy Vocos OR `audiovae_48k` VoxCPM2 AudioVAE v2)."""

    target_type: str = "mel_24k"  # "mel_24k" | "audiovae_48k"
    sample_rate: int = 24_000
    n_fft: int = 1024
    win_length: int = 1024
    hop_length: int = 256
    n_mels: int = 100
    fmin: float = 0.0
    fmax: float = 12_000.0
    mel_clamp_min: float = 1e-7
    mel_mean: float = -0.5
    mel_std: float = 3.0
    f0_st_scale: float = 6.0  # Divides F0 semitones so all 3 prosody targets are O(1)
    # AudioVAE v2 48 kHz continuous latent settings (`target_type == "audiovae_48k"`)
    latent_dim: int = 64
    encode_sample_rate: int = 16_000
    encode_hop_length: int = 640   # 640 / 16000 = 40 ms (25 Hz)
    decode_hop_length: int = 1920  # 1920 / 48000 = 40 ms (25 Hz)
    subframe_hz: float = 100.0     # 10 ms virtual duration/intra_pos grid
    subframe_fold: int = 4         # 4 ordered 10 ms subframes -> 1 40 ms latent frame
    latent_mean: Optional[Tuple[float, ...]] = None
    latent_std: Optional[Tuple[float, ...]] = None

    @classmethod
    def audiovae_48k(
        cls,
        latent_mean: Optional[Tuple[float, ...]] = None,
        latent_std: Optional[Tuple[float, ...]] = None,
    ) -> "AudioConfig":
        return cls(
            target_type="audiovae_48k",
            sample_rate=48_000,
            hop_length=1920,
            latent_dim=64,
            encode_sample_rate=16_000,
            encode_hop_length=640,
            decode_hop_length=1920,
            subframe_hz=100.0,
            subframe_fold=4,
            latent_mean=latent_mean,
            latent_std=latent_std,
        )

    @property
    def is_audiovae(self) -> bool:
        return self.target_type == "audiovae_48k"

    @property
    def target_dim(self) -> int:
        return self.latent_dim if self.is_audiovae else self.n_mels

    @property
    def frame_ms(self) -> float:
        if self.is_audiovae:
            return (self.encode_hop_length / float(self.encode_sample_rate)) * 1000.0
        return (self.hop_length / float(self.sample_rate)) * 1000.0

    @property
    def subframe_ms(self) -> float:
        return 1000.0 / float(self.subframe_hz) if self.is_audiovae else self.frame_ms

    def ms_to_frames(self, duration_ms: float, min_frames: int = 1) -> int:
        return max(min_frames, int(round(duration_ms / self.frame_ms)))

    def ms_to_subframes(self, duration_ms: float, min_subframes: int = 1) -> int:
        return max(min_subframes, int(round(duration_ms / self.subframe_ms)))

    def frames_to_ms(self, n_frames: int) -> float:
        return float(n_frames) * self.frame_ms

    def subframes_to_ms(self, n_subframes: int) -> float:
        return float(n_subframes) * self.subframe_ms


@dataclass(frozen=True)
class ConditioningConfig:
    """4-channel disentangled Track B conditioning dimensions."""

    speaker_emb_dim: int = 192
    num_archetypes: int = len(ARCHETYPE_NAMES)
    num_segment_kinds: int = len(SEGMENT_KINDS)
    num_languages: int = len(LANGUAGES)
    idiolect_dim: int = IDIOLECT_DIM
    emotion_dim: int = len(EMOTION_AXES)
    vocal_mode_dim: int = len(VOCAL_MODE_AXES)
    prosody_dim: int = PROSODY_DIM
    cond_drop_prob: float = 0.15  # Classifier-Free Guidance (CFG) unconditional dropout
    emotion_drop_prob: float = 0.25  # Forces robustness when DAG omits emotion tags
    prosody_override_drop_prob: float = 0.55  # Eliminates MSE prosody exposure bias in v2


@dataclass(frozen=True)
class ModelConfig:
    """Compact acoustic backbone (~41M default, ~18M small_m1, ~0.7M tiny for CPU tests).

    All attention heads use `head_dim = 64` for optimal FlashAttention / SDPA throughput.
    """

    vocab_size: int = 80
    d_model: int = 256
    enc_layers: int = 4
    enc_heads: int = 4
    enc_ff_mult: int = 3
    cfm_dim: int = 512
    cfm_layers: int = 8
    cfm_heads: int = 8
    cfm_ff_mult: int = 2
    conv_kernel: int = 7
    dropout: float = 0.1
    sigma_min: float = 1e-4
    t_scheduler: str = "uniform"  # "uniform" | "logit_normal"
    default_nfe: int = 12
    default_cfg_scale: float = 1.8
    default_temperature: float = 1.0
    use_snake_beta: bool = False
    use_unet_skips: bool = False
    spectral_grad_weight: float = 0.0
    use_prior_loss: bool = True
    zero_init_speaker_proj: bool = True
    use_subframe_lr: bool = False
    audio: AudioConfig = field(default_factory=AudioConfig)
    cond: ConditioningConfig = field(default_factory=ConditioningConfig)

    @classmethod
    def audiovae_v2(
        cls,
        vocab_size: int = 80,
        latent_mean: Optional[Tuple[float, ...]] = None,
        latent_std: Optional[Tuple[float, ...]] = None,
    ) -> "ModelConfig":
        """~110M Liseor-CFM v2 preset targeting VoxCPM2 AudioVAE v2 (48 kHz, 25 Hz 64-d).

        Uses 100 Hz (10 ms) sub-frame 4x-folded LengthRegulator, logit-normal OT-CFM,
        temperature=1.0, cfg_scale=2.0, prosody-override dropout, and zero mel/vocoder loss.
        """
        return cls(
            vocab_size=vocab_size,
            d_model=384,
            enc_layers=6,
            enc_heads=6,
            enc_ff_mult=3,
            cfm_dim=768,
            cfm_layers=12,
            cfm_heads=12,
            cfm_ff_mult=2,
            conv_kernel=5,
            dropout=0.1,
            sigma_min=1e-6,
            t_scheduler="logit_normal",
            default_nfe=24,
            default_cfg_scale=2.0,
            default_temperature=1.0,
            use_snake_beta=True,
            use_unet_skips=True,
            spectral_grad_weight=0.0,
            use_prior_loss=False,
            zero_init_speaker_proj=False,
            use_subframe_lr=True,
            audio=AudioConfig.audiovae_48k(latent_mean=latent_mean, latent_std=latent_std),
        )

    @classmethod
    def tiny_audiovae_test(cls, vocab_size: int = 80) -> "ModelConfig":
        """Sub-2M AudioVAE v2 preset strictly for fast CPU unit & E2E tests."""
        return cls(
            vocab_size=vocab_size,
            d_model=64,
            enc_layers=2,
            enc_heads=4,
            enc_ff_mult=2,
            cfm_dim=96,
            cfm_layers=4,
            cfm_heads=4,
            cfm_ff_mult=2,
            conv_kernel=5,
            dropout=0.0,
            sigma_min=1e-6,
            t_scheduler="logit_normal",
            default_nfe=4,
            default_cfg_scale=2.0,
            default_temperature=1.0,
            use_snake_beta=True,
            use_unet_skips=True,
            spectral_grad_weight=0.0,
            use_prior_loss=False,
            zero_init_speaker_proj=False,
            use_subframe_lr=True,
            audio=AudioConfig.audiovae_48k(),
        )

    @classmethod
    def unet_hifi(cls, vocab_size: int = 80) -> "ModelConfig":
        """~68M Hi-Fi preset: deeper phonetic encoder + 12-layer 1D U-Net + SnakeBeta + spectral loss."""
        return cls(
            vocab_size=vocab_size,
            d_model=384,
            enc_layers=6,
            enc_heads=6,
            enc_ff_mult=3,
            cfm_dim=512,
            cfm_layers=12,
            cfm_heads=8,
            cfm_ff_mult=2,
            conv_kernel=7,
            dropout=0.1,
            default_nfe=24,
            default_cfg_scale=1.15,
            use_snake_beta=True,
            use_unet_skips=True,
            spectral_grad_weight=0.25,
        )

    @classmethod
    def small_m1(cls, vocab_size: int = 80) -> "ModelConfig":
        """~18M-parameter preset ideal for ultra-fast M1 sanity runs (<1h local or ~20m H100)."""
        return cls(
            vocab_size=vocab_size,
            d_model=256,
            enc_layers=4,
            enc_heads=4,
            enc_ff_mult=2,
            cfm_dim=384,
            cfm_layers=6,
            cfm_heads=6,
            cfm_ff_mult=2,
        )

    @classmethod
    def tiny_test(cls, vocab_size: int = 80) -> "ModelConfig":
        """Sub-1M preset strictly for CPU unit tests."""
        return cls(
            vocab_size=vocab_size,
            d_model=64,
            enc_layers=2,
            enc_heads=4,
            enc_ff_mult=2,
            cfm_dim=96,
            cfm_layers=2,
            cfm_heads=4,
            cfm_ff_mult=2,
            dropout=0.0,
            default_nfe=4,
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> "ModelConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw_in: Dict[str, Any]) -> "ModelConfig":
        raw = dict(raw_in)
        raw_audio = dict(raw.pop("audio", {}))
        if raw_audio.get("latent_mean") is not None:
            raw_audio["latent_mean"] = tuple(float(x) for x in raw_audio["latent_mean"])
        if raw_audio.get("latent_std") is not None:
            raw_audio["latent_std"] = tuple(float(x) for x in raw_audio["latent_std"])
        audio_fields = set(AudioConfig.__dataclass_fields__.keys())
        audio = AudioConfig(**{k: v for k, v in raw_audio.items() if k in audio_fields})

        raw_cond = dict(raw.pop("cond", {}))
        cond_fields = set(ConditioningConfig.__dataclass_fields__.keys())
        cond = ConditioningConfig(**{k: v for k, v in raw_cond.items() if k in cond_fields})

        valid_fields = set(cls.__dataclass_fields__.keys())
        filtered = {k: v for k, v in raw.items() if k in valid_fields}
        return cls(**filtered, audio=audio, cond=cond)


@dataclass(frozen=True)
class TrainConfig:
    """Training hyperparameters tuned for BF16 on RTX 3090 (24 GB) and RunPod H100 (80 GB)."""

    batch_size: int = 16
    grad_accum_steps: int = 2
    max_steps: int = 300_000
    lr: float = 3e-4
    min_lr: float = 1e-5
    warmup_steps: int = 2_000
    weight_decay: float = 1e-2
    grad_clip_norm: float = 1.0
    duration_loss_weight: float = 1.0
    prosody_loss_weight: float = 0.5
    prefix_inpaint_prob: float = 0.5
    prefix_min_frames: int = 48  # ~0.51 s
    prefix_max_frames: int = 234  # ~2.50 s
    max_audio_frames: int = 1800  # ~19.2 s
    ema_decay: float = 0.999
    log_every: int = 50
    val_every: int = 2_000
    save_every: int = 5_000
    num_workers: int = 4
    seed: int = 42
    precision: str = "bf16"  # "bf16" | "fp32"
