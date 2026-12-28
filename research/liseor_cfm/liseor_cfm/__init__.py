"""Liseor-CFM v1: Two-track phoneme-duration + OT-CFM expressive audiobook synthesizer."""

from .config import (
    AudioConfig,
    ConditioningConfig,
    EMOTION_AXES,
    IDIOLECT_DIM,
    ModelConfig,
    TrainConfig,
    VOCAL_MODE_AXES,
)
from .phonemes import FrenchG2P, LexicalDirector, PhonemeVocab

__all__ = [
    "AudioConfig",
    "ConditioningConfig",
    "EMOTION_AXES",
    "IDIOLECT_DIM",
    "ModelConfig",
    "TrainConfig",
    "VOCAL_MODE_AXES",
    "FrenchG2P",
    "LexicalDirector",
    "PhonemeVocab",
]
