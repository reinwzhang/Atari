#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Utility functions for seeding, device setup, target updates, and serialization."""

from __future__ import annotations

import logging
import os
import pickle
import random
from typing import Any, Optional

import numpy as np
import tensorflow as tf

logger = logging.getLogger(__name__)

# Maps legacy OpenAI Gym v0/v4 Atari IDs to modern Gymnasium ALE v5 IDs.
LEGACY_ENV_ALIASES = {
    "SpaceInvaders-v0": "ALE/SpaceInvaders-v5",
    "SpaceInvaders-v4": "ALE/SpaceInvaders-v5",
    "Breakout-v0": "ALE/Breakout-v5",
    "Breakout-v4": "ALE/Breakout-v5",
    "Pong-v0": "ALE/Pong-v5",
    "Pong-v4": "ALE/Pong-v5",
    "Enduro-v0": "ALE/Enduro-v5",
    "Seaquest-v0": "ALE/Seaquest-v5",
    "BeamRider-v0": "ALE/BeamRider-v5",
    "Qbert-v0": "ALE/Qbert-v5",
}


def resolve_env_name(env_name: str) -> str:
    """Resolve legacy Gym Atari environment names to modern Gymnasium ALE IDs."""
    if env_name in LEGACY_ENV_ALIASES:
        resolved = LEGACY_ENV_ALIASES[env_name]
        logger.info("Mapped legacy env '%s' -> '%s'", env_name, resolved)
        return resolved
    return env_name


def set_global_seed(seed: Optional[int]) -> None:
    """Seed Python, NumPy, and TensorFlow RNGs for reproducibility."""
    if seed is None:
        return
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def configure_device(gpu_id: Optional[str] = None) -> None:
    """Configure TensorFlow GPU memory growth without forcing a GPU when absent."""
    if gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass


def hard_target_update(target_model, source_model) -> None:
    """Copy weights directly from source_model to target_model in-graph."""
    for target_var, source_var in zip(target_model.variables, source_model.variables):
        target_var.assign(source_var)


def soft_target_update(target_model, source_model, tau: float) -> None:
    """Polyak-average target weights: target <- tau * source + (1 - tau) * target."""
    tau_t = tf.cast(tau, tf.float32)
    one_minus_tau = tf.cast(1.0 - tau, tf.float32)
    for target_var, source_var in zip(target_model.variables, source_model.variables):
        target_var.assign(tau_t * source_var + one_minus_tau * target_var)


def get_hard_target_model_updates(target, source) -> None:
    """Backwards-compatible alias for hard_target_update."""
    hard_target_update(target, source)


def load_pk(path: str) -> Any:
    with open(path, "rb") as fin:
        return pickle.load(fin)


def save_as_pk(data: Any, filename: str) -> None:
    with open(filename, "wb") as fout:
        pickle.dump(data, fout, protocol=pickle.HIGHEST_PROTOCOL)
