#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Q-network architectures and legacy Keras 2 .h5 checkpoint loader."""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import h5py
import keras
import numpy as np
import tensorflow as tf
from keras import layers

logger = logging.getLogger(__name__)


@keras.saving.register_keras_serializable(package="deeprl_p2")
class DuelingCombine(layers.Layer):
    """Combines value stream V(s) and advantage stream A(s, a) into Q(s, a).

    Expects input of shape ``(batch, num_actions + 1)`` where index 0 is V(s)
    and indices ``1:`` are A(s, a).
    """

    def __init__(self, dueling_type: str = "avg", **kwargs) -> None:
        super().__init__(**kwargs)
        if dueling_type not in ("avg", "max", "naive"):
            raise ValueError("dueling_type must be one of {'avg', 'max', 'naive'}")
        self.dueling_type = dueling_type

    def call(self, inputs):
        value = inputs[:, :1]
        advantage = inputs[:, 1:]
        if self.dueling_type == "avg":
            return value + (advantage - tf.reduce_mean(advantage, axis=1, keepdims=True))
        if self.dueling_type == "max":
            return value + (advantage - tf.reduce_max(advantage, axis=1, keepdims=True))
        return value + advantage

    def get_config(self) -> dict:
        config = super().get_config()
        config.update({"dueling_type": self.dueling_type})
        return config


def build_q_network(
    window: int,
    input_shape: Tuple[int, int],
    num_actions: int,
    dueling: bool = False,
    dueling_type: str = "avg",
    arch: str = "classic",
    data_format: str = "channels_last",
    name: Optional[str] = None,
) -> keras.Model:
    """Build a single-input Q-network mapping stacked frames to action Q-values.

    Parameters
    ----------
    window:
        Number of stacked frames (typically 4).
    input_shape:
        ``(height, width)`` of each preprocessed frame (typically ``(84, 84)``).
    num_actions:
        Number of discrete actions in the environment.
    dueling:
        If True, uses a Dueling DQN value + advantage head.
    dueling_type:
        One of ``'avg'``, ``'max'``, ``'naive'``.
    arch:
        ``'classic'`` (2-conv architecture from original repo; compatible with
        legacy 2018 ``.h5`` checkpoints) or ``'nature'`` (Mnih et al. 2015
        3-conv 32/64/64 + 512 FC architecture).
    data_format:
        ``'channels_last'`` (default, works on both CPU and GPU) or
        ``'channels_first'``.
    """
    if arch not in ("classic", "nature"):
        raise ValueError("arch must be 'classic' or 'nature'")
    if data_format not in ("channels_last", "channels_first"):
        raise ValueError("data_format must be 'channels_last' or 'channels_first'")

    h, w = int(input_shape[0]), int(input_shape[1])
    if data_format == "channels_last":
        obs_shape = (h, w, int(window))
    else:
        obs_shape = (int(window), h, w)

    model_name = name or (
        f"{'dueling_' if dueling else ''}q_network_{arch}"
    )

    input_state = keras.Input(shape=obs_shape, dtype="float32", name="input_state")

    if arch == "classic":
        x = layers.Conv2D(
            16,
            (8, 8),
            strides=(4, 4),
            padding="valid",
            activation="relu",
            data_format=data_format,
            kernel_initializer="glorot_uniform",
            name="conv1",
        )(input_state)
        x = layers.Conv2D(
            32,
            (4, 4),
            strides=(2, 2),
            padding="valid",
            activation="relu",
            data_format=data_format,
            kernel_initializer="glorot_uniform",
            name="conv2",
        )(x)
        x = layers.Flatten(name="flatten")(x)
        x = layers.Dense(
            256,
            activation="relu",
            kernel_initializer="glorot_uniform",
            name="fc1",
        )(x)
    else:
        # Mnih et al. (2015) Nature DQN architecture
        x = layers.Conv2D(
            32,
            (8, 8),
            strides=(4, 4),
            padding="valid",
            activation="relu",
            data_format=data_format,
            kernel_initializer="he_normal",
            name="conv1",
        )(input_state)
        x = layers.Conv2D(
            64,
            (4, 4),
            strides=(2, 2),
            padding="valid",
            activation="relu",
            data_format=data_format,
            kernel_initializer="he_normal",
            name="conv2",
        )(x)
        x = layers.Conv2D(
            64,
            (3, 3),
            strides=(1, 1),
            padding="valid",
            activation="relu",
            data_format=data_format,
            kernel_initializer="he_normal",
            name="conv3",
        )(x)
        x = layers.Flatten(name="flatten")(x)
        x = layers.Dense(
            512,
            activation="relu",
            kernel_initializer="he_normal",
            name="fc1",
        )(x)

    if dueling:
        raw_head = layers.Dense(
            num_actions + 1,
            activation="linear",
            kernel_initializer="glorot_uniform",
            name="dueling_head",
        )(x)
        q_values = DuelingCombine(dueling_type=dueling_type, name="q_values")(raw_head)
    else:
        q_values = layers.Dense(
            num_actions,
            activation=None,
            kernel_initializer="glorot_uniform",
            name="q_values",
        )(x)

    return keras.Model(inputs=input_state, outputs=q_values, name=model_name)


def _is_legacy_keras2_h5(weights_path: str) -> bool:
    """Detect whether an HDF5 weights file is from the legacy 2018 Keras 2 layout."""
    try:
        with h5py.File(weights_path, "r") as f:
            keras_ver = f.attrs.get("keras_version")
            if isinstance(keras_ver, bytes):
                keras_ver = keras_ver.decode("utf-8", errors="ignore")
            if isinstance(keras_ver, str) and keras_ver.startswith("2."):
                return True
            if "conv2d_1" in f and "dense_1" in f:
                return True
    except OSError:
        return False
    return False


def _read_legacy_layer_weights(group: h5py.Group) -> Tuple[np.ndarray, np.ndarray]:
    """Extract (kernel, bias) arrays from a legacy Keras 2 HDF5 layer group."""
    kernel = None
    bias = None

    def _collect(name: str, obj) -> None:
        nonlocal kernel, bias
        if isinstance(obj, h5py.Dataset):
            if "kernel" in name:
                kernel = np.asarray(obj, dtype=np.float32)
            elif "bias" in name:
                bias = np.asarray(obj, dtype=np.float32)

    group.visititems(_collect)
    if kernel is None or bias is None:
        raise ValueError(f"Could not locate kernel/bias datasets in group '{group.name}'")
    return kernel, bias


def load_weights_compat(model: keras.Model, weights_path: str) -> str:
    """Load either modern Keras 3 weights or legacy 2018 Keras 2 ``.h5`` weights.

    When loading a legacy 2018 ``channels_first`` checkpoint into a modern
    ``channels_last`` model, the first Dense layer's input rows are
    automatically permuted from ``(C, H, W)`` flatten order to ``(H, W, C)``
    flatten order, preserving exact numerical equivalence.

    Returns
    -------
    str
        ``'legacy_keras2_h5'`` or ``'keras3'`` indicating which format was loaded.
    """
    if not _is_legacy_keras2_h5(weights_path):
        model.load_weights(weights_path)
        return "keras3"

    logger.info("Detected legacy Keras 2 HDF5 checkpoint: %s", weights_path)
    with h5py.File(weights_path, "r") as f:
        conv1_w, conv1_b = _read_legacy_layer_weights(f["conv2d_1"])
        conv2_w, conv2_b = _read_legacy_layer_weights(f["conv2d_2"])
        fc1_w, fc1_b = _read_legacy_layer_weights(f["dense_1"])
        out_w, out_b = _read_legacy_layer_weights(f["dense_2"])

    conv1_layer = model.get_layer("conv1")
    conv2_layer = model.get_layer("conv2")
    fc1_layer = model.get_layer("fc1")
    out_layer = (
        model.get_layer("dueling_head")
        if any(l.name == "dueling_head" for l in model.layers)
        else model.get_layer("q_values")
    )

    if out_layer.get_weights()[0].shape != out_w.shape:
        raise ValueError(
            f"Checkpoint output shape {out_w.shape} does not match model output "
            f"layer '{out_layer.name}' shape {out_layer.get_weights()[0].shape}. "
            "Check --modeltype (dqn vs dueling_dqn) and environment action count."
        )

    # Convert fc1 kernel from channels_first (C, H, W) flatten order to
    # channels_last (H, W, C) flatten order when the target model is NHWC.
    if getattr(conv2_layer, "data_format", "channels_last") == "channels_last":
        conv2_out_shape = conv2_layer.output.shape  # (None, H, W, C)
        h, w, c = int(conv2_out_shape[1]), int(conv2_out_shape[2]), int(conv2_out_shape[3])
        if c * h * w != fc1_w.shape[0]:
            raise ValueError(
                f"Expected legacy fc1 input size {c * h * w}, got {fc1_w.shape[0]}"
            )
        fc1_w = (
            fc1_w.reshape(c, h, w, fc1_w.shape[1])
            .transpose(1, 2, 0, 3)
            .reshape(h * w * c, fc1_w.shape[1])
        )

    conv1_layer.set_weights([conv1_w, conv1_b])
    conv2_layer.set_weights([conv2_w, conv2_b])
    fc1_layer.set_weights([fc1_w, fc1_b])
    out_layer.set_weights([out_w, out_b])
    return "legacy_keras2_h5"
