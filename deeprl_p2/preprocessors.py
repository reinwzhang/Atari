#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fast Atari frame preprocessing and frame-stacking preprocessors."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from PIL import Image

from deeprl_p2.core import Preprocessor


class AtariPreprocessor(Preprocessor):
    """Converts RGB Atari observations to cropped grayscale frames.

    Preserves aspect ratio by scaling the shorter side to ``new_size[0]`` and
    center-cropping to ``new_size``, matching the original 2018 preprocessing
    pipeline so legacy checkpoints remain compatible.

    Optionally takes the pixelwise maximum over the last two raw frames
    (``max_over_frames=True``) to eliminate Atari sprite flickering.
    """

    def __init__(
        self,
        new_size: Tuple[int, int] = (84, 84),
        max_over_frames: bool = False,
    ) -> None:
        self.scale = (int(new_size[0]), int(new_size[1]))
        self.max_over_frames = bool(max_over_frames)
        self._prev_raw_frame: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._prev_raw_frame = None

    def crop_image(self, image: Image.Image, new_height: int, new_width: int) -> Image.Image:
        width, height = image.size
        left = (width - new_width) // 2
        top = (height - new_height) // 2
        right = left + new_width
        bottom = top + new_height
        return image.crop((left, top, right, bottom))

    def _preprocess_uint8(self, state: np.ndarray) -> np.ndarray:
        """Convert raw RGB or grayscale frame into cropped uint8 (H, W) array."""
        if self.max_over_frames:
            if self._prev_raw_frame is not None and self._prev_raw_frame.shape == state.shape:
                frame = np.maximum(state, self._prev_raw_frame)
            else:
                frame = state
            self._prev_raw_frame = state
        else:
            frame = state

        if frame.ndim == 3 and frame.shape[2] == 3:
            img = Image.fromarray(frame, mode="RGB").convert(mode="L")
        elif frame.ndim == 2:
            img = Image.fromarray(frame, mode="L")
        else:
            img = Image.fromarray(frame).convert(mode="L")

        width, height = img.size
        if width != self.scale[1] or height != self.scale[0]:
            short_side = min(width, height)
            long_side = max(width, height)
            long_scale = int(long_side * float(self.scale[0]) / short_side)
            if width <= height:
                resize_dims = (self.scale[0], long_scale)
            else:
                resize_dims = (long_scale, self.scale[0])
            img = img.resize(resize_dims, resample=Image.Resampling.BILINEAR)
            img = self.crop_image(img, self.scale[0], self.scale[1])

        return np.asarray(img, dtype=np.uint8)

    def process_state_for_memory(self, state: np.ndarray) -> np.ndarray:
        """Scale, convert to grayscale, and return as uint8 (H, W)."""
        return self._preprocess_uint8(state)

    def process_state_for_network(self, state: np.ndarray) -> np.ndarray:
        """Scale, convert to grayscale, and return normalized float32 (H, W)."""
        return self._preprocess_uint8(state).astype(np.float32) * (1.0 / 255.0)

    def process_batch(
        self, states: np.ndarray, new_states: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Convert uint8 state batches from replay memory to normalized float32."""
        scale = np.float32(1.0 / 255.0)
        preprocessed_states = states.astype(np.float32) * scale
        preprocessed_new_states = new_states.astype(np.float32) * scale
        return preprocessed_states, preprocessed_new_states

    def process_reward(self, reward: float) -> float:
        """Clip reward to {-1.0, 0.0, 1.0}."""
        if reward > 0:
            return 1.0
        if reward < 0:
            return -1.0
        return 0.0


class PreprocessorSequence(Preprocessor):
    """Combines Atari frame preprocessing with fixed-length frame stacking.

    Maintains a preallocated ``uint8`` history buffer so each raw frame is
    resized and converted to grayscale only ONCE per step (serving both action
    selection and replay-memory storage).
    """

    def __init__(
        self,
        history_length: int,
        new_size: Tuple[int, int],
        num_actions: int,
        data_format: str = "channels_last",
        max_over_frames: bool = False,
    ) -> None:
        if data_format not in ("channels_last", "channels_first"):
            raise ValueError("data_format must be 'channels_last' or 'channels_first'")

        self.atari = AtariPreprocessor(new_size, max_over_frames=max_over_frames)
        self.history_length = int(history_length)
        self.new_size = (int(new_size[0]), int(new_size[1]))
        self.num_actions = int(num_actions)
        self.data_format = data_format

        if self.data_format == "channels_last":
            self._buffer = np.zeros(
                (self.new_size[0], self.new_size[1], self.history_length),
                dtype=np.uint8,
            )
        else:
            self._buffer = np.zeros(
                (self.history_length, self.new_size[0], self.new_size[1]),
                dtype=np.uint8,
            )
        self._initialized = False

    def push_frame(self, raw_state: np.ndarray) -> np.ndarray:
        """Preprocess a raw frame once, append it to history, and return uint8 frame.

        Returns the single preprocessed ``uint8`` frame ``(H, W)`` suitable for
        storing directly in ``ReplayMemory`` without redoing PIL conversion.
        """
        frame_u8 = self.atari.process_state_for_memory(raw_state)
        if not self._initialized:
            if self.data_format == "channels_last":
                self._buffer[...] = frame_u8[..., None]
            else:
                self._buffer[...] = frame_u8[None, ...]
            self._initialized = True
        else:
            if self.data_format == "channels_last":
                self._buffer[..., :-1] = self._buffer[..., 1:]
                self._buffer[..., -1] = frame_u8
            else:
                self._buffer[:-1] = self._buffer[1:]
                self._buffer[-1] = frame_u8
        return frame_u8

    def get_network_state(self) -> np.ndarray:
        """Return current stacked history as a batched float32 tensor in [0, 1]."""
        return (self._buffer.astype(np.float32) * np.float32(1.0 / 255.0))[None, ...]

    def process_state_for_network(self, state: np.ndarray) -> np.ndarray:
        """Push a raw frame into history and return batched float32 state."""
        self.push_frame(state)
        return self.get_network_state()

    def process_batch(
        self, states: np.ndarray, new_states: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        return self.atari.process_batch(states, new_states)

    def process_state_for_memory(self, state: np.ndarray) -> np.ndarray:
        return self.atari.process_state_for_memory(state)

    def process_reward(self, reward: float) -> float:
        return self.atari.process_reward(reward)

    def process_action(self, actions: np.ndarray) -> np.ndarray:
        one_hot = np.zeros((len(actions), self.num_actions), dtype=np.float32)
        one_hot[np.arange(len(actions), dtype=np.intp), actions] = 1.0
        return one_hot

    def reset(self) -> None:
        self._buffer.fill(0)
        self._initialized = False
        self.atari.reset()
