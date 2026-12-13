#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Core RL interfaces and memory-efficient, episode-safe ReplayMemory."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class Sample:
    """Represents a single RL transition tuple (s, a, r, s', terminal)."""

    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    is_terminal: bool


class Preprocessor:
    """Base class for state/reward preprocessors.

    Preprocessors may maintain internal state (such as frame history or
    frame-maxing buffers for Atari flicker removal).
    """

    def process_state_for_network(self, state: np.ndarray) -> np.ndarray:
        """Preprocess state into network input format (float32)."""
        return state

    def process_state_for_memory(self, state: np.ndarray) -> np.ndarray:
        """Preprocess state into compact memory format (uint8)."""
        return state

    def process_batch(
        self, states: np.ndarray, new_states: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Convert a batch of stored states to network input format."""
        return states, new_states

    def process_reward(self, reward: float) -> float:
        """Clip or scale scalar reward."""
        return reward

    def reset(self) -> None:
        """Reset any episode-specific internal state."""
        pass


class ReplayMemory:
    """Memory-efficient circular experience replay buffer for stacked frames.

    Stores individual grayscale frames once as ``uint8`` and reconstructs
    ``window_length``-frame stacks on demand during sampling, saving ~4x RAM
    compared to storing stacked states. Uses ``np.zeros`` allocation so OS
    virtual pages are only committed as frames are written.

    Also respects episode boundaries: if a terminal transition falls inside a
    sampled frame window, earlier frames from the previous episode are replaced
    with the first frame of the current episode (matching ``PreprocessorSequence``).
    """

    def __init__(
        self,
        max_size: int,
        window_length: int = 4,
        frame_shape: Tuple[int, int] = (84, 84),
        data_format: str = "channels_last",
        seed: Optional[int] = None,
    ) -> None:
        if max_size < 2:
            raise ValueError("max_size must be at least 2")
        if window_length < 1:
            raise ValueError("window_length must be at least 1")
        if data_format not in ("channels_last", "channels_first"):
            raise ValueError("data_format must be 'channels_last' or 'channels_first'")

        self.max_size = int(max_size)
        self.window_length = int(window_length)
        self.frame_shape = (int(frame_shape[0]), int(frame_shape[1]))
        self.psize = self.frame_shape[0]
        self.data_format = data_format
        self.rng = np.random.default_rng(seed)

        # Allocate with np.zeros so unused pages remain uncommitted in RSS.
        self.states = np.zeros((self.max_size, *self.frame_shape), dtype=np.uint8)
        self.actions = np.zeros(self.max_size, dtype=np.int32)
        self.rewards = np.zeros(self.max_size, dtype=np.float32)
        self.terminals = np.zeros(self.max_size, dtype=bool)
        # Tracks whether the transition ended an episode (terminated OR truncated)
        # for frame-stacking boundary resets, distinct from MDP termination used
        # for Bellman bootstrapping.
        self.episode_ends = np.zeros(self.max_size, dtype=bool)

        self.ptr = 0
        self.size = 0
        self._offsets = np.arange(-(self.window_length - 1), 2, dtype=np.int64)

    def __len__(self) -> int:
        return self.size

    def append(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        is_terminal: bool,
        episode_end: Optional[bool] = None,
    ) -> None:
        """Store a single frame transition at the current ring-buffer pointer."""
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.terminals[self.ptr] = bool(is_terminal)
        self.episode_ends[self.ptr] = (
            bool(is_terminal) if episode_end is None else bool(episode_end)
        )

        self.ptr = (self.ptr + 1) % self.max_size
        if self.size < self.max_size:
            self.size += 1

    def _valid_index_count(self) -> int:
        """Number of transitions with a valid next_state in the buffer."""
        if self.size <= 1:
            return 0
        # Exclude the most recently written slot (ptr - 1) because its successor
        # slot has not been written yet (or holds the oldest frame when full).
        return self.size - 1

    def sample(
        self,
        batch_size: int,
        indexes: Optional[np.ndarray] = None,
    ) -> Tuple[
        Optional[np.ndarray],
        Optional[np.ndarray],
        Optional[np.ndarray],
        Optional[np.ndarray],
        Optional[np.ndarray],
    ]:
        """Sample a minibatch of (states, actions, rewards, next_states, terminals).

        Parameters
        ----------
        batch_size:
            Number of transitions to sample.
        indexes:
            Optional explicit logical offsets in ``[0, valid_count)`` relative
            to the oldest entry in the buffer.
        """
        valid_count = self._valid_index_count()
        if valid_count <= 0:
            return None, None, None, None, None

        # Logical start of the oldest stored frame in the ring buffer.
        oldest = self.ptr if self.size == self.max_size else 0

        if indexes is not None:
            rel_indices = np.asarray(indexes, dtype=np.int64)
            if np.any((rel_indices < 0) | (rel_indices >= valid_count)):
                raise IndexError(
                    f"indexes must be in [0, {valid_count}), got range "
                    f"[{rel_indices.min()}, {rel_indices.max()}]"
                )
        elif valid_count < batch_size:
            rel_indices = np.arange(0, valid_count, dtype=np.int64)
        else:
            rel_indices = self.rng.integers(0, valid_count, size=batch_size, dtype=np.int64)

        # Compute logical offsets for window_length + 1 consecutive frames:
        # [t - (W-1), ..., t, t + 1]. Clamp offsets < 0 to 0 (repeats earliest
        # stored frame) so indices never wrap into unwritten or future slots.
        rel_window = np.maximum(rel_indices[:, None] + self._offsets[None, :], 0)
        buf_window = (oldest + rel_window) % self.max_size

        # Single vectorized gather for both current and next stacked frames.
        # Shape: (B, W + 1, H, W_img)
        frames = self.states[buf_window]

        # Handle episode boundaries inside the history window [0 .. W-2].
        # If frame k < W-1 ended an episode, all frames <= k came from an older
        # episode; fill them with frame k+1 (the first frame of the current episode).
        w = self.window_length
        if w > 1:
            hist_ends = self.episode_ends[buf_window[:, : w - 1]]
            if np.any(hist_ends):
                rows_with_boundary = np.flatnonzero(np.any(hist_ends, axis=1))
                for r in rows_with_boundary:
                    # Last episode boundary in [0 .. W-2]
                    last_end = int(np.flatnonzero(hist_ends[r])[-1])
                    first_valid = last_end + 1
                    frames[r, :first_valid] = frames[r, first_valid]

        current_buf_indices = buf_window[:, w - 1]
        actions = self.actions[current_buf_indices]
        rewards = self.rewards[current_buf_indices]
        terminals = self.terminals[current_buf_indices]

        if self.data_format == "channels_last":
            # (B, W + 1, H, W_img) -> (B, H, W_img, W + 1)
            frames_nhwc = np.moveaxis(frames, 1, -1)
            state_batch = np.ascontiguousarray(frames_nhwc[..., :w])
            next_state_batch = np.ascontiguousarray(frames_nhwc[..., 1:])
        else:
            state_batch = np.ascontiguousarray(frames[:, :w])
            next_state_batch = np.ascontiguousarray(frames[:, 1:])

        return state_batch, actions, rewards, next_state_batch, terminals

    def clear(self) -> None:
        """Reset buffer pointers without reallocating arrays."""
        self.ptr = 0
        self.size = 0