#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Action-selection policies for exploration and exploitation."""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np


def _flatten_1d(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim == 2 and arr.shape[0] == 1:
        return arr[0]
    if arr.ndim == 1:
        return arr
    raise ValueError(f"Expected 1D or (1, N) array, got shape {arr.shape}")


class Policy:
    """Base class representing an MDP policy."""

    def select_action(self, **kwargs) -> int:
        raise NotImplementedError("This method should be overridden.")

    def select_action_lazy(self, q_values_fn: Callable[[], np.ndarray]) -> int:
        """Select action, invoking ``q_values_fn()`` only when Q-values are needed.

        Avoids redundant CNN forward passes during burn-in and random
        epsilon-greedy exploration steps.
        """
        return self.select_action(q_values_fn())


class UniformRandomPolicy(Policy):
    """Chooses a discrete action with uniform random probability."""

    def __init__(self, num_actions: int, seed: Optional[int] = None) -> None:
        if num_actions < 1:
            raise ValueError("num_actions must be >= 1")
        self.num_actions = int(num_actions)
        self.rng = np.random.default_rng(seed)

    def select_action_lazy(self, q_values_fn: Callable[[], np.ndarray]) -> int:
        return int(self.rng.integers(0, self.num_actions))

    def select_action(self, q_values: Optional[np.ndarray] = None, **kwargs) -> int:
        """Return a uniform random action index."""
        return int(self.rng.integers(0, self.num_actions))

    def get_config(self) -> dict:
        return {"num_actions": self.num_actions}


class GreedyPolicy(Policy):
    """Always returns the best action according to Q-values."""

    def select_action(self, q_values: np.ndarray, **kwargs) -> int:
        q = _flatten_1d(q_values)
        return int(np.argmax(q))


class GreedyEpsilonPolicy(Policy):
    """Selects a random action with probability epsilon, else the greedy action."""

    def __init__(
        self,
        num_actions: int,
        epsilon: float = 0.05,
        seed: Optional[int] = None,
    ) -> None:
        if num_actions < 1:
            raise ValueError("num_actions must be >= 1")
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon must be in [0, 1]")
        self.num_actions = int(num_actions)
        self.epsilon = float(epsilon)
        self.rng = np.random.default_rng(seed)

    def select_action_lazy(self, q_values_fn: Callable[[], np.ndarray]) -> int:
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.num_actions))
        q = _flatten_1d(q_values_fn())
        if q.shape[0] != self.num_actions:
            raise ValueError(
                f"Expected {self.num_actions} Q-values, got {q.shape[0]}"
            )
        return int(np.argmax(q))

    def select_action(self, q_values: np.ndarray, **kwargs) -> int:
        q = _flatten_1d(q_values)
        if q.shape[0] != self.num_actions:
            raise ValueError(
                f"Expected {self.num_actions} Q-values, got {q.shape[0]}"
            )
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.num_actions))
        return int(np.argmax(q))


class LinearDecayGreedyEpsilonPolicy(Policy):
    """Epsilon-greedy policy whose epsilon decays linearly over num_steps."""

    def __init__(
        self,
        num_actions: int,
        start_value: float = 1.0,
        end_value: float = 0.1,
        num_steps: int = 1_000_000,
        seed: Optional[int] = None,
    ) -> None:
        if num_actions < 1:
            raise ValueError("num_actions must be >= 1")
        if num_steps < 1:
            raise ValueError("num_steps must be >= 1")
        self.num_actions = int(num_actions)
        self.start_value = float(start_value)
        self.end_value = float(end_value)
        self.num_steps = int(num_steps)
        self.rng = np.random.default_rng(seed)
        self.steps = 0

    @property
    def current_epsilon(self) -> float:
        frac = min(self.steps / self.num_steps, 1.0)
        return self.start_value + frac * (self.end_value - self.start_value)

    def _step_epsilon(self) -> float:
        eps = self.current_epsilon
        if self.steps < self.num_steps:
            self.steps += 1
        return eps

    def select_action_lazy(self, q_values_fn: Callable[[], np.ndarray]) -> int:
        eps = self._step_epsilon()
        if self.rng.random() < eps:
            return int(self.rng.integers(0, self.num_actions))
        q = _flatten_1d(q_values_fn())
        if q.shape[0] != self.num_actions:
            raise ValueError(
                f"Expected {self.num_actions} Q-values, got {q.shape[0]}"
            )
        return int(np.argmax(q))

    def select_action(self, q_values: np.ndarray, **kwargs) -> int:
        q = _flatten_1d(q_values)
        if q.shape[0] != self.num_actions:
            raise ValueError(
                f"Expected {self.num_actions} Q-values, got {q.shape[0]}"
            )
        eps = self._step_epsilon()
        if self.rng.random() < eps:
            return int(self.rng.integers(0, self.num_actions))
        return int(np.argmax(q))

    def reset(self) -> None:
        """Reset decay schedule back to start_value."""
        self.steps = 0


class SoftmaxPolicy(Policy):
    """Samples actions according to a categorical probability distribution."""

    def __init__(self, num_actions: int, seed: Optional[int] = None) -> None:
        if num_actions < 1:
            raise ValueError("num_actions must be >= 1")
        self.num_actions = int(num_actions)
        self.rng = np.random.default_rng(seed)

    def select_action(self, probs: np.ndarray, **kwargs) -> int:
        p = _flatten_1d(probs).astype(np.float64)
        if p.shape[0] != self.num_actions:
            raise ValueError(
                f"Expected {self.num_actions} probabilities, got {p.shape[0]}"
            )
        p = p / np.sum(p)
        return int(self.rng.choice(self.num_actions, p=p))


class BoltzmannQPolicy(Policy):
    """Boltzmann (softmax) Q-value exploration policy with temperature tau."""

    def __init__(
        self,
        num_actions: int,
        tau: float = 1.0,
        clip: tuple = (-500.0, 500.0),
        seed: Optional[int] = None,
    ) -> None:
        super().__init__()
        if num_actions < 1:
            raise ValueError("num_actions must be >= 1")
        if tau <= 0:
            raise ValueError("tau must be > 0")
        self.num_actions = int(num_actions)
        self.tau = float(tau)
        self.clip = clip
        self.rng = np.random.default_rng(seed)

    def select_action(self, q_values: np.ndarray, **kwargs) -> int:
        q = _flatten_1d(q_values).astype(np.float64)
        if q.shape[0] != self.num_actions:
            raise ValueError(
                f"Expected {self.num_actions} Q-values, got {q.shape[0]}"
            )
        scaled = np.clip((q - np.max(q)) / self.tau, self.clip[0], self.clip[1])
        exp_values = np.exp(scaled)
        probs = exp_values / np.sum(exp_values)
        return int(self.rng.choice(self.num_actions, p=probs))