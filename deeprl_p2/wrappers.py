#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Standard Atari Gymnasium environment wrappers and factory."""

from __future__ import annotations

from typing import Optional

import ale_py
import gymnasium as gym
import numpy as np

from deeprl_p2.utils import resolve_env_name

gym.register_envs(ale_py)


class NoopResetEnv(gym.Wrapper):
    """Sample initial states by taking a random number of NOOP actions on reset."""

    def __init__(self, env: gym.Env, noop_max: int = 30) -> None:
        super().__init__(env)
        self.noop_max = int(noop_max)
        self.noop_action = 0
        meanings = env.unwrapped.get_action_meanings() if hasattr(env.unwrapped, "get_action_meanings") else []
        if meanings and meanings[0] != "NOOP":
            raise ValueError(f"Expected action 0 to be NOOP, got {meanings[0]}")

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        noops = int(self.unwrapped.np_random.integers(1, self.noop_max + 1))
        for _ in range(noops):
            obs, _, terminated, truncated, info = self.env.step(self.noop_action)
            if terminated or truncated:
                obs, info = self.env.reset(**kwargs)
        return obs, info


class FireResetEnv(gym.Wrapper):
    """Take FIRE action on reset for games (e.g. Breakout) that require it to start."""

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        meanings = env.unwrapped.get_action_meanings() if hasattr(env.unwrapped, "get_action_meanings") else []
        self._has_fire = len(meanings) >= 3 and meanings[1] == "FIRE"

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        if self._has_fire:
            obs, _, terminated, truncated, info = self.env.step(1)
            if terminated or truncated:
                obs, info = self.env.reset(**kwargs)
            obs, _, terminated, truncated, info = self.env.step(2)
            if terminated or truncated:
                obs, info = self.env.reset(**kwargs)
        return obs, info


class EpisodicLifeEnv(gym.Wrapper):
    """Treat loss of a life as terminal for value bootstrapping, resetting only on real game over."""

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self.lives = 0
        self.was_real_done = True

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.was_real_done = terminated or truncated
        lives = self.env.unwrapped.ale.lives() if hasattr(self.env.unwrapped, "ale") else 0
        if 0 < lives < self.lives:
            terminated = True
        self.lives = lives
        return obs, reward, terminated, truncated, info

    def reset(self, **kwargs):
        if self.was_real_done:
            obs, info = self.env.reset(**kwargs)
        else:
            obs, _, terminated, truncated, info = self.env.step(0)
            if terminated or truncated:
                obs, info = self.env.reset(**kwargs)
        self.lives = self.env.unwrapped.ale.lives() if hasattr(self.env.unwrapped, "ale") else 0
        return obs, info


class MaxAndSkipEnv(gym.Wrapper):
    """Repeat action for ``skip`` frames and return pixelwise max over the last 2 frames."""

    def __init__(self, env: gym.Env, skip: int = 4) -> None:
        super().__init__(env)
        self._skip = int(skip)

    def step(self, action):
        total_reward = 0.0
        terminated = False
        truncated = False
        info = {}
        last_obs = None
        prev_obs = None
        for _ in range(self._skip):
            obs, reward, terminated, truncated, info = self.env.step(action)
            prev_obs = last_obs
            last_obs = obs
            total_reward += float(reward)
            if terminated or truncated:
                break
        if prev_obs is not None:
            max_frame = np.maximum(prev_obs, last_obs)
        else:
            max_frame = last_obs
        return max_frame, total_reward, terminated, truncated, info


def make_atari_env(
    env_name: str,
    seed: Optional[int] = None,
    render_mode: Optional[str] = None,
    record_video_dir: Optional[str] = None,
    noop_max: int = 0,
    episodic_life: bool = False,
    fire_reset: bool = False,
    frame_skip: Optional[int] = None,
) -> gym.Env:
    """Create a Gymnasium Atari environment with optional DQN training wrappers."""
    resolved = resolve_env_name(env_name)
    make_kwargs = {}
    if render_mode is not None:
        make_kwargs["render_mode"] = render_mode
    elif record_video_dir is not None:
        make_kwargs["render_mode"] = "rgb_array"

    if frame_skip is not None and frame_skip > 1:
        # Disable ALE internal frameskip so MaxAndSkipEnv handles skip + max pooling
        make_kwargs["frameskip"] = 1

    env = gym.make(resolved, **make_kwargs)

    if record_video_dir is not None:
        env = gym.wrappers.RecordVideo(
            env,
            video_folder=record_video_dir,
            episode_trigger=lambda ep: True,
            disable_logger=True,
        )

    if noop_max > 0:
        env = NoopResetEnv(env, noop_max=noop_max)
    if frame_skip is not None and frame_skip > 1:
        env = MaxAndSkipEnv(env, skip=frame_skip)
    if episodic_life:
        env = EpisodicLifeEnv(env)
    if fire_reset:
        env = FireResetEnv(env)

    if seed is not None:
        env.reset(seed=seed)
        env.action_space.seed(seed)

    return env
