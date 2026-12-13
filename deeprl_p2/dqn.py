#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Optimized DQN / Double DQN / Dueling DQN agent using TF2 @tf.function."""

from __future__ import annotations

import logging
import os
import time
from typing import Callable, Dict, List, Optional, Tuple

import keras
import numpy as np
import tensorflow as tf

from deeprl_p2.models import load_weights_compat
from deeprl_p2.objectives import mean_huber_loss
from deeprl_p2.utils import hard_target_update, soft_target_update

logger = logging.getLogger(__name__)


def _reset_env(env):
    """Support both Gymnasium (obs, info) and legacy Gym (obs) reset APIs."""
    result = env.reset()
    if isinstance(result, tuple) and len(result) == 2:
        return result[0]
    return result


def _step_env(env, action: int) -> Tuple[np.ndarray, float, bool, bool, dict]:
    """Support both Gymnasium 5-tuple and legacy Gym 4-tuple step APIs."""
    result = env.step(action)
    if len(result) == 5:
        obs, reward, terminated, truncated, info = result
        return obs, float(reward), bool(terminated), bool(truncated), info
    obs, reward, done, info = result
    return obs, float(reward), bool(done), False, info


class DQNAgent:
    """Deep Q-Network agent supporting DQN, Double DQN, Dueling DQN, and combinations.

    Key optimizations over the 2018 implementation:
      - Compiled ``@tf.function`` inference and training steps with ``GradientTape``
        and ``tf.gather`` (no one-hot action inputs or fragile layer indexing).
      - Direct ``uint8`` batch transfer into the compiled training step (4x less
        memory bandwidth and no intermediate float32 NumPy batch allocations).
      - Single-pass frame preprocessing shared between action selection and
        replay-memory storage.
      - Lazy Q-value evaluation that skips CNN inference during burn-in and
        epsilon-greedy random exploration steps.
      - Supports both hard (``target_update_freq >= 1``) and soft Polyak
        (``0 < target_update_freq < 1``) target network updates in-graph.
    """

    def __init__(
        self,
        q_network: keras.Model,
        preprocessor,
        memory,
        policy: Dict[str, object],
        gamma: float = 0.99,
        target_update_freq: float = 10_000,
        num_burn_in: int = 12_000,
        train_freq: int = 4,
        batch_size: int = 32,
        save_path: str = "model-weights",
        enable_double_dqn: bool = False,
        enable_dueling_network: bool = False,
        dueling_type: str = "avg",
        max_grad_norm: Optional[float] = 10.0,
        save_freq: int = 10_000,
        log_interval: int = 10,
        tensorboard_logdir: Optional[str] = None,
    ) -> None:
        self.enable_double_dqn = bool(enable_double_dqn)
        self.enable_dueling_network = bool(enable_dueling_network)
        self.dueling_type = dueling_type

        self.q_network = q_network
        self.target_network = keras.models.clone_model(q_network)
        # Ensure target network variables are built before copying weights.
        dummy = tf.zeros((1,) + tuple(q_network.input_shape[1:]), dtype=tf.float32)
        self.q_network(dummy, training=False)
        self.target_network(dummy, training=False)
        hard_target_update(self.target_network, self.q_network)

        self.preprocessor = preprocessor
        self.memory = memory
        self.policy = policy
        self.gamma = float(gamma)
        self.target_update_freq = float(target_update_freq)
        self.num_burn_in = int(num_burn_in)
        self.train_freq = int(train_freq)
        self.batch_size = int(batch_size)
        self.save_path = save_path
        self.max_grad_norm = max_grad_norm
        self.save_freq = int(save_freq)
        self.log_interval = int(log_interval)
        self.tensorboard_logdir = tensorboard_logdir

        self.num_steps = 0
        self.num_updates = 0
        self.mode = "init"

        self._optimizer: Optional[keras.optimizers.Optimizer] = None
        self._loss_func: Callable = mean_huber_loss
        self._compiled_predict = None
        self._compiled_train_step = None
        self._compiled_hard_update = None
        self._compiled_soft_update = None
        self._tb_writer = (
            tf.summary.create_file_writer(tensorboard_logdir)
            if tensorboard_logdir
            else None
        )

        self._build_tf_functions()

    @property
    def model_tag(self) -> str:
        if self.enable_double_dqn and self.enable_dueling_network:
            return f"dueling_double_dqn_{self.dueling_type}"
        if self.enable_dueling_network:
            return f"dueling_dqn_{self.dueling_type}"
        if self.enable_double_dqn:
            return "double_dqn"
        return "dqn"

    def _build_tf_functions(self) -> None:
        """Create @tf.function-compiled inference and target-update graphs."""
        q_net = self.q_network
        target_net = self.target_network

        @tf.function(reduce_retracing=True)
        def _predict_q(state_tensor: tf.Tensor) -> tf.Tensor:
            return q_net(state_tensor, training=False)

        @tf.function(reduce_retracing=True)
        def _hard_update() -> None:
            hard_target_update(target_net, q_net)

        @tf.function(reduce_retracing=True)
        def _soft_update(tau: tf.Tensor) -> None:
            soft_target_update(target_net, q_net, tau)

        self._compiled_predict = _predict_q
        self._compiled_hard_update = _hard_update
        self._compiled_soft_update = _soft_update

    def compile(
        self,
        optimizer: Optional[keras.optimizers.Optimizer] = None,
        loss_func: Callable = mean_huber_loss,
    ) -> None:
        """Configure optimizer, loss function, and compiled training step."""
        self._optimizer = optimizer or keras.optimizers.Adam(learning_rate=2.5e-4)
        self._loss_func = loss_func

        q_net = self.q_network
        target_net = self.target_network
        opt = self._optimizer
        gamma = tf.constant(self.gamma, dtype=tf.float32)
        double_dqn = self.enable_double_dqn
        max_grad_norm = self.max_grad_norm

        @tf.function(reduce_retracing=True)
        def _train_step(
            states_u8: tf.Tensor,
            actions: tf.Tensor,
            rewards: tf.Tensor,
            next_states_u8: tf.Tensor,
            terminals: tf.Tensor,
        ) -> tf.Tensor:
            inv_255 = tf.constant(1.0 / 255.0, dtype=tf.float32)
            states = tf.cast(states_u8, tf.float32) * inv_255
            next_states = tf.cast(next_states_u8, tf.float32) * inv_255

            target_next_q = target_net(next_states, training=False)
            if double_dqn:
                online_next_q = q_net(next_states, training=False)
                next_actions = tf.argmax(online_next_q, axis=1, output_type=tf.int32)
                max_next_q = tf.gather(target_next_q, next_actions, batch_dims=1)
            else:
                max_next_q = tf.reduce_max(target_next_q, axis=1)

            not_terminal = 1.0 - tf.cast(terminals, tf.float32)
            targets = rewards + gamma * not_terminal * max_next_q

            with tf.GradientTape() as tape:
                q_pred = q_net(states, training=True)
                action_q = tf.gather(q_pred, actions, batch_dims=1)
                loss = loss_func(targets, action_q)

            grads = tape.gradient(loss, q_net.trainable_variables)
            if max_grad_norm is not None:
                grads, _ = tf.clip_by_global_norm(grads, max_grad_norm)
            opt.apply_gradients(zip(grads, q_net.trainable_variables))
            return loss

        self._compiled_train_step = _train_step

    def load_weights(self, weights_path: str) -> str:
        """Load model weights (supports both Keras 3 and legacy 2018 .h5 files)."""
        fmt = load_weights_compat(self.q_network, weights_path)
        self.update_target_network()
        return fmt

    def save_weights(self, weights_path: str) -> str:
        """Save model weights in Keras 3 ``.weights.h5`` format."""
        if not weights_path.endswith(".weights.h5"):
            if weights_path.endswith(".h5"):
                weights_path = weights_path[:-3] + ".weights.h5"
            else:
                weights_path = weights_path + ".weights.h5"
        parent = os.path.dirname(weights_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self.q_network.save_weights(weights_path)
        return weights_path

    def update_target_network(self) -> None:
        """Hard-copy online weights into the target network."""
        self._compiled_hard_update()

    def calc_q_values(self, state: np.ndarray) -> np.ndarray:
        """Compute Q-values for a batched float32 state array."""
        q = self._compiled_predict(tf.convert_to_tensor(state, dtype=tf.float32))
        return q.numpy()

    def calc_target_q_values(self, state: np.ndarray) -> np.ndarray:
        """Compute target-network Q-values for a batched float32 state array."""
        q = self.target_network(
            tf.convert_to_tensor(state, dtype=tf.float32), training=False
        )
        return q.numpy()

    def select_action(self, state: np.ndarray, **kwargs) -> Tuple[int, np.ndarray]:
        """Preprocess ``state`` once, update frame history, and select an action.

        Returns
        -------
        action : int
            Selected discrete action.
        frame_u8 : np.ndarray
            Single preprocessed ``uint8`` frame ``(H, W)`` ready for ``ReplayMemory``.
        """
        frame_u8 = self.preprocessor.push_frame(state)
        policy = self.policy[self.mode]
        action = policy.select_action_lazy(
            lambda: self.calc_q_values(self.preprocessor.get_network_state())
        )
        return int(action), frame_u8

    def update_predict_network(self) -> Optional[float]:
        """Sample a minibatch from replay memory and run one compiled gradient step."""
        if self._compiled_train_step is None:
            raise RuntimeError("Agent must be compiled before training. Call agent.compile().")

        states, actions, rewards, new_states, is_terminals = self.memory.sample(
            self.batch_size
        )
        if states is None:
            return None

        loss_t = self._compiled_train_step(
            tf.convert_to_tensor(states, dtype=tf.uint8),
            tf.convert_to_tensor(actions, dtype=tf.int32),
            tf.convert_to_tensor(rewards, dtype=tf.float32),
            tf.convert_to_tensor(new_states, dtype=tf.uint8),
            tf.convert_to_tensor(is_terminals, dtype=tf.bool),
        )
        self.num_updates += 1

        if 0.0 < self.target_update_freq < 1.0:
            self._compiled_soft_update(
                tf.constant(self.target_update_freq, dtype=tf.float32)
            )
        elif self.num_updates % int(self.target_update_freq) == 0:
            logger.info(
                "Updating target network at step=%d, update=%d",
                self.num_steps,
                self.num_updates,
            )
            self.update_target_network()

        return float(loss_t.numpy())

    def fit(
        self,
        env,
        num_iterations: int,
        max_episode_length: Optional[int] = None,
    ) -> List[float]:
        """Train the agent for ``num_iterations`` gradient updates.

        Returns a list of per-episode raw (unclipped) total rewards.
        """
        if self._compiled_train_step is None:
            self.compile()

        logger.info(
            "Starting training (%s): burn_in=%d, updates=%d, batch_size=%d, train_freq=%d",
            self.model_tag,
            self.num_burn_in,
            num_iterations,
            self.batch_size,
            self.train_freq,
        )
        self.mode = "init"
        self.memory.clear()
        self.preprocessor.reset()
        self.num_steps = 0
        self.num_updates = 0

        num_episodes = 0
        episode_rewards: List[float] = []
        recent_losses: List[float] = []
        best_avg_reward = -float("inf")
        start_time = time.perf_counter()

        while self.num_updates < num_iterations:
            state = _reset_env(env)
            self.preprocessor.reset()
            num_episodes += 1
            t = 0
            raw_episode_reward = 0.0
            clipped_episode_reward = 0.0

            while self.num_updates < num_iterations:
                self.num_steps += 1
                t += 1

                action, frame_u8 = self.select_action(state)
                next_state, raw_reward, terminated, truncated, _ = _step_env(env, action)

                raw_episode_reward += raw_reward
                clipped_reward = self.preprocessor.process_reward(raw_reward)
                clipped_episode_reward += clipped_reward

                hit_limit = max_episode_length is not None and t >= max_episode_length
                episode_end = terminated or truncated or hit_limit

                self.memory.append(
                    frame_u8,
                    action,
                    clipped_reward,
                    is_terminal=terminated,
                    episode_end=episode_end,
                )

                if self.num_steps > self.num_burn_in:
                    if self.mode != "train":
                        logger.info(
                            "Finished burn-in (%d steps) in %.1fs; starting training.",
                            self.num_steps,
                            time.perf_counter() - start_time,
                        )
                        self.mode = "train"

                    if self.num_steps % self.train_freq == 0:
                        loss = self.update_predict_network()
                        if loss is not None:
                            recent_losses.append(loss)

                        if self.save_freq > 0 and self.num_updates % self.save_freq == 0:
                            ckpt_idx = self.num_updates // self.save_freq
                            ckpt_path = os.path.join(
                                self.save_path,
                                f"{self.model_tag}_weights_{ckpt_idx}.weights.h5",
                            )
                            saved = self.save_weights(ckpt_path)
                            logger.info(
                                "Saved checkpoint at %d updates -> %s",
                                self.num_updates,
                                saved,
                            )

                if episode_end:
                    break
                state = next_state

            episode_rewards.append(raw_episode_reward)

            if self._tb_writer is not None:
                with self._tb_writer.as_default():
                    tf.summary.scalar("episode/raw_reward", raw_episode_reward, step=self.num_steps)
                    tf.summary.scalar("episode/clipped_reward", clipped_episode_reward, step=self.num_steps)
                    tf.summary.scalar("episode/length", t, step=self.num_steps)
                    if recent_losses:
                        tf.summary.scalar("train/loss", float(np.mean(recent_losses)), step=self.num_steps)
                    train_policy = self.policy.get("train")
                    if hasattr(train_policy, "current_epsilon"):
                        tf.summary.scalar("train/epsilon", train_policy.current_epsilon, step=self.num_steps)

            window = episode_rewards[-20:]
            avg_reward = float(np.mean(window))
            if self.mode == "train" and len(window) >= 5 and avg_reward > best_avg_reward:
                best_avg_reward = avg_reward
                if self.save_path:
                    self.save_weights(
                        os.path.join(self.save_path, f"{self.model_tag}_best.weights.h5")
                    )

            if num_episodes == 1 or num_episodes % self.log_interval == 0 or self.num_updates >= num_iterations:
                elapsed = max(time.perf_counter() - start_time, 1e-6)
                fps = self.num_steps / elapsed
                mean_loss = float(np.mean(recent_losses)) if recent_losses else 0.0
                recent_losses.clear()
                eps_str = ""
                train_policy = self.policy.get("train")
                if hasattr(train_policy, "current_epsilon"):
                    eps_str = f", eps={train_policy.current_epsilon:.3f}"
                logger.info(
                    "Episode %d | len=%d | total_steps=%d (%.0f steps/s) | "
                    "reward=%.1f (avg20=%.1f) | loss=%.4f%s | updates=%d/%d",
                    num_episodes,
                    t,
                    self.num_steps,
                    fps,
                    raw_episode_reward,
                    avg_reward,
                    mean_loss,
                    eps_str,
                    self.num_updates,
                    num_iterations,
                )

        if self._tb_writer is not None:
            self._tb_writer.flush()
        return episode_rewards

    def evaluate(
        self,
        env,
        num_episodes: int,
        max_episode_length: Optional[int] = None,
    ) -> Tuple[float, float, float]:
        """Evaluate the agent greedily without updating network weights.

        Returns ``(mean_reward, std_reward, mean_episode_length)``.
        """
        prev_mode = self.mode
        self.mode = "test"
        total_length = 0
        rewards: List[float] = []

        try:
            for _ in range(num_episodes):
                state = _reset_env(env)
                self.preprocessor.reset()
                t = 0
                episode_reward = 0.0
                while True:
                    t += 1
                    action, _ = self.select_action(state)
                    next_state, reward, terminated, truncated, _ = _step_env(env, action)
                    episode_reward += reward
                    total_length += 1
                    if terminated or truncated or (
                        max_episode_length is not None and t >= max_episode_length
                    ):
                        break
                    state = next_state
                rewards.append(episode_reward)
        finally:
            self.mode = prev_mode

        return float(np.mean(rewards)), float(np.std(rewards)), total_length / max(num_episodes, 1)
