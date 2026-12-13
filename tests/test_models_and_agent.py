"""Tests for Q-networks, legacy 2018 .h5 weight equivalence, losses, and DQNAgent."""

import os
import tempfile

import h5py
import keras
import numpy as np
import pytest
import tensorflow as tf

from deeprl_p2.core import ReplayMemory
from deeprl_p2.dqn import DQNAgent
from deeprl_p2.models import build_q_network, load_weights_compat
from deeprl_p2.objectives import huber_loss, mean_huber_loss, pseudo_huber_loss
from deeprl_p2.policy import (
    GreedyPolicy,
    LinearDecayGreedyEpsilonPolicy,
    UniformRandomPolicy,
)
from deeprl_p2.preprocessors import PreprocessorSequence
from deeprl_p2.wrappers import make_atari_env

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEGACY_DQN_PATH = os.path.join(
    REPO_ROOT, "model-weights", "SpaceInvaders-dqn-run1", "model_weights_62.h5"
)
LEGACY_DUELING_PATH = os.path.join(
    REPO_ROOT, "model-weights", "SpaceInvaders-dueling-run2", "model_weights_200.h5"
)


def _numpy_conv2d_nchw(x_nchw: np.ndarray, kernel_hwio: np.ndarray, bias: np.ndarray, stride: int) -> np.ndarray:
    """Reference pure-NumPy NCHW valid Conv2D + ReLU for exact legacy verification."""
    n, c_in, h, w = x_nchw.shape
    kh, kw, kc, c_out = kernel_hwio.shape
    assert c_in == kc
    oh = (h - kh) // stride + 1
    ow = (w - kw) // stride + 1
    out = np.zeros((n, c_out, oh, ow), dtype=np.float32)
    # Transpose kernel to (c_out, c_in, kh, kw)
    k_oihw = np.transpose(kernel_hwio, (3, 2, 0, 1))
    for i in range(oh):
        for j in range(ow):
            patch = x_nchw[:, :, i * stride : i * stride + kh, j * stride : j * stride + kw]
            out[:, :, i, j] = np.tensordot(patch, k_oihw, axes=([1, 2, 3], [1, 2, 3])) + bias
    return np.maximum(out, 0.0)


def _reference_legacy_forward(h5_path: str, x_nchw: np.ndarray, dueling_type: str = None) -> np.ndarray:
    """Compute exact 2018 Keras 2 NCHW Q-values directly from the raw HDF5 tensors."""
    with h5py.File(h5_path, "r") as f:
        c1_w = np.asarray(f["conv2d_1/q_network/conv1/conv2d_1/kernel:0"], dtype=np.float32)
        c1_b = np.asarray(f["conv2d_1/q_network/conv1/conv2d_1/bias:0"], dtype=np.float32)
        c2_w = np.asarray(f["conv2d_2/q_network/conv2/conv2d_2/kernel:0"], dtype=np.float32)
        c2_b = np.asarray(f["conv2d_2/q_network/conv2/conv2d_2/bias:0"], dtype=np.float32)
        d1_w = np.asarray(f["dense_1/q_network/fc/dense_1/kernel:0"], dtype=np.float32)
        d1_b = np.asarray(f["dense_1/q_network/fc/dense_1/bias:0"], dtype=np.float32)
        d2_w = np.asarray(f["dense_2/q_network/output/dense_2/kernel:0"], dtype=np.float32)
        d2_b = np.asarray(f["dense_2/q_network/output/dense_2/bias:0"], dtype=np.float32)

    h1 = _numpy_conv2d_nchw(x_nchw, c1_w, c1_b, stride=4)
    h2 = _numpy_conv2d_nchw(h1, c2_w, c2_b, stride=2)
    flat = h2.reshape(x_nchw.shape[0], -1)
    fc1 = np.maximum(flat @ d1_w + d1_b, 0.0)
    out = fc1 @ d2_w + d2_b
    if dueling_type == "avg":
        v = out[:, :1]
        a = out[:, 1:]
        return v + a - np.mean(a, axis=1, keepdims=True)
    return out


class TestLegacyCheckpointCompatibility:
    @pytest.mark.skipif(not os.path.isfile(LEGACY_DQN_PATH), reason="Legacy DQN weights not present")
    def test_legacy_dqn_h5_exact_numerical_equivalence(self):
        rng = np.random.default_rng(123)
        x_nhwc = rng.uniform(0.0, 1.0, size=(2, 84, 84, 4)).astype(np.float32)
        x_nchw = np.transpose(x_nhwc, (0, 3, 1, 2))

        expected_q = _reference_legacy_forward(LEGACY_DQN_PATH, x_nchw, dueling_type=None)

        model = build_q_network(4, (84, 84), num_actions=6, dueling=False, arch="classic")
        fmt = load_weights_compat(model, LEGACY_DQN_PATH)
        assert fmt == "legacy_keras2_h5"

        actual_q = model(x_nhwc, training=False).numpy()
        np.testing.assert_allclose(actual_q, expected_q, rtol=1e-5, atol=1e-5)

    @pytest.mark.skipif(not os.path.isfile(LEGACY_DUELING_PATH), reason="Legacy Dueling weights not present")
    def test_legacy_dueling_h5_exact_numerical_equivalence(self):
        rng = np.random.default_rng(456)
        x_nhwc = rng.uniform(0.0, 1.0, size=(2, 84, 84, 4)).astype(np.float32)
        x_nchw = np.transpose(x_nhwc, (0, 3, 1, 2))

        expected_q = _reference_legacy_forward(LEGACY_DUELING_PATH, x_nchw, dueling_type="avg")

        model = build_q_network(
            4, (84, 84), num_actions=6, dueling=True, dueling_type="avg", arch="classic"
        )
        fmt = load_weights_compat(model, LEGACY_DUELING_PATH)
        assert fmt == "legacy_keras2_h5"

        actual_q = model(x_nhwc, training=False).numpy()
        np.testing.assert_allclose(actual_q, expected_q, rtol=1e-5, atol=1e-5)


class TestObjectivesAndModels:
    def test_huber_loss_exact_values(self):
        y_true = tf.constant([0.0, 0.0, 0.0], dtype=tf.float32)
        y_pred = tf.constant([0.5, 1.0, 3.0], dtype=tf.float32)
        losses = huber_loss(y_true, y_pred, max_grad=1.0).numpy()
        # 0.5*0.5^2 = 0.125; 0.5*1.0^2 = 0.5; 1.0*(3.0 - 0.5) = 2.5
        np.testing.assert_allclose(losses, [0.125, 0.5, 2.5], atol=1e-6)
        assert np.isclose(mean_huber_loss(y_true, y_pred, 1.0).numpy(), np.mean([0.125, 0.5, 2.5]))

        # Pseudo-Huber stays positive and smooth
        ph = pseudo_huber_loss(y_true, y_pred, max_grad=1.0).numpy()
        assert np.all(ph > 0.0)

    @pytest.mark.parametrize("dueling_type", ["avg", "max", "naive"])
    @pytest.mark.parametrize("arch", ["classic", "nature"])
    def test_model_build_and_keras3_save_load_roundtrip(self, dueling_type, arch):
        model = build_q_network(
            4, (84, 84), num_actions=6, dueling=True, dueling_type=dueling_type, arch=arch
        )
        x = np.random.rand(2, 84, 84, 4).astype(np.float32)
        y_before = model(x, training=False).numpy()
        assert y_before.shape == (2, 6)

        with tempfile.TemporaryDirectory() as tmp:
            wpath = os.path.join(tmp, "test.weights.h5")
            model.save_weights(wpath)

            model2 = build_q_network(
                4, (84, 84), num_actions=6, dueling=True, dueling_type=dueling_type, arch=arch
            )
            fmt = load_weights_compat(model2, wpath)
            assert fmt == "keras3"
            y_after = model2(x, training=False).numpy()
            np.testing.assert_allclose(y_after, y_before, atol=1e-6)


class _DummyAtariEnv:
    """Fast synthetic Gymnasium-compatible Atari env for unit testing DQNAgent."""

    def __init__(self, num_actions: int = 4, episode_len: int = 12):
        self.num_actions = num_actions
        self.episode_len = episode_len
        self.t = 0
        self.rng = np.random.default_rng(0)

    def reset(self, seed=None):
        self.t = 0
        return self.rng.integers(0, 256, size=(84, 84), dtype=np.uint8), {}

    def step(self, action):
        self.t += 1
        obs = self.rng.integers(0, 256, size=(84, 84), dtype=np.uint8)
        reward = 1.0 if action == 0 else 0.0
        terminated = self.t >= self.episode_len
        return obs, reward, terminated, False, {}


class TestDQNAgent:
    @pytest.mark.parametrize(
        "double_dqn,dueling,target_update_freq",
        [
            (False, False, 2),
            (True, False, 2),
            (False, True, 2),
            (True, True, 0.05),  # Also tests soft Polyak target update
        ],
    )
    def test_agent_fit_and_evaluate_all_variants(self, double_dqn, dueling, target_update_freq):
        env = _DummyAtariEnv(num_actions=4, episode_len=10)
        model = build_q_network(4, (84, 84), num_actions=4, dueling=dueling, arch="classic")
        prep = PreprocessorSequence(4, (84, 84), num_actions=4)
        mem = ReplayMemory(max_size=100, window_length=4, frame_shape=(84, 84), seed=0)
        policies = {
            "init": UniformRandomPolicy(4, seed=0),
            "train": LinearDecayGreedyEpsilonPolicy(4, 1.0, 0.1, 20, seed=0),
            "test": GreedyPolicy(),
        }

        with tempfile.TemporaryDirectory() as tmp:
            agent = DQNAgent(
                q_network=model,
                preprocessor=prep,
                memory=mem,
                policy=policies,
                gamma=0.99,
                target_update_freq=target_update_freq,
                num_burn_in=15,
                train_freq=2,
                batch_size=8,
                save_path=tmp,
                enable_double_dqn=double_dqn,
                enable_dueling_network=dueling,
                save_freq=4,
                log_interval=5,
            )
            agent.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3))

            w_before = [w.numpy().copy() for w in agent.q_network.trainable_variables]
            rewards = agent.fit(env, num_iterations=6, max_episode_length=10)
            w_after = [w.numpy().copy() for w in agent.q_network.trainable_variables]

            # Rewards list is per-episode (not per-step!)
            assert len(rewards) >= 1 and len(rewards) <= 10
            assert agent.num_updates == 6
            # Weights actually updated
            assert any(not np.allclose(b, a) for b, a in zip(w_before, w_after))
            # Checkpoint file was created with correct model_tag
            saved_files = os.listdir(tmp)
            assert any(f.startswith(agent.model_tag) and f.endswith(".weights.h5") for f in saved_files)

            mean_r, std_r, mean_len = agent.evaluate(env, num_episodes=2, max_episode_length=10)
            assert mean_len == 10.0
            assert std_r >= 0.0

    @pytest.mark.skipif(not os.path.isfile(LEGACY_DUELING_PATH), reason="Legacy Dueling weights not present")
    def test_real_ale_space_invaders_with_legacy_checkpoint(self):
        env = make_atari_env("SpaceInvaders-v0", seed=0)
        try:
            num_actions = env.action_space.n
            model = build_q_network(
                4, (84, 84), num_actions=num_actions, dueling=True, dueling_type="avg", arch="classic"
            )
            prep = PreprocessorSequence(4, (84, 84), num_actions=num_actions)
            policies = {
                "init": UniformRandomPolicy(num_actions, seed=0),
                "train": GreedyPolicy(),
                "test": GreedyPolicy(),
            }
            agent = DQNAgent(
                q_network=model,
                preprocessor=prep,
                memory=None,
                policy=policies,
                enable_dueling_network=True,
                dueling_type="avg",
            )
            fmt = agent.load_weights(LEGACY_DUELING_PATH)
            assert fmt == "legacy_keras2_h5"

            mean_r, std_r, mean_len = agent.evaluate(env, num_episodes=1, max_episode_length=200)
            assert mean_len > 0
            assert np.isfinite(mean_r)
        finally:
            env.close()
