"""Unit tests for ReplayMemory, Preprocessors, and Policies."""

import numpy as np
import pytest

from deeprl_p2.core import ReplayMemory
from deeprl_p2.policy import (
    BoltzmannQPolicy,
    GreedyEpsilonPolicy,
    GreedyPolicy,
    LinearDecayGreedyEpsilonPolicy,
    SoftmaxPolicy,
    UniformRandomPolicy,
)
from deeprl_p2.preprocessors import AtariPreprocessor, PreprocessorSequence


class TestReplayMemory:
    def test_empty_and_single_frame_returns_none(self):
        mem = ReplayMemory(max_size=10, window_length=4, frame_shape=(8, 8))
        assert mem.sample(4) == (None, None, None, None, None)

        mem.append(np.full((8, 8), 1, dtype=np.uint8), 0, 1.0, False)
        assert len(mem) == 1
        assert mem.sample(4) == (None, None, None, None, None)

    def test_small_buffer_samples_all_valid_without_typo_crash(self):
        mem = ReplayMemory(max_size=20, window_length=4, frame_shape=(8, 8), seed=42)
        for i in range(5):
            mem.append(np.full((8, 8), i + 1, dtype=np.uint8), i % 3, float(i), False)

        states, actions, rewards, next_states, terminals = mem.sample(batch_size=32)
        assert states.shape == (4, 8, 8, 4)
        assert next_states.shape == (4, 8, 8, 4)
        assert actions.shape == (4,)
        assert rewards.shape == (4,)
        assert terminals.shape == (4,)
        assert terminals.dtype == bool

        # First transition (logical index 0) repeats frame 1 for history [1, 1, 1, 1] -> [1, 1, 1, 2]
        assert states[0, 0, 0].tolist() == [1, 1, 1, 1]
        assert next_states[0, 0, 0].tolist() == [1, 1, 1, 2]
        # Fourth transition (logical index 3) has [1, 2, 3, 4] -> [2, 3, 4, 5]
        assert states[3, 0, 0].tolist() == [1, 2, 3, 4]
        assert next_states[3, 0, 0].tolist() == [2, 3, 4, 5]

    def test_episode_boundary_masking_matches_preprocessor_sequence(self):
        mem = ReplayMemory(max_size=20, window_length=4, frame_shape=(4, 4), seed=0)
        # Episode 1: frames 10, 11, 12 (terminal at 12)
        # Episode 2: frames 20, 21, 22, 23
        frames = [10, 11, 12, 20, 21, 22, 23]
        ends = [False, False, True, False, False, False, False]
        for val, end in zip(frames, ends):
            mem.append(np.full((4, 4), val, dtype=np.uint8), 0, 0.0, is_terminal=end)

        # Sample logical index 3 (frame 20: first frame of episode 2)
        s, _, _, ns, _ = mem.sample(batch_size=1, indexes=np.array([3]))
        assert s[0, 0, 0].tolist() == [20, 20, 20, 20]
        assert ns[0, 0, 0].tolist() == [20, 20, 20, 21]

        # Sample logical index 4 (frame 21: second frame of episode 2)
        s, _, _, ns, _ = mem.sample(batch_size=1, indexes=np.array([4]))
        assert s[0, 0, 0].tolist() == [20, 20, 20, 21]
        assert ns[0, 0, 0].tolist() == [20, 20, 21, 22]

        # Sample logical index 5 (frame 22: third frame of episode 2)
        s, _, _, ns, _ = mem.sample(batch_size=1, indexes=np.array([5]))
        assert s[0, 0, 0].tolist() == [20, 20, 21, 22]
        assert ns[0, 0, 0].tolist() == [20, 21, 22, 23]

    def test_ring_buffer_wraparound_and_channels_first(self):
        mem = ReplayMemory(
            max_size=6,
            window_length=3,
            frame_shape=(4, 4),
            data_format="channels_first",
            seed=7,
        )
        for i in range(1, 11):
            mem.append(np.full((4, 4), i, dtype=np.uint8), i % 2, float(i), False)

        # Buffer holds last 6 frames: [5, 6, 7, 8, 9, 10]
        assert len(mem) == 6
        s, a, r, ns, t = mem.sample(batch_size=1, indexes=np.array([4]))
        # Logical index 4 is frame 9 -> state [7, 8, 9], next_state [8, 9, 10]
        assert s.shape == (1, 3, 4, 4)
        assert s[0, :, 0, 0].tolist() == [7, 8, 9]
        assert ns[0, :, 0, 0].tolist() == [8, 9, 10]
        assert r[0] == 9.0
        assert a[0] == 1
        assert not t[0]

    def test_truncated_episode_resets_window_without_terminal_flag(self):
        mem = ReplayMemory(max_size=10, window_length=4, frame_shape=(4, 4))
        mem.append(np.full((4, 4), 1, dtype=np.uint8), 0, 0.0, is_terminal=False, episode_end=True)
        mem.append(np.full((4, 4), 2, dtype=np.uint8), 1, 0.0, is_terminal=False, episode_end=False)
        mem.append(np.full((4, 4), 3, dtype=np.uint8), 2, 0.0, is_terminal=False, episode_end=False)

        # Logical index 0 was truncated: is_terminal is False (bootstrap allowed)
        _, _, _, _, term0 = mem.sample(1, indexes=np.array([0]))
        assert not term0[0]

        # Logical index 1 starts a new episode, so frame 1 must not bleed into frame 2's window
        s1, _, _, ns1, _ = mem.sample(1, indexes=np.array([1]))
        assert s1[0, 0, 0].tolist() == [2, 2, 2, 2]
        assert ns1[0, 0, 0].tolist() == [2, 2, 2, 3]


class TestPreprocessors:
    def test_atari_preprocessor_shapes_and_reward_clipping(self):
        prep = AtariPreprocessor((84, 84))
        rgb = np.random.randint(0, 256, size=(210, 160, 3), dtype=np.uint8)
        u8 = prep.process_state_for_memory(rgb)
        f32 = prep.process_state_for_network(rgb)

        assert u8.shape == (84, 84)
        assert u8.dtype == np.uint8
        assert f32.shape == (84, 84)
        assert f32.dtype == np.float32
        np.testing.assert_allclose(f32, u8.astype(np.float32) / 255.0, atol=1e-6)

        assert prep.process_reward(10.0) == 1.0
        assert prep.process_reward(-5.0) == -1.0
        assert prep.process_reward(0.0) == 0.0

    def test_max_over_frames_removes_flicker(self):
        prep = AtariPreprocessor((84, 84), max_over_frames=True)
        f1 = np.zeros((84, 84), dtype=np.uint8)
        f1[10:20, 10:20] = 200
        f2 = np.zeros((84, 84), dtype=np.uint8)
        f2[30:40, 30:40] = 150

        out1 = prep.process_state_for_memory(f1)
        out2 = prep.process_state_for_memory(f2)
        assert out1[15, 15] == 200 and out1[35, 35] == 0
        # Second frame preserves flickering sprite from first frame
        assert out2[15, 15] == 200 and out2[35, 35] == 150

        prep.reset()
        out3 = prep.process_state_for_memory(f2)
        assert out3[15, 15] == 0 and out3[35, 35] == 150

    def test_preprocessor_sequence_single_pass_and_reset(self):
        seq = PreprocessorSequence(history_length=4, new_size=(84, 84), num_actions=6)
        f1 = np.full((210, 160, 3), 50, dtype=np.uint8)
        f2 = np.full((210, 160, 3), 100, dtype=np.uint8)

        u1 = seq.push_frame(f1)
        net1 = seq.get_network_state()
        assert u1.shape == (84, 84)
        assert net1.shape == (1, 84, 84, 4)
        assert np.allclose(net1[0, 0, 0], 50.0 / 255.0, atol=1e-2)

        seq.push_frame(f2)
        net2 = seq.get_network_state()
        assert np.allclose(net2[0, 0, 0, :3], 50.0 / 255.0, atol=1e-2)
        assert np.allclose(net2[0, 0, 0, 3], 100.0 / 255.0, atol=1e-2)

        seq.reset()
        seq.push_frame(f2)
        net3 = seq.get_network_state()
        assert np.allclose(net3[0, 0, 0], 100.0 / 255.0, atol=1e-2)


class TestPolicies:
    def test_lazy_exploration_skips_q_fn(self):
        calls = 0

        def q_fn():
            nonlocal calls
            calls += 1
            return np.array([[0.1, 0.9, 0.2]], dtype=np.float32)

        # UniformRandomPolicy must never evaluate Q-network
        rand_policy = UniformRandomPolicy(3, seed=0)
        for _ in range(20):
            a = rand_policy.select_action_lazy(q_fn)
            assert 0 <= a < 3
        assert calls == 0

        # LinearDecay starting at eps=1.0 skips Q-network on first step
        decay = LinearDecayGreedyEpsilonPolicy(3, start_value=1.0, end_value=0.0, num_steps=2, seed=0)
        decay.select_action_lazy(q_fn)
        assert calls == 0
        # Advance to eps=0.0 -> must evaluate Q-network and pick argmax=1
        decay.steps = 2
        assert decay.select_action_lazy(q_fn) == 1
        assert calls == 1

    def test_greedy_and_epsilon_accept_1d_and_2d(self):
        greedy = GreedyPolicy()
        assert greedy.select_action(np.array([1.0, 5.0, 2.0])) == 1
        assert greedy.select_action(np.array([[1.0, 5.0, 2.0]])) == 1

        eps = GreedyEpsilonPolicy(3, epsilon=0.0, seed=0)
        assert eps.select_action(np.array([0.0, 0.0, 3.0])) == 2
        assert eps.select_action(np.array([[0.0, 0.0, 3.0]])) == 2

    def test_boltzmann_and_softmax_2d_and_large_values(self):
        boltz = BoltzmannQPolicy(4, tau=1.0, seed=0)
        # Large Q values used to overflow exp() and 2D input used to crash np.random.choice
        q = np.array([[1000.0, 1001.0, 999.0, 1005.0]], dtype=np.float32)
        action = boltz.select_action(q)
        assert isinstance(action, int) and 0 <= action < 4

        sm = SoftmaxPolicy(4, seed=0)
        a = sm.select_action(np.array([[0.1, 0.2, 0.3, 0.4]]))
        assert isinstance(a, int) and 0 <= a < 4
