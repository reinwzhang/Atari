#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CLI entry point for training and evaluating Atari DQN / Double / Dueling agents."""

from __future__ import annotations

import argparse
import logging
import os
from typing import List, Tuple

import keras

from deeprl_p2.core import ReplayMemory
from deeprl_p2.dqn import DQNAgent
from deeprl_p2.models import build_q_network
from deeprl_p2.objectives import mean_huber_loss
from deeprl_p2.policy import (
    GreedyEpsilonPolicy,
    GreedyPolicy,
    LinearDecayGreedyEpsilonPolicy,
    UniformRandomPolicy,
)
from deeprl_p2.preprocessors import PreprocessorSequence
from deeprl_p2.utils import configure_device, set_global_seed
from deeprl_p2.wrappers import make_atari_env

logger = logging.getLogger(__name__)


def create_model(
    window: int,
    input_shape: Tuple[int, int],
    num_actions: int,
    dueling_type: str = "avg",
    model_name: str = "q_network",
    arch: str = "classic",
    data_format: str = "channels_last",
) -> keras.Model:
    """Build a Q-network model matching the requested DQN variant."""
    if model_name in ("q_network", "double_q_network"):
        dueling = False
    elif model_name in ("dueling_q_network", "dueling_double_q_network"):
        dueling = True
    else:
        raise ValueError(f"Unsupported model_name: {model_name}")

    model = build_q_network(
        window=window,
        input_shape=input_shape,
        num_actions=num_actions,
        dueling=dueling,
        dueling_type=dueling_type,
        arch=arch,
        data_format=data_format,
        name=model_name,
    )
    model.summary(print_fn=logger.info)
    return model


def get_output_folder(parent_dir: str, env_name: str) -> str:
    """Create and return the next sequentially numbered run directory."""
    os.makedirs(parent_dir, exist_ok=True)
    safe_env = env_name.replace("/", "_")
    experiment_id = 0
    for folder_name in os.listdir(parent_dir):
        if not os.path.isdir(os.path.join(parent_dir, folder_name)):
            continue
        if "-run" in folder_name:
            try:
                run_num = int(folder_name.rsplit("-run", 1)[-1])
                if run_num > experiment_id:
                    experiment_id = run_num
            except ValueError:
                pass
    experiment_id += 1
    out_dir = os.path.join(parent_dir, f"{safe_env}-run{experiment_id}")
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


def _parse_model_flags(modeltype: str) -> Tuple[bool, bool, str]:
    """Map --modeltype string to (enable_double, enable_dueling, model_name)."""
    mapping = {
        "dqn": (False, False, "q_network"),
        "double_dqn": (True, False, "double_q_network"),
        "dueling_dqn": (False, True, "dueling_q_network"),
        "dueling_double_dqn": (True, True, "dueling_double_q_network"),
    }
    if modeltype not in mapping:
        raise ValueError(
            f"Unknown --modeltype '{modeltype}'. Choose from {list(mapping.keys())}."
        )
    return mapping[modeltype]


def train(args: argparse.Namespace) -> List[float]:
    """Train a DQN / Double DQN / Dueling DQN agent on an Atari environment."""
    configure_device(args.gpu)
    set_global_seed(args.seed)

    env = make_atari_env(
        args.env,
        seed=args.seed,
        noop_max=args.noop_max,
        episodic_life=args.episodic_life,
        fire_reset=args.fire_reset,
        frame_skip=args.frame_skip,
    )
    try:
        num_actions = env.action_space.n
        enable_double, enable_dueling, model_name = _parse_model_flags(args.modeltype)
        frame_shape = (args.cropped_size, args.cropped_size)

        network_model = create_model(
            args.stack_frames,
            frame_shape,
            num_actions,
            dueling_type=args.dueling_type,
            model_name=model_name,
            arch=args.arch,
        )
        preprocessor = PreprocessorSequence(
            args.stack_frames,
            frame_shape,
            num_actions,
            max_over_frames=args.max_over_frames,
        )
        memory = ReplayMemory(
            args.memsize,
            args.stack_frames,
            frame_shape=frame_shape,
            seed=args.seed,
        )
        policies = {
            "init": UniformRandomPolicy(num_actions, seed=args.seed),
            "train": LinearDecayGreedyEpsilonPolicy(
                num_actions,
                start_value=args.eps_start,
                end_value=args.eps_end,
                num_steps=args.eps_decay_steps,
                seed=args.seed,
            ),
            "test": GreedyEpsilonPolicy(num_actions, epsilon=args.eval_epsilon, seed=args.seed),
        }

        agent = DQNAgent(
            q_network=network_model,
            preprocessor=preprocessor,
            memory=memory,
            policy=policies,
            gamma=args.gamma,
            target_update_freq=args.target_update_freq,
            num_burn_in=args.num_burn_in,
            train_freq=args.train_freq,
            batch_size=args.batch_size,
            save_path=args.output,
            enable_double_dqn=enable_double,
            enable_dueling_network=enable_dueling,
            dueling_type=args.dueling_type,
            max_grad_norm=args.max_grad_norm,
            save_freq=args.save_freq,
            log_interval=args.log_interval,
            tensorboard_logdir=args.logdir,
        )
        agent.compile(
            optimizer=keras.optimizers.Adam(learning_rate=args.learning_rate, epsilon=1.5e-4),
            loss_func=mean_huber_loss,
        )

        if args.model_path:
            if not os.path.isfile(args.model_path):
                raise FileNotFoundError(f"Resume checkpoint not found: {args.model_path}")
            fmt = agent.load_weights(args.model_path)
            logger.info("Resumed weights from %s (format=%s)", args.model_path, fmt)

        return agent.fit(env, args.num_iterations, args.max_episode_length)
    finally:
        env.close()


def test(args: argparse.Namespace) -> Tuple[float, float, float]:
    """Evaluate a saved checkpoint without allocating replay memory."""
    if not args.model_path or not os.path.isfile(args.model_path):
        raise FileNotFoundError(
            f"The model path '{args.model_path}' does not exist.\n"
            "Example: python dqn_atari.py --mode test --modeltype dueling_dqn "
            "--dueling_type avg --model_path model-weights/SpaceInvaders-dueling-run2/model_weights_200.h5"
        )

    configure_device(args.gpu)
    set_global_seed(args.seed)

    env = make_atari_env(
        args.env,
        seed=args.seed,
        record_video_dir=args.video_dir if args.record_video else None,
        noop_max=args.noop_max,
    )
    try:
        num_actions = env.action_space.n
        enable_double, enable_dueling, model_name = _parse_model_flags(args.modeltype)
        frame_shape = (args.cropped_size, args.cropped_size)

        network_model = create_model(
            args.stack_frames,
            frame_shape,
            num_actions,
            dueling_type=args.dueling_type,
            model_name=model_name,
            arch=args.arch,
        )
        preprocessor = PreprocessorSequence(
            args.stack_frames,
            frame_shape,
            num_actions,
            max_over_frames=args.max_over_frames,
        )
        test_policy = (
            GreedyPolicy()
            if args.eval_epsilon <= 0.0
            else GreedyEpsilonPolicy(num_actions, epsilon=args.eval_epsilon, seed=args.seed)
        )
        policies = {
            "init": UniformRandomPolicy(num_actions, seed=args.seed),
            "train": test_policy,
            "test": test_policy,
        }

        agent = DQNAgent(
            q_network=network_model,
            preprocessor=preprocessor,
            memory=None,
            policy=policies,
            gamma=args.gamma,
            target_update_freq=args.target_update_freq,
            num_burn_in=0,
            train_freq=args.train_freq,
            batch_size=args.batch_size,
            save_path=args.output,
            enable_double_dqn=enable_double,
            enable_dueling_network=enable_dueling,
            dueling_type=args.dueling_type,
        )
        fmt = agent.load_weights(args.model_path)
        logger.info("Loaded weights from %s (format=%s)", args.model_path, fmt)

        mean_reward, std_reward, mean_len = agent.evaluate(
            env, args.eval_episodes, args.max_episode_length
        )
        logger.info(
            "Evaluation over %d episode(s): mean_reward=%.2f +/- %.2f, mean_length=%.1f",
            args.eval_episodes,
            mean_reward,
            std_reward,
            mean_len,
        )
        return mean_reward, std_reward, mean_len
    finally:
        env.close()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train or evaluate DQN / Double DQN / Dueling DQN on Atari."
    )
    parser.add_argument(
        "--env",
        default="ALE/SpaceInvaders-v5",
        help="Gymnasium Atari environment ID (legacy IDs like SpaceInvaders-v0 also supported)",
    )
    parser.add_argument("--output", default="model-weights", help="Directory to save checkpoints")
    parser.add_argument("--seed", default=0, type=int, help="Random seed")
    parser.add_argument("--gpu", default=None, type=str, help="Optional CUDA_VISIBLE_DEVICES value")
    parser.add_argument(
        "--memsize",
        default=100_000,
        type=int,
        help="Replay memory capacity in frames (100k frames ~ 700 MB; 1M frames ~ 7 GB)",
    )
    parser.add_argument("--mode", default="train", choices=["train", "test"], help="Run mode")
    parser.add_argument("--stack_frames", default=4, type=int, help="Number of stacked frames")
    parser.add_argument("--cropped_size", default=84, type=int, help="Cropped square frame size")
    parser.add_argument(
        "--max_episode_length",
        default=10_000,
        type=int,
        help="Maximum steps per episode",
    )
    parser.add_argument("--gamma", default=0.99, type=float, help="Discount factor")
    parser.add_argument(
        "--target_update_freq",
        default=10_000,
        type=float,
        help="Target update interval in updates (>=1 for hard update, (0,1) for soft Polyak tau)",
    )
    parser.add_argument(
        "--num_burn_in",
        default=12_000,
        type=int,
        help="Random warm-up steps collected before training begins",
    )
    parser.add_argument(
        "--train_freq",
        default=4,
        type=int,
        help="Environment steps between each Q-network gradient update",
    )
    parser.add_argument("--batch_size", default=32, type=int, help="Minibatch size")
    parser.add_argument("--learning_rate", default=2.5e-4, type=float, help="Adam learning rate")
    parser.add_argument(
        "--max_grad_norm",
        default=10.0,
        type=float,
        help="Global gradient norm clipping threshold",
    )
    parser.add_argument(
        "--num_iterations",
        default=2_000_000,
        type=int,
        help="Total number of Q-network gradient updates",
    )
    parser.add_argument(
        "--modeltype",
        default="dqn",
        choices=["dqn", "double_dqn", "dueling_dqn", "dueling_double_dqn"],
        help="DQN algorithm variant",
    )
    parser.add_argument(
        "--arch",
        default="classic",
        choices=["classic", "nature"],
        help="CNN backbone ('classic' is compatible with legacy 2018 .h5 checkpoints)",
    )
    parser.add_argument(
        "--dueling_type",
        default="avg",
        choices=["avg", "max", "naive"],
        help="Advantage aggregation method for dueling networks",
    )
    parser.add_argument("--eps_start", default=1.0, type=float, help="Initial training epsilon")
    parser.add_argument("--eps_end", default=0.1, type=float, help="Final training epsilon")
    parser.add_argument(
        "--eps_decay_steps",
        default=1_000_000,
        type=int,
        help="Steps over which training epsilon decays linearly",
    )
    parser.add_argument("--eval_epsilon", default=0.05, type=float, help="Epsilon during evaluation")
    parser.add_argument("--eval_episodes", default=5, type=int, help="Number of episodes in test mode")
    parser.add_argument("--model_path", default="", type=str, help="Checkpoint path to load or resume")
    parser.add_argument("--save_freq", default=10_000, type=int, help="Updates between checkpoint saves")
    parser.add_argument("--log_interval", default=10, type=int, help="Episodes between log messages")
    parser.add_argument("--logdir", default=None, type=str, help="Optional TensorBoard log directory")
    parser.add_argument("--record_video", action="store_true", help="Record evaluation episodes to video")
    parser.add_argument("--video_dir", default="videos", type=str, help="Directory for recorded videos")
    parser.add_argument("--noop_max", default=0, type=int, help="Max random NOOPs on reset (0 disables)")
    parser.add_argument("--episodic_life", action="store_true", help="Treat life loss as terminal in training")
    parser.add_argument("--fire_reset", action="store_true", help="Press FIRE on episode reset")
    parser.add_argument("--frame_skip", default=None, type=int, help="Custom MaxAndSkipEnv frame skip")
    parser.add_argument(
        "--max_over_frames",
        action="store_true",
        help="Pixelwise max over consecutive frames to reduce Atari sprite flicker",
    )
    return parser


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.mode == "train":
        args.output = get_output_folder(args.output, args.env)
        train(args)
    else:
        test(args)


if __name__ == "__main__":
    main()
