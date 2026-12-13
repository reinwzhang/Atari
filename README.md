# Atari Deep Q-Network (DQN / Double DQN / Dueling DQN)

Deep Reinforcement Learning implementation for Atari environments supporting **DQN**, **Double DQN**, **Dueling DQN** (`avg`, `max`, `naive`), and **Dueling Double DQN**, modernized for Python 3.10+, TensorFlow 2 / Keras 3, and Gymnasium + ALE while preserving full compatibility with the legacy 2018 `.h5` checkpoints in `model-weights/`.

## Setup

```bash
git clone https://github.com/reinwzhang/Atari.git
cd Atari
pip install -r requirements.txt
```

For CPU-only machines you may install `tensorflow-cpu` instead of `tensorflow`.

## Usage

### Train

```bash
# Train Dueling Double DQN on SpaceInvaders
python dqn_atari.py \
  --env ALE/SpaceInvaders-v5 \
  --modeltype dueling_double_dqn \
  --dueling_type avg \
  --arch classic \
  --num_iterations 500000

# Train with the 3-conv Nature DQN backbone + Atari wrappers + TensorBoard logs
python dqn_atari.py \
  --env ALE/Breakout-v5 \
  --modeltype dueling_double_dqn \
  --arch nature \
  --noop_max 30 \
  --episodic_life \
  --fire_reset \
  --max_over_frames \
  --logdir logs/breakout
```

Supported `--modeltype` values: `dqn`, `double_dqn`, `dueling_dqn`, `dueling_double_dqn`.
Supported `--arch` values: `classic` (2-conv, compatible with 2018 `.h5` weights) and `nature` (3-conv Mnih et al. 2015).

Legacy Gym environment names such as `SpaceInvaders-v0` or `Breakout-v0` are automatically mapped to their modern Gymnasium `ALE/*-v5` equivalents.

### Evaluate (including legacy 2018 checkpoints)

```bash
# Evaluate the included 2018 SpaceInvaders Dueling DQN checkpoint
python dqn_atari.py \
  --mode test \
  --env ALE/SpaceInvaders-v5 \
  --modeltype dueling_dqn \
  --dueling_type avg \
  --eval_episodes 5 \
  --model_path model-weights/SpaceInvaders-dueling-run2/model_weights_200.h5

# Evaluate the included 2018 SpaceInvaders DQN checkpoint
python dqn_atari.py \
  --mode test \
  --env ALE/SpaceInvaders-v5 \
  --modeltype dqn \
  --eval_episodes 5 \
  --model_path model-weights/SpaceInvaders-dqn-run1/model_weights_62.h5
```

Pass `--record_video --video_dir videos` to record evaluation episodes with Gymnasium's `RecordVideo` wrapper (requires `moviepy` / `ffmpeg`).

## Tests

```bash
pytest -v
```
