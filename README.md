# Super Mario Bros Recurrent PPO + RND (Gym Super Mario Bros)

This project trains a Mario agent from pixel observations using a recurrent PPO learner with intrinsic exploration and lightweight population-based hyperparameter perturbation.

## What Changed

The training stack now uses:

- Recurrent PPO (primary learner)
- IMPALA-style CNN encoder
- Optional auxiliary non-visual state features
- RND intrinsic reward for exploration
- Periodic PBT-style hyperparameter perturbation
- Subprocess vectorized environment rollouts

The old evolutionary-only training flow has been replaced.

## Core Features

- Gym Super Mario Bros support through nes-py
- Visual input pipeline: grayscale, resize to 84x84, normalize, stack 4 frames
- Discrete action modes: full, right_only, simple, complex
- LSTM policy option for long-horizon memory
- Optional aux inputs from environment info (x_pos, score, timer, lives)
- Intrinsic reward from RND predictor error
- PPO with GAE, clipping, entropy regularization, target-KL early stop
- Automatic checkpointing and metrics logging
- Backend dashboard support for both old and new checkpoint formats

## Project Structure

- main.py: Training entrypoint
- config.py: Dataclass configs and CLI overrides
- trainer.py: PPO trainer, rollout workers, update loop, evaluation
- model.py: IMPALA encoder, recurrent actor-critic, RND, compatibility policy
- environment.py: Mario wrapper, frame stack, preprocessing, shaped reward integration
- utils/reward.py: Reward shaping with anti-farming progress logic
- utils/actions.py: Action-space wrappers
- utils/logging_utils.py: CSV and JSON metrics logger
- utils/plotting.py: Training plots
- backend/app.py: Flask + Socket.IO simulation server for checkpoint inference
- frontend/: Next.js dashboard client

## Setup

### 1) Python environment

```bash
uv venv .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

If `uv` is unavailable, use your normal virtualenv + pip flow.

### 2) Optional backend dependencies

```bash
pip install -r backend/requirements.txt
```

### 3) Verify Mario environments

```bash
uv run python -c "import gym, gym_super_mario_bros; print([k for k in gym.envs.registry.keys() if 'SuperMarioBros' in str(k)][:25])"
```

## Training

### Quick start

```bash
uv run python main.py
```

### Recommended multi-level run

```bash
uv run python main.py \
  --env-ids SuperMarioBros-1-1-v0,SuperMarioBros-1-2-v0,SuperMarioBros-2-1-v0,SuperMarioBros-4-1-v0,SuperMarioBros-8-4-v0 \
  --action-mode simple \
  --num-envs 16 \
  --rollout-steps 128 \
  --total-updates 2000 \
  --epochs 3 \
  --minibatches 4
```

### Smoke test run

```bash
uv run python main.py --num-envs 4 --rollout-steps 64 --total-updates 20
```

## Key CLI Flags

Environment and rollout:

- `--env-id`
- `--env-ids`
- `--action-mode`
- `--seed`
- `--max-episode-steps`
- `--frame-skip`
- `--num-envs`
- `--rollout-steps`
- `--total-updates`

PPO optimization:

- `--epochs`
- `--minibatches`
- `--lr`
- `--clip-range`
- `--entropy-coef`
- `--vf-coef`
- `--gamma-ext`
- `--gamma-int`
- `--gae-lambda`

RND exploration:

- `--rnd-lr`
- `--rnd-coef-start`
- `--rnd-coef-end`
- `--rnd-anneal-updates`

Feature toggles:

- `--disable-lstm`
- `--disable-aux`
- `--disable-pbt`
- `--render`

## Outputs

Generated under `outputs/`:

- `outputs/run_config.json`
- `outputs/checkpoints/best_overall.pt`
- `outputs/checkpoints/update_XXXXX.pt`
- `outputs/logs/training_metrics.csv`
- `outputs/logs/training_metrics.json`
- `outputs/plots/reward_vs_generation.png`
- `outputs/plots/distance_vs_generation.png`
- `outputs/plots/survival_vs_generation.png`

Note: training-time GIF export from the old evolutionary pipeline is no longer part of the new trainer.

## Checkpoint Format

New checkpoints include:

- `policy_state_dict`
- `policy_kwargs`
- `rnd_predictor_state_dict`
- optimizer states

For compatibility, when LSTM and aux are both disabled, a legacy-style `model_state_dict` is also exported.

## Reward Design

Reward shaping in `utils/reward.py` emphasizes stable progress:

- Reward only newly achieved best x-position progress
- Small positive score delta term
- Per-step time pressure
- Backward movement penalty
- Stillness penalty after an idle window
- Terminal death penalty and finish bonus

This reduces common reward-hacking patterns like oscillating left-right to farm shaping terms.

## Backend Dashboard

Backend and frontend are still supported:

### Run backend

```bash
python backend/app.py
```

### Run frontend

```bash
cd frontend
pnpm install
pnpm dev
```

Open:

- Frontend: `http://127.0.0.1:3000`
- Backend: `http://127.0.0.1:5000`

The backend can load both old (`model_state_dict`) and new (`policy_state_dict`) checkpoints.

## Troubleshooting

- `ImportError: gym-super-mario-bros is required`
  - Install dependencies in the active Python environment.

- `Environment not found`
  - Use a valid Mario env ID such as `SuperMarioBros-1-1-v0`.

- Backend import errors for Flask packages
  - Install backend dependencies with `pip install -r backend/requirements.txt`.

- Slow training
  - Reduce `--num-envs`, `--rollout-steps`, and `--total-updates` for quick iteration.

## Notes

- `EvolutionTrainer` is kept as a compatibility alias to `PPOTrainer` in `trainer.py`.
- Existing old checkpoints can still be used for dashboard simulation.
