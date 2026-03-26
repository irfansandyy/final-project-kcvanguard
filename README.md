# Super Mario Bros Evolutionary RL (Gym Super Mario Bros)

This project trains a population of agents to play NES Super Mario Bros with a CNN policy and population-based evolutionary training.

## Features

- Gym Super Mario Bros environment support (nes-py emulator)
- Raw pixel state pipeline: grayscale, resize to `84x84`, normalize, stack 4 frames
- Full NES action space by default (`256` discrete actions)
- Optional constrained action sets: `right_only`, `simple`, `complex`
- Population-based training (default `100` agents per generation)
- Evolutionary selection with elitism, crossover, mutation
- Modular custom reward shaping
- Optional rendering and best-agent playback each generation
- Policy input uses downsampled stacked frames, while saved videos use original raw emulator frames
- Default environment is a harder stage (`SuperMarioBros-8-4-v0`)
- Generation metrics saved to CSV/JSON + training plots
- Best model checkpoint per generation

## Project Structure

- `main.py`: training entrypoint
- `config.py`: config dataclasses + CLI overrides
- `environment.py`: Gym Super Mario wrapper, preprocessing, frame stacking
- `model.py`: CNN policy network
- `agent.py`: population agent + genetics operations
- `trainer.py`: evolutionary training loop
- `utils/actions.py`: action-mode wrappers (`full`, `right_only`, `simple`, `complex`)
- `utils/reward.py`: configurable reward shaping
- `utils/logging_utils.py`: CSV/JSON metrics
- `utils/plotting.py`: matplotlib progress plots
- `mario-reinforcement.py`: compatibility launcher

## Setup

### 1) Install dependencies

```bash
uv venv .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

If your platform has a resolver issue, try `uv venv .venv --python 3.10` and reinstall.

### 2) Verify available environments

You can inspect registered Mario environments:

```bash
uv run python -c "import gym, gym_super_mario_bros; print([k for k in gym.envs.registry.keys() if 'SuperMarioBros' in k][:20])"
```

Common examples:

- `SuperMarioBros-8-4-v0`
- `SuperMarioBros-v3`
- `SuperMarioBros-1-1-v0`
- `SuperMarioBrosRandomStages-v0`

## Run Training

Minimal run:

```bash
uv run python main.py
```

Aggressive multi-level run (recommended):

```bash
uv run python main.py \
  --generations 100 \
  --population-size 200 \
  --mutation-rate 0.12 \
  --mutation-std 0.05 \
  --crossover-rate 0.8 \
  --frame-skip 4 \
  --env-ids SuperMarioBros-1-1-v0,SuperMarioBros-2-1-v0,SuperMarioBros-4-1-v0,SuperMarioBros-8-4-v0 \
  --envs-per-eval 2 \
  --action-mode simple \
  --save-videos \
  --video-top-k 10
```

Train across multiple levels to reduce overfitting (cycles one env per generation):

```bash
uv run python main.py \
  --generations 100 \
  --population-size 200 \
  --env-ids SuperMarioBros-1-1-v0,SuperMarioBros-2-1-v0,SuperMarioBros-8-4-v0 \
  --action-mode simple \
  --frame-skip 4
```

Render best agent each generation:

```bash
uv run python main.py --render
```

Render all agents (slow):

```bash
uv run python main.py --render --render-all
```

Save one generation GIF containing top-K agents (default 10):

```bash
uv run python main.py --save-videos --video-top-k 10
```

Use constrained action set (faster but less expressive):

```bash
uv run python main.py --action-mode simple
```

## Output Artifacts

Generated under `outputs/`:

- `outputs/run_config.json`
- `outputs/checkpoints/gen_XXXX_best.pt`
- `outputs/checkpoints/best_overall.pt`
- `outputs/logs/training_metrics.csv`
- `outputs/logs/training_metrics.json`
- `outputs/plots/reward_vs_generation.png`
- `outputs/plots/distance_vs_generation.png`
- `outputs/plots/survival_vs_generation.png`
- `outputs/videos/gen_XXXX_best.gif`

Each saved GIF contains top-K ranked agents shown simultaneously in a single grid (parallel playback).

Open saved playback on Linux:

```bash
xdg-open outputs/videos/gen_0001_best.gif
```

## Reward Shaping

Reward combines:

- progress to the right
- score delta
- time penalty per step
- stillness penalty
- death penalty
- optional left movement penalty
- optional jump bonus proxy

All reward weights are configurable in `config.py`.

## Performance Notes

- For speed, train without rendering.
- Rendering all agents is very expensive.
- Default uses CUDA when available (`torch.cuda.is_available()`).
- Weak-agent early stopping is enabled by default to reduce wasted rollout time.

## Troubleshooting

- Gym warning about being unmaintained
  - Expected from upstream `gym` dependency used by `gym-super-mario-bros`; this warning does not block training.
- `ImportError: gym-super-mario-bros is required`
  - Install dependencies and ensure your Python env is active.
- `Environment not found`
  - Check `--env-id` and use a valid ID like `SuperMarioBros-8-4-v0`.
- Very slow training
  - Disable rendering, reduce generations for smoke tests, reduce population for debugging.
