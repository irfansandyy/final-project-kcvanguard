from __future__ import annotations

from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any
import argparse
import json

import torch


@dataclass
class EnvConfig:
    env_id: str = "SuperMarioBros-1-1-v0"
    # Optional list of env ids to cycle through across generations.
    env_ids: list[str] = field(default_factory=list)
    # When env_ids is provided, evaluate each agent on this many envs per generation
    # (sampled deterministically). Higher values reduce overfitting but increase runtime.
    envs_per_eval: int = 2
    action_mode: str = "full"
    stack_frames: int = 4
    frame_width: int = 84
    frame_height: int = 84
    grayscale: bool = True
    normalize: bool = True
    frame_skip: int = 4
    render: bool = False
    render_best_only: bool = True
    render_all_agents: bool = False
    max_episode_steps: int = 4500
    seed: int = 42


@dataclass
class RewardConfig:
    progress_weight: float = 2.0
    # Keep score reward small and positive-only in shaping logic.
    score_weight: float = 0.005
    # Per-step shaping. This used to be a positive "survival" reward, which can
    # create a local optimum where agents prefer to stall or die early after
    # collecting some progress. Keep it as a small time penalty instead.
    survival_weight: float = -0.01
    stillness_penalty: float = -0.10
    # Terminal shaping. Keep this large enough to outweigh "run a bit then die".
    death_penalty: float = -120.0
    life_loss_penalty: float = -60.0
    # Applied when the level is completed (flag_get). This doesn't trigger on
    # death/timeout terminations.
    finish_bonus: float = 400.0
    # Applied when x_pos appears to reset sharply (common in multi-room levels).
    # Helps prevent agents from exploiting room transitions to farm progress.
    transition_penalty: float = 0.0
    # Threshold (in x_pos units) to detect a room/warp reset.
    transition_reset_dx_threshold: float = -50.0
    # Require making at least this much progress in a segment before counting it
    # toward global progress when a transition happens.
    transition_min_segment_advance: float = 40.0
    left_movement_penalty: float = -0.05
    jump_bonus: float = 0.10
    # Reward clipping is applied per environment step; raise it so terminal
    # penalties/bonuses actually affect selection.
    max_abs_reward: float = 500.0
    stillness_window: int = 20
    # Clip new-best-progress per step for mutation-stable dense shaping.
    progress_clip: float = 15.0
    # Treat tiny progress as idling to avoid local optima (jitter / jump-in-place).
    idle_progress_epsilon: float = 0.1
    # Cap left-movement penalty spikes from sudden transitions.
    backward_dx_clip: float = 8.0


@dataclass
class PopulationConfig:
    population_size: int = 100
    generations: int = 50
    elite_fraction: float = 0.1
    selection_top_fraction: float = 0.3
    mutation_rate: float = 0.05
    mutation_std: float = 0.02
    crossover_rate: float = 0.7
    early_stop_weak_agents: bool = True
    weak_agent_min_steps: int = 350
    weak_agent_min_distance: float = 120.0
    # Number of worker processes for parallel environment simulation.
    # 1 keeps legacy sequential behavior.
    num_workers: int = 1
    # Start method for multiprocessing. "spawn" is safest with emulators.
    mp_start_method: str = "spawn"


@dataclass
class LoggingConfig:
    output_dir: str = "outputs"
    checkpoints_dir: str = "outputs/checkpoints"
    logs_dir: str = "outputs/logs"
    plots_dir: str = "outputs/plots"
    videos_dir: str = "outputs/videos"
    save_videos: bool = False
    video_top_k_agents: int = 10
    save_best_every_generation: bool = True


@dataclass
class TrainConfig:
    env: EnvConfig = field(default_factory=EnvConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    population: PopulationConfig = field(default_factory=PopulationConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    def ensure_dirs(self) -> None:
        for directory in [
            self.logging.output_dir,
            self.logging.checkpoints_dir,
            self.logging.logs_dir,
            self.logging.plots_dir,
            self.logging.videos_dir,
        ]:
            Path(directory).mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def save_config_snapshot(config: TrainConfig, path: str) -> None:
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(config.to_dict(), fp, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Population-based Mario RL trainer")
    parser.add_argument("--population-size", type=int, default=None)
    parser.add_argument("--generations", type=int, default=None)
    parser.add_argument("--mutation-rate", type=float, default=None)
    parser.add_argument("--mutation-std", type=float, default=None)
    parser.add_argument("--crossover-rate", type=float, default=None)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--render-all", action="store_true")
    parser.add_argument("--save-videos", action="store_true")
    parser.add_argument("--video-top-k", type=int, default=None)
    parser.add_argument("--env-id", type=str, default=None)
    parser.add_argument(
        "--env-ids",
        type=str,
        default=None,
        help="Comma-separated env ids to cycle each generation (e.g. 'SuperMarioBros-1-1-v3,SuperMarioBros-2-1-v3').",
    )
    parser.add_argument(
        "--envs-per-eval",
        type=int,
        default=None,
        help="When using --env-ids, evaluate each agent on N envs per generation (default: 2).",
    )
    parser.add_argument("--game", type=str, default=None)
    parser.add_argument(
        "--action-mode",
        type=str,
        choices=["full", "right_only", "simple", "complex"],
        default=None,
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-episode-steps", type=int, default=None)
    parser.add_argument("--frame-skip", type=int, default=None)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Parallel evaluation workers for environment simulation (default: 1).",
    )
    parser.add_argument(
        "--mp-start-method",
        type=str,
        choices=["spawn", "fork", "forkserver"],
        default=None,
        help="Multiprocessing start method for rollout workers (default: spawn).",
    )
    return parser.parse_args()


def apply_overrides(config: TrainConfig, args: argparse.Namespace) -> TrainConfig:
    if args.population_size is not None:
        config.population.population_size = args.population_size
    if args.generations is not None:
        config.population.generations = args.generations
    if args.mutation_rate is not None:
        config.population.mutation_rate = args.mutation_rate
    if args.mutation_std is not None:
        config.population.mutation_std = args.mutation_std
    if args.crossover_rate is not None:
        config.population.crossover_rate = args.crossover_rate
    if args.env_id is not None:
        config.env.env_id = args.env_id
    if args.env_ids is not None:
        env_ids = [e.strip() for e in args.env_ids.split(",") if e.strip()]
        config.env.env_ids = env_ids
        if env_ids and args.env_id is None and args.game is None:
            config.env.env_id = env_ids[0]
    if args.envs_per_eval is not None:
        config.env.envs_per_eval = max(1, int(args.envs_per_eval))
    if args.game is not None:
        config.env.env_id = args.game
    if args.action_mode is not None:
        config.env.action_mode = args.action_mode
    if args.seed is not None:
        config.env.seed = args.seed
    if args.max_episode_steps is not None:
        config.env.max_episode_steps = args.max_episode_steps
    if args.frame_skip is not None:
        config.env.frame_skip = args.frame_skip
    if args.num_workers is not None:
        config.population.num_workers = max(1, int(args.num_workers))
    if args.mp_start_method is not None:
        config.population.mp_start_method = args.mp_start_method
    if args.video_top_k is not None:
        config.logging.video_top_k_agents = max(1, args.video_top_k)

    config.env.render = args.render
    config.env.render_all_agents = args.render_all
    config.logging.save_videos = args.save_videos
    return config