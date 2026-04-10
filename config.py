from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
import argparse
import json

import torch


@dataclass
class EnvConfig:
    env_id: str = "SuperMarioBros-1-1-v0"
    env_ids: list[str] = field(default_factory=list)
    action_mode: str = "simple"
    stack_frames: int = 4
    frame_width: int = 84
    frame_height: int = 84
    grayscale: bool = True
    normalize: bool = True
    frame_skip: int = 4
    render: bool = False
    max_episode_steps: int = 4500
    seed: int = 42


@dataclass
class RewardConfig:
    progress_weight: float = 1.0
    score_weight: float = 0.003
    survival_weight: float = -0.002
    stillness_penalty: float = -0.08
    death_penalty: float = -30.0
    finish_bonus: float = 200.0
    timeout_penalty: float = -10.0
    left_movement_penalty: float = -0.02
    forward_movement_weight: float = 0.04
    jump_bonus: float = 0.0
    max_abs_reward: float = 20.0
    stillness_window: int = 50
    progress_clip: float = 8.0
    forward_dx_clip: float = 3.0
    idle_progress_epsilon: float = 0.1
    backward_dx_clip: float = 6.0
    transition_reset_dx_threshold: float = -50.0
    transition_min_segment_advance: float = 40.0
    transition_penalty: float = 0.0


@dataclass
class PPOConfig:
    num_envs: int = 16
    rollout_steps: int = 128
    total_updates: int = 4000
    epochs: int = 6
    minibatches: int = 8

    gamma_ext: float = 0.995
    gamma_int: float = 0.997
    gae_lambda: float = 0.97

    clip_range: float = 0.22
    entropy_coef: float = 0.02
    vf_coef: float = 0.6
    max_grad_norm: float = 0.5
    rnd_max_grad_norm: float = 1.0

    lr: float = 3.5e-4
    rnd_lr: float = 1.0e-4

    rnd_coef_start: float = 1.2
    rnd_coef_end: float = 0.2
    rnd_anneal_updates: int = 3000
    rnd_loss_coef: float = 1.0
    rnd_dim: int = 256
    advantage_scale: float = 1.4

    use_lstm: bool = True
    lstm_hidden: int = 256

    use_aux_input: bool = True
    aux_dim: int = 4

    amp: bool = True
    torch_compile: bool = False
    target_kl: float = 0.012

    eval_interval: int = 20
    save_interval: int = 50


@dataclass
class PBTConfig:
    enabled: bool = True
    interval_updates: int = 200
    exploit_fraction: float = 0.2
    perturb_factors: tuple[float, ...] = (0.9, 1.1)


@dataclass
class LoggingConfig:
    output_dir: str = "outputs"
    checkpoints_dir: str = "outputs/checkpoints"
    logs_dir: str = "outputs/logs"
    plots_dir: str = "outputs/plots"
    videos_dir: str = "outputs/videos"
    save_videos: bool = False
    save_best_every_eval: bool = True


@dataclass
class TrainConfig:
    env: EnvConfig = field(default_factory=EnvConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    pbt: PBTConfig = field(default_factory=PBTConfig)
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
    parser = argparse.ArgumentParser(description="Recurrent PPO + RND Mario trainer")

    parser.add_argument("--env-id", type=str, default=None)
    parser.add_argument("--env-ids", type=str, default=None)
    parser.add_argument("--action-mode", type=str, choices=["full", "right_only", "simple", "complex"], default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-episode-steps", type=int, default=None)
    parser.add_argument("--frame-skip", type=int, default=None)

    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--rollout-steps", type=int, default=None)
    parser.add_argument("--total-updates", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--minibatches", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--rnd-lr", type=float, default=None)
    parser.add_argument("--clip-range", type=float, default=None)
    parser.add_argument("--entropy-coef", type=float, default=None)
    parser.add_argument("--vf-coef", type=float, default=None)
    parser.add_argument("--gamma-ext", type=float, default=None)
    parser.add_argument("--gamma-int", type=float, default=None)
    parser.add_argument("--gae-lambda", type=float, default=None)
    parser.add_argument("--rnd-coef-start", type=float, default=None)
    parser.add_argument("--rnd-coef-end", type=float, default=None)
    parser.add_argument("--rnd-anneal-updates", type=int, default=None)
    parser.add_argument("--rnd-loss-coef", type=float, default=None)
    parser.add_argument("--rnd-max-grad-norm", type=float, default=None)
    parser.add_argument("--advantage-scale", type=float, default=None)
    parser.add_argument("--disable-lstm", action="store_true")
    parser.add_argument("--disable-aux", action="store_true")
    parser.add_argument("--disable-pbt", action="store_true")

    parser.add_argument("--render", action="store_true")
    parser.add_argument("--save-videos", action="store_true")

    return parser.parse_args()


def apply_overrides(config: TrainConfig, args: argparse.Namespace) -> TrainConfig:
    if args.env_id is not None:
        config.env.env_id = args.env_id
    if args.env_ids is not None:
        env_ids = [e.strip() for e in args.env_ids.split(",") if e.strip()]
        config.env.env_ids = env_ids
        if env_ids and args.env_id is None:
            config.env.env_id = env_ids[0]
    if args.action_mode is not None:
        config.env.action_mode = args.action_mode
    if args.seed is not None:
        config.env.seed = int(args.seed)
    if args.max_episode_steps is not None:
        config.env.max_episode_steps = int(args.max_episode_steps)
    if args.frame_skip is not None:
        config.env.frame_skip = int(args.frame_skip)

    if args.num_envs is not None:
        config.ppo.num_envs = max(1, int(args.num_envs))
    if args.rollout_steps is not None:
        config.ppo.rollout_steps = max(8, int(args.rollout_steps))
    if args.total_updates is not None:
        config.ppo.total_updates = max(1, int(args.total_updates))
    if args.epochs is not None:
        config.ppo.epochs = max(1, int(args.epochs))
    if args.minibatches is not None:
        config.ppo.minibatches = max(1, int(args.minibatches))
    if args.lr is not None:
        config.ppo.lr = float(args.lr)
    if args.rnd_lr is not None:
        config.ppo.rnd_lr = float(args.rnd_lr)
    if args.clip_range is not None:
        config.ppo.clip_range = float(args.clip_range)
    if args.entropy_coef is not None:
        config.ppo.entropy_coef = float(args.entropy_coef)
    if args.vf_coef is not None:
        config.ppo.vf_coef = float(args.vf_coef)
    if args.gamma_ext is not None:
        config.ppo.gamma_ext = float(args.gamma_ext)
    if args.gamma_int is not None:
        config.ppo.gamma_int = float(args.gamma_int)
    if args.gae_lambda is not None:
        config.ppo.gae_lambda = float(args.gae_lambda)
    if args.rnd_coef_start is not None:
        config.ppo.rnd_coef_start = float(args.rnd_coef_start)
    if args.rnd_coef_end is not None:
        config.ppo.rnd_coef_end = float(args.rnd_coef_end)
    if args.rnd_anneal_updates is not None:
        config.ppo.rnd_anneal_updates = max(1, int(args.rnd_anneal_updates))
    if args.rnd_loss_coef is not None:
        config.ppo.rnd_loss_coef = float(args.rnd_loss_coef)
    if args.rnd_max_grad_norm is not None:
        config.ppo.rnd_max_grad_norm = float(args.rnd_max_grad_norm)
    if args.advantage_scale is not None:
        config.ppo.advantage_scale = float(args.advantage_scale)

    if args.disable_lstm:
        config.ppo.use_lstm = False
    if args.disable_aux:
        config.ppo.use_aux_input = False
        config.ppo.aux_dim = 0
    if args.disable_pbt:
        config.pbt.enabled = False

    config.env.render = bool(args.render)
    config.logging.save_videos = bool(args.save_videos)
    return config
