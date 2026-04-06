from __future__ import annotations

from pathlib import Path
from utils.gym_noise_control import silence_gym_noise

silence_gym_noise()

from config import TrainConfig, apply_overrides, parse_args, save_config_snapshot
from trainer import EvolutionTrainer


def main() -> None:
    args = parse_args()
    config = apply_overrides(TrainConfig(), args)
    config.ensure_dirs()

    save_config_snapshot(config, str(Path(config.logging.output_dir) / "run_config.json"))

    trainer = EvolutionTrainer(config)
    trainer.train()


if __name__ == "__main__":
    main()