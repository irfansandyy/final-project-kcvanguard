from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


def _get_first(info: dict[str, Any], keys: list[str], default: float = 0.0) -> float:
    for key in keys:
        if key in info:
            try:
                return float(info[key])
            except (TypeError, ValueError):
                return default
    return default


@dataclass
class RewardBreakdown:
    total: float
    progress: float
    score: float
    survival: float
    stillness: float
    death: float
    left_penalty: float
    jump_bonus: float
    finish: float


class RewardShaper:
    def __init__(self, config: Any) -> None:
        self.config = config
        self.best_x: float | None = None
        self.prev_x: float | None = None
        self.prev_score: float | None = None
        self.idle_steps: int = 0

    @staticmethod
    def extract_metrics(info: dict[str, Any]) -> dict[str, float]:
        x_pos = _get_first(info, ["x", "x_pos", "screen_x", "distance"])
        score = _get_first(info, ["score", "points"])
        lives = _get_first(info, ["lives", "life"], default=2.0)
        timer = _get_first(info, ["time", "timer"], default=0.0)
        y_pos = _get_first(info, ["y", "y_pos", "screen_y"], default=0.0)
        return {
            "x_pos": x_pos,
            "score": score,
            "lives": lives,
            "timer": timer,
            "y_pos": y_pos,
        }

    def reset(self) -> None:
        self.best_x = None
        self.prev_x = None
        self.prev_score = None
        self.idle_steps = 0

    def compute(
        self,
        prev_info: dict[str, Any],
        curr_info: dict[str, Any],
        done: bool,
    ) -> RewardBreakdown:
        if not prev_info:
            prev = self.extract_metrics(curr_info)
        else:
            prev = self.extract_metrics(prev_info)
        curr = self.extract_metrics(curr_info)

        x = float(curr["x_pos"])
        prev_x = float(prev["x_pos"])
        score = float(curr["score"])
        prev_score = float(prev["score"])

        if self.best_x is None:
            self.best_x = x
        if self.prev_x is None:
            self.prev_x = x
        if self.prev_score is None:
            self.prev_score = score

        dx = x - prev_x
        dscore = max(0.0, score - prev_score)

        # Reward only newly achieved best x to avoid left-right farming.
        delta_best = max(0.0, x - self.best_x)
        if x > self.best_x:
            self.best_x = x

        progress = min(delta_best, float(getattr(self.config, "progress_clip", 8.0))) * float(
            self.config.progress_weight
        )
        score_term = min(dscore, 200.0) * float(self.config.score_weight)
        survival_term = float(self.config.survival_weight)

        left_term = 0.0
        if dx < 0.0:
            left_term = float(self.config.left_movement_penalty) * min(
                abs(dx), float(getattr(self.config, "backward_dx_clip", 6.0))
            )

        # Dense forward movement signal improves PPO credit assignment between sparse "new best x" events.
        forward_term = 0.0
        if dx > 0.0:
            forward_term = min(dx, float(getattr(self.config, "forward_dx_clip", 3.0))) * float(
                getattr(self.config, "forward_movement_weight", 0.0)
            )

        if delta_best <= float(getattr(self.config, "idle_progress_epsilon", 0.1)):
            self.idle_steps += 1
        else:
            self.idle_steps = 0

        stillness_term = 0.0
        if self.idle_steps >= int(self.config.stillness_window):
            stillness_term = float(self.config.stillness_penalty)

        finish_term = 0.0
        death_term = 0.0
        if done:
            if bool(curr_info.get("flag_get", False)):
                finish_term = float(getattr(self.config, "finish_bonus", 200.0))
            else:
                death_term = float(self.config.death_penalty)
                if curr_info.get("time", curr_info.get("timer", 1)) == 0:
                    death_term += float(getattr(self.config, "timeout_penalty", 0.0))

        total = progress + score_term + survival_term + stillness_term + death_term + left_term + forward_term + finish_term
        total = float(np.clip(total, -self.config.max_abs_reward, self.config.max_abs_reward))

        self.prev_x = x
        self.prev_score = score

        return RewardBreakdown(
            total=total,
            progress=progress,
            score=score_term,
            survival=survival_term,
            stillness=stillness_term,
            death=death_term,
            left_penalty=left_term,
            jump_bonus=forward_term,
            finish=finish_term,
        )
