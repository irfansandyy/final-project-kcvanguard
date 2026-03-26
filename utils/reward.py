from __future__ import annotations

from collections import deque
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
        self.recent_positions: deque[float] = deque(maxlen=config.stillness_window)
        self._segment_start_x: float | None = None
        self._segment_best_x: float | None = None
        self._global_offset: float = 0.0
        self._best_global_progress: float | None = None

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
        self.recent_positions.clear()
        self._segment_start_x = None
        self._segment_best_x = None
        self._global_offset = 0.0
        self._best_global_progress = None

    def _current_global_progress(self, curr_x: float) -> float:
        if self._segment_start_x is None:
            self._segment_start_x = curr_x
            self._segment_best_x = curr_x
        assert self._segment_start_x is not None
        return self._global_offset + (curr_x - self._segment_start_x)

    def compute(
        self,
        prev_info: dict[str, Any],
        curr_info: dict[str, Any],
        done: bool,
    ) -> RewardBreakdown:
        # Some gym/gym-super-mario-bros versions return an empty info dict on reset.
        # If we treat missing previous metrics as zeros, the first step can get a
        # large fake progress reward (e.g., 0 -> 40) even if the agent never moved.
        if not prev_info:
            prev = self.extract_metrics(curr_info)
        else:
            prev = self.extract_metrics(prev_info)
        curr = self.extract_metrics(curr_info)

        flag_get = bool(curr_info.get("flag_get", False))

        dx = curr["x_pos"] - prev["x_pos"]
        # In some levels (notably 8-4), transitions can reset x_pos.
        transition_reset = dx < float(getattr(self.config, "transition_reset_dx_threshold", -50.0))
        if transition_reset:
            dx = 0.0
        score_delta = curr["score"] - prev["score"]

        # Track segment-wise progress and build a "global progress" estimate that
        # remains monotonic across room transitions.
        curr_x = float(curr["x_pos"])
        if self._segment_start_x is None:
            self._segment_start_x = curr_x
            self._segment_best_x = curr_x

        assert self._segment_start_x is not None
        assert self._segment_best_x is not None

        # Update best within the current segment.
        self._segment_best_x = max(self._segment_best_x, curr_x)

        if transition_reset:
            segment_advance = float(self._segment_best_x - self._segment_start_x)
            min_adv = float(getattr(self.config, "transition_min_segment_advance", 0.0))
            if segment_advance >= min_adv:
                self._global_offset += segment_advance
            # Start a new segment after the transition.
            self._segment_start_x = curr_x
            self._segment_best_x = curr_x

        curr_global_progress = self._current_global_progress(curr_x)

        # Reward only *new* best global progress.
        if self._best_global_progress is None:
            self._best_global_progress = curr_global_progress
        delta_best = max(0.0, curr_global_progress - self._best_global_progress)
        if curr_global_progress > self._best_global_progress:
            self._best_global_progress = curr_global_progress

        progress_term = float(delta_best) * self.config.progress_weight
        score_term = score_delta * self.config.score_weight
        survival_term = self.config.survival_weight

        # Stillness should be based on global progress, not room-local x_pos.
        self.recent_positions.append(curr_global_progress)
        stillness_term = 0.0
        if len(self.recent_positions) == self.recent_positions.maxlen:
            movement_window = max(self.recent_positions) - min(self.recent_positions)
            if movement_window < 2.0:
                stillness_term = self.config.stillness_penalty

        left_term = 0.0
        if dx < 0:
            left_term = self.config.left_movement_penalty * abs(dx)

        jump_term = 0.0
        if curr["y_pos"] > prev["y_pos"] and dx > 0:
            jump_term = self.config.jump_bonus

        transition_term = 0.0
        if transition_reset:
            transition_term = getattr(self.config, "transition_penalty", 0.0)

        death_term = 0.0
        finish_term = 0.0
        if done:
            # `gym-super-mario-bros` info is not always consistent across wrappers.
            # Penalize any termination that isn't a successful level completion.
            if flag_get:
                finish_term = getattr(self.config, "finish_bonus", 0.0)
            else:
                death_term = self.config.death_penalty

            # Optional extra penalty for losing a life, when the signal is available.
            if curr["lives"] < prev["lives"]:
                death_term += getattr(self.config, "life_loss_penalty", 0.0)

        total = (
            progress_term
            + score_term
            + survival_term
            + stillness_term
            + death_term
            + left_term
            + jump_term
            + transition_term
            + finish_term
        )
        total = float(np.clip(total, -self.config.max_abs_reward, self.config.max_abs_reward))

        return RewardBreakdown(
            total=total,
            progress=progress_term,
            score=score_term,
            survival=survival_term,
            stillness=stillness_term,
            death=death_term,
            left_penalty=left_term,
            jump_bonus=jump_term,
            finish=finish_term,
        )