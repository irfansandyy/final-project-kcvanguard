from __future__ import annotations

from collections import deque
from typing import Any, Optional

import numpy as np
from PIL import Image

from config import EnvConfig, RewardConfig
from utils.gym_noise_control import silence_gym_noise
from utils.actions import maybe_wrap_action_space
from utils.reward import RewardShaper, RewardBreakdown

silence_gym_noise()


class MarioEnv:
    def __init__(self, env_config: EnvConfig, reward_config: RewardConfig) -> None:
        self.env_config = env_config
        self.reward_shaper = RewardShaper(reward_config)
        self.frame_stack: deque[np.ndarray] = deque(maxlen=env_config.stack_frames)

        try:
            import gym_super_mario_bros
        except ImportError as exc:
            raise ImportError(
                "gym-super-mario-bros is required. Install dependencies from requirements.txt."
            ) from exc

        try:
            try:
                self.env = gym_super_mario_bros.make(
                    env_config.env_id,
                    apply_api_compatibility=True,
                    disable_env_checker=True,
                )
            except TypeError:
                self.env = gym_super_mario_bros.make(env_config.env_id)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to create environment '{env_config.env_id}'. "
                "Use an env like SuperMarioBros-v0 or SuperMarioBros-1-1-v0."
            ) from exc

        self.env = maybe_wrap_action_space(self.env, env_config.action_mode)
        if hasattr(self.env, "seed"):
            self.env.seed(env_config.seed)

        self.n_actions = int(self.env.action_space.n)
        self._step_count = 0
        self.prev_info: dict[str, Any] = {}
        self.last_raw_frame: Optional[np.ndarray] = None

    def close(self) -> None:
        self.env.close()

    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        image = Image.fromarray(frame)
        if self.env_config.grayscale:
            image = image.convert("L")
        image = image.resize(
            (self.env_config.frame_width, self.env_config.frame_height),
            Image.Resampling.BILINEAR,
        )
        frame = np.asarray(image)
        if self.env_config.normalize:
            frame = frame.astype(np.float32) / 255.0
        else:
            frame = frame.astype(np.float32)
        return frame

    def _stacked_state(self) -> np.ndarray:
        return np.stack(list(self.frame_stack), axis=0)

    def reset(self, seed: Optional[int] = None) -> tuple[np.ndarray, dict[str, Any]]:
        self.reward_shaper.reset()
        self._step_count = 0

        try:
            obs = self.env.reset(seed=self.env_config.seed if seed is None else seed)
        except TypeError:
            obs = self.env.reset()
        info = {}
        if isinstance(obs, tuple):
            obs, info = obs

        self.last_raw_frame = np.asarray(obs)

        processed = self._preprocess(obs)
        self.frame_stack.clear()
        for _ in range(self.env_config.stack_frames):
            self.frame_stack.append(processed)

        self.prev_info = info or {}
        return self._stacked_state(), info

    def step(
        self,
        action_idx: int,
        render: bool = False,
    ) -> tuple[np.ndarray, float, bool, dict[str, Any], RewardBreakdown]:
        action = int(action_idx)

        total_reward = 0.0
        done = False
        final_info: dict[str, Any] = {}
        breakdown: Optional[RewardBreakdown] = None
        frame = None

        for _ in range(self.env_config.frame_skip):
            output = self.env.step(action)
            if len(output) == 5:
                frame, _, terminated, truncated, info = output
                done = bool(terminated or truncated)
            else:
                frame, _, done, info = output

            self.last_raw_frame = np.asarray(frame)

            breakdown = self.reward_shaper.compute(self.prev_info, info, done)
            total_reward += breakdown.total
            self.prev_info = info
            final_info = info
            self._step_count += 1

            if render:
                self.env.render()
            if done:
                break

        processed = self._preprocess(frame)
        self.frame_stack.append(processed)

        if self._step_count >= self.env_config.max_episode_steps:
            done = True

        assert breakdown is not None
        return self._stacked_state(), total_reward, done, final_info, breakdown

    def get_last_raw_frame(self) -> Optional[np.ndarray]:
        if self.last_raw_frame is None:
            return None
        return self.last_raw_frame.copy()