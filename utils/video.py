from __future__ import annotations

from math import ceil
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image


def save_gif(frames: Sequence[np.ndarray], output_path: str, fps: int = 30) -> None:
    if not frames:
        return

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    pil_frames = [Image.fromarray(frame.astype(np.uint8)) for frame in frames]
    frame_duration_ms = max(1, int(1000 / max(1, fps)))
    pil_frames[0].save(
        output_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=frame_duration_ms,
        loop=0,
    )


def combine_parallel_episode_grid(
    episodes: Sequence[Sequence[np.ndarray]],
    max_cols: int = 5,
    gutter: int = 2,
) -> list[np.ndarray]:
    valid_episodes = [ep for ep in episodes if ep]
    if not valid_episodes:
        return []

    first_frame = np.asarray(valid_episodes[0][0])
    frame_h, frame_w = first_frame.shape[:2]
    channels = 1 if first_frame.ndim == 2 else first_frame.shape[2]

    n = len(valid_episodes)
    cols = min(max_cols, n)
    rows = int(ceil(n / cols))

    canvas_h = rows * frame_h + (rows - 1) * gutter
    canvas_w = cols * frame_w + (cols - 1) * gutter

    total_steps = max(len(ep) for ep in valid_episodes)
    output_frames: list[np.ndarray] = []

    for step_idx in range(total_steps):
        if channels == 1:
            canvas = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
        else:
            canvas = np.zeros((canvas_h, canvas_w, channels), dtype=np.uint8)

        for episode_idx, episode in enumerate(valid_episodes):
            frame = np.asarray(episode[min(step_idx, len(episode) - 1)])
            row = episode_idx // cols
            col = episode_idx % cols

            y0 = row * (frame_h + gutter)
            x0 = col * (frame_w + gutter)
            canvas[y0 : y0 + frame_h, x0 : x0 + frame_w] = frame

        output_frames.append(canvas)

    return output_frames
