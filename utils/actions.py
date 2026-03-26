from __future__ import annotations

from typing import Any, Sequence


def action_mode_names() -> tuple[str, ...]:
    return ("full", "right_only", "simple", "complex")


def _mode_actions(mode: str) -> Sequence[Sequence[str]]:
    from gym_super_mario_bros.actions import COMPLEX_MOVEMENT, RIGHT_ONLY, SIMPLE_MOVEMENT

    normalized = mode.lower()
    if normalized == "right_only":
        return RIGHT_ONLY
    if normalized == "simple":
        return SIMPLE_MOVEMENT
    if normalized == "complex":
        return COMPLEX_MOVEMENT
    return ()


def maybe_wrap_action_space(env: Any, mode: str) -> Any:
    from nes_py.wrappers import JoypadSpace

    normalized = mode.lower()
    if normalized == "full":
        return env
    legal_actions = _mode_actions(normalized)
    if not legal_actions:
        raise ValueError(
            f"Unsupported action mode '{mode}'. Valid values: {', '.join(action_mode_names())}"
        )
    return JoypadSpace(env, legal_actions)


def describe_action_mode(mode: str) -> str:
    normalized = mode.lower()
    if normalized == "full":
        return "Full NES action space (256 discrete actions)"
    if normalized == "right_only":
        return "RIGHT_ONLY action set"
    if normalized == "simple":
        return "SIMPLE_MOVEMENT action set"
    if normalized == "complex":
        return "COMPLEX_MOVEMENT action set"
    return f"Custom mode '{mode}'"