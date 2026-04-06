from __future__ import annotations

import sys
import types
import warnings


def silence_gym_noise() -> None:
    """Silence known noisy Gym messages across main and spawned worker processes."""
    # Gym 0.26 prints a multi-line deprecation notice from gym/__init__.py by
    # importing gym_notices.notices and printing notices[__version__]. Override
    # that module early so the lookup returns no notice.
    if "gym_notices.notices" not in sys.modules:
        stub = types.ModuleType("gym_notices.notices")
        stub.notices = {}
        sys.modules["gym_notices.notices"] = stub

    # Gym environment-version warning (registration.py).
    warnings.filterwarnings(
        "ignore",
        category=UserWarning,
        message=r".*The environment .* is out of date\. You should consider upgrading to version `v\d+`\..*",
    )

    # Gym unmaintained warning.
    warnings.filterwarnings(
        "ignore",
        category=Warning,
        message=r"^Gym has been unmaintained since 2022.*",
    )
