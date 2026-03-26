from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt


def _plot_metric(
    rows: list[dict],
    max_key: str,
    avg_key: str,
    title: str,
    y_label: str,
    output_path: Path,
) -> None:
    generations = [r["generation"] for r in rows]
    max_vals = [r[max_key] for r in rows]
    avg_vals = [r[avg_key] for r in rows]

    plt.figure(figsize=(10, 5))
    plt.plot(generations, max_vals, label=f"Max {y_label}")
    plt.plot(generations, avg_vals, label=f"Avg {y_label}")
    plt.title(title)
    plt.xlabel("Generation")
    plt.ylabel(y_label)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def save_training_plots(rows: list[dict], plots_dir: str) -> None:
    if not rows:
        return

    out_dir = Path(plots_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    _plot_metric(
        rows,
        max_key="max_reward",
        avg_key="avg_reward",
        title="Reward vs Generation",
        y_label="Reward",
        output_path=out_dir / "reward_vs_generation.png",
    )
    _plot_metric(
        rows,
        max_key="max_distance",
        avg_key="avg_distance",
        title="Distance vs Generation",
        y_label="Distance",
        output_path=out_dir / "distance_vs_generation.png",
    )
    _plot_metric(
        rows,
        max_key="max_survival",
        avg_key="avg_survival",
        title="Survival vs Generation",
        y_label="Survival Steps",
        output_path=out_dir / "survival_vs_generation.png",
    )