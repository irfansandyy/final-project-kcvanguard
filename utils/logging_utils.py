from __future__ import annotations

from pathlib import Path
import csv
import json


class MetricsLogger:
    def __init__(self, logs_dir: str) -> None:
        self.logs_dir = Path(logs_dir)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.logs_dir / "training_metrics.csv"
        self.json_path = self.logs_dir / "training_metrics.json"
        self._rows: list[dict] = []

        if not self.csv_path.exists():
            with open(self.csv_path, "w", newline="", encoding="utf-8") as fp:
                writer = csv.DictWriter(
                    fp,
                    fieldnames=[
                        "generation",
                        "envs",
                        "max_reward",
                        "avg_reward",
                        "max_distance",
                        "avg_distance",
                        "max_survival",
                        "avg_survival",
                        "max_fitness",
                        "avg_fitness",
                    ],
                )
                writer.writeheader()

    def log_generation(self, row: dict) -> None:
        self._rows.append(row)
        with open(self.csv_path, "a", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(row.keys()))
            writer.writerow(row)
        with open(self.json_path, "w", encoding="utf-8") as fp:
            json.dump(self._rows, fp, indent=2)

    @property
    def rows(self) -> list[dict]:
        return self._rows