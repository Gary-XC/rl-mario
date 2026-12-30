"""Structured JSONL metric logger for reproducible experiments and plotting."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class MetricLogger:
    """Append-only JSONL logger tracking wall-clock time and step metrics."""

    def __init__(self, log_path: str | Path) -> None:
        self.path = Path(log_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.start_time = time.perf_counter()
        self.records: list[dict[str, Any]] = []
        # Clear any previous run at the exact same path
        self.path.write_text("", encoding="utf-8")

    def log(self, step: int, **metrics: float | int | str) -> None:
        row: dict[str, Any] = {
            "step": int(step),
            "wall_time": round(time.perf_counter() - self.start_time, 3),
        }
        for k, v in metrics.items():
            if isinstance(v, (int, float)):
                row[k] = round(float(v), 5) if isinstance(v, float) else int(v)
            else:
                row[k] = v
        self.records.append(row)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    @staticmethod
    def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        with Path(path).open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows
