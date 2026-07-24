"""Machine-readable stage-two UR-FUNNY result rows and summaries."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


@dataclass
class Stage2ResultRow:
    seed: int
    variant: str
    stage1_checkpoint: str
    stage1_checkpoint_sha256: str
    stage2_checkpoint: str
    asset_path: str
    direction: str
    sampler: str
    M: int
    K: int
    ESS_target: float
    temperature: float
    lambda_base: float
    lambda_syn: float
    beta_keep: float
    learning_rate: float
    best_epoch: int
    initial_val_acc1: float
    best_val_acc1: float
    stage1_test_acc1_matched_loader: float
    stage2_test_acc1: float
    paired_test_delta: float = field(init=False)

    def __post_init__(self) -> None:
        self.paired_test_delta = float(self.stage2_test_acc1) - float(
            self.stage1_test_acc1_matched_loader
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def write_results_jsonl(rows: Sequence[Stage2ResultRow], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row.to_dict()) + "\n")


def write_results_csv(rows: Sequence[Stage2ResultRow], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fieldnames = list(rows[0].to_dict().keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow(row.to_dict())


def summarize_paired_deltas(rows: Sequence[Stage2ResultRow]) -> Dict[str, Any]:
    deltas = [float(r.paired_test_delta) for r in rows]
    if not deltas:
        return {"n": 0, "mean_delta": float("nan"), "std_delta": float("nan")}
    mean = sum(deltas) / len(deltas)
    var = sum((d - mean) ** 2 for d in deltas) / max(len(deltas) - 1, 1)
    return {
        "n": len(deltas),
        "mean_delta": mean,
        "std_delta": math.sqrt(var),
        "per_seed": [
            {
                "seed": r.seed,
                "variant": r.variant,
                "delta": r.paired_test_delta,
                "stage1_test_acc1": r.stage1_test_acc1_matched_loader,
                "stage2_test_acc1": r.stage2_test_acc1,
            }
            for r in rows
        ],
    }
