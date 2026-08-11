"""MOSI stage-two multi-metric logging and checkpoint selection registry.

Always-computed validation metrics (coarse + continuous ridge / InfMasking) are
defined here so Lightning monitors and ModelCheckpoint callbacks stay in sync.

Continuous Acc-7 from the ridge probe is logged as ``ridge_acc7`` so it does
not collide with coarse-grained linear-probe ``acc7`` / Lightning ``acc1``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

# Lightning key -> (mode, human label). These are the metrics eligible for
# per-metric best-checkpoint saves.
MOSI_CHECKPOINT_METRIC_SPECS: Dict[str, Dict[str, str]] = {
    # Coarse linear probes (existing stage-2 path).
    "acc1": {"mode": "max", "label": "coarse_acc7"},  # legacy Lightning key
    "acc2": {"mode": "max", "label": "coarse_acc2"},
    "acc5": {"mode": "max", "label": "coarse_acc5"},
    "acc7": {"mode": "max", "label": "coarse_acc7"},
    # Continuous ridge + InfMasking probes (evaluation/mosi_full_eval.py).
    "mae": {"mode": "min", "label": "ridge_mae"},
    "corr": {"mode": "max", "label": "ridge_corr"},
    "ridge_acc7": {"mode": "max", "label": "ridge_acc7"},
    "acc2_nonzero": {"mode": "max", "label": "ridge_acc2_nonzero"},
    "acc2_haszero": {"mode": "max", "label": "ridge_acc2_haszero"},
    "infmasking_balanced_acc": {"mode": "max", "label": "infmasking_balanced_acc"},
    "infmasking_plain_acc": {"mode": "max", "label": "infmasking_plain_acc"},
}

# Default ``checkpoint_metrics=all`` set (scientific selection suite).
MOSI_CHECKPOINT_METRICS_ALL: Tuple[str, ...] = (
    "acc1",
    "acc2",
    "mae",
    "corr",
    "ridge_acc7",
    "acc2_nonzero",
    "infmasking_balanced_acc",
)

# Always logged to Lightning / probe_history (superset of checkpointable).
MOSI_LOG_METRIC_KEYS: Tuple[str, ...] = (
    "acc1",
    "acc2",
    "acc5",
    "acc7",
    "mae",
    "corr",
    "ridge_acc7",
    "acc2_nonzero",
    "f1_nonzero_weighted",
    "acc2_haszero",
    "f1_haszero_weighted",
    "infmasking_balanced_acc",
    "infmasking_plain_acc",
    "ridge_alpha",
    "ridge_selection_mae",
)


def is_better(value: float, best: float, *, mode: str) -> bool:
    """Strict improvement (ties do not beat the incumbent)."""
    if mode == "min":
        return float(value) < float(best)
    if mode == "max":
        return float(value) > float(best)
    raise ValueError(f"Unknown mode={mode!r}")


def is_better_or_equal(value: float, best: float, *, mode: str) -> bool:
    """Prefer incumbent on ties via caller (init uses >= / <=)."""
    if mode == "min":
        return float(value) <= float(best)
    if mode == "max":
        return float(value) >= float(best)
    raise ValueError(f"Unknown mode={mode!r}")


def parse_checkpoint_metrics(
    raw: Union[str, Sequence[Any], None],
    *,
    default: Sequence[str] = ("acc1",),
) -> List[str]:
    """Parse Hydra CLI / yaml ``checkpoint_metrics``.

    Accepts:
      * ``None`` → ``default``
      * ``\"all\"`` → :data:`MOSI_CHECKPOINT_METRICS_ALL`
      * comma-separated string ``\"mae,corr,acc2\"``
      * list / tuple of names
    """
    if raw is None:
        return list(default)
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return list(default)
        if text.lower() == "all":
            return list(MOSI_CHECKPOINT_METRICS_ALL)
        parts = [p.strip() for p in text.split(",") if p.strip()]
    else:
        parts = []
        for item in raw:
            s = str(item).strip()
            if not s:
                continue
            if s.lower() == "all":
                return list(MOSI_CHECKPOINT_METRICS_ALL)
            parts.append(s)
    if not parts:
        return list(default)
    unknown = [p for p in parts if p not in MOSI_CHECKPOINT_METRIC_SPECS]
    if unknown:
        raise ValueError(
            f"Unknown checkpoint_metrics={unknown}; "
            f"known={sorted(MOSI_CHECKPOINT_METRIC_SPECS)}"
        )
    # Preserve order, drop duplicates.
    seen = set()
    out: List[str] = []
    for p in parts:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def metric_mode(name: str) -> str:
    return str(MOSI_CHECKPOINT_METRIC_SPECS[name]["mode"])


def select_best_for_metric(
    *,
    metric: str,
    initial: Optional[float],
    best_trained: float,
    best_trained_epoch: int,
    trained_ckpt_path: str,
    init_fusion_path: str,
) -> Dict[str, Any]:
    """Init-vs-trained selection for one metric (prefer init on ties)."""
    mode = metric_mode(metric)
    init_val = float(initial) if initial is not None else (
        float("inf") if mode == "min" else float("-inf")
    )
    trained_ok = bool(trained_ckpt_path) and Path(trained_ckpt_path).is_file()
    if not trained_ok:
        return {
            "metric": metric,
            "mode": mode,
            "selected_type": "init",
            "selected_checkpoint": init_fusion_path,
            "best_epoch": -1,
            "initial_val": init_val,
            "best_val": init_val,
            "best_trained_val": float(best_trained),
            "best_trained_epoch": int(best_trained_epoch),
            "best_model_path": trained_ckpt_path,
        }
    # Prefer init when it is at least as good as trained.
    prefer_init = is_better_or_equal(init_val, float(best_trained), mode=mode)
    if prefer_init:
        return {
            "metric": metric,
            "mode": mode,
            "selected_type": "init",
            "selected_checkpoint": init_fusion_path,
            "best_epoch": -1,
            "initial_val": init_val,
            "best_val": init_val,
            "best_trained_val": float(best_trained),
            "best_trained_epoch": int(best_trained_epoch),
            "best_model_path": trained_ckpt_path,
        }
    return {
        "metric": metric,
        "mode": mode,
        "selected_type": "trained",
        "selected_checkpoint": trained_ckpt_path,
        "best_epoch": int(best_trained_epoch),
        "initial_val": init_val,
        "best_val": float(best_trained),
        "best_trained_val": float(best_trained),
        "best_trained_epoch": int(best_trained_epoch),
        "best_model_path": trained_ckpt_path,
    }


def sanitize_metric_filename(metric: str) -> str:
    """Safe fragment for ``selected_fusion_transformer_{metric}.pt``."""
    return metric.replace("/", "_")
