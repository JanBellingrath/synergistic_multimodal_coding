"""MOSI full evaluation on the official fixed split.

For any frozen MOSI representation checkpoint (InfMasking, CoMM, SynFoNCE, or
baseline), produces one integrated evaluation:

* Original MOSI regression metrics: MAE and Pearson correlation
* Modern MOSI metrics: Acc-7, nonzero Acc-2/F1, Has0 Acc-2/F1
* Exact-length InfMasking-compatible binary linear-probe score
* Stage-one Multibench padded probe path (``LinearProbingCallback``), the
  protocol behind checkpoint filenames such as ``acc1=0.7032``

By default MAE / Corr / Acc-7 / exact-length InfMasking metrics are reported on
the **test** split (hyperparameters tuned on val). Use ``--score-splits val``,
``test``, or ``both`` to choose which official split(s) to score.

This is *not* the literal 2016 five-fold MOSI protocol. It reports original and
modern MOSI metrics on the official fixed split, plus InfMasking linear-probe
reproduction under both the exact-length and Multibench padded loader paths.

Exact-length feature extraction is performed once per split and reused for the
ridge + exact-length InfMasking probes. The Multibench path extracts separately
through ``LinearProbingCallback`` (padded batches, binary labels).
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import subprocess
import sys
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

# Allow ``python evaluation/mosi_full_eval.py`` from the InfMasking root.
_INF = Path(__file__).resolve().parents[1]
if str(_INF) not in sys.path:
    sys.path.insert(0, str(_INF))

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from evaluation.linear_probe import evaluate_linear_probe, train_linear_probe

logger = logging.getLogger("mosi_full_eval")

SCORE_SPLITS = ("val", "test")

SPLIT_METRIC_KEYS = (
    "mae",
    "corr",
    "acc7",
    "acc2_nonzero",
    "f1_nonzero_weighted",
    "acc2_haszero",
    "f1_haszero_weighted",
    "infmasking_balanced_acc",
    "infmasking_plain_acc",
    "ridge_alpha",
    "ridge_selection_mae",
    "n_eval",
)

PRIMARY_KEYS = (
    "method",
    "seed",
    "scored_split",
    *SPLIT_METRIC_KEYS,
    "multibench_val_acc1",
    "multibench_test_acc1",
)

RIDGE_ALPHAS = 10.0 ** (np.arange(-12, 13) / 2.0)


# ---------------------------------------------------------------------------
# Pure metrics
# ---------------------------------------------------------------------------


def compute_mosi_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    ridge_alpha: float,
    ridge_val_mae: float,
) -> Dict[str, Union[float, int]]:
    """Compute original + modern MOSI metrics from one continuous prediction.

    Both arguments must be 1-D ``float64`` arrays of equal nonzero length.
    Acc-7 / Acc-2 / F1 are derived from the same ``y_pred`` (no second probe).
    """
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError("y_true and y_pred must be one-dimensional")
    if y_true.shape != y_pred.shape:
        raise ValueError(f"shape mismatch: y_true={y_true.shape} y_pred={y_pred.shape}")
    if y_true.size == 0:
        raise ValueError("y_true / y_pred must be nonempty")

    mae = float(np.mean(np.abs(y_pred - y_true)))

    if np.var(y_pred) == 0.0 or np.var(y_true) == 0.0:
        warnings.warn(
            "Zero variance in y_pred or y_true; Pearson corr is NaN",
            RuntimeWarning,
            stacklevel=2,
        )
        corr = float("nan")
    else:
        corr = float(np.corrcoef(y_pred, y_true)[0, 1])

    pred7 = np.rint(np.clip(y_pred, -3.0, 3.0)).astype(np.int64)
    true7 = np.rint(np.clip(y_true, -3.0, 3.0)).astype(np.int64)
    acc7 = float(accuracy_score(true7, pred7))

    mask = y_true != 0
    true_nonzero = (y_true[mask] > 0).astype(np.int64)
    pred_nonzero = (y_pred[mask] > 0).astype(np.int64)
    if true_nonzero.size == 0:
        acc2_nonzero = float("nan")
        f1_nonzero = float("nan")
    else:
        acc2_nonzero = float(accuracy_score(true_nonzero, pred_nonzero))
        f1_nonzero = float(
            f1_score(
                true_nonzero,
                pred_nonzero,
                labels=[0, 1],
                average="weighted",
                zero_division=0,
            )
        )

    true_haszero = (y_true >= 0).astype(np.int64)
    pred_haszero = (y_pred >= 0).astype(np.int64)
    acc2_haszero = float(accuracy_score(true_haszero, pred_haszero))
    f1_haszero = float(
        f1_score(
            true_haszero,
            pred_haszero,
            labels=[0, 1],
            average="weighted",
            zero_division=0,
        )
    )

    n_zero = int(np.sum(y_true == 0))
    return {
        "mae": mae,
        "corr": corr,
        "acc7": acc7,
        "acc2_nonzero": acc2_nonzero,
        "f1_nonzero_weighted": f1_nonzero,
        "acc2_haszero": acc2_haszero,
        "f1_haszero_weighted": f1_haszero,
        "n_eval": int(y_true.size),
        "n_zero": n_zero,
        "n_nonzero": int(y_true.size - n_zero),
        "ridge_alpha": float(ridge_alpha),
        "ridge_selection_mae": float(ridge_val_mae),
        # Backward-compatible alias used in earlier result dumps.
        "ridge_val_mae": float(ridge_val_mae),
        "n_test": int(y_true.size),
    }


# ---------------------------------------------------------------------------
# Continuous ridge probe
# ---------------------------------------------------------------------------


def _ridge_pipeline(alpha: float) -> Pipeline:
    return Pipeline(
        [
            ("scale", StandardScaler()),
            ("ridge", Ridge(alpha=float(alpha), fit_intercept=True, solver="svd")),
        ]
    )


def select_ridge_alpha(
    H_train: np.ndarray,
    y_train: np.ndarray,
    H_val: np.ndarray,
    y_val: np.ndarray,
    alphas: Sequence[float] = RIDGE_ALPHAS,
) -> Tuple[float, float]:
    """Pick alpha by lowest validation MAE; ties → smaller alpha.

    Fits on train only. Never touches test data.
    """
    H_train = np.asarray(H_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).reshape(-1)
    H_val = np.asarray(H_val, dtype=np.float64)
    y_val = np.asarray(y_val, dtype=np.float64).reshape(-1)

    best_alpha: Optional[float] = None
    best_mae = float("inf")
    for alpha in alphas:
        pipe = _ridge_pipeline(alpha)
        pipe.fit(H_train, y_train)
        pred = pipe.predict(H_val)
        mae = float(np.mean(np.abs(pred - y_val)))
        if mae < best_mae or (mae == best_mae and (best_alpha is None or alpha < best_alpha)):
            best_mae = mae
            best_alpha = float(alpha)
    if best_alpha is None:
        raise RuntimeError("Ridge alpha search failed")
    return best_alpha, best_mae


def fit_ridge_predict(
    H_fit: np.ndarray,
    y_fit: np.ndarray,
    H_eval: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Fresh pipeline fit on ``H_fit``; predict ``H_eval`` once."""
    pipe = _ridge_pipeline(alpha)
    pipe.fit(
        np.asarray(H_fit, dtype=np.float64),
        np.asarray(y_fit, dtype=np.float64).reshape(-1),
    )
    return np.asarray(pipe.predict(np.asarray(H_eval, dtype=np.float64)), dtype=np.float64)


def run_ridge_probe(
    H_train: np.ndarray,
    y_train: np.ndarray,
    H_val: np.ndarray,
    y_val: np.ndarray,
    H_eval: np.ndarray,
    y_eval: np.ndarray,
    *,
    score_split: str,
    alphas: Sequence[float] = RIDGE_ALPHAS,
    holdout_train_size: float = 0.6,
    holdout_seed: int = 48,
) -> Tuple[Dict[str, Union[float, int]], np.ndarray]:
    """Ridge probe with a leak-safe protocol for the requested score split.

    * ``score_split="test"``: select alpha on official val, refit train+val, score test.
    * ``score_split="val"``: select alpha on a train holdout, refit full train, score val.
      Official val is never used for alpha selection; test is never touched.
    """
    if score_split not in SCORE_SPLITS:
        raise ValueError(f"score_split must be one of {SCORE_SPLITS}, got {score_split!r}")

    H_train = np.asarray(H_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).reshape(-1)
    H_val = np.asarray(H_val, dtype=np.float64)
    y_val = np.asarray(y_val, dtype=np.float64).reshape(-1)
    H_eval = np.asarray(H_eval, dtype=np.float64)
    y_eval = np.asarray(y_eval, dtype=np.float64).reshape(-1)

    if score_split == "test":
        alpha, selection_mae = select_ridge_alpha(
            H_train, y_train, H_val, y_val, alphas=alphas
        )
        H_fit = np.concatenate([H_train, H_val], axis=0)
        y_fit = np.concatenate([y_train, y_val], axis=0)
    else:
        from sklearn.model_selection import ShuffleSplit

        tr_idx, ho_idx = next(
            ShuffleSplit(
                n_splits=1, train_size=holdout_train_size, random_state=holdout_seed
            ).split(H_train)
        )
        alpha, selection_mae = select_ridge_alpha(
            H_train[tr_idx],
            y_train[tr_idx],
            H_train[ho_idx],
            y_train[ho_idx],
            alphas=alphas,
        )
        H_fit, y_fit = H_train, y_train

    y_pred = fit_ridge_predict(H_fit, y_fit, H_eval, alpha)
    metrics = compute_mosi_metrics(
        y_eval, y_pred, ridge_alpha=alpha, ridge_val_mae=selection_mae
    )
    metrics["scored_split"] = score_split
    return metrics, y_pred


# ---------------------------------------------------------------------------
# Exact InfMasking binary probe
# ---------------------------------------------------------------------------


def _to_infmasking_binary(y_continuous: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
    """InfMasking MOSI binary labels: 1 if y > 0 else 0 (neutrals stay in class 0)."""
    if torch.is_tensor(y_continuous):
        y = y_continuous.detach().cpu().float().reshape(-1)
    else:
        y = torch.as_tensor(np.asarray(y_continuous, dtype=np.float64).reshape(-1), dtype=torch.float32)
    return (y > 0).long()


def run_infmasking_binary_probe(
    H_train: torch.Tensor,
    y_train: Union[np.ndarray, torch.Tensor],
    H_val: torch.Tensor,
    y_val: Union[np.ndarray, torch.Tensor],
    H_test: torch.Tensor,
    y_test: Union[np.ndarray, torch.Tensor],
    *,
    score_split: str = "test",
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Exact InfMasking linear probe on unprojected fusion features (no scaling).

    Uses the repository ``evaluate_linear_probe`` with the official InfMasking
    settings. ``infmasking_balanced_acc`` is the renamed ``acc1`` (macro mean
    per-class recall for two classes).

    * ``score_split="test"``: official val for cost search, refit train+val, score test
      (``LinearProbingCallback.linear_probing`` / ``mode=test``).
    * ``score_split="val"``: cost search on a train holdout, score official val
      (``LinearProbingCallback.val_linear_probing`` / checkpoint monitor).
    """
    if score_split not in SCORE_SPLITS:
        raise ValueError(f"score_split must be one of {SCORE_SPLITS}, got {score_split!r}")
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr_x = H_train.detach().to(device=device, dtype=torch.float32)
    va_x = H_val.detach().to(device=device, dtype=torch.float32)
    te_x = H_test.detach().to(device=device, dtype=torch.float32)
    tr_y = _to_infmasking_binary(y_train).to(device)
    va_y = _to_infmasking_binary(y_val).to(device)
    te_y = _to_infmasking_binary(y_test).to(device)

    if score_split == "test":
        scores = evaluate_linear_probe(
            train_feats=tr_x,
            train_labels=tr_y,
            test_feats=te_x,
            test_labels=te_y,
            val_feats=va_x,
            val_labels=va_y,
            use_mean_accuracy=True,
            use_sklearn=False,
            fastsearch=False,
            max_iter=100,
            combine_trainval=True,
            logging_level="WARNING",
        )
        clf = train_linear_probe(
            tr_x,
            tr_y,
            va_x,
            va_y,
            use_mean_accuracy=True,
            max_iter=100,
            combine_trainval=True,
            use_sklearn=False,
            multilabel=False,
            fastsearch=False,
            logger=logging.getLogger("Linear probing"),
        )
        pred = clf.predict(te_x).detach().cpu().numpy().astype(np.int64)
        gold = te_y.detach().cpu().numpy().astype(np.int64)
    else:
        # Exact stage-one val protocol: holdout from train; score official val.
        scores = evaluate_linear_probe(
            train_feats=tr_x,
            train_labels=tr_y,
            test_feats=va_x,
            test_labels=va_y,
            val_feats=None,
            val_labels=None,
            use_mean_accuracy=True,
            use_sklearn=False,
            fastsearch=False,
            max_iter=100,
            combine_trainval=True,
            logging_level="WARNING",
        )
        # Rebuild the same train/holdout that evaluate_linear_probe used.
        from sklearn.model_selection import StratifiedShuffleSplit

        tr_idx, ho_idx = next(
            StratifiedShuffleSplit(train_size=0.6, random_state=48).split(
                np.ones((len(tr_x), 1)), tr_y.detach().cpu().numpy()
            )
        )
        clf = train_linear_probe(
            tr_x[tr_idx],
            tr_y[tr_idx],
            tr_x[ho_idx],
            tr_y[ho_idx],
            use_mean_accuracy=True,
            max_iter=100,
            combine_trainval=True,
            use_sklearn=False,
            multilabel=False,
            fastsearch=False,
            logger=logging.getLogger("Linear probing"),
        )
        pred = clf.predict(va_x).detach().cpu().numpy().astype(np.int64)
        gold = va_y.detach().cpu().numpy().astype(np.int64)

    balanced = float(scores["acc1"])
    cm = confusion_matrix(gold, pred, labels=[0, 1]).tolist()
    recalls = recall_score(gold, pred, labels=[0, 1], average=None, zero_division=0)
    return {
        "infmasking_balanced_acc": balanced,
        "infmasking_plain_acc": float(accuracy_score(gold, pred)),
        "infmasking_recall_nonpositive": float(recalls[0]),
        "infmasking_recall_positive": float(recalls[1]),
        "infmasking_confusion_matrix": cm,  # rows=gold, cols=prediction
        "infmasking_y_pred": pred,
        "scored_split": score_split,
    }


# ---------------------------------------------------------------------------
# Feature cache
# ---------------------------------------------------------------------------


@dataclass
class FeatureCache:
    """Cached unprojected fusion representations for one checkpoint."""

    H_train: torch.Tensor
    y_train: np.ndarray
    H_val: torch.Tensor
    y_val: np.ndarray
    H_test: torch.Tensor
    y_test: np.ndarray
    ids_train: Optional[List[str]] = None
    ids_val: Optional[List[str]] = None
    ids_test: Optional[List[str]] = None
    extract_counts: Dict[str, int] = field(default_factory=dict)

    @property
    def dim(self) -> int:
        return int(self.H_train.shape[1])

    def numpy_views(self) -> Dict[str, np.ndarray]:
        return {
            "H_train": self.H_train.detach().cpu().numpy().astype(np.float64, copy=False),
            "y_train": np.asarray(self.y_train, dtype=np.float64).reshape(-1),
            "H_val": self.H_val.detach().cpu().numpy().astype(np.float64, copy=False),
            "y_val": np.asarray(self.y_val, dtype=np.float64).reshape(-1),
            "H_test": self.H_test.detach().cpu().numpy().astype(np.float64, copy=False),
            "y_test": np.asarray(self.y_test, dtype=np.float64).reshape(-1),
        }


def _assert_continuous_labels(y: np.ndarray, split: str) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if y.ndim != 1 or y.size == 0:
        raise AssertionError(f"{split}: labels must have shape (N,), got {y.shape}")
    uniq = set(np.unique(y).tolist())
    if uniq.issubset({0.0, 1.0}):
        raise AssertionError(
            f"{split}: labels look binary {{0,1}}; expected continuous MOSI in [-3, 3]"
        )
    if not np.isfinite(y).all():
        raise AssertionError(f"{split}: non-finite labels")
    if np.any(y < -3.0) or np.any(y > 3.0):
        raise AssertionError(f"{split}: labels outside [-3, 3]")
    return y


def _validate_cache(cache: FeatureCache) -> None:
    for name, H, y in (
        ("train", cache.H_train, cache.y_train),
        ("val", cache.H_val, cache.y_val),
        ("test", cache.H_test, cache.y_test),
    ):
        if H.ndim != 2:
            raise AssertionError(f"{name}: expected H shape (N, D), got {tuple(H.shape)}")
        if len(H) != len(y):
            raise AssertionError(f"{name}: len(H)={len(H)} != len(y)={len(y)}")
        if not torch.isfinite(H).all():
            raise AssertionError(f"{name}: non-finite representations")
        _assert_continuous_labels(y, name)

    id_sets = []
    for ids in (cache.ids_train, cache.ids_val, cache.ids_test):
        if ids is not None:
            id_sets.append(set(ids))
    if len(id_sets) == 3:
        for a, b, pair in (
            (id_sets[0], id_sets[1], "train/val"),
            (id_sets[0], id_sets[2], "train/test"),
            (id_sets[1], id_sets[2], "val/test"),
        ):
            overlap = a & b
            if overlap:
                raise AssertionError(f"split IDs overlap ({pair}): e.g. {next(iter(overlap))}")


def extract_feature_cache(
    extract_fn: Callable,
    train_loader,
    val_loader,
    test_loader,
    *,
    ids_train: Optional[List[str]] = None,
    ids_val: Optional[List[str]] = None,
    ids_test: Optional[List[str]] = None,
) -> FeatureCache:
    """Extract fusion features once per split (caller supplies ``extract_fn``)."""
    counts = {"train": 0, "val": 0, "test": 0}

    def _one(name: str, loader):
        counts[name] += 1
        H, y = extract_fn(loader)
        H = H.detach().cpu()
        if H.ndim > 2:
            H = H.view(H.shape[0], -1)
        y_np = y.detach().cpu().numpy().astype(np.float64).reshape(-1)
        return H, y_np

    H_tr, y_tr = _one("train", train_loader)
    H_va, y_va = _one("val", val_loader)
    H_te, y_te = _one("test", test_loader)
    cache = FeatureCache(
        H_train=H_tr,
        y_train=y_tr,
        H_val=H_va,
        y_val=y_va,
        H_test=H_te,
        y_test=y_te,
        ids_train=ids_train,
        ids_val=ids_val,
        ids_test=ids_test,
        extract_counts=counts,
    )
    _validate_cache(cache)
    return cache


# ---------------------------------------------------------------------------
# Data + model construction (reuse stage-two utilities)
# ---------------------------------------------------------------------------


def build_mosi_adapters(
    *,
    data_path: Optional[str] = None,
    repo_infmasking_root: Optional[Union[str, Path]] = None,
):
    """MOSI adapters with continuous labels (task=regression inside Affect)."""
    from synfonce.stage2.adapters.multibench_affect import AffectPairedAdapter
    from synfonce.stage2.affect_specs import MOSI_SPEC

    kwargs: Dict[str, Any] = {
        "spec": MOSI_SPEC,
        "align": True,
        "data_path": data_path,
    }
    if repo_infmasking_root is not None:
        kwargs["repo_infmasking_root"] = repo_infmasking_root
    return {
        "train": AffectPairedAdapter(split="train", **kwargs),
        "val": AffectPairedAdapter(split="val", **kwargs),
        "test": AffectPairedAdapter(split="test", **kwargs),
    }


def build_mosi_loaders(
    adapters: Mapping[str, Any],
    *,
    batch_size: int = 32,
    seed: int = 0,
    num_workers: int = 0,
):
    """Exact-length supervised loaders matching InfMasking / stage-two probe eval."""
    from synfonce.stage2.eval_probe import make_supervised_loader

    return {
        "train": make_supervised_loader(
            adapters["train"], batch_size=batch_size, shuffle=False, seed=seed, num_workers=num_workers
        ),
        "val": make_supervised_loader(
            adapters["val"], batch_size=batch_size, shuffle=False, seed=seed + 1, num_workers=num_workers
        ),
        "test": make_supervised_loader(
            adapters["test"], batch_size=batch_size, shuffle=False, seed=seed + 2, num_workers=num_workers
        ),
    }


def _load_fusion_into_module(module: torch.nn.Module, checkpoint: Union[str, Path]) -> None:
    """Load stage-two fusion weights (``.pt`` state or Lightning ``.ckpt``)."""
    path = Path(checkpoint)
    if not path.is_file():
        raise FileNotFoundError(path)
    ft = module.encoder.fusion_transformer
    if path.suffix == ".pt":
        state = torch.load(path, map_location="cpu", weights_only=True)
        ft.load_state_dict(state, strict=True)
        return
    pl_ckpt = torch.load(path, map_location="cpu", weights_only=False)
    raw = pl_ckpt.get("state_dict", pl_ckpt)
    fusion_state: Dict[str, torch.Tensor] = {}
    for k, v in raw.items():
        if "fusion_transformer" not in k:
            continue
        for prefix in (
            "backend.pl_module.encoder.fusion_transformer.",
            "backend.encoder.fusion_transformer.",
            "encoder.fusion_transformer.",
        ):
            if k.startswith(prefix):
                fusion_state[k[len(prefix) :]] = v
                break
    if not fusion_state:
        raise RuntimeError(f"No fusion_transformer weights in {path}")
    ft.load_state_dict(fusion_state, strict=True)


def load_representation_module(
    *,
    stage1_checkpoint: Union[str, Path],
    fusion_checkpoint: Optional[Union[str, Path]] = None,
    device: Optional[torch.device] = None,
) -> torch.nn.Module:
    """Load Affect InfMasking (optionally with stage-two fusion override).

    Reuses ``load_affect_stage1_checkpoint``. Returns a module exposing
    ``extract_features(loader)`` → unprojected full-fusion ``(N, D)``.
    """
    from synfonce.stage2.affect_specs import MOSI_SPEC
    from synfonce.stage2.affect_stage1 import load_affect_stage1_checkpoint

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded = load_affect_stage1_checkpoint(stage1_checkpoint, MOSI_SPEC, strict=True)
    module = loaded["module"]
    if fusion_checkpoint is not None:
        _load_fusion_into_module(module, fusion_checkpoint)
    module.eval()
    module.to(device)
    return module


def resolve_stage2_run(
    run_dir: Union[str, Path],
    *,
    fusion_metric: Optional[str] = None,
) -> Dict[str, Any]:
    """Resolve stage-two ``train_meta.json`` into checkpoint paths + metadata.

    ``fusion_metric`` selects a multi-metric saved fusion when present
    (e.g. ``acc2_nonzero``, ``mae``, ``infmasking_balanced_acc``). Default
    keeps the primary ``selected_fusion_transformer.pt``.
    """
    run_dir = Path(run_dir)
    meta_path = run_dir / "train_meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(meta_path)
    meta = json.loads(meta_path.read_text())
    stage1 = meta.get("stage1_checkpoint") or (meta.get("stage1") or {}).get("checkpoint_path")

    fusion = None
    selection_criterion = meta.get("acc1_means", "acc7")
    if fusion_metric:
        key = str(fusion_metric)
        by_metric = meta.get("selected_by_metric") or {}
        paths = meta.get("selected_fusion_paths") or {}
        if key in by_metric and by_metric[key].get("selected_fusion_path"):
            fusion = by_metric[key]["selected_fusion_path"]
            selection_criterion = key
        elif key in paths:
            fusion = paths[key]
            selection_criterion = key
        else:
            named = run_dir / f"selected_fusion_transformer_{key}.pt"
            if named.is_file():
                fusion = str(named)
                selection_criterion = key
            else:
                raise FileNotFoundError(
                    f"No fusion for metric={key!r} under {run_dir} "
                    f"(checked train_meta selected_by_metric / selected_fusion_paths "
                    f"and {named.name})"
                )

    if fusion is None:
        fusion = (
            meta.get("selected_checkpoint")
            or meta.get("selected_fusion_transformer_path")
            or str(run_dir / "selected_fusion_transformer.pt")
        )
    if not stage1:
        raise ValueError(f"No stage1_checkpoint in {meta_path}")
    return {
        "stage1_checkpoint": str(stage1),
        "fusion_checkpoint": str(fusion),
        "seed": int(meta.get("seed", -1)),
        "selection_criterion": selection_criterion,
        "fusion_metric": fusion_metric,
        "best_epoch": meta.get("best_epoch"),
        "best_val_acc1": meta.get("best_val_acc1"),
        "selected_type": meta.get("selected_type"),
        "method": "synfonce_stage2",
        "train_meta": meta,
    }


def git_commit(repo_root: Optional[Path] = None) -> str:
    root = repo_root or Path(__file__).resolve().parents[1]
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(root),
            stderr=subprocess.DEVNULL,
        )
        return out.decode().strip()
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Stage-one Multibench probe path (LinearProbingCallback — not rewritten)
# ---------------------------------------------------------------------------


class _Rank0Trainer:
    """Minimal stand-in so ``LinearProbingCallback`` runs on rank 0."""

    global_rank = 0


class _MetricCapture:
    """Proxy that forwards to a Lightning module and records ``log_dict``."""

    def __init__(self, module: torch.nn.Module) -> None:
        object.__setattr__(self, "_module", module)
        object.__setattr__(self, "metrics", {})

    def __getattr__(self, name: str):
        return getattr(self._module, name)

    def log_dict(self, metrics, **kwargs) -> None:  # noqa: ANN001
        captured = {}
        for k, v in dict(metrics).items():
            if torch.is_tensor(v):
                captured[str(k)] = float(v.detach().cpu().item())
            else:
                captured[str(k)] = float(v)
        self.metrics.update(captured)


def run_multibench_stage1_probe(
    module: torch.nn.Module,
    *,
    batch_size: int = 64,
    num_workers: int = 0,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Call InfMasking stage-one ``LinearProbingCallback`` unchanged.

    Uses ``MultiBenchDataModule(dataset=mosi, model=Sup, task=classification,
    batch_size=64)`` — padded max-in-batch loaders with binary labels.

    Returns:
      * ``multibench_val_acc1`` — ``val_linear_probing`` (checkpoint monitor)
      * ``multibench_test_acc1`` — ``linear_probing`` / ``mode=test``
    """
    from dataset.multibench import MultiBenchDataModule
    from evaluation.linear_probe import LinearProbingCallback

    dm = MultiBenchDataModule(
        dataset="mosi",
        model="Sup",
        batch_size=int(batch_size),
        num_workers=int(num_workers),
        modalities=("vision", "text"),
        task="classification",
    )
    cb = LinearProbingCallback(
        downstream_data_modules=[dm],
        names=["mosi"],
        use_sklearn=False,
        fastsearch=False,
        max_iter=100,
        logging_level="WARNING",
    )
    trainer = _Rank0Trainer()
    was_training = module.training
    module.eval()

    if seed is not None:
        torch.manual_seed(int(seed))
    cap_val = _MetricCapture(module)
    cb.val_linear_probing(trainer, cap_val, log=True)

    if seed is not None:
        torch.manual_seed(int(seed))
    cap_test = _MetricCapture(module)
    cb.linear_probing(trainer, cap_test, log=True)

    if was_training:
        module.train()

    if "acc1" not in cap_val.metrics or "acc1" not in cap_test.metrics:
        raise RuntimeError(
            "LinearProbingCallback did not log acc1 "
            f"(val keys={sorted(cap_val.metrics)}, test keys={sorted(cap_test.metrics)})"
        )
    return {
        "multibench_val_acc1": float(cap_val.metrics["acc1"]),
        "multibench_test_acc1": float(cap_test.metrics["acc1"]),
        "multibench_val_metrics": dict(cap_val.metrics),
        "multibench_test_metrics": dict(cap_test.metrics),
        "multibench_batch_size": int(batch_size),
        "multibench_path": (
            "evaluation.linear_probe.LinearProbingCallback "
            "+ MultiBenchDataModule(mosi, Sup, classification, padded)"
        ),
    }


# ---------------------------------------------------------------------------
# End-to-end evaluation
# ---------------------------------------------------------------------------


def parse_score_splits(raw: Union[str, Sequence[str], None]) -> Tuple[str, ...]:
    """Parse ``val`` / ``test`` / ``val,test`` into a unique ordered tuple."""
    if raw is None:
        return ("test",)
    if isinstance(raw, str):
        parts = [p.strip().lower() for p in raw.replace(" ", ",").split(",") if p.strip()]
    else:
        parts = [str(p).strip().lower() for p in raw if str(p).strip()]
    if not parts:
        raise ValueError("score_splits must be non-empty")
    out: List[str] = []
    for p in parts:
        if p == "both":
            for s in SCORE_SPLITS:
                if s not in out:
                    out.append(s)
            continue
        if p not in SCORE_SPLITS:
            raise ValueError(f"Unknown score split {p!r}; expected {SCORE_SPLITS} or 'both'")
        if p not in out:
            out.append(p)
    return tuple(out)


def _score_one_split(
    cache: FeatureCache,
    views: Mapping[str, np.ndarray],
    *,
    score_split: str,
    device: Optional[torch.device],
) -> Dict[str, Any]:
    if score_split == "test":
        H_eval, y_eval = views["H_test"], views["y_test"]
        H_eval_t, y_eval_src = cache.H_test, cache.y_test
    else:
        H_eval, y_eval = views["H_val"], views["y_val"]
        H_eval_t, y_eval_src = cache.H_val, cache.y_val

    ridge_metrics, y_pred_ridge = run_ridge_probe(
        views["H_train"],
        views["y_train"],
        views["H_val"],
        views["y_val"],
        H_eval,
        y_eval,
        score_split=score_split,
    )
    # For val scoring, pass a dummy unused test tensor; probe ignores it.
    inf = run_infmasking_binary_probe(
        cache.H_train,
        cache.y_train,
        cache.H_val,
        cache.y_val,
        cache.H_test if score_split == "test" else H_eval_t,
        cache.y_test if score_split == "test" else y_eval_src,
        score_split=score_split,
        device=device,
    )
    return {
        "scored_split": score_split,
        **{k: ridge_metrics[k] for k in (
            "mae",
            "corr",
            "acc7",
            "acc2_nonzero",
            "f1_nonzero_weighted",
            "acc2_haszero",
            "f1_haszero_weighted",
            "ridge_alpha",
            "ridge_selection_mae",
            "ridge_val_mae",
            "n_eval",
            "n_zero",
            "n_nonzero",
        )},
        "infmasking_balanced_acc": inf["infmasking_balanced_acc"],
        "infmasking_plain_acc": inf["infmasking_plain_acc"],
        "infmasking_recall_positive": inf["infmasking_recall_positive"],
        "infmasking_recall_nonpositive": inf["infmasking_recall_nonpositive"],
        "infmasking_confusion_matrix": inf["infmasking_confusion_matrix"],
        "_y_true": np.asarray(y_eval, dtype=np.float64),
        "_y_pred_ridge": y_pred_ridge,
        "_y_pred_infmasking": inf["infmasking_y_pred"],
    }


def evaluate_cached(
    cache: FeatureCache,
    *,
    method: str,
    seed: int,
    device: Optional[torch.device] = None,
    score_splits: Union[str, Sequence[str], None] = ("test",),
) -> Dict[str, Any]:
    """Run ridge + InfMasking probes on an already-extracted feature cache.

    ``score_splits`` selects which official split(s) receive final metrics:
    ``test`` (default), ``val``, or both. Hyperparameters are never tuned on the
    scored split when that would leak (val uses a train holdout; test uses val).
    """
    splits = parse_score_splits(score_splits)
    views = cache.numpy_views()
    by_split = {
        split: _score_one_split(cache, views, score_split=split, device=device)
        for split in splits
    }

    # Flatten the primary split (prefer test when both) for CSV / console defaults.
    primary = "test" if "test" in by_split else splits[0]
    primary_metrics = by_split[primary]
    row: Dict[str, Any] = {
        "method": method,
        "seed": int(seed),
        "scored_split": primary,
        "score_splits": list(splits),
        "by_split": {k: {kk: vv for kk, vv in v.items() if not str(kk).startswith("_")} for k, v in by_split.items()},
        **{k: primary_metrics[k] for k in SPLIT_METRIC_KEYS if k in primary_metrics},
        "infmasking_recall_positive": primary_metrics["infmasking_recall_positive"],
        "infmasking_recall_nonpositive": primary_metrics["infmasking_recall_nonpositive"],
        "infmasking_confusion_matrix": primary_metrics["infmasking_confusion_matrix"],
        "representation_dim": cache.dim,
        "n_train": int(len(cache.y_train)),
        "n_val": int(len(cache.y_val)),
        "n_test": int(len(cache.y_test)),
        "split_label_counts": {
            "train": _label_counts(cache.y_train),
            "val": _label_counts(cache.y_val),
            "test": _label_counts(cache.y_test),
        },
        "_by_split_private": by_split,
        # Backward-compatible prediction keys for the primary split.
        "_y_true_test": primary_metrics["_y_true"] if primary == "test" else None,
        "_y_pred_ridge": primary_metrics["_y_pred_ridge"],
        "_y_pred_infmasking": primary_metrics["_y_pred_infmasking"],
    }
    # Also expose suffixed flat keys when both splits are requested.
    if len(splits) > 1:
        for split, metrics in by_split.items():
            for key in SPLIT_METRIC_KEYS:
                if key in metrics:
                    row[f"{key}_{split}"] = metrics[key]
    return row


def _label_counts(y: np.ndarray) -> Dict[str, int]:
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    return {
        "n": int(y.size),
        "n_zero": int(np.sum(y == 0)),
        "n_positive": int(np.sum(y > 0)),
        "n_negative": int(np.sum(y < 0)),
    }


def evaluate_representation(
    module: torch.nn.Module,
    *,
    method: str,
    seed: int,
    batch_size: int = 32,
    data_path: Optional[str] = None,
    device: Optional[torch.device] = None,
    run_multibench: bool = True,
    multibench_batch_size: int = 64,
    score_splits: Union[str, Sequence[str], None] = ("test",),
) -> Dict[str, Any]:
    """Full MOSI eval for one frozen representation module."""
    module.eval()
    adapters = build_mosi_adapters(data_path=data_path)
    loaders = build_mosi_loaders(adapters, batch_size=batch_size, seed=seed)
    ids = {
        split: [adapters[split].sample_id(i) for i in range(len(adapters[split]))]
        for split in ("train", "val", "test")
    }

    def extract_fn(loader):
        with torch.inference_mode():
            return module.extract_features(loader)

    cache = extract_feature_cache(
        extract_fn,
        loaders["train"],
        loaders["val"],
        loaders["test"],
        ids_train=ids["train"],
        ids_val=ids["val"],
        ids_test=ids["test"],
    )
    row = evaluate_cached(
        cache,
        method=method,
        seed=seed,
        device=device,
        score_splits=score_splits,
    )
    row["modalities"] = list(adapters["train"].modality_names)
    row["padding"] = "exact_length_homogeneous"
    row["probe_batch_size"] = int(batch_size)
    row["extract_counts"] = dict(cache.extract_counts)

    if run_multibench:
        mb = run_multibench_stage1_probe(
            module,
            batch_size=multibench_batch_size,
            seed=seed,
        )
        row["multibench_val_acc1"] = mb["multibench_val_acc1"]
        row["multibench_test_acc1"] = mb["multibench_test_acc1"]
        row["multibench_val_metrics"] = mb["multibench_val_metrics"]
        row["multibench_test_metrics"] = mb["multibench_test_metrics"]
        row["multibench_batch_size"] = mb["multibench_batch_size"]
        row["multibench_path"] = mb["multibench_path"]
    else:
        row["multibench_val_acc1"] = float("nan")
        row["multibench_test_acc1"] = float("nan")
    return row


def aggregate_seed_results(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Mean / sample-std across independently trained representation seeds."""
    if not rows:
        raise ValueError("no rows to aggregate")
    metric_keys = [
        *SPLIT_METRIC_KEYS,
        "multibench_val_acc1",
        "multibench_test_acc1",
    ]
    out: Dict[str, Any] = {
        "method": rows[0].get("method"),
        "n_seeds": len(rows),
        "seeds": [r.get("seed") for r in rows],
        "per_seed": [{k: r.get(k) for k in PRIMARY_KEYS} for r in rows],
    }
    for key in metric_keys:
        if any(key not in r for r in rows):
            continue
        vals = np.asarray([float(r[key]) for r in rows], dtype=np.float64)
        out[key] = {
            "mean": float(np.mean(vals)),
            "std": None if len(vals) == 1 else float(np.std(vals, ddof=1)),
            "values": vals.tolist(),
        }
    return out


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def _public_row(row: Mapping[str, Any]) -> Dict[str, Any]:
    """Drop private arrays from a result row."""
    return {k: v for k, v in row.items() if not str(k).startswith("_")}


def write_outputs(
    row: Mapping[str, Any],
    output_dir: Union[str, Path],
    *,
    metadata: Optional[Mapping[str, Any]] = None,
    save_predictions: bool = True,
    aggregate: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Path]:
    """Write JSON, CSV row, and optionally compressed predictions."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    seed = row.get("seed", "na")
    method = row.get("method", "method")
    stem = f"{method}_seed{seed}"

    payload = {
        "description": (
            "Original and modern MOSI metrics on the official fixed split, "
            "plus InfMasking linear-probe reproduction (exact-length and "
            "stage-one Multibench padded LinearProbingCallback paths)."
        ),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "result": _public_row(row),
        "metadata": dict(metadata or {}),
    }
    if aggregate is not None:
        payload["aggregate"] = dict(aggregate)

    json_path = output_dir / f"{stem}.json"
    json_path.write_text(json.dumps(payload, indent=2, allow_nan=True) + "\n")

    csv_path = output_dir / f"{stem}.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(PRIMARY_KEYS))
        writer.writeheader()
        writer.writerow({k: row.get(k) for k in PRIMARY_KEYS})

    paths = {"json": json_path, "csv": csv_path}
    private = row.get("_by_split_private") or {}
    if save_predictions and private:
        arrays = {}
        for split, metrics in private.items():
            arrays[f"y_true_{split}"] = np.asarray(metrics["_y_true"], dtype=np.float64)
            arrays[f"y_pred_ridge_{split}"] = np.asarray(
                metrics["_y_pred_ridge"], dtype=np.float64
            )
            arrays[f"y_pred_infmasking_{split}"] = np.asarray(
                metrics["_y_pred_infmasking"], dtype=np.int64
            )
        npz_path = output_dir / f"{stem}_predictions.npz"
        np.savez_compressed(npz_path, **arrays)
        paths["npz"] = npz_path
    elif save_predictions and row.get("_y_pred_ridge") is not None:
        npz_path = output_dir / f"{stem}_predictions.npz"
        y_true = row.get("_y_true_test")
        np.savez_compressed(
            npz_path,
            y_true=np.asarray(y_true, dtype=np.float64),
            y_pred_ridge=np.asarray(row["_y_pred_ridge"], dtype=np.float64),
            y_pred_infmasking=np.asarray(row["_y_pred_infmasking"], dtype=np.int64),
        )
        paths["npz"] = npz_path
    return paths


def _format_split_block(metrics: Mapping[str, Any], *, title: str) -> List[str]:
    def pct(x):
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return "nan"
        return f"{100.0 * float(x):6.2f}%"

    def num(x):
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return "nan"
        return f"{float(x):.6f}"

    sel = metrics.get("ridge_selection_mae", metrics.get("ridge_val_mae"))
    return [
        title,
        f"  MAE                 {num(metrics.get('mae'))}",
        f"  Corr                {num(metrics.get('corr'))}",
        f"  Acc-7               {pct(metrics.get('acc7'))}",
        f"  Acc-2 nonzero       {pct(metrics.get('acc2_nonzero'))}",
        f"  F1  nonzero (w)     {pct(metrics.get('f1_nonzero_weighted'))}",
        f"  Acc-2 Has0          {pct(metrics.get('acc2_haszero'))}",
        f"  F1  Has0 (w)        {pct(metrics.get('f1_haszero_weighted'))}",
        f"  Exact-len Inf bal.  {pct(metrics.get('infmasking_balanced_acc'))}",
        f"  Exact-len Inf plain {pct(metrics.get('infmasking_plain_acc'))}",
        f"  ridge alpha={metrics.get('ridge_alpha')}  selection MAE={num(sel)}",
    ]


def print_console_table(row: Mapping[str, Any]) -> None:
    """Human-readable summary (accuracies / F1 as percentages)."""

    def pct(x):
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return "nan"
        return f"{100.0 * float(x):6.2f}%"

    by_split = row.get("by_split") or {}
    lines = [
        f"method={row.get('method')}  seed={row.get('seed')}  dim={row.get('representation_dim')}  "
        f"score_splits={row.get('score_splits', [row.get('scored_split', 'test')])}",
    ]
    if by_split:
        for split in ("val", "test"):
            if split not in by_split:
                continue
            label = "VALIDATION" if split == "val" else "TEST"
            lines.extend(
                _format_split_block(
                    by_split[split],
                    title=f"[{label}] exact-length ridge + InfMasking probe",
                )
            )
    else:
        lines.extend(
            _format_split_block(
                row,
                title=(
                    f"[{str(row.get('scored_split', 'test')).upper()}] "
                    "exact-length ridge + InfMasking probe"
                ),
            )
        )
    lines.extend(
        [
            f"  Multibench val acc1 {pct(row.get('multibench_val_acc1'))}  (stage-1 checkpoint monitor)",
            f"  Multibench test acc1{pct(row.get('multibench_test_acc1'))}  (stage-1 mode=test)",
        ]
    )
    print("\n".join(lines))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "MOSI full eval: original + modern metrics + InfMasking binary probe "
            "on the official fixed split."
        )
    )
    p.add_argument(
        "--method",
        default=None,
        help="Method name for reporting (default: inferred from inputs)",
    )
    p.add_argument(
        "--stage2-run-dir",
        default=None,
        help="Stage-two run directory containing train_meta.json + selected fusion",
    )
    p.add_argument(
        "--stage1-checkpoint",
        default=None,
        help="Stage-one / InfMasking / baseline Lightning checkpoint",
    )
    p.add_argument(
        "--fusion-checkpoint",
        default=None,
        help="Optional fusion override (.pt or Lightning .ckpt)",
    )
    p.add_argument(
        "--fusion-metric",
        default=None,
        help=(
            "For multi-metric stage-2 runs: select "
            "selected_fusion_transformer_<metric>.pt "
            "(e.g. acc2_nonzero, mae, infmasking_balanced_acc). "
            "Default uses primary selected_fusion_transformer.pt."
        ),
    )
    p.add_argument("--seed", type=int, default=None, help="Representation-training seed")
    p.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Evaluate multiple representation seeds (each independently)",
    )
    p.add_argument(
        "--stage2-root",
        default=None,
        help="Root with seed_*/<variant>/ for multi-seed stage-two eval",
    )
    p.add_argument("--variant", default="text_conditioned")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument(
        "--multibench-batch-size",
        type=int,
        default=64,
        help="Batch size for stage-one Multibench LinearProbingCallback path",
    )
    p.add_argument(
        "--skip-multibench-probe",
        action="store_true",
        help="Skip stage-one Multibench padded LinearProbingCallback path",
    )
    p.add_argument(
        "--score-splits",
        default="test",
        help=(
            "Which official split(s) to score for MAE/Corr/Acc-7/exact-len InfMasking: "
            "'test' (default), 'val', 'both', or 'val,test'. "
            "Val uses a train holdout for hyperparameter search; test uses official val."
        ),
    )
    p.add_argument("--data-path", default=None)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--device", default=None, choices=["cpu", "cuda"])
    p.add_argument("--no-save-predictions", action="store_true")
    return p.parse_args(argv)


def _resolve_jobs(args: argparse.Namespace) -> List[Dict[str, Any]]:
    """Expand CLI into a list of per-seed jobs."""
    jobs: List[Dict[str, Any]] = []
    if args.stage2_root and args.seeds:
        root = Path(args.stage2_root)
        for seed in args.seeds:
            run_dir = root / f"seed_{seed}" / args.variant
            info = resolve_stage2_run(run_dir, fusion_metric=args.fusion_metric)
            jobs.append(
                {
                    "method": args.method or info["method"],
                    "seed": seed,
                    "stage1_checkpoint": info["stage1_checkpoint"],
                    "fusion_checkpoint": info["fusion_checkpoint"],
                    "meta": info,
                }
            )
        return jobs

    if args.stage2_run_dir:
        info = resolve_stage2_run(
            args.stage2_run_dir, fusion_metric=args.fusion_metric
        )
        seed = args.seed if args.seed is not None else info["seed"]
        jobs.append(
            {
                "method": args.method or info["method"],
                "seed": seed,
                "stage1_checkpoint": info["stage1_checkpoint"],
                "fusion_checkpoint": info["fusion_checkpoint"],
                "meta": info,
            }
        )
        return jobs

    if args.stage1_checkpoint:
        seed = args.seed if args.seed is not None else 0
        jobs.append(
            {
                "method": args.method or "infmasking",
                "seed": seed,
                "stage1_checkpoint": args.stage1_checkpoint,
                "fusion_checkpoint": args.fusion_checkpoint,
                "meta": {},
            }
        )
        return jobs

    raise SystemExit(
        "Provide --stage2-run-dir, or --stage1-checkpoint, "
        "or --stage2-root with --seeds"
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = _parse_args(argv)
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    jobs = _resolve_jobs(args)
    output_dir = Path(args.output_dir)
    rows: List[Dict[str, Any]] = []

    for job in jobs:
        logger.info(
            "Evaluating method=%s seed=%s device=%s",
            job["method"],
            job["seed"],
            device,
        )
        module = load_representation_module(
            stage1_checkpoint=job["stage1_checkpoint"],
            fusion_checkpoint=job.get("fusion_checkpoint"),
            device=device,
        )
        row = evaluate_representation(
            module,
            method=job["method"],
            seed=int(job["seed"]),
            batch_size=args.batch_size,
            data_path=args.data_path,
            device=device,
            run_multibench=not args.skip_multibench_probe,
            multibench_batch_size=args.multibench_batch_size,
            score_splits=args.score_splits,
        )
        meta = {
            "stage1_checkpoint": job["stage1_checkpoint"],
            "fusion_checkpoint": job.get("fusion_checkpoint"),
            "checkpoint_selection": {
                "criterion": (job.get("meta") or {}).get("selection_criterion"),
                "best_epoch": (job.get("meta") or {}).get("best_epoch"),
                "best_val_acc1": (job.get("meta") or {}).get("best_val_acc1"),
                "selected_type": (job.get("meta") or {}).get("selected_type"),
            },
            "device": str(device),
            "representation_training_seed": int(job["seed"]),
        }
        paths = write_outputs(
            row,
            output_dir,
            metadata=meta,
            save_predictions=not args.no_save_predictions,
        )
        print_console_table(row)
        logger.info("Wrote %s", paths["json"])
        rows.append(row)
        del module
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if len(rows) > 1:
        agg = aggregate_seed_results(rows)
        agg_path = output_dir / f"{rows[0]['method']}_aggregate.json"
        agg_path.write_text(
            json.dumps(
                {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "git_commit": git_commit(),
                    "aggregate": agg,
                },
                indent=2,
                allow_nan=True,
            )
            + "\n"
        )
        logger.info("Wrote aggregate %s", agg_path)
        print("\nAggregate (mean ± sample std across seeds):")
        for key in (
            "mae",
            "corr",
            "acc7",
            "acc2_nonzero",
            "f1_nonzero_weighted",
            "acc2_haszero",
            "f1_haszero_weighted",
            "infmasking_balanced_acc",
            "infmasking_plain_acc",
            "multibench_val_acc1",
            "multibench_test_acc1",
        ):
            m = agg[key]
            std = "null" if m["std"] is None else f"{m['std']:.6f}"
            print(f"  {key}: mean={m['mean']:.6f}  std={std}")


if __name__ == "__main__":
    main()
