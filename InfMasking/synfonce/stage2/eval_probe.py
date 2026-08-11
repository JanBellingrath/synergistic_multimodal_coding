"""Stage-two linear-probe evaluation with exact-length batching."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from pytorch_lightning import Callback, LightningModule, Trainer
from torch.utils.data import DataLoader, Sampler

from evaluation.linear_probe import evaluate_linear_probe
from evaluation.mosi_full_eval import run_infmasking_binary_probe, run_ridge_probe
from synfonce.stage2.adapters.multibench_affect import (
    AffectPairedAdapter,
    AffectSupervisedDataset,
)
from synfonce.stage2.mosi_checkpoint_metrics import (
    MOSI_CHECKPOINT_METRIC_SPECS,
    MOSI_LOG_METRIC_KEYS,
    is_better,
    metric_mode,
)
from synfonce.stage2.mosi_labels import (
    MOSI_COARSE_NS,
    MOSI_SELECTION_N,
    coarse_mosi_label_tensor,
)


class ExactLengthBatchSampler(Sampler[List[int]]):
    """Yield index batches homogeneous in ``adapter.batch_compatibility_key``."""

    def __init__(
        self,
        adapter: AffectPairedAdapter,
        batch_size: int,
        *,
        shuffle: bool = False,
        seed: int = 0,
        drop_last: bool = False,
    ) -> None:
        self.adapter = adapter
        self.batch_size = int(batch_size)
        self.shuffle = shuffle
        self.seed = int(seed)
        self.drop_last = drop_last
        groups: Dict[Any, List[int]] = defaultdict(list)
        for i in range(len(adapter)):
            groups[adapter.batch_compatibility_key(i)].append(i)
        self.groups = list(groups.values())

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed)
        order = (
            torch.randperm(len(self.groups), generator=g).tolist()
            if self.shuffle
            else list(range(len(self.groups)))
        )
        for gi in order:
            members = list(self.groups[gi])
            if self.shuffle:
                perm = torch.randperm(len(members), generator=g).tolist()
                members = [members[j] for j in perm]
            for start in range(0, len(members), self.batch_size):
                batch = members[start : start + self.batch_size]
                if len(batch) < self.batch_size and self.drop_last:
                    continue
                yield batch

    def __len__(self) -> int:
        total = 0
        for members in self.groups:
            n = len(members)
            if self.drop_last:
                total += n // self.batch_size
            else:
                total += (n + self.batch_size - 1) // self.batch_size
        return total


def make_supervised_loader(
    adapter: AffectPairedAdapter,
    *,
    batch_size: int = 32,
    shuffle: bool = False,
    seed: int = 0,
    num_workers: int = 0,
) -> DataLoader:
    ds = AffectSupervisedDataset(adapter)
    sampler = ExactLengthBatchSampler(
        adapter, batch_size, shuffle=shuffle, seed=seed
    )
    return DataLoader(
        ds,
        batch_sampler=sampler,
        collate_fn=AffectSupervisedDataset.collate_exact_length,
        num_workers=num_workers,
    )


def run_linear_probe(
    extract_fn,
    train_loader: DataLoader,
    eval_loader: DataLoader,
    *,
    probe_val_loader: Optional[DataLoader] = None,
    use_sklearn: bool = False,
    fastsearch: bool = False,
    max_iter: int = 100,
    combine_trainval: bool = True,
) -> Dict[str, float]:
    """Fit probe on train features; score on ``eval_loader`` (val or test).

    During stage-two model selection, omit ``probe_val_loader`` so
    regularization is tuned on a deterministic holdout from training and the
    official validation split is used only as the selection metric.

    During final testing, pass the official validation loader as
    ``probe_val_loader`` so cost selection uses official val features and the
    final classifier is refit on train+val before a single test evaluation.
    """
    train_feats, train_labels = extract_fn(train_loader)
    eval_feats, eval_labels = extract_fn(eval_loader)
    val_feats, val_labels = None, None
    if probe_val_loader is not None:
        val_feats, val_labels = extract_fn(probe_val_loader)
    scores = evaluate_linear_probe(
        train_feats=train_feats,
        train_labels=train_labels,
        test_feats=eval_feats,
        test_labels=eval_labels,
        val_feats=val_feats,
        val_labels=val_labels,
        use_sklearn=use_sklearn,
        fastsearch=fastsearch,
        max_iter=max_iter,
        combine_trainval=combine_trainval,
        logging_level="WARNING",
    )
    return {k: float(v) for k, v in scores.items()}


def run_mosi_coarse_probes_from_features(
    train_feats: torch.Tensor,
    train_raw: torch.Tensor,
    eval_feats: torch.Tensor,
    eval_raw: torch.Tensor,
    *,
    val_feats: Optional[torch.Tensor] = None,
    val_raw: Optional[torch.Tensor] = None,
    use_sklearn: bool = False,
    fastsearch: bool = False,
    max_iter: int = 100,
    combine_trainval: bool = True,
    coarse_ns: Sequence[int] = MOSI_COARSE_NS,
) -> Dict[str, float]:
    """Linear-probe under each MOSI coarse-grain ``n`` on pre-extracted features."""
    out: Dict[str, float] = {}
    for n in coarse_ns:
        n = int(n)
        tr = coarse_mosi_label_tensor(train_raw, n).to(train_feats.device)
        te = coarse_mosi_label_tensor(eval_raw, n).to(eval_feats.device)
        va = (
            coarse_mosi_label_tensor(val_raw, n).to(val_feats.device)
            if val_feats is not None and val_raw is not None
            else None
        )
        scores = evaluate_linear_probe(
            train_feats=train_feats,
            train_labels=tr,
            test_feats=eval_feats,
            test_labels=te,
            val_feats=val_feats,
            val_labels=va,
            use_sklearn=use_sklearn,
            fastsearch=fastsearch,
            max_iter=max_iter,
            combine_trainval=combine_trainval,
            logging_level="WARNING",
        )
        out[f"acc{n}"] = float(scores["acc1"])
        if "roc_auc" in scores:
            out[f"roc_auc{n}"] = float(scores["roc_auc"])
        if "acc5" in scores:
            out[f"top5_acc{n}"] = float(scores["acc5"])

    # Lightning / checkpoint monitor key: 7-class accuracy.
    out["acc1"] = float(out[f"acc{MOSI_SELECTION_N}"])
    return out


def run_mosi_coarse_probes(
    extract_fn,
    train_loader: DataLoader,
    eval_loader: DataLoader,
    *,
    probe_val_loader: Optional[DataLoader] = None,
    use_sklearn: bool = False,
    fastsearch: bool = False,
    max_iter: int = 100,
    combine_trainval: bool = True,
    coarse_ns: Sequence[int] = MOSI_COARSE_NS,
) -> Dict[str, float]:
    """Extract features once; linear-probe under each MOSI coarse-grain ``n``.

    Returns ``acc2`` / ``acc5`` / ``acc7`` (and matching ``roc_auc{n}`` when
    available). ``acc1`` is set to 7-class accuracy so existing Lightning
    ``monitor="acc1"`` selects on the agreed MOSI metric.
    """
    train_feats, train_raw = extract_fn(train_loader)
    eval_feats, eval_raw = extract_fn(eval_loader)
    val_feats, val_raw = None, None
    if probe_val_loader is not None:
        val_feats, val_raw = extract_fn(probe_val_loader)
    return run_mosi_coarse_probes_from_features(
        train_feats,
        train_raw,
        eval_feats,
        eval_raw,
        val_feats=val_feats,
        val_raw=val_raw,
        use_sklearn=use_sklearn,
        fastsearch=fastsearch,
        max_iter=max_iter,
        combine_trainval=combine_trainval,
        coarse_ns=coarse_ns,
    )


def run_mosi_full_val_metrics_from_features(
    train_feats: torch.Tensor,
    train_raw: torch.Tensor,
    val_feats: torch.Tensor,
    val_raw: torch.Tensor,
    *,
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    """Reuse ``evaluation.mosi_full_eval`` ridge + InfMasking probes on val.

    Protocol matches offline full eval with ``score_split=\"val\"`` (alpha / cost
    selected on a train holdout; official val scored once). Ridge Acc-7 is
    returned as ``ridge_acc7`` to avoid colliding with coarse ``acc7``.
    """
    H_train = train_feats.detach().cpu().numpy().astype(np.float64)
    y_train = (
        train_raw.detach().cpu().numpy().astype(np.float64).reshape(-1)
        if torch.is_tensor(train_raw)
        else np.asarray(train_raw, dtype=np.float64).reshape(-1)
    )
    H_val = val_feats.detach().cpu().numpy().astype(np.float64)
    y_val = (
        val_raw.detach().cpu().numpy().astype(np.float64).reshape(-1)
        if torch.is_tensor(val_raw)
        else np.asarray(val_raw, dtype=np.float64).reshape(-1)
    )

    ridge_metrics, _ = run_ridge_probe(
        H_train,
        y_train,
        H_val,
        y_val,
        H_val,
        y_val,
        score_split="val",
    )
    inf = run_infmasking_binary_probe(
        train_feats.detach(),
        train_raw,
        val_feats.detach(),
        val_raw,
        val_feats.detach(),
        val_raw,
        score_split="val",
        device=device,
    )

    out: Dict[str, float] = {
        "mae": float(ridge_metrics["mae"]),
        "corr": float(ridge_metrics["corr"]),
        "ridge_acc7": float(ridge_metrics["acc7"]),
        "acc2_nonzero": float(ridge_metrics["acc2_nonzero"]),
        "f1_nonzero_weighted": float(ridge_metrics["f1_nonzero_weighted"]),
        "acc2_haszero": float(ridge_metrics["acc2_haszero"]),
        "f1_haszero_weighted": float(ridge_metrics["f1_haszero_weighted"]),
        "ridge_alpha": float(ridge_metrics["ridge_alpha"]),
        "ridge_selection_mae": float(ridge_metrics["ridge_selection_mae"]),
        "infmasking_balanced_acc": float(inf["infmasking_balanced_acc"]),
        "infmasking_plain_acc": float(inf["infmasking_plain_acc"]),
        "n_eval": float(ridge_metrics["n_eval"]),
    }
    return out


def uses_mosi_coarse_probe(adapter: AffectPairedAdapter) -> bool:
    return getattr(adapter, "dataset_alias", None) == "mosi" or bool(
        getattr(adapter, "_continuous_labels", False)
    )


class Stage2LinearProbeCallback(Callback):
    """Run MultiBench-style linear probing without a Lightning validation loop.

    Fires at ``on_fit_start`` (initialization baseline) and each
    ``on_train_epoch_end``. Logs ``acc1`` for ModelCheckpoint monitoring.
    Never touches the test split.

    For MOSI, probes binary / 5-class / 7-class coarse labels and, when
    ``full_mosi=True``, also the continuous ridge + InfMasking metrics from
    ``evaluation.mosi_full_eval`` (all logged every epoch). Checkpointable
    metrics are tracked individually for multi-metric best-ckpt saves.

    Model selection uses train features with an internal holdout for probe
    regularization, and scores on the official validation split.
    """

    def __init__(
        self,
        train_adapter: AffectPairedAdapter,
        val_adapter: AffectPairedAdapter,
        *,
        batch_size: int = 32,
        seed: int = 0,
        use_sklearn: bool = False,
        fastsearch: bool = False,
        max_iter: int = 100,
        run_on_fit_start: bool = True,
        full_mosi: Optional[bool] = None,
        track_metrics: Optional[Sequence[str]] = None,
    ) -> None:
        super().__init__()
        self.train_loader = make_supervised_loader(
            train_adapter, batch_size=batch_size, shuffle=False, seed=seed
        )
        self.val_loader = make_supervised_loader(
            val_adapter, batch_size=batch_size, shuffle=False, seed=seed + 1
        )
        self.use_sklearn = use_sklearn
        self.fastsearch = fastsearch
        self.max_iter = max_iter
        self.run_on_fit_start = run_on_fit_start
        self.mosi_coarse = uses_mosi_coarse_probe(train_adapter)
        self.full_mosi = (
            bool(full_mosi)
            if full_mosi is not None
            else bool(self.mosi_coarse)
        )
        self.track_metrics: List[str] = (
            list(track_metrics)
            if track_metrics is not None
            else (["acc1"] if not self.mosi_coarse else ["acc1"])
        )
        self.history: List[Dict[str, Any]] = []
        self.initial_val_acc1: Optional[float] = None
        self.best_val_acc1: float = float("-inf")
        self.best_epoch: int = -1
        self.best_trained_val_acc1: float = float("-inf")
        self.best_trained_epoch: int = -1
        self.initial_coarse: Optional[Dict[str, float]] = None
        self.best_trained_coarse: Optional[Dict[str, float]] = None
        # Per-metric tracking for multi-checkpoint selection.
        self.initial_metrics: Dict[str, float] = {}
        self.best_trained_metrics: Dict[str, float] = {}
        self.best_trained_epochs: Dict[str, int] = {}

    def _update_metric_trackers(
        self, scores: Dict[str, float], *, epoch: int, tag: str
    ) -> None:
        for key in self.track_metrics:
            if key not in scores:
                continue
            val = float(scores[key])
            mode = metric_mode(key) if key in MOSI_CHECKPOINT_METRIC_SPECS else "max"
            if tag == "init":
                self.initial_metrics[key] = val
                # Seed best_trained with worst sentinel so init comparison works.
                if key not in self.best_trained_metrics:
                    self.best_trained_metrics[key] = (
                        float("inf") if mode == "min" else float("-inf")
                    )
                    self.best_trained_epochs[key] = -1
            elif tag == "epoch":
                cur_best = self.best_trained_metrics.get(
                    key, float("inf") if mode == "min" else float("-inf")
                )
                if is_better(val, cur_best, mode=mode):
                    self.best_trained_metrics[key] = val
                    self.best_trained_epochs[key] = int(epoch)

    def _probe(self, pl_module: LightningModule, *, epoch: int, tag: str) -> Dict[str, float]:
        was_training = pl_module.training
        pl_module.eval()
        device = getattr(pl_module, "device", None)

        if self.mosi_coarse:
            # One feature extract shared by coarse + full MOSI probes.
            train_feats, train_raw = pl_module.extract_features(self.train_loader)
            val_feats, val_raw = pl_module.extract_features(self.val_loader)
            scores = run_mosi_coarse_probes_from_features(
                train_feats,
                train_raw,
                val_feats,
                val_raw,
                use_sklearn=self.use_sklearn,
                fastsearch=self.fastsearch,
                max_iter=self.max_iter,
            )
            if self.full_mosi:
                full = run_mosi_full_val_metrics_from_features(
                    train_feats,
                    train_raw,
                    val_feats,
                    val_raw,
                    device=device if isinstance(device, torch.device) else None,
                )
                scores.update(full)
        else:
            scores = run_linear_probe(
                pl_module.extract_features,
                self.train_loader,
                self.val_loader,
                probe_val_loader=None,
                use_sklearn=self.use_sklearn,
                fastsearch=self.fastsearch,
                max_iter=self.max_iter,
            )

        if was_training:
            pl_module.train()

        acc1 = float(scores.get("acc1", float("nan")))
        record = {"epoch": float(epoch), "tag": tag, **scores}
        self.history.append(record)
        self._update_metric_trackers(scores, epoch=epoch, tag=tag)

        if tag == "init":
            self.initial_val_acc1 = acc1
            self.initial_coarse = dict(scores)
        if tag == "epoch":
            if acc1 > self.best_trained_val_acc1:
                self.best_trained_val_acc1 = acc1
                self.best_trained_epoch = int(epoch)
                self.best_trained_coarse = dict(scores)
        # Prefer init on ties: update overall best with >= only for init, else >
        if tag == "init":
            if acc1 >= self.best_val_acc1:
                self.best_val_acc1 = acc1
                self.best_epoch = int(epoch)
        elif acc1 > self.best_val_acc1:
            self.best_val_acc1 = acc1
            self.best_epoch = int(epoch)

        if self.mosi_coarse:
            parts = " ".join(
                f"acc{n}={float(scores.get(f'acc{n}', float('nan'))):.4f}"
                for n in MOSI_COARSE_NS
            )
            extra = ""
            if self.full_mosi:
                extra = (
                    f" mae={float(scores.get('mae', float('nan'))):.4f}"
                    f" corr={float(scores.get('corr', float('nan'))):.4f}"
                    f" ridge_acc7={float(scores.get('ridge_acc7', float('nan'))):.4f}"
                    f" acc2_nz={float(scores.get('acc2_nonzero', float('nan'))):.4f}"
                    f" inf_bal={float(scores.get('infmasking_balanced_acc', float('nan'))):.4f}"
                )
            print(
                f"Stage2 MOSI probe ({tag}, epoch={epoch}): {parts}{extra} "
                f"(legacy_monitor=acc{MOSI_SELECTION_N})"
            )
        else:
            print(f"Stage2 linear probe ({tag}, epoch={epoch}): acc1={acc1:.4f}")

        # Lightning forbids self.log during on_fit_start; log only after epochs
        # so ModelCheckpoint / EarlyStopping can monitor metrics.
        if tag != "init" and hasattr(pl_module, "log"):
            if self.mosi_coarse:
                for key in MOSI_LOG_METRIC_KEYS:
                    if key not in scores:
                        continue
                    pl_module.log(
                        key,
                        float(scores[key]),
                        on_epoch=True,
                        prog_bar=(key == "acc1"),
                        logger=True,
                    )
            else:
                pl_module.log("acc1", acc1, on_epoch=True, prog_bar=True, logger=True)
        return scores

    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if self.run_on_fit_start and trainer.global_rank == 0:
            self._probe(pl_module, epoch=-1, tag="init")

    def on_train_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if trainer.global_rank == 0:
            self._probe(pl_module, epoch=int(trainer.current_epoch), tag="epoch")
