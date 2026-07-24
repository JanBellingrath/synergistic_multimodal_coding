"""Stage-two linear-probe evaluation with exact-length batching."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from pytorch_lightning import Callback, LightningModule, Trainer
from torch.utils.data import DataLoader, Sampler

from evaluation.linear_probe import evaluate_linear_probe
from synfonce.stage2.adapters.multibench_affect import (
    AffectPairedAdapter,
    AffectSupervisedDataset,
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


class Stage2LinearProbeCallback(Callback):
    """Run MultiBench-style linear probing without a Lightning validation loop.

    Fires at ``on_fit_start`` (initialization baseline) and each
    ``on_train_epoch_end``. Logs ``acc1`` for ModelCheckpoint monitoring.
    Never touches the test split.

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
        self.history: List[Dict[str, float]] = []
        self.initial_val_acc1: Optional[float] = None
        self.best_val_acc1: float = float("-inf")
        self.best_epoch: int = -1
        self.best_trained_val_acc1: float = float("-inf")
        self.best_trained_epoch: int = -1

    def _probe(self, pl_module: LightningModule, *, epoch: int, tag: str) -> Dict[str, float]:
        was_training = pl_module.training
        pl_module.eval()
        # Selection: holdout from train for regularization; official val for score.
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
        if tag == "init":
            self.initial_val_acc1 = acc1
        if tag == "epoch":
            if acc1 > self.best_trained_val_acc1:
                self.best_trained_val_acc1 = acc1
                self.best_trained_epoch = int(epoch)
        # Prefer init on ties: update overall best with >= only for init, else >
        if tag == "init":
            if acc1 >= self.best_val_acc1:
                self.best_val_acc1 = acc1
                self.best_epoch = int(epoch)
        elif acc1 > self.best_val_acc1:
            self.best_val_acc1 = acc1
            self.best_epoch = int(epoch)
        print(f"Stage2 linear probe ({tag}, epoch={epoch}): acc1={acc1:.4f}")
        # Lightning forbids self.log during on_fit_start; log only after epochs
        # so ModelCheckpoint / EarlyStopping can monitor acc1.
        if tag != "init" and hasattr(pl_module, "log"):
            pl_module.log("acc1", acc1, on_epoch=True, prog_bar=True, logger=True)
        return scores

    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if self.run_on_fit_start and trainer.global_rank == 0:
            self._probe(pl_module, epoch=-1, tag="init")

    def on_train_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if trainer.global_rank == 0:
            self._probe(pl_module, epoch=int(trainer.current_epoch), tag="epoch")
