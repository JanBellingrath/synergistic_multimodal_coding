"""DDP-safe training callbacks for SynfoNCE runs.

The upstream ``LinearProbingCallback`` only executes the expensive linear-probe
fit on ``global_rank == 0``. Under multi-GPU DDP the other ranks return
immediately from ``on_validation_epoch_end`` without logging probe metrics.
Lightning's ``log_dict(..., sync_dist=True)`` then never runs on non-zero ranks,
so ``callback_metrics`` lacks ``acc1_synergy`` and EarlyStopping raises::

    Early stopping conditioned on metric `acc1_synergy` which is not available

``DDPSafeLinearProbingCallback`` runs the probe on rank 0, broadcasts the metric
dict to every rank, has all ranks ``log_dict(..., sync_dist=False)``, then
barriers so later callbacks see consistent metrics on every process.
"""

from __future__ import annotations

import gc
from typing import Any

import torch
import torch.distributed as dist
from pytorch_lightning import LightningModule, Trainer

from evaluation.linear_probe import LinearProbingCallback


def _ddp_barrier(trainer: Trainer) -> None:
    """Block until all ranks catch up (no-op for single-process training)."""
    if trainer.world_size > 1 and dist.is_available() and dist.is_initialized():
        dist.barrier()


def _ddp_broadcast_metrics(trainer: Trainer, metrics_holder: list[Any | None]) -> None:
    """Broadcast probe metrics from rank 0 to all ranks (in-place on *metrics_holder*)."""
    if trainer.world_size > 1 and dist.is_available() and dist.is_initialized():
        dist.broadcast_object_list(metrics_holder, src=0)


class DDPSafeLinearProbingCallback(LinearProbingCallback):
    """``LinearProbingCallback`` with broadcast probe metrics and a DDP barrier."""

    def _ddp_safe_val_linear_probing(
        self, trainer: Trainer, pl_module: LightningModule, *, log: bool
    ) -> None:
        metrics_holder: list[dict[str, Any] | None] = [None]
        if trainer.global_rank == 0:
            if log:
                captured: dict[str, Any] = {}
                orig_log_dict = pl_module.log_dict

                def _capture(d: dict[str, Any], **kwargs: Any) -> None:
                    captured.update(d)

                pl_module.log_dict = _capture
                try:
                    super().val_linear_probing(trainer, pl_module, log=True)
                finally:
                    pl_module.log_dict = orig_log_dict
                metrics_holder[0] = captured or None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            else:
                super().val_linear_probing(trainer, pl_module, log=False)

        if log:
            _ddp_broadcast_metrics(trainer, metrics_holder)
            if metrics_holder[0] is not None:
                pl_module.log_dict(metrics_holder[0], on_epoch=True, sync_dist=False)

        _ddp_barrier(trainer)

    def on_validation_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if self.frequency == "by_epoch":
            self._ddp_safe_val_linear_probing(trainer, pl_module, log=True)

    def on_fit_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if self.frequency == "by_fit":
            self._ddp_safe_val_linear_probing(trainer, pl_module, log=False)
