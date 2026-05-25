"""Unit tests for DDP-safe linear-probing callback."""

from __future__ import annotations

import importlib.util
import os
import sys
from unittest import mock

REPO = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from evaluation.linear_probe import LinearProbingCallback

_CALLBACKS_PATH = os.path.join(REPO, "synfonce", "callbacks.py")
_spec = importlib.util.spec_from_file_location("synfonce_callbacks", _CALLBACKS_PATH)
_callbacks_mod = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_callbacks_mod)
sys.modules["synfonce_callbacks"] = _callbacks_mod
DDPSafeLinearProbingCallback = _callbacks_mod.DDPSafeLinearProbingCallback
_CALLBACKS_MOD = "synfonce_callbacks"


def test_rank0_runs_probe_broadcasts_logs_then_barriers():
    cb = DDPSafeLinearProbingCallback([], names=["synergy"], val_loaders=False)
    trainer = mock.Mock(global_rank=0, world_size=4)
    pl_module = mock.Mock()

    probe_metrics = {"acc1_synergy": 0.533, "acc5_synergy": 0.9}

    def fake_super_probe(self, trainer, pl_module, log=True):
        pl_module.log_dict(probe_metrics, on_epoch=True, sync_dist=True)

    with mock.patch.object(
        LinearProbingCallback, "val_linear_probing", fake_super_probe
    ), mock.patch(f"{_CALLBACKS_MOD}._ddp_broadcast_metrics") as broadcast, \
         mock.patch(f"{_CALLBACKS_MOD}.dist.is_initialized", return_value=True), \
         mock.patch(f"{_CALLBACKS_MOD}.dist.barrier") as barrier:
        cb.on_validation_epoch_end(trainer, pl_module)

    broadcast.assert_called_once()
    pl_module.log_dict.assert_called_once_with(
        probe_metrics, on_epoch=True, sync_dist=False
    )
    barrier.assert_called_once()


def test_nonzero_rank_skips_probe_broadcasts_logs_then_barriers():
    cb = DDPSafeLinearProbingCallback([], names=["synergy"], val_loaders=False)
    trainer = mock.Mock(global_rank=2, world_size=4)
    pl_module = mock.Mock()
    probe_metrics = {"acc1_synergy": 0.533}

    def fill_metrics_from_rank0(trainer, holder):
        holder[0] = probe_metrics

    with mock.patch.object(LinearProbingCallback, "val_linear_probing") as probe, \
         mock.patch(
             f"{_CALLBACKS_MOD}._ddp_broadcast_metrics",
             side_effect=fill_metrics_from_rank0,
         ) as broadcast, \
         mock.patch(f"{_CALLBACKS_MOD}.dist.is_initialized", return_value=True), \
         mock.patch(f"{_CALLBACKS_MOD}.dist.barrier") as barrier:
        cb.on_validation_epoch_end(trainer, pl_module)

    probe.assert_not_called()
    broadcast.assert_called_once()
    pl_module.log_dict.assert_called_once_with(
        probe_metrics, on_epoch=True, sync_dist=False
    )
    barrier.assert_called_once()


def test_single_gpu_no_broadcast_but_logs():
    cb = DDPSafeLinearProbingCallback([], names=["synergy"], val_loaders=False)
    trainer = mock.Mock(global_rank=0, world_size=1)
    pl_module = mock.Mock()

    probe_metrics = {"acc1_synergy": 0.5}

    def fake_super_probe(self, trainer, pl_module, log=True):
        pl_module.log_dict(probe_metrics, on_epoch=True, sync_dist=True)

    with mock.patch.object(
        DDPSafeLinearProbingCallback.__bases__[0], "val_linear_probing", fake_super_probe
    ), mock.patch(f"{_CALLBACKS_MOD}._ddp_broadcast_metrics") as broadcast, \
         mock.patch(f"{_CALLBACKS_MOD}.dist.barrier") as barrier:
        cb.on_validation_epoch_end(trainer, pl_module)

    broadcast.assert_called_once()
    pl_module.log_dict.assert_called_once_with(
        probe_metrics, on_epoch=True, sync_dist=False
    )
    barrier.assert_not_called()


if __name__ == "__main__":
    test_rank0_runs_probe_broadcasts_logs_then_barriers()
    test_nonzero_rank_skips_probe_broadcasts_logs_then_barriers()
    test_single_gpu_no_broadcast_but_logs()
    print("All DDP callback unit tests passed.")
