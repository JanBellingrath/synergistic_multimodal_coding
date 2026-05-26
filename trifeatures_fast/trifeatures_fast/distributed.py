"""Optional DDP support for ``trifeatures_fast``.

By default the whole repository runs as a single-process, single-GPU job
exactly as before.  When the environment variable ``WORLD_SIZE`` is greater
than 1 (set by ``torchrun`` / ``srun``) **and** ``cfg.distributed`` is
``True``, this module activates a thin layer on top of
``torch.distributed`` that:

* parses the launcher-provided env vars (``RANK``, ``WORLD_SIZE``,
  ``LOCAL_RANK`` / ``SLURM_LOCALID``, ``MASTER_ADDR``, ``MASTER_PORT``);
* initialises an NCCL process group;
* exposes rank / local-rank / world-size accessors;
* provides a ``GatherLayer`` autograd Function and an
  ``all_gather_with_grad`` helper that port
  ``InfMasking/utils.py::all_gather_batch_with_grad`` so the upstream base
  losses (CoMMLoss, InfMaskingLoss) can run with global contrastive
  negatives across ranks.

Every helper here is a **no-op** when distributed is not active.  Callers
can therefore use the same code path on one GPU or four; the single-GPU
math is unchanged.
"""

from __future__ import annotations

import os
from typing import List, Sequence, Union

import torch

try:
    import torch.distributed as dist
    _DIST_AVAILABLE = True
except ImportError:  # pragma: no cover - torch.distributed always present
    dist = None  # type: ignore[assignment]
    _DIST_AVAILABLE = False

from torch import autograd


_INITIALIZED: bool = False


# ---------------------------------------------------------------------------
# Env parsing.
# ---------------------------------------------------------------------------

def _env_world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))


def _env_rank() -> int:
    return int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", "0")))


def _env_local_rank() -> int:
    if "LOCAL_RANK" in os.environ:
        return int(os.environ["LOCAL_RANK"])
    if "SLURM_LOCALID" in os.environ:
        return int(os.environ["SLURM_LOCALID"])
    return 0


# ---------------------------------------------------------------------------
# Init / teardown.
# ---------------------------------------------------------------------------

def init_distributed_if_needed(backend: str = "nccl") -> bool:
    """Initialise the process group exactly once.

    Returns ``True`` iff distributed is active after the call.  Safe to
    invoke multiple times; subsequent calls are no-ops.

    When activated, also calls ``torch.cuda.set_device(local_rank)`` so
    that any subsequent ``tensor.to('cuda')`` lands on the right GPU.
    """
    global _INITIALIZED
    if _INITIALIZED:
        return is_distributed()
    if not _DIST_AVAILABLE or _env_world_size() <= 1:
        return False

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")

    local_rank = _env_local_rank()
    if torch.cuda.is_available():
        # Pin this process to its assigned GPU.  When Slurm exposes only
        # one GPU per task (``--gpus-per-task=1``) this becomes ``cuda:0``;
        # when all GPUs are visible to every task we still get the right
        # mapping because ``local_rank`` matches the visible index order.
        device_index = local_rank % max(1, torch.cuda.device_count())
        torch.cuda.set_device(device_index)

    dist.init_process_group(
        backend=backend,
        init_method="env://",
        world_size=_env_world_size(),
        rank=_env_rank(),
    )
    _INITIALIZED = True
    return True


def cleanup_distributed() -> None:
    """Tear down the process group if it was initialised."""
    global _INITIALIZED
    if _INITIALIZED and dist.is_initialized():
        dist.destroy_process_group()
        _INITIALIZED = False


# ---------------------------------------------------------------------------
# Accessors.
# ---------------------------------------------------------------------------

def is_distributed() -> bool:
    return _DIST_AVAILABLE and dist.is_initialized()


def get_world_size() -> int:
    return dist.get_world_size() if is_distributed() else 1


def get_rank() -> int:
    return dist.get_rank() if is_distributed() else 0


def get_local_rank() -> int:
    return _env_local_rank()


def is_main_process() -> bool:
    return get_rank() == 0


def safe_barrier() -> None:
    """``dist.barrier()`` when distributed, no-op otherwise."""
    if is_distributed():
        dist.barrier()


def current_device() -> torch.device:
    """Return the device this rank should compute on.

    Matches whatever ``torch.cuda.set_device`` was set to (typically the
    Slurm-assigned GPU for this task).  Falls back to CPU when CUDA is
    unavailable.
    """
    if torch.cuda.is_available():
        return torch.device(f"cuda:{torch.cuda.current_device()}")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# All-gather with gradient (port of InfMasking/utils.py::GatherLayer).
# ---------------------------------------------------------------------------

class GatherLayer(autograd.Function):
    """All-gather a tensor across ranks; backward returns the local slice.

    Mirrors ``InfMasking/utils.py::GatherLayer`` so that gradients flow
    through the gather (vanilla ``dist.all_gather`` detaches the
    non-local rows).
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor):  # type: ignore[override]
        if not is_distributed():
            return (x,)
        world = dist.get_world_size()
        ctx.world = world
        outs = [torch.empty_like(x) for _ in range(world)]
        dist.all_gather(outs, x.contiguous())
        return tuple(outs)

    @staticmethod
    def backward(ctx, *grads):  # type: ignore[override]
        if not is_distributed():
            return grads[0]
        rank = dist.get_rank()
        all_grads = torch.stack(grads)
        dist.all_reduce(all_grads, op=dist.ReduceOp.SUM)
        return all_grads[rank]


def all_gather_with_grad(
    tensors: Union[torch.Tensor, Sequence[torch.Tensor]],
) -> Union[torch.Tensor, List[torch.Tensor]]:
    """Port of ``InfMasking/utils.py::all_gather_batch_with_grad``.

    Accepts a single tensor or a list of tensors.  When the world size is
    1 (or distributed is not initialised) returns the input unchanged.
    Otherwise, each tensor is concatenated along dim 0 with its replicas
    on every other rank, and gradients flow back to the local slice via
    :class:`GatherLayer`.
    """
    if not is_distributed():
        return tensors
    if isinstance(tensors, torch.Tensor):
        gathered = GatherLayer.apply(tensors)
        return torch.cat(gathered, dim=0)
    return [torch.cat(GatherLayer.apply(t), dim=0) for t in tensors]
