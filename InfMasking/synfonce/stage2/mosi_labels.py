"""Standard MOSI discrete coarse-graining of continuous sentiment labels.

Raw MOSI labels lie in ``[-3, 3]``. Evaluation uses the usual discrete setups:

* ``n=2`` — binary polarity: ``y > 0`` → 1 else 0 (matches InfMasking stage-one)
* ``n=5`` — round and clip to ``{-2,-1,0,1,2}``, then shift to ``{0..4}``
* ``n=7`` — round and clip to ``{-3..3}``, then shift to ``{0..6}``

Stage-two model selection for MOSI monitors 7-class accuracy.
"""

from __future__ import annotations

from typing import Iterable, Sequence, Union

import numpy as np
import torch

MOSI_COARSE_NS = (2, 5, 7)
MOSI_SELECTION_N = 7


def coarse_mosi_label(y: float, n: int) -> int:
    """Map one continuous MOSI label to a class id in ``{0, ..., n-1}``."""
    if n not in MOSI_COARSE_NS:
        raise ValueError(f"Unsupported MOSI coarse-grain n={n}; expected one of {MOSI_COARSE_NS}")
    val = float(y)
    if n == 2:
        return 1 if val > 0.0 else 0
    if n == 5:
        return int(np.clip(np.rint(val), -2, 2)) + 2
    return int(np.clip(np.rint(val), -3, 3)) + 3


def coarse_mosi_labels(
    ys: Union[Sequence[float], np.ndarray, torch.Tensor],
    n: int,
) -> np.ndarray:
    """Vectorized :func:`coarse_mosi_label` → ``int64`` array."""
    if torch.is_tensor(ys):
        arr = ys.detach().cpu().numpy().reshape(-1)
    else:
        arr = np.asarray(ys, dtype=np.float64).reshape(-1)
    return np.asarray([coarse_mosi_label(float(v), n) for v in arr], dtype=np.int64)


def coarse_mosi_label_tensor(
    ys: Union[Sequence[float], np.ndarray, torch.Tensor],
    n: int,
) -> torch.Tensor:
    return torch.as_tensor(coarse_mosi_labels(ys, n), dtype=torch.long)
