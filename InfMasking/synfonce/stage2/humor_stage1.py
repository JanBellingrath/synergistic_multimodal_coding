"""Backward-compatible UR-FUNNY / humor stage-one helpers.

Prefer :mod:`synfonce.stage2.affect_stage1` for new code.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union

from synfonce.stage2.affect_specs import HUMOR_SPEC
from synfonce.stage2.affect_stage1 import (
    build_affect_infmasking,
    load_affect_stage1_checkpoint,
)


def build_humor_infmasking(
    *,
    mask_ratio: float = 0.5,
    num_mask: int = 4,
    temperature: float = 0.05,
    mask_lambda: float = 2.0,
    weights: Optional[Sequence[float]] = None,
    lr: float = 1e-3,
):
    """Construct InfMasking matching the current humor MultiBench experiment."""
    from dataclasses import replace

    spec = replace(
        HUMOR_SPEC,
        mask_ratio=float(mask_ratio),
        num_mask=int(num_mask),
        stage1_temperature=float(temperature),
        stage1_mask_lambda=float(mask_lambda),
        stage1_lr=float(lr),
        infmasking_weights=(
            tuple(float(w) for w in weights)
            if weights is not None
            else HUMOR_SPEC.infmasking_weights
        ),
    )
    return build_affect_infmasking(spec)


def load_humor_stage1_checkpoint(
    checkpoint_path: Union[str, Path],
    *,
    strict: bool = True,
) -> Dict[str, Any]:
    """Build the humor InfMasking module and strict-load a stage-one checkpoint."""
    return load_affect_stage1_checkpoint(
        checkpoint_path, HUMOR_SPEC, strict=strict
    )
