#!/usr/bin/env python3
"""Emit shell-friendly stage-one InfMasking overrides from AffectBenchmarkSpec.

Usage:
  eval "$(python run_scripts/infmasking_stage1_affect_spec.py urfunny)"
"""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

# Allow running from InfMasking/ or repo root.
_INF = Path(__file__).resolve().parents[1]
if str(_INF) not in sys.path:
    sys.path.insert(0, str(_INF))

from synfonce.stage2.affect_specs import get_affect_spec  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "benchmark",
        help="Public or internal name: urfunny|mosi|mustard|humor|sarcasm",
    )
    p.add_argument(
        "--format",
        choices=("exports", "json"),
        default="exports",
        help="exports: shell assignments; json: AffectBenchmarkSpec.to_model_config()",
    )
    args = p.parse_args()
    spec = get_affect_spec(args.benchmark)

    if args.format == "json":
        import json

        print(json.dumps(spec.to_model_config(), indent=2, sort_keys=True))
        return

    weights = (
        "[" + ",".join(str(int(w) if float(w).is_integer() else w) for w in spec.infmasking_weights) + "]"
        if spec.infmasking_weights is not None
        else ""
    )
    assigns = {
        "DATASET_ALIAS": spec.dataset_alias,
        "DISPLAY_NAME": spec.display_name,
        "VISION_WIDTH": str(spec.vision_width),
        "TEXT_WIDTH": str(spec.text_width),
        "LR": f"{spec.stage1_lr:g}",
        "WEIGHT_DECAY": f"{spec.stage1_weight_decay:g}",
        "TEMPERATURE": f"{spec.stage1_temperature:g}",
        "MASK_LAMBDA": f"{spec.stage1_mask_lambda:g}",
        "MASK_RATIO": f"{spec.mask_ratio:g}",
        "NUM_MASK": str(spec.num_mask),
        "INFMASKING_WEIGHTS": weights,
        "HAS_WEIGHTS": "1" if spec.infmasking_weights is not None else "0",
    }
    for key, value in assigns.items():
        print(f"{key}={shlex.quote(value)}")


if __name__ == "__main__":
    main()
