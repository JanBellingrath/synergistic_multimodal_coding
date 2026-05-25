#!/usr/bin/env python
"""Run the canonical 4-axis ablation sweep in one process.

Axes:
    encoder_size:    {small_cnn-w64 (default), small_cnn-w256, alexnet_like}
    infmasking:      {False, True}
    synfonce:        {False, True}
    lambda_syn:      {0.05, 0.1, 0.25}   (only used when synfonce=True)
    seed:            {42, 43, 44}

Use ``--quick`` to drop seed counts and skip the larger encoder sizes.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

# Allow `python scripts/run_sweep.py`.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from trifeatures_fast.configs import SweepConfig, TrainConfig
from trifeatures_fast.sweep import run_sweep


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=None)
    p.add_argument("--asset", required=True,
                   help="Path to the SynfoNCE asset .pt (used by syn=True runs).")
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--k-step", type=int, default=8)
    p.add_argument("--quick", action="store_true",
                   help="Tiny sweep: 1 encoder width, 2 seeds, 1 lambda value.")
    p.add_argument("--overnight", action="store_true",
                   help="Deeper sweep: 5 seeds x 4 lambda_syn values "
                        "(overrides --quick).")
    p.add_argument("--probe-all-epochs", action="store_true",
                   help="Run linear probes every probe_every epochs (not just "
                        "the final epoch).  Writes acc curves to metrics.jsonl.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    base = TrainConfig()
    if args.root is not None:
        base.root = args.root
    base.asset_path = args.asset
    base.epochs = args.epochs
    base.batch_size = args.batch_size
    base.k_step = args.k_step

    probe_only_final = not args.probe_all_epochs
    sweep_kwargs = dict(
        base=base,
        probe_only_final=probe_only_final,
        out_dir=args.out,
    )
    if args.overnight:
        sweep = SweepConfig(
            **sweep_kwargs,
            encoder_sizes=("small_cnn",),
            encoder_widths=(64,),
            infmasking_options=(False, True),
            synfonce_options=(False, True),
            lambda_syn_values=(0.05, 0.1, 0.25, 0.5),
            seeds=(42, 43, 44, 45, 46),
        )
    elif args.quick:
        sweep = SweepConfig(
            **sweep_kwargs,
            encoder_sizes=("small_cnn",),
            encoder_widths=(64,),
            infmasking_options=(False, True),
            synfonce_options=(False, True),
            lambda_syn_values=(0.1,),
            seeds=(42, 43),
        )
    else:
        sweep = SweepConfig(
            **sweep_kwargs,
            encoder_sizes=("small_cnn",),
            encoder_widths=(64, 256),
            infmasking_options=(False, True),
            synfonce_options=(False, True),
            lambda_syn_values=(0.05, 0.1, 0.25),
            seeds=(42, 43, 44),
        )

    mode = "overnight" if args.overnight else ("quick" if args.quick else "default")
    print(f"[run_sweep] mode={mode}  asset={args.asset}  out={args.out}  "
          f"epochs={args.epochs}  probe_only_final={probe_only_final}")
    run_sweep(sweep)


if __name__ == "__main__":
    main()
