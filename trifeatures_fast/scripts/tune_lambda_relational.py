#!/usr/bin/env python
"""Sweep ``lambda_syn`` for the ``relational_invalid`` SynfoNCE sampler.

We observed that with ``lambda_syn=0.1`` the SynfoNCE loss collapses to
near zero almost immediately (the rule-invalid negatives are easy to
contrast in the conditioner-free regime). Raising ``lambda_syn`` keeps
the contrastive gradient meaningful for the base encoder, which is what
should actually drive the synergy feature into the all-modal embedding.

Run several values in one Slurm job and write the final-epoch probe
scores to a JSONL summary, plus a compact stdout table.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from trifeatures_fast.configs import TrainConfig
from trifeatures_fast.train import train


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=None)
    p.add_argument("--asset", required=True,
                   help="Path to a SynfoNCE asset .pt (we only read "
                        "idx_pairs and correlated_feature_pairs).")
    p.add_argument("--log-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--k-step", type=int, default=16)
    p.add_argument("--lambdas", nargs="+", type=float,
                   default=[0.5, 1.0, 2.0, 5.0])
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--synfonce-temperature", type=float, default=None,
                   help="Override SynfoNCE temperature (defaults to "
                        "--temperature).")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    root = args.root or os.environ.get("TRIFEAT_ROOT")
    if not root:
        raise RuntimeError("Set --root or TRIFEAT_ROOT.")
    if not os.path.isfile(args.asset):
        raise RuntimeError(f"Asset not found: {args.asset}")
    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    t0 = time.time()
    records = []
    with open(args.out, "w", buffering=1) as fp:
        for lam in args.lambdas:
            cfg = TrainConfig()
            cfg.root = root
            cfg.asset_path = args.asset
            cfg.log_dir = args.log_dir
            cfg.seed = args.seed
            cfg.epochs = args.epochs
            cfg.batch_size = args.batch_size
            cfg.lambda_syn = float(lam)
            cfg.synfonce_enabled = True
            cfg.negative_sampler = "relational_invalid"
            cfg.k_step = args.k_step
            cfg.temperature = args.temperature
            cfg.synfonce_temperature = args.synfonce_temperature
            cfg.probe_only_final = True
            cfg.run_name = f"rel_lam{lam:g}_k{args.k_step}"
            print(f"\n==================== lambda_syn={lam} (k_step={args.k_step}, "
                  f"temperature={args.temperature}) ====================")
            scores = train(cfg)
            rec = {
                "lambda_syn": float(lam),
                "negative_sampler": "relational_invalid",
                "k_step": int(args.k_step),
                "temperature": float(args.temperature),
                "synfonce_temperature": (None if args.synfonce_temperature is None
                                          else float(args.synfonce_temperature)),
                "epochs": int(args.epochs),
                "seed": int(args.seed),
                "scores": scores,
            }
            fp.write(json.dumps(rec, default=str) + "\n")
            records.append(rec)

    print(f"\nTotal wallclock: {time.time() - t0:.1f}s")
    keys = ["acc1_share", "acc1_unique1", "acc1_unique2", "acc1_synergy"]
    print("\nSummary (macro):")
    header = "lambda".ljust(8) + "  " + "  ".join(k.ljust(14) for k in keys)
    print(header); print("-" * len(header))
    for rec in records:
        row = f"{rec['lambda_syn']:.3g}".ljust(8) + "  " + "  ".join(
            f"{float(rec['scores'].get(k, 0)):.4f}".ljust(14) for k in keys)
        print(row)
    return 0


if __name__ == "__main__":
    sys.exit(main())
