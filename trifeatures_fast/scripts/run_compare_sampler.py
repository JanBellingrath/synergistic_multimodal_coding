#!/usr/bin/env python
"""Compare SynfoNCE negative samplers on the bimodal-Trifeatures synergy task.

Runs three trifeatures-fast configurations back-to-back on a single GPU:

    1. SynfoNCE OFF baseline.
    2. SynfoNCE ON with ``negative_sampler="knn"`` (the preserved baseline;
       requires the precomputed asset_k64.pt).
    3. SynfoNCE ON with ``negative_sampler="relational_invalid"`` (the new
       sampler; the asset's KNN tables are ignored).

Each config uses the fast iteration profile (SmallCNN @ 64x64, 50 epochs,
k_step=8). Probes are run once at the final epoch, which is enough to read
off the synergy probe accuracy delta between samplers.

The script writes a tiny JSONL summary to ``--out`` for downstream parsing
and prints a human-readable comparison table to stdout.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from typing import Dict, List

# Bootstrap repo on path.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from trifeatures_fast.configs import TrainConfig
from trifeatures_fast.train import train


def _make_cfg(
    *,
    root: str,
    asset_path: str,
    log_dir: str,
    seed: int,
    epochs: int,
    batch_size: int,
    lambda_syn: float,
    synfonce_enabled: bool,
    negative_sampler: str,
    k_step: int,
    run_name: str,
    temperature: float = 0.1,
    synfonce_temperature: float = None,
) -> TrainConfig:
    cfg = TrainConfig()
    cfg.root = root
    cfg.asset_path = asset_path
    cfg.log_dir = log_dir
    cfg.seed = seed
    cfg.epochs = epochs
    cfg.batch_size = batch_size
    cfg.lambda_syn = lambda_syn
    cfg.synfonce_enabled = synfonce_enabled
    cfg.negative_sampler = negative_sampler
    cfg.k_step = k_step
    cfg.temperature = temperature
    cfg.synfonce_temperature = synfonce_temperature
    cfg.probe_only_final = True
    cfg.run_name = run_name
    return cfg


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=None,
                   help="Trifeatures root dir. Defaults to env TRIFEAT_ROOT.")
    p.add_argument("--asset", required=True,
                   help="Path to the SynfoNCE asset_k64.pt (needed for the kNN baseline).")
    p.add_argument("--log-dir", required=True)
    p.add_argument("--out", required=True,
                   help="JSONL output file: one line per config with its final scores.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lambda-syn", type=float, default=0.1)
    p.add_argument("--k-step", type=int, default=8)
    p.add_argument(
        "--configs", nargs="+",
        default=["synfonce_off", "knn", "relational_invalid"],
        help="Subset of configs to run (default: all three).",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    root = args.root or os.environ.get("TRIFEAT_ROOT")
    if not root:
        raise RuntimeError("Set --root or the TRIFEAT_ROOT environment variable.")
    if not os.path.isfile(args.asset):
        raise RuntimeError(f"Asset not found: {args.asset}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    if os.path.dirname(args.log_dir):
        os.makedirs(args.log_dir, exist_ok=True)

    def cfg_synfonce_off():
        return _make_cfg(
            root=root, asset_path=args.asset, log_dir=args.log_dir,
            seed=args.seed, epochs=args.epochs, batch_size=args.batch_size,
            lambda_syn=0.0, synfonce_enabled=False, negative_sampler="knn",
            k_step=args.k_step, run_name="synfonce_off",
        )

    def cfg_knn():
        return _make_cfg(
            root=root, asset_path=args.asset, log_dir=args.log_dir,
            seed=args.seed, epochs=args.epochs, batch_size=args.batch_size,
            lambda_syn=args.lambda_syn, synfonce_enabled=True,
            negative_sampler="knn", k_step=args.k_step, run_name="syn_knn",
        )

    def cfg_rel():
        return _make_cfg(
            root=root, asset_path=args.asset, log_dir=args.log_dir,
            seed=args.seed, epochs=args.epochs, batch_size=args.batch_size,
            lambda_syn=args.lambda_syn, synfonce_enabled=True,
            negative_sampler="relational_invalid", k_step=args.k_step,
            run_name="syn_relational_invalid",
        )

    factory = {
        "synfonce_off": cfg_synfonce_off,
        "knn": cfg_knn,
        "relational_invalid": cfg_rel,
    }
    results: List[Dict] = []
    t0 = time.time()
    with open(args.out, "w", buffering=1) as fp:
        for name in args.configs:
            if name not in factory:
                raise ValueError(f"Unknown config name: {name}")
            cfg = factory[name]()
            print(f"\n==================== running config={name} ====================")
            scores = train(cfg)
            rec = {
                "config": name,
                "negative_sampler": cfg.negative_sampler,
                "lambda_syn": cfg.lambda_syn,
                "synfonce_enabled": cfg.synfonce_enabled,
                "seed": cfg.seed,
                "epochs": cfg.epochs,
                "scores": scores,
            }
            results.append(rec)
            fp.write(json.dumps(rec, default=str) + "\n")
            print(f"---- final scores [{name}] ----")
            print(json.dumps(scores, default=str, indent=2))
    print(f"\nTotal wallclock: {time.time() - t0:.1f}s")

    # Print a compact comparison row.
    keys = ["acc1_share", "acc1_unique1", "acc1_unique2", "acc1_synergy"]
    print("\nSummary (macro accuracy):")
    header = "config".ljust(28) + "  " + "  ".join(k.ljust(14) for k in keys)
    print(header)
    print("-" * len(header))
    for rec in results:
        row = rec["config"].ljust(28) + "  " + "  ".join(
            f"{float(rec['scores'].get(k, 0.0)):.4f}".ljust(14) for k in keys)
        print(row)
    return 0


if __name__ == "__main__":
    sys.exit(main())
