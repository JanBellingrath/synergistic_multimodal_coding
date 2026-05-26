#!/usr/bin/env python
"""InfMasking + synthetic-relational SynfoNCE on the upstream Trifeatures capacity.

Combines the ablation finding that **network capacity** drives synergy (~10 pp
between fast-default and L2_capacity512) with the **synthetic_relational**
sampler (fixed marginals, synergy-only positive match, no KNN).

Architecture matches ``InfMasking/run_scripts/trifeatures_run.sh`` overrides:
  embed_dim=512, n_heads=8, num_mask=6, mask_ratio=0.7, proj 512->256.
We keep SmallCNN @ 64x64 (efficient repo) because AlexNet @ 224 OOMs on a
single V100 in this codebase.

Run via Slurm:
    sbatch slurm/large_net_synthetic_syn.sbatch
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from typing import Any, Dict, List

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from trifeatures_fast.configs import TrainConfig
from trifeatures_fast.train import train

# Upstream InfMasking Trifeatures capacity (ablation cell L2_capacity512).
UPSTREAM_CAPACITY: Dict[str, Any] = {
    "num_mask": 6,
    "mask_ratio": 0.7,
    "embed_dim": 512,
    "n_heads": 8,
    "proj_hidden": 512,
    "proj_out": 256,
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=None)
    p.add_argument("--log-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument(
        "--lambdas", nargs="+", type=float,
        default=[0.5, 1.0, 2.0, 5.0],
    )
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--probe-every", type=int, default=5)
    return p.parse_args()


def _make_cfg(
    name: str,
    *,
    root: str,
    log_dir: str,
    seed: int,
    epochs: int,
    batch_size: int,
    lambda_syn: float,
    temperature: float,
    probe_every: int,
) -> TrainConfig:
    cfg = TrainConfig()
    cfg.root = root
    cfg.log_dir = log_dir
    cfg.seed = seed
    cfg.epochs = epochs
    cfg.batch_size = batch_size
    cfg.temperature = float(temperature)
    cfg.probe_every = int(probe_every)
    cfg.probe_only_final = False

    # Upstream InfMasking capacity on Trifeatures.
    for k, v in UPSTREAM_CAPACITY.items():
        setattr(cfg, k, v)

    # Latest SynfoNCE formulation: fixed marginals, syn-only positive, no KNN.
    cfg.infmasking_enabled = True
    cfg.synfonce_enabled = True
    cfg.negative_sampler = "synthetic_relational"
    cfg.synthetic_directions = "both"
    cfg.disable_base_loss = False
    cfg.asset_path = None
    cfg.lambda_syn = float(lambda_syn)
    cfg.run_name = name
    return cfg


def _build_configs(args: argparse.Namespace) -> List[TrainConfig]:
    root = args.root or os.environ.get("TRIFEAT_ROOT")
    if not root:
        raise RuntimeError("Set --root or TRIFEAT_ROOT.")
    cfgs: List[TrainConfig] = []
    for lam in args.lambdas:
        for seed in args.seeds:
            lam_s = f"{lam:g}".replace(".", "p")
            cfgs.append(_make_cfg(
                f"L2_syn_lam{lam_s}_s{seed}",
                root=root,
                log_dir=args.log_dir,
                seed=seed,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lambda_syn=lam,
                temperature=args.temperature,
                probe_every=args.probe_every,
            ))
    return cfgs


def main() -> int:
    args = parse_args()
    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    cfgs = _build_configs(args)
    t0 = time.time()
    records: List[Dict[str, Any]] = []
    print(f"[large_net_synthetic_syn] {len(cfgs)} configs")
    print(f"  capacity={UPSTREAM_CAPACITY}")
    print(f"  sampler=synthetic_relational (no KNN)")
    print(f"  lambdas={args.lambdas}  seeds={args.seeds}  epochs={args.epochs}")

    with open(args.out, "w", buffering=1) as fp:
        for i, cfg in enumerate(cfgs):
            tag = (f"#{i + 1:03d}/{len(cfgs)} {cfg.run_name} "
                   f"lam={cfg.lambda_syn} seed={cfg.seed} "
                   f"embed={cfg.embed_dim} n_mask={cfg.num_mask}")
            print("\n========= " + tag + " =========")
            t_run = time.time()
            try:
                scores = train(cfg)
                status = "ok"
                err = None
            except Exception as e:
                scores = {}
                status = "error"
                err = "".join(traceback.format_exception_only(type(e), e)).strip()
                print(f"[large_net_synthetic_syn] {cfg.run_name} FAILED: {err}")
                traceback.print_exc()
            rec: Dict[str, Any] = {
                "idx": i,
                "run_name": cfg.run_name,
                "negative_sampler": cfg.negative_sampler,
                "embed_dim": cfg.embed_dim,
                "n_heads": cfg.n_heads,
                "num_mask": cfg.num_mask,
                "mask_ratio": cfg.mask_ratio,
                "proj_hidden": cfg.proj_hidden,
                "proj_out": cfg.proj_out,
                "infmasking_enabled": cfg.infmasking_enabled,
                "lambda_syn": cfg.lambda_syn,
                "temperature": cfg.temperature,
                "epochs": cfg.epochs,
                "seed": cfg.seed,
                "status": status,
                "error": err,
                "wallclock_s": time.time() - t_run,
                "scores": scores,
            }
            fp.write(json.dumps(rec, default=str) + "\n")
            records.append(rec)

    elapsed = time.time() - t0
    print(f"\n[large_net_synthetic_syn] total wallclock: {elapsed:.1f}s "
          f"({elapsed / 3600:.2f} h)")
    keys = ["acc1_share", "acc1_unique1", "acc1_unique2", "acc1_synergy"]
    header = "name".ljust(28) + "  " + "  ".join(k.ljust(14) for k in keys) + "  status"
    print("\n" + header)
    print("-" * len(header))
    for rec in records:
        row = rec["run_name"].ljust(28) + "  " + "  ".join(
            f"{float(rec['scores'].get(k, 0)):.4f}".ljust(14) for k in keys
        ) + "  " + rec["status"]
        print(row)
    return 0


if __name__ == "__main__":
    sys.exit(main())
