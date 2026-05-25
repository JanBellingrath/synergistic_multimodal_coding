#!/usr/bin/env python
"""Overnight sweep using the ``synthetic_relational`` SynfoNCE sampler.

Order (first config = pure SynfoNCE, as requested by the user):

  Pure SynfoNCE (no CoMM, no InfMasking; base_loss_weight=0)
      1.  lambda_syn=1.0, seed=42, temperature=0.1, epochs=80
      2.  lambda_syn=1.0, seed=43, temperature=0.1, epochs=80
      3.  lambda_syn=1.0, seed=44, temperature=0.1, epochs=80
      4.  lambda_syn=1.0, seed=42, temperature=0.05, epochs=80   (lower T)
      5.  lambda_syn=1.0, seed=42, temperature=0.2, epochs=80    (higher T)
      6.  lambda_syn=1.0, seed=42, temperature=0.1, epochs=150   (longer)
      7.  lambda_syn=1.0, seed=42, temperature=0.1, epochs=80,
           directions="mod1"                                    (one-direction)

  SynfoNCE + CoMM (infmasking_enabled=False, base_loss_weight=1)
      8.  lambda_syn=0.1, seed=42
      9.  lambda_syn=0.5, seed=42
      10. lambda_syn=1.0, seed=42
      11. lambda_syn=2.0, seed=42
      12. lambda_syn=1.0, seed=43

  SynfoNCE + InfMasking (infmasking_enabled=True, base_loss_weight=1)
      13. lambda_syn=0.1, seed=42
      14. lambda_syn=0.5, seed=42
      15. lambda_syn=1.0, seed=42
      16. lambda_syn=2.0, seed=42
      17. lambda_syn=1.0, seed=43

  Reference baselines for comparison (other samplers, same training profile)
      18. Pure SynfoNCE + relational_invalid, lambda_syn=1.0, seed=42
      19. SynfoNCE + CoMM + relational_invalid, lambda_syn=0.5, seed=42
      20. SynfoNCE + InfMasking + knn (legacy), lambda_syn=0.1, seed=42 (asset
          required; skipped when absent)

Each run writes its own run_dir under --log-dir; a per-run JSONL line is
appended to --out as soon as the run finishes.

Run via Slurm:
    sbatch trifeatures_fast/slurm/overnight_synthetic.sbatch
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from dataclasses import asdict
from typing import Any, Dict, List, Optional

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from trifeatures_fast.configs import TrainConfig
from trifeatures_fast.train import train


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=None,
                   help="Trifeatures root dir; defaults to TRIFEAT_ROOT env.")
    p.add_argument("--asset", default=None,
                   help="Optional SynfoNCE asset .pt for the KNN-baseline run "
                        "(config 20). When absent, that run is skipped.")
    p.add_argument("--log-dir", required=True)
    p.add_argument("--out", required=True,
                   help="JSONL summary path; one line per finished run.")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--epochs-default", type=int, default=80)
    p.add_argument("--epochs-long", type=int, default=150)
    p.add_argument("--skip-knn-baseline", action="store_true")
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
    sampler: str,
    infmasking: bool,
    disable_base_loss: bool,
    temperature: float,
    synthetic_directions: str = "both",
    asset_path: Optional[str] = None,
    k_step: int = 8,
    synfonce_temperature: Optional[float] = None,
) -> TrainConfig:
    cfg = TrainConfig()
    cfg.root = root
    cfg.asset_path = asset_path
    cfg.log_dir = log_dir
    cfg.seed = seed
    cfg.epochs = epochs
    cfg.batch_size = batch_size
    cfg.lambda_syn = float(lambda_syn)
    cfg.synfonce_enabled = True
    cfg.negative_sampler = sampler
    cfg.synthetic_directions = synthetic_directions
    cfg.disable_base_loss = bool(disable_base_loss)
    cfg.infmasking_enabled = bool(infmasking)
    cfg.temperature = float(temperature)
    cfg.synfonce_temperature = synfonce_temperature
    cfg.k_step = int(k_step)
    cfg.probe_only_final = True
    cfg.run_name = name
    return cfg


def _build_overnight_configs(args: argparse.Namespace) -> List[TrainConfig]:
    root = args.root or os.environ.get("TRIFEAT_ROOT")
    if not root:
        raise RuntimeError("Set --root or TRIFEAT_ROOT.")
    bs = args.batch_size
    E = args.epochs_default
    EL = args.epochs_long

    cfgs: List[TrainConfig] = []

    # 1-7: Pure SynfoNCE with synthetic_relational
    cfgs.append(_make_cfg("pure_syn_seed42",
                          root=root, log_dir=args.log_dir, seed=42,
                          epochs=E, batch_size=bs, lambda_syn=1.0,
                          sampler="synthetic_relational",
                          infmasking=False, disable_base_loss=True,
                          temperature=0.1))
    cfgs.append(_make_cfg("pure_syn_seed43",
                          root=root, log_dir=args.log_dir, seed=43,
                          epochs=E, batch_size=bs, lambda_syn=1.0,
                          sampler="synthetic_relational",
                          infmasking=False, disable_base_loss=True,
                          temperature=0.1))
    cfgs.append(_make_cfg("pure_syn_seed44",
                          root=root, log_dir=args.log_dir, seed=44,
                          epochs=E, batch_size=bs, lambda_syn=1.0,
                          sampler="synthetic_relational",
                          infmasking=False, disable_base_loss=True,
                          temperature=0.1))
    cfgs.append(_make_cfg("pure_syn_T0.05",
                          root=root, log_dir=args.log_dir, seed=42,
                          epochs=E, batch_size=bs, lambda_syn=1.0,
                          sampler="synthetic_relational",
                          infmasking=False, disable_base_loss=True,
                          temperature=0.05))
    cfgs.append(_make_cfg("pure_syn_T0.2",
                          root=root, log_dir=args.log_dir, seed=42,
                          epochs=E, batch_size=bs, lambda_syn=1.0,
                          sampler="synthetic_relational",
                          infmasking=False, disable_base_loss=True,
                          temperature=0.2))
    cfgs.append(_make_cfg("pure_syn_long",
                          root=root, log_dir=args.log_dir, seed=42,
                          epochs=EL, batch_size=bs, lambda_syn=1.0,
                          sampler="synthetic_relational",
                          infmasking=False, disable_base_loss=True,
                          temperature=0.1))
    cfgs.append(_make_cfg("pure_syn_mod1_only",
                          root=root, log_dir=args.log_dir, seed=42,
                          epochs=E, batch_size=bs, lambda_syn=1.0,
                          sampler="synthetic_relational",
                          infmasking=False, disable_base_loss=True,
                          temperature=0.1,
                          synthetic_directions="mod1"))

    # 8-12: SynfoNCE + CoMM
    for lam in (0.1, 0.5, 1.0, 2.0):
        cfgs.append(_make_cfg(f"comm_syn_lam{lam:g}",
                              root=root, log_dir=args.log_dir, seed=42,
                              epochs=E, batch_size=bs, lambda_syn=lam,
                              sampler="synthetic_relational",
                              infmasking=False, disable_base_loss=False,
                              temperature=0.1))
    cfgs.append(_make_cfg("comm_syn_lam1.0_s43",
                          root=root, log_dir=args.log_dir, seed=43,
                          epochs=E, batch_size=bs, lambda_syn=1.0,
                          sampler="synthetic_relational",
                          infmasking=False, disable_base_loss=False,
                          temperature=0.1))

    # 13-17: SynfoNCE + InfMasking
    for lam in (0.1, 0.5, 1.0, 2.0):
        cfgs.append(_make_cfg(f"inf_syn_lam{lam:g}",
                              root=root, log_dir=args.log_dir, seed=42,
                              epochs=E, batch_size=bs, lambda_syn=lam,
                              sampler="synthetic_relational",
                              infmasking=True, disable_base_loss=False,
                              temperature=0.1))
    cfgs.append(_make_cfg("inf_syn_lam1.0_s43",
                          root=root, log_dir=args.log_dir, seed=43,
                          epochs=E, batch_size=bs, lambda_syn=1.0,
                          sampler="synthetic_relational",
                          infmasking=True, disable_base_loss=False,
                          temperature=0.1))

    # 18-19: relational_invalid baselines (other-sampler reference).
    cfgs.append(_make_cfg("ref_pure_relinv",
                          root=root, log_dir=args.log_dir, seed=42,
                          epochs=E, batch_size=bs, lambda_syn=1.0,
                          sampler="relational_invalid",
                          infmasking=False, disable_base_loss=True,
                          temperature=0.1, k_step=16))
    cfgs.append(_make_cfg("ref_comm_relinv_lam0.5",
                          root=root, log_dir=args.log_dir, seed=42,
                          epochs=E, batch_size=bs, lambda_syn=0.5,
                          sampler="relational_invalid",
                          infmasking=False, disable_base_loss=False,
                          temperature=0.1, k_step=16))

    # 20: legacy knn baseline (requires asset).
    if not args.skip_knn_baseline and args.asset and os.path.isfile(args.asset):
        cfgs.append(_make_cfg("ref_inf_knn_lam0.1",
                              root=root, log_dir=args.log_dir, seed=42,
                              epochs=E, batch_size=bs, lambda_syn=0.1,
                              sampler="knn",
                              infmasking=True, disable_base_loss=False,
                              temperature=0.1, k_step=8,
                              asset_path=args.asset))
    return cfgs


def main() -> int:
    args = parse_args()
    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    cfgs = _build_overnight_configs(args)
    t0 = time.time()
    records: List[Dict[str, Any]] = []
    print(f"[overnight] will run {len(cfgs)} configs; log dir={args.log_dir}")
    with open(args.out, "w", buffering=1) as fp:
        for i, cfg in enumerate(cfgs):
            tag = (f"#{i + 1:02d}/{len(cfgs)} {cfg.run_name} "
                   f"sampler={cfg.negative_sampler} "
                   f"infm={cfg.infmasking_enabled} "
                   f"disable_base={cfg.disable_base_loss} "
                   f"lam={cfg.lambda_syn} "
                   f"T={cfg.temperature} "
                   f"epochs={cfg.epochs} seed={cfg.seed}")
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
                print(f"[overnight] {cfg.run_name} FAILED: {err}")
                traceback.print_exc()
            wallclock_s = time.time() - t_run
            rec: Dict[str, Any] = {
                "idx": i,
                "run_name": cfg.run_name,
                "negative_sampler": cfg.negative_sampler,
                "synthetic_directions": getattr(cfg, "synthetic_directions", None),
                "infmasking_enabled": cfg.infmasking_enabled,
                "disable_base_loss": cfg.disable_base_loss,
                "lambda_syn": cfg.lambda_syn,
                "temperature": cfg.temperature,
                "epochs": cfg.epochs,
                "seed": cfg.seed,
                "k_step": cfg.k_step,
                "asset_path": cfg.asset_path,
                "status": status,
                "error": err,
                "wallclock_s": wallclock_s,
                "scores": scores,
            }
            fp.write(json.dumps(rec, default=str) + "\n")
            records.append(rec)

    print(f"\n[overnight] total wallclock: {time.time() - t0:.1f}s "
          f"({(time.time() - t0)/60:.1f} min)")
    # Pretty summary table.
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
