#!/usr/bin/env python
"""Overnight sweep: SynfoNCE + CoMM or InfMasking with ``synthetic_relational``.

Pure SynfoNCE (``disable_base_loss=True``) is excluded — base multimodal
learning is required alongside the pinned-marginal relational contrast.

Grid (default):
  - ``lambda_syn``: 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0
  - ``seed``: 42, 43, 44
  - ``infmasking_enabled``: False (CoMM) and True (InfMasking)
  - ``negative_sampler``: synthetic_relational, directions=both
  - ``temperature``: 0.1, ``epochs``: 80

Optional extras (``--include-extras``):
  - Temperature 0.05 / 0.2 at lambda_syn in {0.5, 1.0}, seed 42
  - ``synthetic_directions`` mod1 / mod2 at lambda_syn=1.0, seed 42
  - CoMM + relational_invalid references at lambda_syn in {0.5, 1.0}

Run via Slurm:
    sbatch slurm/overnight_base_syn.sbatch
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from typing import Any, Dict, List, Optional

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from trifeatures_fast.configs import TrainConfig
from trifeatures_fast.train import train


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=None)
    p.add_argument("--log-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument(
        "--lambdas", nargs="+", type=float,
        default=[0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0],
    )
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--include-extras", action="store_true",
                   help="Add T/direction/relational_invalid reference configs.")
    p.add_argument("--probe-every", type=int, default=5,
                   help="Run linear probes every N epochs (default 5).")
    p.add_argument("--probe-only-final", action="store_true",
                   help="If set, probe only on the last epoch (sweep default: off).")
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
    temperature: float,
    synthetic_directions: str = "both",
    k_step: int = 8,
    probe_every: int = 5,
    probe_only_final: bool = False,
) -> TrainConfig:
    cfg = TrainConfig()
    cfg.root = root
    cfg.log_dir = log_dir
    cfg.seed = seed
    cfg.epochs = epochs
    cfg.batch_size = batch_size
    cfg.lambda_syn = float(lambda_syn)
    cfg.synfonce_enabled = True
    cfg.negative_sampler = sampler
    cfg.synthetic_directions = synthetic_directions
    cfg.disable_base_loss = False
    cfg.infmasking_enabled = bool(infmasking)
    cfg.temperature = float(temperature)
    cfg.k_step = int(k_step)
    cfg.probe_every = int(probe_every)
    cfg.probe_only_final = bool(probe_only_final)
    cfg.run_name = name
    return cfg


def _build_configs(args: argparse.Namespace) -> List[TrainConfig]:
    root = args.root or os.environ.get("TRIFEAT_ROOT")
    if not root:
        raise RuntimeError("Set --root or TRIFEAT_ROOT.")
    cfgs: List[TrainConfig] = []
    seen_names: set = set()

    def add(cfg: TrainConfig) -> None:
        if cfg.run_name in seen_names:
            return
        seen_names.add(cfg.run_name)
        cfgs.append(cfg)

    base = dict(
        root=root, log_dir=args.log_dir, epochs=args.epochs,
        batch_size=args.batch_size, sampler="synthetic_relational",
        temperature=args.temperature,
        probe_every=args.probe_every,
        probe_only_final=args.probe_only_final,
    )

    # Core grid: CoMM+Syn and InfMasking+Syn × lambda × seed.
    for infm, tag in ((False, "comm"), (True, "inf")):
        for lam in args.lambdas:
            for seed in args.seeds:
                lam_s = f"{lam:g}".replace(".", "p")
                add(_make_cfg(
                    f"{tag}_syn_lam{lam_s}_s{seed}",
                    seed=seed, lambda_syn=lam, infmasking=infm, **base,
                ))

    if args.include_extras:
        for T in (0.05, 0.2):
            for lam in (0.5, 1.0):
                for infm, tag in ((False, "comm"), (True, "inf")):
                    lam_s = f"{lam:g}".replace(".", "p")
                    T_s = f"{T:g}".replace(".", "p")
                    add(_make_cfg(
                        f"{tag}_syn_lam{lam_s}_T{T_s}_s42",
                        seed=42, lambda_syn=lam, infmasking=infm,
                        temperature=T, **{k: v for k, v in base.items()
                                          if k != "temperature"},
                    ))
        for directions in ("mod1", "mod2"):
            for infm, tag in ((False, "comm"), (True, "inf")):
                add(_make_cfg(
                    f"{tag}_syn_lam1_s42_{directions}",
                    seed=42, lambda_syn=1.0, infmasking=infm,
                    synthetic_directions=directions,
                    **base,
                ))
        for lam in (0.5, 1.0):
            lam_s = f"{lam:g}".replace(".", "p")
            add(_make_cfg(
                f"comm_relinv_lam{lam_s}_s42",
                seed=42, lambda_syn=lam, infmasking=False,
                sampler="relational_invalid", k_step=16,
                **{k: v for k, v in base.items() if k != "sampler"},
            ))

    return cfgs


def main() -> int:
    args = parse_args()
    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    cfgs = _build_configs(args)
    t0 = time.time()
    records: List[Dict[str, Any]] = []
    print(f"[base_syn_sweep] {len(cfgs)} configs; log_dir={args.log_dir}")
    with open(args.out, "w", buffering=1) as fp:
        for i, cfg in enumerate(cfgs):
            tag = (f"#{i + 1:03d}/{len(cfgs)} {cfg.run_name} "
                   f"sampler={cfg.negative_sampler} "
                   f"{'InfMasking' if cfg.infmasking_enabled else 'CoMM'} "
                   f"lam={cfg.lambda_syn} T={cfg.temperature} "
                   f"dir={cfg.synthetic_directions} "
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
                print(f"[base_syn_sweep] {cfg.run_name} FAILED: {err}")
                traceback.print_exc()
            rec: Dict[str, Any] = {
                "idx": i,
                "run_name": cfg.run_name,
                "negative_sampler": cfg.negative_sampler,
                "synthetic_directions": cfg.synthetic_directions,
                "infmasking_enabled": cfg.infmasking_enabled,
                "disable_base_loss": cfg.disable_base_loss,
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
    print(f"\n[base_syn_sweep] total wallclock: {elapsed:.1f}s ({elapsed/3600:.2f} h)")
    keys = ["acc1_share", "acc1_unique1", "acc1_unique2", "acc1_synergy"]
    header = "name".ljust(32) + "  " + "  ".join(k.ljust(14) for k in keys) + "  status"
    print("\n" + header)
    print("-" * len(header))
    for rec in records:
        row = rec["run_name"].ljust(32) + "  " + "  ".join(
            f"{float(rec['scores'].get(k, 0)):.4f}".ljust(14) for k in keys
        ) + "  " + rec["status"]
        print(row)
    return 0


if __name__ == "__main__":
    sys.exit(main())
