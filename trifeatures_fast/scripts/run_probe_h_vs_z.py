#!/usr/bin/env python3
"""Retrain sweep configs with linear probes on both h and z (final epoch only).

Models from the original sweep were not checkpointed; this reruns training with
``probe_feature_space='both'`` so each run logs:
  acc1_synergy      (pre-projection h)
  proj_acc1_synergy (L2-normalized projected z)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, List

from scripts.run_overnight_base_syn_synthetic import _build_configs


def main() -> int:
    from trifeatures_fast.train import train

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True)
    p.add_argument("--log-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--include-extras", action="store_true")
    p.add_argument("--configs", type=str, default="all",
                   help="'all', 'main' (42-grid only), or comma-separated run names.")
    args = p.parse_args()

    ns = argparse.Namespace(
        root=args.root,
        log_dir=args.log_dir,
        out=args.out,
        batch_size=args.batch_size,
        epochs=args.epochs,
        temperature=args.temperature,
        include_extras=args.include_extras,
        lambdas=[0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0],
        seeds=[42, 43, 44],
        probe_every=5,
        probe_only_final=False,
    )
    cfgs = _build_configs(ns)

    if args.configs == "main":
        cfgs = [c for c in cfgs if "T0p" not in c.run_name and "_mod" not in c.run_name
                and "relinv" not in c.run_name]
    elif args.configs != "all":
        want = set(args.configs.split(","))
        cfgs = [c for c in cfgs if c.run_name in want]

    for cfg in cfgs:
        cfg.probe_only_final = True
        cfg.probe_feature_space = "both"

    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    records: List[Dict[str, Any]] = []
    print(f"[probe_h_vs_z] {len(cfgs)} configs; log_dir={args.log_dir}")
    with open(args.out, "w", buffering=1) as fp:
        for i, cfg in enumerate(cfgs):
            tag = (f"#{i + 1:03d}/{len(cfgs)} {cfg.run_name} "
                   f"probe_space=both final_only")
            print(f"\n========= {tag} =========")
            t0 = time.time()
            rec: Dict[str, Any] = {"run_name": cfg.run_name, "status": "ok", "error": None}
            try:
                scores = train(cfg)
                rec["scores"] = scores
                rec["wallclock_s"] = time.time() - t0
                h_syn = scores.get("acc1_synergy")
                z_syn = scores.get("proj_acc1_synergy")
                print(f"[probe_h_vs_z] h_synergy={h_syn:.4f}  z_synergy={z_syn:.4f}  "
                      f"delta={z_syn - h_syn:+.4f}")
            except Exception as err:
                rec["status"] = "fail"
                rec["error"] = repr(err)
                rec["wallclock_s"] = time.time() - t0
                print(f"[probe_h_vs_z] FAILED: {err}")
            records.append(rec)
            fp.write(json.dumps(rec) + "\n")
            fp.flush()

    print("\n=== summary: synergy h vs z (final epoch) ===")
    ok = [r for r in records if r["status"] == "ok"]
    for r in ok:
        s = r["scores"]
        print(f"  {r['run_name']:<32} h={s['acc1_synergy']:.4f}  "
              f"z={s.get('proj_acc1_synergy', float('nan')):.4f}  "
              f"Δz-h={s.get('proj_acc1_synergy', 0) - s['acc1_synergy']:+.4f}")
    if ok:
        import statistics as stats
        dh = [r["scores"]["acc1_synergy"] for r in ok]
        dz = [r["scores"]["proj_acc1_synergy"] for r in ok]
        print(f"  MEAN h={stats.mean(dh):.4f}  z={stats.mean(dz):.4f}  "
              f"Δ={stats.mean(dz) - stats.mean(dh):+.4f}")
    return 0 if all(r["status"] == "ok" for r in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
