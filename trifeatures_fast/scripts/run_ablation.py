#!/usr/bin/env python
"""Cumulative ablation: which upstream knob restores synergy?

Hypothesis: one (or a small subset) of the efficiency knobs in
``make_fast_config()`` is responsible for synergy macro staying near chance.
We test this by adding upstream values back one step at a time and recording
the synergy probe over epochs.

Cells (each runs with IM=True, syn=True, lambda_syn=0.1):

  L0   fast baseline                                        (control)
  L1   L0 + num_mask=6, mask_ratio=0.7                       (InfMasking signal)
  L2   L1 + embed=512, n_heads=8, proj_hidden=512, proj_out=256
  L3   L2 + aug=simclr, normalize=True, scale_min=0.08
  L4   L3 + image_size=128
  L5   L3 + image_size=224                                   (full input res)
  repro make_repro_config() = AlexNet @224, 100 epochs, full upstream

Results are streamed to ``<out>/ablation_summary.csv`` with one row per run.
Per-epoch probes land in ``<out>/<run_name>/metrics.jsonl``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import asdict
from typing import Dict, List, Tuple

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch

from trifeatures_fast.configs import TrainConfig, make_repro_config
from trifeatures_fast.train import train


# Each cell is (label, overrides-applied-on-top-of-base).
# Base is TrainConfig() (== make_fast_config()).
CUMULATIVE_LADDER: List[Tuple[str, Dict]] = [
    ("L0_fast_baseline", {}),
    ("L1_num_mask6", {
        "num_mask": 6, "mask_ratio": 0.7,
    }),
    ("L2_capacity512", {
        "num_mask": 6, "mask_ratio": 0.7,
        "embed_dim": 512, "n_heads": 8,
        "proj_hidden": 512, "proj_out": 256,
    }),
    ("L3_simclr_augs", {
        "num_mask": 6, "mask_ratio": 0.7,
        "embed_dim": 512, "n_heads": 8,
        "proj_hidden": 512, "proj_out": 256,
        "aug_pipeline": "simclr", "aug_scale_min": 0.08,
        "aug_normalize": True,
    }),
    ("L4_img128", {
        "num_mask": 6, "mask_ratio": 0.7,
        "embed_dim": 512, "n_heads": 8,
        "proj_hidden": 512, "proj_out": 256,
        "aug_pipeline": "simclr", "aug_scale_min": 0.08,
        "aug_normalize": True,
        "image_size": 128,
    }),
    ("L5_img224", {
        "num_mask": 6, "mask_ratio": 0.7,
        "embed_dim": 512, "n_heads": 8,
        "proj_hidden": 512, "proj_out": 256,
        "aug_pipeline": "simclr", "aug_scale_min": 0.08,
        "aug_normalize": True,
        "image_size": 224,
    }),
]

# Per-cell seed list.  Larger / slower cells get fewer seeds to fit overnight.
DEFAULT_SEEDS = {
    "L0_fast_baseline": (42, 43, 44),
    "L1_num_mask6":     (42, 43, 44),
    "L2_capacity512":   (42, 43, 44),
    "L3_simclr_augs":   (42, 43, 44),
    "L4_img128":        (42, 43),
    "L5_img224":        (42, 43),
    "repro_alexnet":    (42,),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=None)
    p.add_argument("--asset", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=50,
                   help="Default epochs for L0..L5; repro uses 100.")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--cells", nargs="*", default=None,
                   help="Subset of cell labels to run; default = all.")
    p.add_argument("--skip-baseline", action="store_true",
                   help="Skip L0 (already have it from overnight sweep).")
    p.add_argument("--skip-repro", action="store_true",
                   help="Skip the slow AlexNet @224 repro anchor.")
    return p.parse_args()


def _build_cfg_for_cell(label: str, overrides: Dict, seed: int,
                        epochs: int, batch_size: int, root: str,
                        asset: str, out_dir: str) -> TrainConfig:
    """Cells L0..L5 start from fast defaults; repro uses make_repro_config()."""
    if label == "repro_alexnet":
        cfg = make_repro_config()
    else:
        cfg = TrainConfig()
        for k, v in overrides.items():
            setattr(cfg, k, v)

    cfg.seed = seed
    cfg.epochs = epochs if label != "repro_alexnet" else 100
    cfg.batch_size = batch_size
    if root is not None:
        cfg.root = root
    cfg.asset_path = asset
    cfg.log_dir = out_dir
    cfg.run_name = f"{label}_seed{seed}"
    # Always log probes per cfg.probe_every (=5 by default) so we get curves.
    cfg.probe_only_final = False
    cfg.infmasking_enabled = True
    cfg.synfonce_enabled = True
    cfg.lambda_syn = 0.1
    return cfg


def main() -> None:
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)

    cells: List[Tuple[str, Dict]] = list(CUMULATIVE_LADDER)
    if not args.skip_repro:
        cells.append(("repro_alexnet", {}))

    if args.cells is not None:
        wanted = set(args.cells)
        cells = [(lab, ov) for lab, ov in cells if lab in wanted]

    if args.skip_baseline:
        cells = [(lab, ov) for lab, ov in cells if lab != "L0_fast_baseline"]

    print(f"[ablation] {len(cells)} cells: {[c[0] for c in cells]}")
    print(f"[ablation] asset={args.asset}  out={args.out}  epochs={args.epochs}")

    csv_path = os.path.join(args.out, "ablation_summary.csv")
    json_path = os.path.join(args.out, "ablation_summary.jsonl")
    csv_fp = open(csv_path, "w", newline="")
    json_fp = open(json_path, "w")
    csv_writer = None

    t_total = time.time()
    for ci, (label, overrides) in enumerate(cells):
        seeds = DEFAULT_SEEDS.get(label, (42,))
        for si, seed in enumerate(seeds):
            cfg = _build_cfg_for_cell(
                label, overrides, seed,
                epochs=args.epochs, batch_size=args.batch_size,
                root=args.root, asset=args.asset, out_dir=args.out,
            )
            run_name = cfg.run_name
            print(f"\n[ablation] === cell {ci+1}/{len(cells)} ({label}) "
                  f"seed {si+1}/{len(seeds)} (seed={seed}) ===")
            print(f"[ablation] overrides = {json.dumps(overrides, default=str)}")

            t0 = time.time()
            try:
                scores = train(cfg)
                status = "ok"
                err = ""
            except Exception as exc:  # noqa: BLE001
                scores = {}
                status = "error"
                err = repr(exc)
                print(f"[ablation] {run_name} -> ERROR {err}")
            elapsed = time.time() - t0
            torch.cuda.empty_cache()

            row = {
                "run_name": run_name,
                "cell": label,
                "seed": seed,
                "image_size": cfg.image_size,
                "encoder_name": cfg.encoder_name,
                "num_mask": cfg.num_mask,
                "mask_ratio": cfg.mask_ratio,
                "embed_dim": cfg.embed_dim,
                "n_heads": cfg.n_heads,
                "proj_hidden": cfg.proj_hidden,
                "proj_out": cfg.proj_out,
                "aug_pipeline": cfg.aug_pipeline,
                "aug_normalize": cfg.aug_normalize,
                "aug_scale_min": cfg.aug_scale_min,
                "epochs": cfg.epochs,
                "k_step": cfg.k_step,
                "elapsed_s": round(elapsed, 2),
                "status": status,
                "error": err,
                **{k: v for k, v in scores.items() if isinstance(v, (int, float))},
            }
            if csv_writer is None:
                csv_writer = csv.DictWriter(csv_fp, fieldnames=list(row.keys()))
                csv_writer.writeheader()
            else:
                for k in row:
                    if k not in csv_writer.fieldnames:
                        csv_writer.fieldnames.append(k)
            csv_writer.writerow(row)
            csv_fp.flush()
            json_fp.write(json.dumps(row, default=str) + "\n")
            json_fp.flush()

            print(f"[ablation] {run_name}  status={status}  "
                  f"acc1_synergy={scores.get('acc1_synergy', float('nan')):.3f}  "
                  f"acc1_share={scores.get('acc1_share', float('nan')):.3f}  "
                  f"elapsed={elapsed:.1f}s  total={time.time()-t_total:.1f}s")

    csv_fp.close()
    json_fp.close()
    print(f"\n[ablation] DONE in {time.time()-t_total:.1f}s.  Summary -> {csv_path}")


if __name__ == "__main__":
    main()
