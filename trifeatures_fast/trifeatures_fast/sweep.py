"""In-process sweep over the small ablation grid.

The sweep iterates over ``encoder_size x infmasking x synfonce x lambda_syn x seed``
and writes one summary CSV row per config.

Compared to running 6+ separate Slurm jobs, this keeps the GPU image cache and
the SynfoNCE asset hot in memory between configs (rebuilding only the encoder
+ projection between runs), so per-config startup is essentially zero.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from dataclasses import asdict
from itertools import product
from typing import Dict, List

import torch

from trifeatures_fast.configs import SweepConfig, TrainConfig
from trifeatures_fast.train import train


def _config_label(cfg: TrainConfig) -> str:
    bits = [
        f"enc-{cfg.encoder_name}-w{cfg.encoder_width}",
        "IM" if cfg.infmasking_enabled else "noIM",
        f"sy{cfg.lambda_syn:.3f}" if cfg.synfonce_enabled else "syOFF",
        f"k{cfg.k_step}",
        f"seed{cfg.seed}",
    ]
    return "_".join(bits)


def run_sweep(sweep: SweepConfig) -> List[Dict]:
    """Run the sweep; returns a list of {config..., scores...} dicts."""
    os.makedirs(sweep.out_dir, exist_ok=True)
    csv_path = os.path.join(sweep.out_dir, "sweep_summary.csv")
    json_path = os.path.join(sweep.out_dir, "sweep_summary.jsonl")

    rows: List[Dict] = []
    csv_writer = None
    csv_fp = open(csv_path, "w", newline="")
    json_fp = open(json_path, "w")

    grid = list(product(
        sweep.encoder_sizes,
        sweep.encoder_widths,
        sweep.infmasking_options,
        sweep.synfonce_options,
        sweep.lambda_syn_values,
        sweep.seeds,
    ))
    # When SynfoNCE is off, the ``lambda_syn`` axis is degenerate
    # (loss does not depend on it).  Keep only the *first* lambda for those
    # configurations to avoid burning compute on dupes.
    first_lambda = sweep.lambda_syn_values[0]
    grid = [g for g in grid if g[3] or g[4] == first_lambda]
    print(f"[sweep] {len(grid)} configurations (after dedup)")

    t_total = time.time()
    for i, (enc, width, im_flag, syn_flag, lam, seed) in enumerate(grid):
        cfg = TrainConfig(**{**asdict(sweep.base)})
        cfg.encoder_name = enc
        cfg.encoder_width = width
        cfg.infmasking_enabled = bool(im_flag)
        cfg.synfonce_enabled = bool(syn_flag)
        cfg.lambda_syn = float(lam)
        cfg.seed = int(seed)
        cfg.log_dir = sweep.out_dir
        cfg.run_name = _config_label(cfg)
        cfg.probe_only_final = sweep.probe_only_final
        print(f"[sweep] === {i+1}/{len(grid)}  {cfg.run_name} ===")

        t0 = time.time()
        try:
            scores = train(cfg)
            status = "ok"
            err = ""
        except Exception as exc:  # noqa: BLE001
            scores = {}
            status = "error"
            err = repr(exc)
            print(f"[sweep] {cfg.run_name} -> ERROR {err}")
        elapsed = time.time() - t0
        torch.cuda.empty_cache()

        row = {
            "run_name": cfg.run_name,
            "encoder_name": cfg.encoder_name,
            "encoder_width": cfg.encoder_width,
            "infmasking_enabled": cfg.infmasking_enabled,
            "synfonce_enabled": cfg.synfonce_enabled,
            "lambda_syn": cfg.lambda_syn,
            "seed": cfg.seed,
            "elapsed_s": round(elapsed, 2),
            "status": status,
            "error": err,
            **{k: v for k, v in scores.items() if isinstance(v, (int, float))},
        }
        rows.append(row)
        if csv_writer is None:
            csv_writer = csv.DictWriter(csv_fp, fieldnames=list(row.keys()))
            csv_writer.writeheader()
        else:
            # Backfill any new keys that were not present at first call.
            for k in row:
                if k not in csv_writer.fieldnames:
                    csv_writer.fieldnames.append(k)
        csv_writer.writerow(row)
        csv_fp.flush()
        json_fp.write(json.dumps(row, default=str) + "\n")
        json_fp.flush()

    csv_fp.close()
    json_fp.close()
    print(f"[sweep] DONE in {time.time() - t_total:.1f}s.  Summary -> {csv_path}")
    return rows
