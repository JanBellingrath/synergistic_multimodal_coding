#!/usr/bin/env python
"""Build the SynfoNCE KNN asset from a trained small-CNN conditioner.

Usage:

    python scripts/run_preprocess.py \\
        --root /tmpdir/$USER/data/trifeatures_3combi \\
        --conditioner /tmpdir/$USER/cache/trifeatures_fast/conditioner.pt \\
        --output /tmpdir/$USER/cache/trifeatures_fast/asset_k64.pt \\
        --k 64 --seed 42
"""

from __future__ import annotations

import argparse
import json
import os
import sys

# Allow `python scripts/run_preprocess.py` from anywhere.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch

from trifeatures_fast.preprocess import (
    PreprocessConfig,
    build_synfonce_assets,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=os.environ.get(
        "TRIFEAT_ROOT", "/tmpdir/{USER}/data/trifeatures_3combi".format(
            USER=os.environ.get("USER", "user"))))
    p.add_argument("--output", required=True)
    p.add_argument("--conditioner", required=True,
                   help="Path to the .pt produced by scripts/train_conditioner.py")
    p.add_argument("--split", default="train", choices=["train", "test"])
    p.add_argument("--share-attr", default="shape")
    p.add_argument("--unique-attr", default="texture")
    p.add_argument("--synergy-attr", nargs=2, default=["texture", "color"])
    p.add_argument("--biased", action="store_true", default=True)
    p.add_argument("--no-biased", dest="biased", action="store_false")
    p.add_argument("--max-size", type=int, default=10000)
    p.add_argument("--num-per-combination", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--k", type=int, default=64)
    p.add_argument("--image-size", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--conditioner-width", type=int, default=64)
    p.add_argument("--conditioner-depth", type=int, default=4)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    print(f"[run_preprocess] args = {json.dumps(vars(args), indent=2)}")
    cfg = PreprocessConfig(
        root=args.root,
        output=args.output,
        conditioner_weights=args.conditioner,
        split=args.split,
        share_attr=args.share_attr,
        unique_attr=args.unique_attr,
        synergy_attr=tuple(args.synergy_attr),
        biased=args.biased,
        max_size=args.max_size,
        num_per_combination=args.num_per_combination,
        seed=args.seed,
        k=args.k,
        image_size=args.image_size,
        batch_size=args.batch_size,
        device=args.device,
        conditioner_width=args.conditioner_width,
        conditioner_depth=args.conditioner_depth,
    )
    build_synfonce_assets(cfg)


if __name__ == "__main__":
    main()
