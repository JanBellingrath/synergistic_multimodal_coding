#!/usr/bin/env python
"""Build a pre-augmented + pre-encoded latent cache for the frozen encoder.

Required prerequisite: a pretrained encoder checkpoint produced by
``scripts/pretrain_encoder.py``.  The cache contains, per train image,
``K_aug`` augmented views encoded through the frozen encoder; downstream
``run_train.py --latent-cache <path>`` then skips the encoder forward at
training time and gathers feature maps directly from the cache.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from trifeatures_fast.latent_cache import LatentCacheConfig, build_latent_cache


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=None)
    p.add_argument("--encoder", required=True, help="Pretrained encoder .pt path")
    p.add_argument("--save-path", default=None)
    p.add_argument("--log-dir", default="./runs/latent_cache")

    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--k-aug", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bf16",
                   choices=["bf16", "fp16", "fp32"])

    p.add_argument("--aug-pipeline", default="simclr",
                   choices=["simclr", "crop_flip", "none"])
    p.add_argument("--no-normalize", dest="aug_normalize", action="store_false")
    p.set_defaults(aug_normalize=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = LatentCacheConfig()
    if args.root is not None:
        cfg.root = args.root
    cfg.encoder_path = args.encoder
    if args.save_path is not None:
        cfg.save_path = args.save_path
    cfg.log_dir = args.log_dir
    cfg.image_size = args.image_size
    cfg.k_aug = args.k_aug
    cfg.batch_size = args.batch_size
    cfg.seed = args.seed
    cfg.device = args.device
    cfg.dtype = args.dtype
    cfg.aug_pipeline = args.aug_pipeline
    cfg.aug_normalize = bool(args.aug_normalize)

    print(f"[build_latent_cache] config = "
          f"{json.dumps(asdict(cfg), default=str, indent=2)}")
    metadata = build_latent_cache(cfg)
    print(f"[build_latent_cache] result = {json.dumps(metadata, indent=2)}")


if __name__ == "__main__":
    main()
