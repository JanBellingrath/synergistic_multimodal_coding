#!/usr/bin/env python
"""Pretrain the unimodal image encoder with supervised CE on Trifeatures.

Run once; the resulting encoder backbone .pt can be reused across many
downstream multimodal runs (CoMM / InfMasking / SynfoNCE) by setting
``--pretrained-encoder`` on ``run_train.py``.

Defaults match ``InfMasking/synfonce/train_conditioner.py``: AlexNet through
the 4096-d classifier trunk, mild RandomResizedCrop (no colour jitter),
Adam lr=1e-3, 100 epochs.  Only ``backbone.features`` is exported.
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

from trifeatures_fast.pretrain_encoder import PretrainConfig, pretrain_encoder


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=None)
    p.add_argument("--save-path", default=None)
    p.add_argument("--log-dir", default="./runs/pretrain_encoder")

    p.add_argument("--encoder-name", default="alexnet",
                   choices=["alexnet", "alexnet_like", "small_cnn"])
    p.add_argument("--head-mode", default="classifier4096",
                   choices=["classifier4096", "spatial"],
                   help="classifier4096 = upstream TrifeaturesAlexNet CE path")
    p.add_argument("--encoder-dropout", type=float, default=0.5)
    p.add_argument("--encoder-width", type=int, default=64)
    p.add_argument("--encoder-depth", type=int, default=4)
    p.add_argument("--head-latent-dim", type=int, default=512)
    p.add_argument("--head-dropout", type=float, default=0.5)

    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--aug-pipeline", default="mild_crop",
                   choices=["mild_crop", "simclr", "crop_flip", "none"])
    p.add_argument("--aug-scale-min", type=float, default=0.7)
    p.add_argument("--aug-scale-max", type=float, default=1.0)
    p.add_argument("--aug-flip-p", type=float, default=0.0)
    p.add_argument("--no-normalize", dest="aug_normalize", action="store_false")
    p.set_defaults(aug_normalize=True)

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--loss-sum", dest="loss_mean", action="store_false",
                   help="Sum CE heads instead of mean (legacy).")
    p.set_defaults(loss_mean=True)
    p.add_argument("--lr-scheduler", default="cosine", choices=["cosine", "none"])

    p.add_argument("--amp-dtype", default="bf16",
                   choices=["bf16", "fp16", "off"])
    p.add_argument("--no-amp", dest="amp", action="store_false")
    p.set_defaults(amp=True)

    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = PretrainConfig()
    if args.root is not None:
        cfg.root = args.root
    if args.save_path is not None:
        cfg.save_path = args.save_path
    cfg.log_dir = args.log_dir
    cfg.encoder_name = args.encoder_name
    cfg.head_mode = args.head_mode
    cfg.encoder_dropout = args.encoder_dropout
    cfg.encoder_width = args.encoder_width
    cfg.encoder_depth = args.encoder_depth
    cfg.head_latent_dim = args.head_latent_dim
    cfg.head_dropout = args.head_dropout
    cfg.image_size = args.image_size
    cfg.aug_pipeline = args.aug_pipeline
    cfg.aug_scale_min = args.aug_scale_min
    cfg.aug_scale_max = args.aug_scale_max
    cfg.aug_flip_p = args.aug_flip_p
    cfg.aug_normalize = bool(args.aug_normalize)
    cfg.seed = args.seed
    cfg.epochs = args.epochs
    cfg.batch_size = args.batch_size
    cfg.lr = args.lr
    cfg.weight_decay = args.weight_decay
    cfg.loss_mean = bool(args.loss_mean)
    cfg.lr_scheduler = args.lr_scheduler
    cfg.amp = bool(args.amp)
    cfg.amp_dtype = args.amp_dtype
    cfg.log_every = args.log_every
    cfg.eval_every = args.eval_every
    cfg.device = args.device

    print(f"[pretrain_encoder] config = "
          f"{json.dumps(asdict(cfg), default=str, indent=2)}")
    metadata = pretrain_encoder(cfg)
    print(f"[pretrain_encoder] result = {json.dumps(metadata, indent=2)}")


if __name__ == "__main__":
    main()
