#!/usr/bin/env python
"""Train a single trifeatures-fast configuration end-to-end."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict

# Allow `python scripts/run_train.py ...`.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from trifeatures_fast.configs import TrainConfig
from trifeatures_fast.train import train


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    # Paths
    p.add_argument("--root", default=None)
    p.add_argument("--asset", default=None,
                   help="Optional SynfoNCE asset .pt path (enables SynfoNCE).")
    p.add_argument("--log-dir", default="./runs/trifeat_fast")
    p.add_argument("--run-name", default=None)

    # Reproducibility / optim
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)

    # Image
    p.add_argument("--image-size", type=int, default=64)

    # Encoder
    p.add_argument("--encoder-name", default="small_cnn",
                   choices=["small_cnn", "alexnet_like"])
    p.add_argument("--encoder-width", type=int, default=64)
    p.add_argument("--encoder-depth", type=int, default=4)

    # Fusion
    p.add_argument("--embed-dim", type=int, default=128)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-layers", type=int, default=1)
    p.add_argument("--num-mask", type=int, default=2)
    p.add_argument("--mask-ratio", type=float, default=0.5)

    # Probe head
    p.add_argument("--proj-hidden", type=int, default=256)
    p.add_argument("--proj-out", type=int, default=128)

    # Losses
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--mask-lambda", type=float, default=1.0)
    p.add_argument("--no-infmasking", dest="infmasking_enabled",
                   action="store_false")
    p.set_defaults(infmasking_enabled=True)

    # SynfoNCE
    p.add_argument("--lambda-syn", type=float, default=0.1)
    p.add_argument("--lambda-syn-warmup-epochs", type=int, default=0)
    p.add_argument("--lambda-syn-start", type=float, default=0.0)
    p.add_argument("--synfonce-temperature", type=float, default=None)
    p.add_argument("--k-step", type=int, default=8)
    p.add_argument("--no-synfonce", dest="synfonce_enabled",
                   action="store_false")
    p.set_defaults(synfonce_enabled=True)

    # Probing
    p.add_argument("--probe-every", type=int, default=5)
    p.add_argument("--probe-c", type=float, default=1.0)
    p.add_argument("--probe-max-iter", type=int, default=1000)

    # AMP
    p.add_argument("--amp-dtype", default="bf16",
                   choices=["bf16", "fp16", "off"])
    p.add_argument("--no-amp", dest="amp", action="store_false")
    p.set_defaults(amp=True)

    # Distributed (optional; the env vars from torchrun/srun are also
    # honoured but ``cfg.distributed`` controls whether to actually wire
    # DDP).  ``--batch-size`` always denotes the **global** batch size.
    p.add_argument("--distributed", dest="distributed",
                   action="store_true",
                   help="Enable DDP when launched under torchrun/srun.")
    p.add_argument("--no-sync-bn", dest="sync_bn", action="store_false",
                   help="Disable SyncBatchNorm conversion in DDP mode.")
    p.add_argument("--no-ddp-find-unused", dest="ddp_find_unused_parameters",
                   action="store_false",
                   help="Disable DDP find_unused_parameters.")
    p.set_defaults(distributed=False, sync_bn=True,
                   ddp_find_unused_parameters=True)

    p.add_argument("--save-model", action="store_true")
    p.add_argument("--log-every", type=int, default=50)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    kwargs = {k: v for k, v in vars(args).items() if v is not None
              or k in {"asset", "run_name", "synfonce_temperature", "root"}}

    # Build config from defaults then override.
    cfg = TrainConfig()
    if args.root is not None:
        cfg.root = args.root
    cfg.asset_path = args.asset
    cfg.log_dir = args.log_dir
    cfg.run_name = args.run_name
    cfg.seed = args.seed
    cfg.epochs = args.epochs
    cfg.batch_size = args.batch_size
    cfg.lr = args.lr
    cfg.weight_decay = args.weight_decay
    cfg.image_size = args.image_size
    cfg.encoder_name = args.encoder_name
    cfg.encoder_width = args.encoder_width
    cfg.encoder_depth = args.encoder_depth
    cfg.embed_dim = args.embed_dim
    cfg.n_heads = args.n_heads
    cfg.n_layers = args.n_layers
    cfg.num_mask = args.num_mask
    cfg.mask_ratio = args.mask_ratio
    cfg.proj_hidden = args.proj_hidden
    cfg.proj_out = args.proj_out
    cfg.temperature = args.temperature
    cfg.mask_lambda = args.mask_lambda
    cfg.infmasking_enabled = bool(args.infmasking_enabled)
    cfg.synfonce_enabled = bool(args.synfonce_enabled)
    cfg.lambda_syn = args.lambda_syn
    cfg.lambda_syn_warmup_epochs = args.lambda_syn_warmup_epochs
    cfg.lambda_syn_start = args.lambda_syn_start
    cfg.synfonce_temperature = args.synfonce_temperature
    cfg.k_step = args.k_step
    cfg.probe_every = args.probe_every
    cfg.probe_C = args.probe_c
    cfg.probe_max_iter = args.probe_max_iter
    cfg.amp = args.amp
    cfg.amp_dtype = args.amp_dtype
    cfg.distributed = bool(args.distributed)
    cfg.sync_bn = bool(args.sync_bn)
    cfg.ddp_find_unused_parameters = bool(args.ddp_find_unused_parameters)
    cfg.save_model = args.save_model
    cfg.log_every = args.log_every

    # Only rank 0 prints the config (under DDP every rank would print
    # otherwise) to keep the log readable.
    from trifeatures_fast.distributed import is_main_process
    if is_main_process():
        print(f"[run_train] config = {json.dumps(asdict(cfg), default=str, indent=2)}")
    scores = train(cfg)
    if is_main_process():
        print(f"[run_train] final scores = {json.dumps(scores, default=str)}")


if __name__ == "__main__":
    main()
