#!/usr/bin/env python
"""Measure the per-step wallclock at the canonical SmallCNN/64x64/B=256/K_step=8 config.

Prints the median ms/step over a timed window (default 100 steps after 20
warmup steps) and writes a JSON summary.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

# Allow `python scripts/benchmark_step.py`.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch

from trifeatures_fast.configs import TrainConfig
from trifeatures_fast.combined_loss import CombinedLoss
from trifeatures_fast.data import (
    KNNCandidateBuilder,
    build_idx_pairs,
    list_images,
    load_image_cache,
    random_resized_crop_flip,
)
from trifeatures_fast.fusion import build_default_bimodal_encoder
from trifeatures_fast.infmasking_loss import InfMaskingLoss
from trifeatures_fast.preprocess import load_synfonce_asset
from trifeatures_fast.synfonce_loss import SynfoNCELoss


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=None)
    p.add_argument("--asset", required=True)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--measure", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--k-step", type=int, default=8)
    p.add_argument("--num-mask", type=int, default=2)
    p.add_argument("--image-size", type=int, default=64)
    p.add_argument("--encoder-width", type=int, default=64)
    p.add_argument("--encoder-depth", type=int, default=4)
    p.add_argument("--amp-dtype", default="bf16")
    p.add_argument("--out", default=None,
                   help="Optional JSON path to write timing results.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    torch.manual_seed(0)
    np.random.seed(0)

    cfg = TrainConfig()
    if args.root is not None:
        cfg.root = args.root
    cfg.asset_path = args.asset
    cfg.batch_size = args.batch_size
    cfg.k_step = args.k_step
    cfg.num_mask = args.num_mask
    cfg.image_size = args.image_size
    cfg.encoder_width = args.encoder_width
    cfg.encoder_depth = args.encoder_depth
    cfg.amp_dtype = args.amp_dtype
    cfg.synfonce_enabled = True
    cfg.infmasking_enabled = True

    device = "cuda"
    print(f"[benchmark] loading data from {cfg.root}")
    images_train, names_train = load_image_cache(
        cfg.root, "train", image_size=cfg.image_size,
        device=device, dtype=torch.float32)
    asset = load_synfonce_asset(cfg.asset_path)
    idx_pairs_t = asset["idx_pairs"].long().to(device)
    knn = KNNCandidateBuilder(asset["knn_mod1"], asset["knn_mod2"], cfg.k_step).to(device)

    model = build_default_bimodal_encoder(
        image_size=cfg.image_size,
        encoder_kwargs=dict(image_size=cfg.image_size,
                            width=cfg.encoder_width, depth=cfg.encoder_depth),
        embed_dim=cfg.embed_dim,
        n_heads=cfg.n_heads,
        n_layers=cfg.n_layers,
        num_mask=cfg.num_mask,
        mask_ratio=cfg.mask_ratio,
        proj_hidden=cfg.proj_hidden,
        proj_out=cfg.proj_out,
    ).to(device)
    base = InfMaskingLoss(temperature=cfg.temperature, mask_lambda=cfg.mask_lambda)
    syn = SynfoNCELoss(temperature=cfg.temperature)
    combined = CombinedLoss(base, syn, lambda_syn=0.1).to(device)
    combined.set_current_epoch(0)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

    has_bf16_hw = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    if cfg.amp_dtype == "bf16" and has_bf16_hw:
        autocast = lambda: torch.cuda.amp.autocast(dtype=torch.bfloat16)
    elif cfg.amp_dtype == "fp16" or (cfg.amp_dtype == "bf16" and not has_bf16_hw):
        if cfg.amp_dtype == "bf16":
            print("[benchmark] bf16 requested but device has no bf16 HW; using fp16.")
        autocast = lambda: torch.cuda.amp.autocast(dtype=torch.float16)
    else:
        autocast = lambda: torch.cuda.amp.autocast(enabled=False)

    n_pairs = idx_pairs_t.shape[0]
    print(f"[benchmark] model params = {sum(p.numel() for p in model.parameters())}  "
          f"N_pairs={n_pairs}  B={cfg.batch_size}  K_step={cfg.k_step}")

    def one_step() -> float:
        anchor_pair_idx = torch.randint(0, n_pairs, (cfg.batch_size,), device=device)
        pool = knn(anchor_pair_idx)
        pool_idx_pairs = idx_pairs_t.index_select(0, pool.pool_pair_idx)
        im1 = images_train.index_select(0, pool_idx_pairs[:, 0])
        im2 = images_train.index_select(0, pool_idx_pairs[:, 1])
        x1m1 = random_resized_crop_flip(im1, cfg.image_size)
        x2m1 = random_resized_crop_flip(im1, cfg.image_size)
        x1m2 = random_resized_crop_flip(im2, cfg.image_size)
        x2m2 = random_resized_crop_flip(im2, cfg.image_size)
        B = cfg.batch_size
        M = pool.pool_pair_idx.shape[0]
        all_masks = model.gen_all_possible_masks(2)
        with autocast():
            z1_a, m_out1 = model([x1m1[:B], x1m2[:B]], mask_modalities=all_masks)
            z2_a, m_out2 = model([x2m1[:B], x2m2[:B]], mask_modalities=all_masks)
            if M > B:
                with torch.no_grad():
                    z1n = model.encode_all_modal([x1m1[B:], x1m2[B:]])
                    z2n = model.encode_all_modal([x2m1[B:], x2m2[B:]])
                z_v1 = torch.cat([z1_a[-1], z1n], 0)
                z_v2 = torch.cat([z2_a[-1], z2n], 0)
            else:
                z_v1 = z1_a[-1]; z_v2 = z2_a[-1]
            base_outputs = {
                "aug1_embed": z1_a, "aug2_embed": z2_a,
                "mask_out1": m_out1, "mask_out2": m_out2,
                "prototype": -1, "epoch": 0, "max_epochs": 50,
            }
            syn_outputs = {
                "z_view1": z_v1, "z_view2": z_v2,
                "anchor_pool_idx": pool.anchor_pool_idx,
                "candidate_mask_mod1": pool.candidate_mask_mod1,
                "candidate_mask_mod2": pool.candidate_mask_mod2,
            }
            out = combined(base_outputs, syn_outputs)
            loss = out["loss"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return float(loss.item())

    print(f"[benchmark] warming up for {args.warmup} steps...")
    for _ in range(args.warmup):
        one_step()
    torch.cuda.synchronize()

    print(f"[benchmark] measuring {args.measure} steps...")
    times_ms = []
    for _ in range(args.measure):
        t0 = time.perf_counter()
        one_step()
        torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    med = statistics.median(times_ms)
    mean = sum(times_ms) / len(times_ms)
    p10 = float(np.percentile(times_ms, 10))
    p90 = float(np.percentile(times_ms, 90))
    print(f"[benchmark] ms/step median={med:.2f}  mean={mean:.2f}  "
          f"p10={p10:.2f}  p90={p90:.2f}")
    result = {
        "median_ms": med, "mean_ms": mean, "p10_ms": p10, "p90_ms": p90,
        "num_steps": len(times_ms),
        "warmup": args.warmup,
        "batch_size": cfg.batch_size,
        "k_step": cfg.k_step,
        "num_mask": cfg.num_mask,
        "image_size": cfg.image_size,
        "encoder_width": cfg.encoder_width,
        "encoder_depth": cfg.encoder_depth,
        "amp_dtype": cfg.amp_dtype,
    }
    if args.out is not None:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)
        print(f"[benchmark] wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
