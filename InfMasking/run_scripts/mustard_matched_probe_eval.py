#!/usr/bin/env python3
"""Matched probe eval for MUSTARD stage-one ckpt vs stage-two selected fusion.

Same data loaders (stage-two exact-length Affect adapters) for every cell.
For each fusion state (init / selected), fit the linear probe two ways:
  - GPU features  (stage-one extract_features convention)
  - CPU features  (stage-two extract_features convention)

Also checks that stage-one encoder.forward and stage-two fuse_encoded match
on the init fusion weights.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import torch

_INF = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_INF))


def _extract(
    backend,
    loader,
    *,
    device: torch.device,
    feat_device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    Xs, ys = [], []
    backend.eval()
    for batch in loader:
        X_, y_ = batch
        X_ = [x.to(device) for x in X_]
        with torch.inference_mode():
            h1 = backend.encode_modality(0, X_[0])
            h2 = backend.encode_modality(1, X_[1])
            z = backend.fuse_encoded(h1, h2)
        Xs.append(z.detach().to(feat_device))
        ys.append(y_.detach().to(feat_device))
    return torch.cat(Xs, 0), torch.cat(ys, 0)


def _probe(
    train_feats: torch.Tensor,
    train_labels: torch.Tensor,
    eval_feats: torch.Tensor,
    eval_labels: torch.Tensor,
    *,
    fastsearch: bool,
) -> Dict[str, float]:
    from evaluation.linear_probe import evaluate_linear_probe

    scores = evaluate_linear_probe(
        train_feats=train_feats,
        train_labels=train_labels,
        test_feats=eval_feats,
        test_labels=eval_labels,
        val_feats=None,
        val_labels=None,
        use_sklearn=False,
        fastsearch=fastsearch,
        max_iter=100,
        combine_trainval=True,
        logging_level="WARNING",
    )
    return {k: float(v) for k, v in scores.items()}


def _load_fusion(backend, path: Path) -> None:
    from main_synfonce_stage2 import _load_fusion_into_backend

    _load_fusion_into_backend(backend, "init", str(path))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--stage1-ckpt",
        type=str,
        default=(
            "/home/janerik/runs/infmasking_multibench_affective_baseline/"
            "InfMasking/sarcasm/seed_42/logs/version_1/checkpoints/"
            "epoch=08-acc1=0.6533.ckpt"
        ),
    )
    p.add_argument(
        "--stage2-dir",
        type=str,
        default=(
            "/home/janerik/runs/synfonce_stage2_mustard/seed_42/text_conditioned"
        ),
    )
    p.add_argument(
        "--out",
        type=str,
        default=(
            "/home/janerik/runs/synfonce_stage2_mustard/seed_42/"
            "diagnostics/matched_probe_eval.json"
        ),
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--fastsearch", action="store_true", default=False)
    args = p.parse_args()

    from synfonce.stage2.affect_specs import SARCASM_SPEC
    from synfonce.stage2.affect_stage1 import load_affect_stage1_checkpoint
    from synfonce.stage2.adapters.multibench_affect import AffectPairedAdapter
    from synfonce.stage2.eval_probe import make_supervised_loader

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA required for matched GPU/CPU probe comparison")

    stage2_dir = Path(args.stage2_dir)
    init_fusion = stage2_dir / "init_fusion_transformer.pt"
    selected_fusion = stage2_dir / "selected_fusion_transformer.pt"
    for path in (init_fusion, selected_fusion, Path(args.stage1_ckpt)):
        if not path.is_file():
            raise FileNotFoundError(path)

    print(f"device={device}", flush=True)
    print(f"stage1_ckpt={args.stage1_ckpt}", flush=True)
    print(f"init_fusion={init_fusion}", flush=True)
    print(f"selected_fusion={selected_fusion}", flush=True)

    loaded = load_affect_stage1_checkpoint(args.stage1_ckpt, SARCASM_SPEC, strict=True)
    module = loaded["module"]
    backend = loaded["backend"]
    backend.freeze_for_stage2()
    module.to(device)
    backend.to(device)
    module.eval()
    backend.eval()
    print("stage1 load report:", loaded["load_report"], flush=True)

    train_ad = AffectPairedAdapter(dataset_alias="sarcasm", split="train", spec=SARCASM_SPEC)
    val_ad = AffectPairedAdapter(dataset_alias="sarcasm", split="val", spec=SARCASM_SPEC)
    test_ad = AffectPairedAdapter(dataset_alias="sarcasm", split="test", spec=SARCASM_SPEC)
    train_loader = make_supervised_loader(
        train_ad, batch_size=args.batch_size, seed=args.seed
    )
    val_loader = make_supervised_loader(
        val_ad, batch_size=args.batch_size, seed=args.seed + 1
    )
    test_loader = make_supervised_loader(
        test_ad, batch_size=args.batch_size, seed=args.seed + 2
    )
    print(
        f"splits train={len(train_ad)} val={len(val_ad)} test={len(test_ad)}",
        flush=True,
    )

    # Feature-path equality on init fusion (stage1 encoder.forward vs stage2 fuse).
    _load_fusion(backend, init_fusion)
    with torch.inference_mode():
        z1_parts, z2_parts = [], []
        for batch in val_loader:
            X_, _ = batch
            X_ = [x.to(device) for x in X_]
            out, _ = module.encoder(X_)
            z1_parts.append(out.detach().cpu())
            h1 = backend.encode_modality(0, X_[0])
            h2 = backend.encode_modality(1, X_[1])
            z2_parts.append(backend.fuse_encoded(h1, h2).detach().cpu())
        z1 = torch.cat(z1_parts, 0)
        z2 = torch.cat(z2_parts, 0)
        feat_max_diff = float((z1 - z2).abs().max().item())
        feat_mean_diff = float((z1 - z2).abs().mean().item())
    print(
        f"init feature path max_abs_diff={feat_max_diff:.6e} "
        f"mean_abs_diff={feat_mean_diff:.6e}",
        flush=True,
    )

    rows: Dict[str, Any] = {}
    for name, fusion_path in (
        ("init", init_fusion),
        ("selected_stage2", selected_fusion),
    ):
        print(f"\n=== fusion={name} ===", flush=True)
        _load_fusion(backend, fusion_path)

        # Extract once on GPU, then probe both ways from the same tensors.
        tr_gpu, tr_y_gpu = _extract(
            backend, train_loader, device=device, feat_device=device
        )
        va_gpu, va_y_gpu = _extract(
            backend, val_loader, device=device, feat_device=device
        )
        te_gpu, te_y_gpu = _extract(
            backend, test_loader, device=device, feat_device=device
        )

        gpu_val = _probe(
            tr_gpu, tr_y_gpu, va_gpu, va_y_gpu, fastsearch=args.fastsearch
        )
        gpu_test = _probe(
            tr_gpu, tr_y_gpu, te_gpu, te_y_gpu, fastsearch=args.fastsearch
        )
        print(
            f"  GPU probe  val_acc1={gpu_val['acc1']:.4f} "
            f"test_acc1={gpu_test['acc1']:.4f}",
            flush=True,
        )

        cpu_val = _probe(
            tr_gpu.cpu(),
            tr_y_gpu.cpu(),
            va_gpu.cpu(),
            va_y_gpu.cpu(),
            fastsearch=args.fastsearch,
        )
        cpu_test = _probe(
            tr_gpu.cpu(),
            tr_y_gpu.cpu(),
            te_gpu.cpu(),
            te_y_gpu.cpu(),
            fastsearch=args.fastsearch,
        )
        print(
            f"  CPU probe  val_acc1={cpu_val['acc1']:.4f} "
            f"test_acc1={cpu_test['acc1']:.4f}",
            flush=True,
        )

        rows[name] = {
            "fusion_path": str(fusion_path),
            "gpu_probe": {"val": gpu_val, "test": gpu_test},
            "cpu_probe": {"val": cpu_val, "test": cpu_test},
            "val_acc1_gpu_minus_cpu": float(gpu_val["acc1"] - cpu_val["acc1"]),
            "test_acc1_gpu_minus_cpu": float(gpu_test["acc1"] - cpu_test["acc1"]),
        }
        del tr_gpu, tr_y_gpu, va_gpu, va_y_gpu, te_gpu, te_y_gpu
        torch.cuda.empty_cache()

    init_cpu = rows["init"]["cpu_probe"]["val"]["acc1"]
    sel_cpu = rows["selected_stage2"]["cpu_probe"]["val"]["acc1"]
    init_gpu = rows["init"]["gpu_probe"]["val"]["acc1"]
    sel_gpu = rows["selected_stage2"]["gpu_probe"]["val"]["acc1"]

    summary = {
        "benchmark": "MUSTARD",
        "seed": args.seed,
        "stage1_ckpt": args.stage1_ckpt,
        "loaders": "stage2_exact_length_affect_adapters",
        "fastsearch": bool(args.fastsearch),
        "init_feature_path_max_abs_diff": feat_max_diff,
        "init_feature_path_mean_abs_diff": feat_mean_diff,
        "rows": rows,
        "matched_lifts": {
            "cpu_probe_val_acc1_selected_minus_init": float(sel_cpu - init_cpu),
            "gpu_probe_val_acc1_selected_minus_init": float(sel_gpu - init_gpu),
            "cpu_probe_test_acc1_selected_minus_init": float(
                rows["selected_stage2"]["cpu_probe"]["test"]["acc1"]
                - rows["init"]["cpu_probe"]["test"]["acc1"]
            ),
            "gpu_probe_test_acc1_selected_minus_init": float(
                rows["selected_stage2"]["gpu_probe"]["test"]["acc1"]
                - rows["init"]["gpu_probe"]["test"]["acc1"]
            ),
        },
        "interpretation": (
            "Compare init vs selected only within the same probe device. "
            "GPU vs CPU on the same features isolates probe-device effects. "
            "Do not compare these numbers to stage-one Multibench padded-loader "
            "acc1 without a separate padded-loader matched eval."
        ),
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(summary["matched_lifts"], indent=2), flush=True)
    print(f"Wrote {out}", flush=True)


if __name__ == "__main__":
    main()
