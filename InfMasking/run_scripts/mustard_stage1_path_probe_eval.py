#!/usr/bin/env python3
"""Re-evaluate Affect checkpoints with the *stage-one* Multibench probe path.

Stage-one LinearProbingCallback.val_linear_probing uses:

  * MultiBench ``model=Sup`` Affect loaders (batch_size=64)
  * collate pads each batch to the max sequence length in that batch
  * InfMasking.extract_features → encoder(X)
  * features kept on **GPU** for logistic regression
  * fastsearch=false, use_sklearn=false
  * train loader shuffle=True

Pad masking depends on the stage-one checkpoint (``Transformer.pad_value``):
legacy runs leave pads unmasked; ``MASK_PADDING=1`` runs set pad_value=0.0.

Optionally also runs the stage-two exact-length probe for comparison.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader

_INF = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_INF))

_DATASET_TO_SPEC = {
    "sarcasm": "sarcasm",
    "mustard": "sarcasm",
    "humor": "humor",
    "urfunny": "humor",
    "mosi": "mosi",
}


def _probe(tr, tr_y, te, te_y, *, fastsearch: bool) -> Dict[str, float]:
    from evaluation.linear_probe import evaluate_linear_probe

    scores = evaluate_linear_probe(
        train_feats=tr,
        train_labels=tr_y,
        test_feats=te,
        test_labels=te_y,
        val_feats=None,
        val_labels=None,
        use_sklearn=False,
        fastsearch=fastsearch,
        max_iter=100,
        combine_trainval=True,
        logging_level="WARNING",
    )
    return {k: float(v) for k, v in scores.items()}


def _load_fusion_into_module(module, fusion_path: Path) -> None:
    """Load a bare fusion ``.pt`` or extract fusion weights from a Lightning ckpt."""
    blob = torch.load(fusion_path, map_location="cpu", weights_only=False)
    if isinstance(blob, dict) and "state_dict" in blob:
        sd = blob["state_dict"]
        pref = "backend.pl_module.encoder.fusion_transformer."
        state = {k[len(pref) :]: v for k, v in sd.items() if k.startswith(pref)}
        if not state:
            raise KeyError(
                f"No fusion_transformer weights under {pref!r} in {fusion_path}"
            )
    elif isinstance(blob, dict):
        state = blob
    else:
        raise TypeError(f"Unsupported fusion file type: {type(blob)} ({fusion_path})")
    module.encoder.fusion_transformer.load_state_dict(state, strict=True)


def _make_multibench_sup_loaders(
    *,
    dataset: str,
    batch_size: int,
    num_workers: int,
    train_shuffle_seed: int,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, int]]:
    """Match main_multibench.py downstream_data_module (model=Sup)."""
    from dataset.multibench import MultiBenchDataModule

    dm = MultiBenchDataModule(
        dataset=dataset,
        model="Sup",
        batch_size=batch_size,
        num_workers=num_workers,
        modalities=("vision", "text"),
        task="classification",
    )
    # Rebuild train loader with a fixed generator so shuffle is reproducible.
    g = torch.Generator()
    g.manual_seed(int(train_shuffle_seed))
    train_loader = DataLoader(
        dm.train_dataset,
        batch_size=batch_size,
        collate_fn=dm.train_dataset.collate_fn,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        generator=g,
    )
    val_loader = dm.val_dataloader()
    test_loader = dm.test_dataloader()
    sizes = {
        "train": len(dm.train_dataset),
        "val": len(dm.val_dataset),
        "test": len(dm.test_dataset),
    }
    return train_loader, val_loader, test_loader, sizes


def _pad_stats(loader: DataLoader, n_batches: int = 8) -> Dict[str, Any]:
    """Summarize how much zero-padding Multibench adds."""
    lengths: List[int] = []
    pad_fracs: List[float] = []
    for bi, batch in enumerate(loader):
        if bi >= n_batches:
            break
        X, _ = batch
        # X[0] vision (B, T, D); true length ≈ first all-zero trailing? Affect
        # pads with zeros at the end. Count non-all-zero timesteps.
        v = X[0]
        # A timestep is "content" if any feature is nonzero.
        content = (v.abs().sum(dim=-1) > 0).float()  # (B, T)
        t_max = v.shape[1]
        for b in range(v.shape[0]):
            L = int(content[b].sum().item())
            lengths.append(L)
            pad_fracs.append(1.0 - (L / float(t_max)))
    return {
        "n_samples_seen": len(lengths),
        "batch_T_examples": "max-in-batch (variable)",
        "mean_content_len": float(sum(lengths) / max(len(lengths), 1)),
        "mean_pad_frac_of_batch_T": float(sum(pad_fracs) / max(len(pad_fracs), 1)),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--dataset",
        type=str,
        default="sarcasm",
        help="MultiBench alias: sarcasm|mustard|humor|urfunny|mosi",
    )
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
        "--selected-fusion",
        type=str,
        default="",
        help=(
            "Optional selected fusion .pt or Lightning .ckpt. "
            "Default: <stage2-dir>/selected_fusion_transformer.pt"
        ),
    )
    p.add_argument(
        "--out",
        type=str,
        default=(
            "/home/janerik/runs/synfonce_stage2_mustard/seed_42/diagnostics/"
            "stage1_path_probe_eval.json"
        ),
    )
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument(
        "--train-shuffle-seeds",
        type=str,
        default="42,0,1",
        help="Comma-separated train DataLoader shuffle seeds (padding depends on batching).",
    )
    p.add_argument("--fastsearch", action="store_true", default=False)
    p.add_argument(
        "--also-exact-length",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Also run stage-two exact-length probe (default: off).",
    )
    p.add_argument(
        "--fusions",
        type=str,
        default="init,selected",
        help="Comma-separated: init and/or selected (default: both).",
    )
    args = p.parse_args()

    from synfonce.stage2.affect_specs import get_affect_spec
    from synfonce.stage2.affect_stage1 import load_affect_stage1_checkpoint
    from synfonce.stage2.adapters.multibench_affect import AffectPairedAdapter
    from synfonce.stage2.eval_probe import make_supervised_loader

    ds_key = args.dataset.lower().strip()
    if ds_key not in _DATASET_TO_SPEC:
        raise SystemExit(f"Unknown --dataset={args.dataset!r}; choose {sorted(_DATASET_TO_SPEC)}")
    dataset_alias = _DATASET_TO_SPEC[ds_key]
    spec = get_affect_spec(dataset_alias)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA required (stage-one probe keeps features on GPU)")

    stage2_dir = Path(args.stage2_dir)
    init_fusion = stage2_dir / "init_fusion_transformer.pt"
    selected_fusion = (
        Path(args.selected_fusion)
        if args.selected_fusion
        else stage2_dir / "selected_fusion_transformer.pt"
    )
    want = {s.strip() for s in args.fusions.split(",") if s.strip()}
    fusion_jobs: List[Tuple[str, Path]] = []
    if "init" in want:
        fusion_jobs.append(("init", init_fusion))
    if "selected" in want or "selected_stage2" in want:
        fusion_jobs.append(("selected_stage2", selected_fusion))
    if not fusion_jobs:
        raise SystemExit(f"--fusions={args.fusions!r} selected nothing")
    required = [Path(args.stage1_ckpt)] + [p for _, p in fusion_jobs]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)

    shuffle_seeds = [int(s) for s in args.train_shuffle_seeds.split(",") if s.strip()]

    print(f"device={device}", flush=True)
    print(f"dataset={dataset_alias} ({spec.display_name})", flush=True)
    print(f"stage1_ckpt={args.stage1_ckpt}", flush=True)
    print(f"fusions={[n for n,_ in fusion_jobs]}", flush=True)
    print(f"selected_fusion={selected_fusion}", flush=True)
    print(f"batch_size={args.batch_size} fastsearch={args.fastsearch}", flush=True)
    print(f"train_shuffle_seeds={shuffle_seeds}", flush=True)

    loaded = load_affect_stage1_checkpoint(args.stage1_ckpt, spec, strict=True)
    module = loaded["module"]
    module.to(device)
    module.eval()
    print("stage1 load report:", loaded["load_report"], flush=True)

    # Padding diagnostics on one shuffled train loader.
    tr0, va0, te0, sizes = _make_multibench_sup_loaders(
        dataset=dataset_alias,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        train_shuffle_seed=shuffle_seeds[0],
    )
    pad_train = _pad_stats(tr0, n_batches=16)
    pad_val = _pad_stats(va0, n_batches=16)
    print(f"multibench sizes={sizes}", flush=True)
    print(f"pad_stats train={pad_train}", flush=True)
    print(f"pad_stats val={pad_val}", flush=True)

    enc0 = module.encoder.encoders[0]
    enc1 = module.encoder.encoders[1]
    print(
        f"transformer pad_value={getattr(enc0, 'pad_value', None)} / "
        f"{getattr(enc1, 'pad_value', None)}",
        flush=True,
    )

    rows: Dict[str, Any] = {}
    for fusion_name, fusion_path in fusion_jobs:
        print(f"\n=== fusion={fusion_name} ===", flush=True)
        _load_fusion_into_module(module, fusion_path)
        module.eval()

        stage1_seed_rows = []
        for seed in shuffle_seeds:
            train_loader, val_loader, test_loader, _ = _make_multibench_sup_loaders(
                dataset=dataset_alias,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                train_shuffle_seed=seed,
            )
            # Stage-one path: InfMasking.extract_features → GPU tensors.
            tr, tr_y = module.extract_features(train_loader)
            va, va_y = module.extract_features(val_loader)
            te, te_y = module.extract_features(test_loader)
            assert tr.device.type == "cuda", tr.device
            val_m = _probe(tr, tr_y, va, va_y, fastsearch=args.fastsearch)
            test_m = _probe(tr, tr_y, te, te_y, fastsearch=args.fastsearch)
            print(
                f"  [padded Multibench bs={args.batch_size} shuffle_seed={seed}] "
                f"val={val_m['acc1']:.4f} test={test_m['acc1']:.4f}",
                flush=True,
            )
            stage1_seed_rows.append(
                {
                    "train_shuffle_seed": seed,
                    "val": val_m,
                    "test": test_m,
                }
            )
            del tr, tr_y, va, va_y, te, te_y
            torch.cuda.empty_cache()

        val_accs = [r["val"]["acc1"] for r in stage1_seed_rows]
        test_accs = [r["test"]["acc1"] for r in stage1_seed_rows]
        stage1_summary = {
            "path": "multibench_sup_padded_batches_gpu_probe",
            "batch_size": args.batch_size,
            "per_shuffle_seed": stage1_seed_rows,
            "val_acc1_mean": float(sum(val_accs) / len(val_accs)),
            "val_acc1_std": float(torch.tensor(val_accs).std(unbiased=False).item()),
            "test_acc1_mean": float(sum(test_accs) / len(test_accs)),
            "test_acc1_std": float(torch.tensor(test_accs).std(unbiased=False).item()),
            "val_acc1_max": float(max(val_accs)),
        }
        print(
            f"  padded summary val_mean={stage1_summary['val_acc1_mean']:.4f} "
            f"± {stage1_summary['val_acc1_std']:.4f} "
            f"(max={stage1_summary['val_acc1_max']:.4f})",
            flush=True,
        )

        exact_summary: Optional[Dict[str, Any]] = None
        if args.also_exact_length:
            from synfonce.stage2.backends import InfMaskingFusionBackend

            backend = InfMaskingFusionBackend(
                module, modality_names=("vision", "text")
            )
            backend.to(device)
            backend.eval()
            train_ad = AffectPairedAdapter(
                dataset_alias=dataset_alias, split="train", spec=spec
            )
            val_ad = AffectPairedAdapter(
                dataset_alias=dataset_alias, split="val", spec=spec
            )
            test_ad = AffectPairedAdapter(
                dataset_alias=dataset_alias, split="test", spec=spec
            )
            # Match stage-two probe batch size 32 + seeds from Stage2LinearProbeCallback.
            tr_loader = make_supervised_loader(train_ad, batch_size=32, seed=42)
            va_loader = make_supervised_loader(val_ad, batch_size=32, seed=43)
            te_loader = make_supervised_loader(test_ad, batch_size=32, seed=44)

            def _extract(loader, feat_device: torch.device):
                Xs, ys = [], []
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

            # Stage-two convention: CPU features.
            tr, tr_y = _extract(tr_loader, torch.device("cpu"))
            va, va_y = _extract(va_loader, torch.device("cpu"))
            te, te_y = _extract(te_loader, torch.device("cpu"))
            val_cpu = _probe(tr, tr_y, va, va_y, fastsearch=args.fastsearch)
            test_cpu = _probe(tr, tr_y, te, te_y, fastsearch=args.fastsearch)
            # Same exact-length features, GPU probe (isolates device).
            val_gpu = _probe(
                tr.to(device),
                tr_y.to(device),
                va.to(device),
                va_y.to(device),
                fastsearch=args.fastsearch,
            )
            test_gpu = _probe(
                tr.to(device),
                tr_y.to(device),
                te.to(device),
                te_y.to(device),
                fastsearch=args.fastsearch,
            )
            exact_summary = {
                "path": "stage2_exact_length_homogeneous_batches",
                "batch_size": 32,
                "cpu_probe": {"val": val_cpu, "test": test_cpu},
                "gpu_probe": {"val": val_gpu, "test": test_gpu},
                "n_train": len(train_ad),
                "n_val": len(val_ad),
                "n_test": len(test_ad),
            }
            print(
                f"  exact-length CPU val={val_cpu['acc1']:.4f} test={test_cpu['acc1']:.4f} | "
                f"GPU val={val_gpu['acc1']:.4f} test={test_gpu['acc1']:.4f}",
                flush=True,
            )
            del tr, tr_y, va, va_y, te, te_y
            torch.cuda.empty_cache()

        rows[fusion_name] = {
            "fusion_path": str(fusion_path),
            "stage1_padded_multibench": stage1_summary,
            "stage2_exact_length": exact_summary,
        }

    lifts: Dict[str, Any] = {}
    if "init" in rows and "selected_stage2" in rows:
        init_pad = rows["init"]["stage1_padded_multibench"]["val_acc1_mean"]
        sel_pad = rows["selected_stage2"]["stage1_padded_multibench"]["val_acc1_mean"]
        lifts["padded_multibench_val_selected_minus_init"] = float(sel_pad - init_pad)
        lifts["padded_multibench_test_selected_minus_init"] = float(
            rows["selected_stage2"]["stage1_padded_multibench"]["test_acc1_mean"]
            - rows["init"]["stage1_padded_multibench"]["test_acc1_mean"]
        )
        lifts["padded_multibench_val_selected_minus_stage1_ckpt_0.6410"] = float(
            sel_pad - 0.6410
        )
        if rows["init"]["stage2_exact_length"] is not None:
            lifts["exact_length_cpu_val_selected_minus_init"] = float(
                rows["selected_stage2"]["stage2_exact_length"]["cpu_probe"]["val"][
                    "acc1"
                ]
                - rows["init"]["stage2_exact_length"]["cpu_probe"]["val"]["acc1"]
            )
            lifts["exact_length_cpu_test_selected_minus_init"] = float(
                rows["selected_stage2"]["stage2_exact_length"]["cpu_probe"]["test"][
                    "acc1"
                ]
                - rows["init"]["stage2_exact_length"]["cpu_probe"]["test"]["acc1"]
            )
    elif "selected_stage2" in rows:
        sel_pad = rows["selected_stage2"]["stage1_padded_multibench"]["val_acc1_mean"]
        lifts["padded_multibench_val_selected"] = float(sel_pad)
        lifts["padded_multibench_val_selected_minus_stage1_ckpt_0.6410"] = float(
            sel_pad - 0.6410
        )
        lifts["padded_multibench_test_selected"] = float(
            rows["selected_stage2"]["stage1_padded_multibench"]["test_acc1_mean"]
        )

    pad_value = getattr(module.encoder.encoders[0], "pad_value", None)
    out_blob = {
        "benchmark": spec.display_name,
        "dataset_alias": dataset_alias,
        "seed": 42,
        "stage1_ckpt": args.stage1_ckpt,
        "selected_fusion": str(selected_fusion),
        "fastsearch": bool(args.fastsearch),
        "stage1_probe_protocol": {
            "callback": "evaluation.linear_probe.LinearProbingCallback.val_linear_probing",
            "loaders": f"MultiBenchDataModule(dataset={dataset_alias}, model=Sup)",
            "collate": "pad_sequence to max length in batch (zero pad)",
            "extract": "InfMasking.extract_features → encoder(X)",
            "pad_value": pad_value,
            "pad_masking": (
                "enabled (unimodal+fusion key_padding_mask)"
                if pad_value is not None
                else "disabled (Transformer.pad_value=None; all-False masks)"
            ),
            "probe_device": "GPU",
            "probe_hparams": {
                "use_sklearn": False,
                "fastsearch": bool(args.fastsearch),
                "max_iter": 100,
            },
            "batch_size": args.batch_size,
            "train_loader_shuffle": True,
        },
        "pad_diagnostics": {"train": pad_train, "val": pad_val, "sizes": sizes},
        "rows": rows,
        "lifts": lifts,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(out_blob, indent=2) + "\n")
    print("\n=== LIFTS ===", flush=True)
    print(json.dumps(lifts, indent=2), flush=True)
    print(f"Wrote {out}", flush=True)


if __name__ == "__main__":
    main()
