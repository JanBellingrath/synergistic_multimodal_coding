#!/usr/bin/env python3
"""Aggregate Test-3 oracle ablation metrics + final bottleneck verdict."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

_INF = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_INF))


def _load_json(path: Path):
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--oracle-root",
        type=str,
        default="/home/janerik/runs/synfonce_stage2_urfunny/seed_42/oracle_same_label",
    )
    p.add_argument(
        "--diag-dir",
        type=str,
        default=(
            "/home/janerik/runs/synfonce_stage2_urfunny/seed_42/diagnostics/"
            "same_label_bottleneck"
        ),
    )
    p.add_argument(
        "--stage1-ckpt",
        type=str,
        default=(
            "/home/janerik/runs/infmasking_multibench_affective_baseline/"
            "InfMasking/humor/seed_42/logs/version_1/checkpoints/"
            "epoch=34-acc1=0.6392.ckpt"
        ),
    )
    args = p.parse_args()
    oracle_root = Path(args.oracle_root)
    diag_dir = Path(args.diag_dir)

    from synfonce.stage2.affect_specs import HUMOR_SPEC
    from synfonce.stage2.affect_stage1 import load_affect_stage1_checkpoint
    from synfonce.stage2.adapters.multibench_affect import AffectPairedAdapter
    from synfonce.stage2.eval_probe import make_supervised_loader
    from synfonce.stage2.same_label_bottleneck import probe_metrics
    from main_synfonce_stage2 import _load_fusion_into_backend

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ad = AffectPairedAdapter(dataset_alias="humor", split="train", spec=HUMOR_SPEC)
    val_ad = AffectPairedAdapter(dataset_alias="humor", split="val", spec=HUMOR_SPEC)
    test_ad = AffectPairedAdapter(dataset_alias="humor", split="test", spec=HUMOR_SPEC)
    train_loader = make_supervised_loader(train_ad, batch_size=32, seed=42)
    val_loader = make_supervised_loader(val_ad, batch_size=32, seed=43)
    test_loader = make_supervised_loader(test_ad, batch_size=32, seed=44)

    conditions = ["alpha1", "alpha0.5", "alpha0", "random", "opposite_refill"]
    rows = []
    for name in conditions:
        d = oracle_root / name
        meta = _load_json(d / "train_meta.json")
        if meta is None:
            rows.append({"condition": name, "status": "missing"})
            continue
        # Load stage1 + selected fusion
        loaded = load_affect_stage1_checkpoint(args.stage1_ckpt, HUMOR_SPEC, strict=True)
        backend = loaded["backend"]
        backend.freeze_for_stage2()
        backend.to(device)
        sel = meta.get("selected_fusion_transformer_path") or meta.get(
            "selected_checkpoint"
        )
        sel_type = meta.get("selected_type", "trained")
        if sel and Path(sel).is_file():
            _load_fusion_into_backend(backend, sel_type, sel)
        backend.eval()

        def extract(loader, be=backend):
            Xs, ys = [], []
            for batch in loader:
                X_, y_ = batch
                X_ = [x.to(device) for x in X_]
                with torch.inference_mode():
                    h1 = be.encode_modality(0, X_[0])
                    h2 = be.encode_modality(1, X_[1])
                    z = be.fuse_encoded(h1, h2)
                Xs.append(z.detach().cpu())
                ys.append(y_.detach().cpu())
            return torch.cat(Xs, 0), torch.cat(ys, 0)

        val_m = probe_metrics(extract, train_loader, val_loader, fastsearch=True)
        test_m = probe_metrics(extract, train_loader, test_loader, fastsearch=True)
        rows.append(
            {
                "condition": name,
                "status": "ok",
                "selected_type": sel_type,
                "best_epoch": meta.get("best_epoch"),
                "best_val_acc1_during_train": meta.get("best_val_acc1"),
                "initial_val_acc1": meta.get("initial_val_acc1"),
                "val": val_m,
                "test": test_m,
            }
        )
        print(name, "val", val_m, "test", test_m)

    partial = _load_json(diag_dir / "partial_verdict_tests_1_2.json") or {}
    test1 = _load_json(diag_dir / "test1_repulsive_mass.json") or {}
    test2 = _load_json(diag_dir / "test2_gradient_alignment.json") or {}

    # Decision rule
    alpha1 = next((r for r in rows if r["condition"] == "alpha1" and r["status"] == "ok"), None)
    improved = []
    if alpha1 is not None:
        base = alpha1["val"]["acc1"]
        for r in rows:
            if r["status"] != "ok" or r["condition"] == "alpha1":
                continue
            if r["val"]["acc1"] > base + 0.005:
                improved.append(r["condition"])

    t1_elev = bool(partial.get("test1_elevated_same_label_mass"))
    t2_sign = partial.get("test2_A_same_sign", "unknown")
    t3_helps = len(improved) > 0
    bottleneck = bool(t1_elev and t2_sign in ("hurts", "orthogonal") and t3_helps)

    verdict = {
        "test1_elevated_same_label_mass": t1_elev,
        "test2_A_same_sign": t2_sign,
        "test3_oracle_improved_over_alpha1": improved,
        "same_label_repulsion_is_bottleneck": bottleneck,
        "interpretation": (
            "Genuine bottleneck: elevated same-label gradient mass, "
            "task-opposed/orthogonal same-label grads, and label-aware oracle improves probe."
            if bottleneck
            else (
                "Not a clear same-label bottleneck under the three-part decision rule "
                "(see per-test fields)."
            )
        ),
        "oracle_rows": rows,
        "partial_tests_1_2": partial,
    }
    out = oracle_root / "oracle_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(verdict, indent=2) + "\n")
    # Also copy next to diagnostics
    (diag_dir / "final_verdict.json").write_text(json.dumps(verdict, indent=2) + "\n")
    print(json.dumps({k: verdict[k] for k in (
        "test1_elevated_same_label_mass",
        "test2_A_same_sign",
        "test3_oracle_improved_over_alpha1",
        "same_label_repulsion_is_bottleneck",
        "interpretation",
    )}, indent=2))
    print("Wrote", out)


if __name__ == "__main__":
    main()
