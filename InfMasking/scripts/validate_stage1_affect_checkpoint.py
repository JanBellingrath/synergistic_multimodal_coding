#!/usr/bin/env python3
"""Acceptance checks for paper-faithful Affect InfMasking stage-one checkpoints.

For a seed under ``${BASELINE_ROOT}/InfMasking/${dataset}/seed_${SEED}/``:

1. Discover the highest-validation ``acc1`` checkpoint (same as stage-two).
2. Validate optional Hydra hyper-parameters against ``AffectBenchmarkSpec``.
3. Strict-load through ``load_affect_stage1_checkpoint``.
4. Require zero critical missing/unexpected encoder/head keys.
5. Confirm modality order ``("vision", "text")``.
6. Confirm discovery returns the same selected checkpoint.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

_INF = Path(__file__).resolve().parents[1]
if str(_INF) not in sys.path:
    sys.path.insert(0, str(_INF))

from synfonce.stage2.affect_specs import AffectBenchmarkSpec, get_affect_spec
from synfonce.stage2.affect_stage1 import load_affect_stage1_checkpoint
from synfonce.stage2.checkpoint_discovery import (
    best_validation_checkpoint,
    discover_affect_stage1_checkpoint,
    parse_ckpt_acc1,
)


def _nested_get(blob: Any, *keys: str) -> Any:
    cur = blob
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def _as_plain(obj: Any) -> Any:
    """Convert OmegaConf containers to plain Python dict/list when needed."""
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(obj):
            return OmegaConf.to_container(obj, resolve=True)
    except Exception:
        pass
    return obj


def _validate_hparams(ckpt: Dict[str, Any], spec: AffectBenchmarkSpec) -> None:
    """Fail if saved Hydra hparams disagree with the AffectBenchmarkSpec."""
    hp = _as_plain(ckpt.get("hyper_parameters") or ckpt.get("hparams"))
    if not isinstance(hp, dict):
        print(
            "WARNING: checkpoint has no hyper_parameters; "
            "skipping Hydra config comparison (older / bare state_dict)."
        )
        return

    dataset = (
        _nested_get(hp, "data", "data_module", "dataset")
        or _nested_get(hp, "data_module", "dataset")
        or hp.get("dataset")
    )
    if dataset is not None and str(dataset) != spec.dataset_alias:
        raise AssertionError(
            f"Checkpoint dataset={dataset!r} != spec {spec.dataset_alias!r}"
        )

    encoders = _nested_get(hp, spec.dataset_alias, "encoders")
    if isinstance(encoders, (list, tuple)) and len(encoders) >= 2:
        dims = []
        for enc in encoders[:2]:
            if isinstance(enc, dict) and "n_features" in enc:
                dims.append(int(enc["n_features"]))
        expected = [spec.vision_width, spec.text_width]
        if dims and dims != expected:
            raise AssertionError(
                f"Encoder widths {dims} != expected {expected} for {spec.dataset_alias}"
            )

    loss = _nested_get(hp, "model", "model", "loss_kwargs") or {}
    if "temperature" in loss:
        if abs(float(loss["temperature"]) - float(spec.stage1_temperature)) > 1e-9:
            raise AssertionError(
                f"temperature {loss['temperature']} != {spec.stage1_temperature}"
            )
    if "mask_lambda" in loss:
        if abs(float(loss["mask_lambda"]) - float(spec.stage1_mask_lambda)) > 1e-9:
            raise AssertionError(
                f"mask_lambda {loss['mask_lambda']} != {spec.stage1_mask_lambda}"
            )
    if "weights" in loss:
        got = list(loss["weights"]) if loss["weights"] is not None else None
        exp = list(spec.infmasking_weights) if spec.infmasking_weights is not None else None
        if got is not None and exp is not None:
            if [float(x) for x in got] != [float(x) for x in exp]:
                raise AssertionError(f"weights {got} != {exp}")

    optim = hp.get("optim") or {}
    if "lr" in optim and abs(float(optim["lr"]) - float(spec.stage1_lr)) > 1e-12:
        raise AssertionError(f"lr {optim['lr']} != {spec.stage1_lr}")
    if (
        "weight_decay" in optim
        and abs(float(optim["weight_decay"]) - float(spec.stage1_weight_decay)) > 1e-12
    ):
        raise AssertionError(
            f"weight_decay {optim['weight_decay']} != {spec.stage1_weight_decay}"
        )

    enc_cfg = _nested_get(hp, "model", "model", "encoder") or {}
    if "mask_ratio" in enc_cfg:
        if abs(float(enc_cfg["mask_ratio"]) - float(spec.mask_ratio)) > 1e-9:
            raise AssertionError(
                f"mask_ratio {enc_cfg['mask_ratio']} != {spec.mask_ratio}"
            )
    if "num_mask" in enc_cfg:
        if int(enc_cfg["num_mask"]) != int(spec.num_mask):
            raise AssertionError(
                f"num_mask {enc_cfg['num_mask']} != {spec.num_mask}"
            )


def validate_run(
    *,
    benchmark: str,
    seed: int,
    baseline_root: Path,
    checkpoint: Optional[Path] = None,
) -> Dict[str, Any]:
    spec = get_affect_spec(benchmark)
    baseline_root = Path(baseline_root)

    if checkpoint is None:
        manifest = discover_affect_stage1_checkpoint(
            spec.dataset_alias,
            seed,
            baseline_root=baseline_root,
            spec=spec,
            repo_root=_INF.parent,
        )
        ckpt_path = Path(manifest.checkpoint_path)
        discovered_acc1 = float(manifest.validation_acc1)
    else:
        ckpt_path = Path(checkpoint)
        if not ckpt_path.is_file():
            raise FileNotFoundError(ckpt_path)
        discovered_acc1 = parse_ckpt_acc1(ckpt_path)
        if discovered_acc1 is None:
            raise ValueError(f"Cannot parse acc1 from {ckpt_path.name}")

    run_dir = baseline_root / "InfMasking" / spec.dataset_alias / f"seed_{int(seed)}"
    again = best_validation_checkpoint(run_dir)
    if again is None:
        raise FileNotFoundError(f"No *acc1=*.ckpt under {run_dir}")
    if again.resolve() != ckpt_path.resolve():
        raise AssertionError(
            f"Discovery mismatch:\n  first={ckpt_path}\n  again={again}"
        )

    import torch

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict):
        _validate_hparams(ckpt, spec)

    loaded = load_affect_stage1_checkpoint(ckpt_path, spec, strict=True)
    report = loaded["load_report"]
    if report["critical_missing"] or report["critical_unexpected"]:
        raise AssertionError(f"Critical key mismatch: {report}")
    if tuple(loaded["backend"].modality_names) != ("vision", "text"):
        raise AssertionError(
            f"modality_names={loaded['backend'].modality_names!r}, expected ('vision','text')"
        )

    meta_path = run_dir / "run_meta.json"
    early_stopping = None
    if meta_path.is_file():
        early_stopping = json.loads(meta_path.read_text()).get("early_stopping")

    out = {
        "benchmark": spec.display_name,
        "dataset_alias": spec.dataset_alias,
        "seed": int(seed),
        "checkpoint": str(ckpt_path.resolve()),
        "validation_acc1": discovered_acc1,
        "early_stopping": early_stopping,
        "load_report": {
            "critical_missing": report["critical_missing"],
            "critical_unexpected": report["critical_unexpected"],
            "missing_keys": report["missing_keys"],
            "unexpected_keys": report["unexpected_keys"],
        },
        "modality_names": list(loaded["backend"].modality_names),
        "ok": True,
    }
    print(json.dumps(out, indent=2))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--baseline-root", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, default=None)
    args = p.parse_args()
    validate_run(
        benchmark=args.benchmark,
        seed=args.seed,
        baseline_root=args.baseline_root,
        checkpoint=args.checkpoint,
    )


if __name__ == "__main__":
    main()
