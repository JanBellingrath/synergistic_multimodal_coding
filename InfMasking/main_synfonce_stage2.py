"""Stage-two SynFoNCE entry point (synthetic smoke + Affect benchmarks).

Supported Affect benchmarks: UR-FUNNY (humor), MOSI (mosi), MUSTARD (sarcasm).

Checkpoint concepts (do not conflate):
  - stage1_init_checkpoint: initialize a *new* stage-two optimization
    (strict weight load, freeze, fresh optimizer, epoch 0). Never pass this
    as Lightning ``trainer.fit(..., ckpt_path=...)``.
  - resume_stage2_checkpoint: resume an interrupted stage-two run.

Outputs go under a separate directory and must not overwrite stage-one
checkpoints or preprocessing assets.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import hydra
import numpy as np
import pytorch_lightning as pl
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader

from synfonce.stage2.affect_specs import AffectBenchmarkSpec, get_affect_spec
from synfonce.stage2.assets import load_stage2_assets, sha256_file
from synfonce.stage2.checkpoint_discovery import (
    discover_affect_stage1_checkpoint,
    discover_and_write_manifests,
    parse_ckpt_acc1,
    write_manifest,
)
from synfonce.stage2.contracts import (
    AssetValidationError,
    BatchInvariancePolicy,
    CandidateMode,
    ContrastSpace,
    PoolingConfig,
    SamplerBackend,
    Stage2GeometryConfig,
    Stage2ObjectiveConfig,
)
from synfonce.stage2.eval_probe import (
    Stage2LinearProbeCallback,
    make_supervised_loader,
    run_linear_probe,
    run_mosi_coarse_probes,
)
from synfonce.stage2.mosi_checkpoint_metrics import (
    MOSI_CHECKPOINT_METRIC_SPECS,
    metric_mode,
    parse_checkpoint_metrics,
    sanitize_metric_filename,
    select_best_for_metric,
)
from synfonce.stage2.mosi_labels import MOSI_COARSE_NS, MOSI_SELECTION_N
from synfonce.stage2.module import (
    AnchorIndexDataset,
    CompatibilityBatchSampler,
    Stage2SynFoNCEModule,
    collate_anchor_indices,
)
from synfonce.stage2.preprocess import build_stage2_assets, state_dict_sha256
from synfonce.stage2.reporting import Stage2ResultRow, write_results_csv, write_results_jsonl
from synfonce.stage2.synthetic import SyntheticFusionBackend, SyntheticPairedAdapter


def _objective_from_cfg(cfg: DictConfig) -> Stage2ObjectiveConfig:
    from synfonce.stage2.contracts import NegativeLabelPolicy

    obj = cfg.get("objective") or cfg.model.get("objective", {})
    mode = CandidateMode(str(obj.get("candidate_mode", "copy_anchor")))
    contrast = ContrastSpace(str(obj.get("contrast_space", "pre_projection")))
    dirs = tuple(int(d) for d in obj.get("enabled_directions", [1, 2]))
    dw = obj.get("direction_weights", None)
    direction_weights = None
    if dw is not None:
        direction_weights = (float(dw[0]), float(dw[1]))
    policy = NegativeLabelPolicy(str(obj.get("negative_label_policy", "none")))
    return Stage2ObjectiveConfig(
        lambda_base=float(obj.get("lambda_base", 0.0)),
        lambda_syn=float(obj.get("lambda_syn", 1.0)),
        beta_keep=float(obj.get("beta_keep", 0.0)),
        lambda_syn_warmup_epochs=int(obj.get("lambda_syn_warmup_epochs", 0)),
        lambda_syn_start=float(obj.get("lambda_syn_start", 0.0)),
        temperature=float(obj.get("temperature", 0.1)),
        direction_weights=direction_weights,
        enabled_directions=dirs,
        candidate_mode=mode,
        contrast_space=contrast,
        negative_label_policy=policy,
        same_label_negative_weight=float(obj.get("same_label_negative_weight", 1.0)),
    )


def _geometry_from_cfg(cfg: DictConfig) -> Stage2GeometryConfig:
    g = cfg.get("preprocess", {})
    mg = cfg.get("geometry") or cfg.model.get("geometry", {})
    return Stage2GeometryConfig(
        M=int(g.get("M", mg.get("M", 64))),
        K=int(g.get("K", mg.get("K", 9))),
        ess_target=float(g.get("ess_target", mg.get("ess_target", 32.0))),
        block_size=int(mg.get("block_size", 1024)),
        sampler=SamplerBackend(str(mg.get("sampler", "adaptive_kernel"))),
        pooling=PoolingConfig(str(mg.get("pooling", "masked_mean"))),
        seed=int(cfg.seed),
    )


def _build_synthetic(cfg: DictConfig):
    s = cfg.synthetic
    adapter = SyntheticPairedAdapter(
        n=int(s.n), dim1=int(s.dim1), dim2=int(s.dim2), seed=int(cfg.seed)
    )
    backend = SyntheticFusionBackend(
        dim1=int(s.dim1), dim2=int(s.dim2), embed_dim=int(s.embed_dim)
    )
    return adapter, backend


def _resolve_output_dir(cfg: DictConfig) -> Path:
    if cfg.get("output_dir"):
        return Path(str(cfg.output_dir))
    if cfg.get("use_synthetic", True):
        return Path("./stage2_runs")
    root = Path(str(cfg.get("output_root", "./stage2_runs")))
    variant = str(cfg.get("variant", "default"))
    return root / f"seed_{int(cfg.seed)}" / variant


def _canonical_assets_path(cfg: DictConfig) -> Path:
    """Always ``${output_root}/seed_${SEED}/assets/stage2_assets.pt`` unless overridden."""
    explicit = cfg.get("stage2_assets_path") or cfg.model.get("stage2_assets_path")
    if explicit:
        return Path(str(explicit))
    root = Path(str(cfg.get("output_root", "./stage2_runs")))
    return root / f"seed_{int(cfg.seed)}" / "assets" / "stage2_assets.pt"


def _build_affect_adapter(cfg: DictConfig, spec: AffectBenchmarkSpec, split: str = "train"):
    from synfonce.stage2.adapters.multibench_affect import AffectPairedAdapter

    data_path = cfg.get("data_path")
    max_samples = cfg.get("max_train_samples") if split == "train" else None
    if cfg.get("smoke") and split == "train" and max_samples is None:
        max_samples = 128
    return AffectPairedAdapter(
        dataset_alias=spec.dataset_alias,
        data_path=data_path,
        spec=spec,
        split=split,
        align=True,
        max_samples=int(max_samples) if max_samples is not None else None,
    )


def _resolve_stage1_checkpoint(
    cfg: DictConfig,
    spec: AffectBenchmarkSpec,
    output_dir: Path,
) -> Tuple[str, Dict[str, Any]]:
    stage1_init = cfg.get("stage1_init_checkpoint") or cfg.model.get("stage1_init_checkpoint")
    if stage1_init:
        path = str(stage1_init)
        meta = {
            "seed": int(cfg.seed),
            "dataset_alias": spec.dataset_alias,
            "display_name": spec.display_name,
            "checkpoint_path": path,
            "checkpoint_sha256": sha256_file(path),
            "validation_acc1": float("nan"),
            "source": "explicit",
            "model_config": spec.to_model_config(),
        }
        return path, meta

    baseline = cfg.get("stage1_baseline_root")
    if not baseline:
        raise ValueError(
            f"{spec.display_name} requires stage1_init_checkpoint or stage1_baseline_root"
        )
    manifest = discover_affect_stage1_checkpoint(
        spec.dataset_alias,
        int(cfg.seed),
        baseline_root=Path(str(baseline)),
        spec=spec,
        repo_root=Path(__file__).resolve().parent.parent,
    )
    man_dir = Path(str(cfg.get("output_root", output_dir))) / "manifests"
    write_manifest(manifest, man_dir / f"stage1_{spec.dataset_alias}_seed_{cfg.seed}.json")
    if spec.dataset_alias == "humor":
        write_manifest(manifest, man_dir / f"stage1_seed_{cfg.seed}.json")
    return manifest.checkpoint_path, manifest.to_dict()


def _ensure_assets(
    cfg: DictConfig,
    adapter,
    backend,
    assets_path: Path,
    stage1_init: str,
    geometry: Stage2GeometryConfig,
) -> None:
    overwrite = bool(cfg.get("overwrite_assets", False))
    if assets_path.is_file() and not overwrite:
        try:
            load_stage2_assets(
                assets_path,
                expected_dataset_fingerprint=adapter.dataset_fingerprint(),
                expected_sample_signatures=[
                    adapter.sample_signature(i) for i in range(len(adapter))
                ],
                expected_modality_names=list(adapter.modality_names),
                expected_checkpoint_sha256=sha256_file(stage1_init),
                required_K=geometry.K,
            )
            print(f"Validated existing assets at {assets_path}")
            return
        except AssetValidationError as e:
            raise AssetValidationError(
                f"Existing asset at {assets_path} does not match the current "
                f"adapter/checkpoint ({e}). Pass overwrite_assets=true to rebuild."
            ) from e

    if assets_path.is_file() and overwrite:
        print(f"overwrite_assets=true: rebuilding {assets_path}")

    # Caller must already have loaded stage-one weights into ``backend``.
    backend.freeze_for_stage2()
    state_sha = state_dict_sha256(backend)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if hasattr(backend, "to"):
        backend.to(device)
    result = build_stage2_assets(
        adapter,
        backend,
        assets_path,
        stage1_checkpoint_path=stage1_init,
        geometry=geometry,
        batch_size=int(cfg.preprocess.get("batch_size", 32)),
        device=device,
        cache_Z0=bool(cfg.preprocess.get("cache_Z0", cfg.get("cache_Z0", True))),
        repo_root=Path(__file__).resolve().parent.parent,
        require_loaded_weights=True,
        backend_state_sha256=state_sha,
    )
    report = {
        "dataset_alias": getattr(adapter, "dataset_alias", None),
        "display_name": getattr(getattr(adapter, "spec", None), "display_name", None),
        "n_samples_after_filtering": len(adapter),
        "sequence_length_histogram": adapter.length_histogram()
        if hasattr(adapter, "length_histogram")
        else {},
        "split": getattr(adapter, "split", "train"),
        "valid_anchor_coverage": {
            "mod1": float(
                result["tables_mod1"].valid_anchor_mask.float().mean().item()
            ),
            "mod2": float(
                result["tables_mod2"].valid_anchor_mask.float().mean().item()
            ),
        },
        "diagnostics": result.get("diagnostics"),
        "proof_train_split_only": getattr(adapter, "split", None) == "train",
        "stage1_checkpoint_sha256": result.get("stage1_checkpoint_sha256"),
    }
    report_path = assets_path.with_suffix(".preprocess_report.json")
    report_path.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(f"Wrote preprocess report to {report_path}")
    print(
        f"Preprocess: n={report['n_samples_after_filtering']} "
        f"valid_anchor_coverage={report['valid_anchor_coverage']} "
        f"length_histogram_keys={len(report['sequence_length_histogram'])}"
    )


def _make_train_loader(adapter, module, batch_size: int, seed: int) -> DataLoader:
    """Synthetic / legacy path: may use exact-length outer batches."""
    train_ds = AnchorIndexDataset(valid_indices=module.valid_anchor_indices)
    if adapter.batch_invariance_policy == BatchInvariancePolicy.EXACT_LENGTH_HOMOGENEOUS_BATCHES:
        sampler = CompatibilityBatchSampler(
            adapter,
            module.valid_anchor_indices,
            batch_size,
            shuffle=True,
            seed=seed,
        )
        return DataLoader(
            train_ds,
            batch_sampler=sampler,
            collate_fn=collate_anchor_indices,
            num_workers=0,
        )
    return DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_anchor_indices,
        num_workers=0,
    )


def _make_affect_train_loader(module, batch_size: int, seed: int) -> DataLoader:
    """Ordinary shuffled anchor batches; length grouping stays inside the module."""
    train_ds = AnchorIndexDataset(valid_indices=module.valid_anchor_indices)
    g = torch.Generator()
    g.manual_seed(int(seed))
    return DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        generator=g,
        collate_fn=collate_anchor_indices,
        num_workers=0,
    )


def _direction_label(objective: Stage2ObjectiveConfig) -> str:
    dirs = list(objective.enabled_directions)
    if dirs == [2]:
        return "text_conditioned"
    if dirs == [1]:
        return "vision_conditioned"
    if set(dirs) == {1, 2}:
        return "symmetric"
    return "dirs_" + "_".join(str(d) for d in dirs)


def _apply_continuation_control(cfg: DictConfig, objective: Stage2ObjectiveConfig) -> Stage2ObjectiveConfig:
    """Define continuation_control as InfMasking continuation (no Syn / no keep)."""
    variant = str(cfg.get("variant", "")).lower()
    if variant != "continuation_control":
        return objective
    from dataclasses import replace

    return replace(
        objective,
        lambda_syn=0.0,
        lambda_base=1.0,
        beta_keep=0.0,
    )


def _extract_fusion_state_from_lightning(ckpt_path: str) -> Dict[str, torch.Tensor]:
    pl_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = pl_ckpt.get("state_dict", pl_ckpt)
    fusion_state = {}
    for k, v in state.items():
        if "fusion_transformer" not in k:
            continue
        for prefix in (
            "backend.pl_module.encoder.fusion_transformer.",
            "backend.encoder.fusion_transformer.",
            "encoder.fusion_transformer.",
        ):
            if k.startswith(prefix):
                fusion_state[k[len(prefix) :]] = v
                break
    if not fusion_state:
        raise RuntimeError(f"Could not find fusion_transformer weights in {ckpt_path}")
    return fusion_state


def _select_stage2_checkpoint(
    *,
    output_dir: Path,
    probe_cb: Stage2LinearProbeCallback,
    ckpt_cb: ModelCheckpoint,
    init_fusion_path: Path,
) -> Dict[str, Any]:
    """Choose init vs best-validation trained checkpoint; never prefer last-epoch alone.

    Prefer init on ties. Used by unit tests and as the Acc-7 / ``acc1`` rule.
    Multi-metric training uses :func:`_select_and_persist_multi_metric`.
    """
    initial = float(
        probe_cb.initial_val_acc1
        if probe_cb.initial_val_acc1 is not None
        else float("-inf")
    )
    trained_best = float(probe_cb.best_trained_val_acc1)
    trained_epoch = int(probe_cb.best_trained_epoch)
    trained_path = str(ckpt_cb.best_model_path) if ckpt_cb.best_model_path else ""

    if initial >= trained_best or not trained_path or not Path(trained_path).is_file():
        selected_type = "init"
        selected_checkpoint = str(init_fusion_path)
        best_epoch = -1
        best_val = initial
    else:
        selected_type = "trained"
        selected_checkpoint = trained_path
        best_epoch = trained_epoch
        best_val = trained_best

    return {
        "selected_type": selected_type,
        "selected_checkpoint": selected_checkpoint,
        "best_epoch": best_epoch,
        "initial_val_acc1": initial,
        "best_val_acc1": best_val,
        "best_trained_val_acc1": trained_best,
        "best_trained_epoch": trained_epoch,
        "best_model_path": trained_path,
        "init_fusion_path": str(init_fusion_path),
        "primary_metric": "acc1",
    }


def _persist_selected_fusion(
    *,
    selection: Dict[str, Any],
    init_fusion_path: Path,
    dest: Path,
) -> Path:
    """Write fusion weights for an init-or-trained selection to ``dest``."""
    if selection["selected_type"] == "init":
        dest.write_bytes(init_fusion_path.read_bytes())
    else:
        fusion_state = _extract_fusion_state_from_lightning(
            selection["selected_checkpoint"]
        )
        torch.save(fusion_state, dest)
    return dest


def _select_and_persist_multi_metric(
    *,
    output_dir: Path,
    probe_cb: Stage2LinearProbeCallback,
    ckpt_cbs: Dict[str, ModelCheckpoint],
    init_fusion_path: Path,
    checkpoint_metrics: Sequence[str],
    primary_metric: str,
) -> Dict[str, Any]:
    """Select + write ``selected_fusion_transformer.pt`` and per-metric copies."""
    by_metric: Dict[str, Any] = {}
    selected_paths: Dict[str, str] = {}
    for metric in checkpoint_metrics:
        ckpt_cb = ckpt_cbs[metric]
        sel = select_best_for_metric(
            metric=metric,
            initial=probe_cb.initial_metrics.get(metric),
            best_trained=float(
                probe_cb.best_trained_metrics.get(
                    metric,
                    float("inf") if metric_mode(metric) == "min" else float("-inf"),
                )
            ),
            best_trained_epoch=int(probe_cb.best_trained_epochs.get(metric, -1)),
            trained_ckpt_path=(
                str(ckpt_cb.best_model_path) if ckpt_cb.best_model_path else ""
            ),
            init_fusion_path=str(init_fusion_path),
        )
        if metric == primary_metric:
            dest = output_dir / "selected_fusion_transformer.pt"
        else:
            dest = (
                output_dir
                / f"selected_fusion_transformer_{sanitize_metric_filename(metric)}.pt"
            )
        _persist_selected_fusion(
            selection=sel, init_fusion_path=init_fusion_path, dest=dest
        )
        sel = dict(sel)
        sel["selected_checkpoint"] = str(dest)
        sel["selected_fusion_path"] = str(dest)
        by_metric[metric] = sel
        selected_paths[metric] = str(dest)

    primary_sel = by_metric[primary_metric]
    primary_path = output_dir / "selected_fusion_transformer.pt"
    # Also keep a named primary alias for uniform post-hoc eval scripts.
    primary_named = (
        output_dir
        / f"selected_fusion_transformer_{sanitize_metric_filename(primary_metric)}.pt"
    )
    if not primary_named.is_file():
        primary_named.write_bytes(primary_path.read_bytes())
        selected_paths[f"{primary_metric}_named"] = str(primary_named)

    acc1_sel = by_metric.get("acc1", primary_sel)
    return {
        "selected_type": primary_sel["selected_type"],
        "selected_checkpoint": str(primary_path),
        "best_epoch": primary_sel["best_epoch"],
        "initial_val_acc1": float(probe_cb.initial_metrics.get("acc1", float("nan"))),
        "best_val_acc1": float(acc1_sel.get("best_val", probe_cb.best_val_acc1)),
        "best_trained_val_acc1": float(
            probe_cb.best_trained_metrics.get("acc1", probe_cb.best_trained_val_acc1)
        ),
        "best_trained_epoch": int(
            probe_cb.best_trained_epochs.get("acc1", probe_cb.best_trained_epoch)
        ),
        "best_model_path": (
            str(ckpt_cbs["acc1"].best_model_path)
            if "acc1" in ckpt_cbs and ckpt_cbs["acc1"].best_model_path
            else (
                str(ckpt_cbs[primary_metric].best_model_path)
                if ckpt_cbs[primary_metric].best_model_path
                else ""
            )
        ),
        "init_fusion_path": str(init_fusion_path),
        "primary_metric": primary_metric,
        "checkpoint_metrics": list(checkpoint_metrics),
        "selected_by_metric": by_metric,
        "selected_fusion_paths": selected_paths,
        "selected_fusion_transformer_path": str(primary_path),
    }


def _load_fusion_into_backend(backend, selected_type: str, selected_checkpoint: str) -> None:
    path = Path(selected_checkpoint)
    if not path.is_file():
        raise FileNotFoundError(selected_checkpoint)
    if selected_type == "init" or path.suffix == ".pt":
        ft_state = torch.load(path, map_location="cpu", weights_only=True)
        backend.encoder.fusion_transformer.load_state_dict(ft_state, strict=True)
    else:
        fusion_state = _extract_fusion_state_from_lightning(str(path))
        backend.encoder.fusion_transformer.load_state_dict(fusion_state, strict=True)


def _run_affect_benchmark(cfg: DictConfig, spec: AffectBenchmarkSpec) -> None:
    from synfonce.stage2.affect_stage1 import load_affect_stage1_checkpoint

    output_dir = _resolve_output_dir(cfg)
    output_dir.mkdir(parents=True, exist_ok=True)
    geometry = _geometry_from_cfg(cfg)
    objective = _apply_continuation_control(cfg, _objective_from_cfg(cfg))

    if bool(cfg.preprocess.get("cache_Z0", cfg.get("cache_Z0", True))) is False and (
        objective.beta_keep != 0.0
    ):
        raise ValueError(f"beta_keep > 0 requires cache_Z0=true for {spec.display_name}")

    stage1_init, stage1_meta = _resolve_stage1_checkpoint(cfg, spec, output_dir)
    assets_path = _canonical_assets_path(cfg)
    assets_path.parent.mkdir(parents=True, exist_ok=True)

    train_adapter = _build_affect_adapter(cfg, spec, split="train")
    print(
        f"{spec.display_name} ({spec.dataset_alias}) train adapter: "
        f"n={len(train_adapter)} modalities={train_adapter.modality_names} "
        f"fingerprint={train_adapter.dataset_fingerprint()}"
    )
    if spec.dataset_alias == "sarcasm":
        print(
            f"MUSTARD filtered train samples={len(train_adapter)} "
            f"length_histogram={train_adapter.length_histogram()}"
        )

    if cfg.mode == "discover_ckpts":
        seeds = cfg.get("seeds", [42, 43, 44, 45, 46])
        man_dir = Path(str(cfg.get("output_root", output_dir))) / "manifests"
        discover_and_write_manifests(
            seeds,
            baseline_root=Path(str(cfg.stage1_baseline_root)),
            output_dir=man_dir,
            repo_root=Path(__file__).resolve().parent.parent,
            dataset_alias=spec.dataset_alias,
            spec=spec,
        )
        print(f"Wrote manifests under {man_dir}")
        return

    loaded = load_affect_stage1_checkpoint(stage1_init, spec, strict=True)
    backend = loaded["backend"]
    print("stage1 load report:", loaded["load_report"])

    if cfg.mode == "preprocess":
        _ensure_assets(cfg, train_adapter, backend, assets_path, stage1_init, geometry)
        print(f"Wrote stage-two assets to {assets_path}")
        return

    # Train / test need validated assets.
    _ensure_assets(cfg, train_adapter, backend, assets_path, stage1_init, geometry)

    backend.freeze_for_stage2()
    freeze_report = backend.report_trainable_frozen_params()
    print("trainable:", freeze_report.trainable_names)

    ckpt_sha = sha256_file(stage1_init)
    module = Stage2SynFoNCEModule(
        backend,
        train_adapter,
        str(assets_path),
        objective_cfg=objective,
        geometry_K=geometry.K,
        sampler=geometry.sampler,
        experiment_seed=int(cfg.seed),
        optim_kwargs=dict(cfg.optim),
        assert_optimizer_params=True,
        expected_checkpoint_sha256=ckpt_sha,
    )

    if objective.beta_keep != 0.0 and module.Z0 is not None:
        with torch.no_grad():
            sample_n = min(8, len(train_adapter))
            idxs = list(range(sample_n))
            from collections import defaultdict

            groups = defaultdict(list)
            for i in idxs:
                groups[train_adapter.batch_compatibility_key(i)].append(i)
            max_err = 0.0
            for group in groups.values():
                x1s, x2s = [], []
                z0s = []
                for i in group:
                    a, b = train_adapter.load_unaugmented(i)
                    x1s.append(a)
                    x2s.append(b)
                    z0s.append(module.Z0[i])
                b1 = train_adapter.collate_modality(0, x1s)
                b2 = train_adapter.collate_modality(1, x2s)
                h1 = backend.encode_modality(0, b1)
                h2 = backend.encode_modality(1, b2)
                z = backend.fuse_encoded(h1, h2).cpu()
                err = (z - torch.stack(z0s)).abs().max().item()
                max_err = max(max_err, err)
            print(f"Init Z vs Z0 max abs err (n={sample_n}): {max_err:.3e}")
            if max_err > 1e-4:
                print(
                    "WARNING: Z_theta and cached Z0 differ beyond 1e-4 at init; "
                    "check checkpoint load / feature path"
                )

    batch_size = int(cfg.get("batch_size", 32))
    train_loader = _make_affect_train_loader(module, batch_size, int(cfg.seed))

    val_adapter = _build_affect_adapter(cfg, spec, split="val")
    mosi_full = bool(cfg.get("probe_full_mosi", spec.dataset_alias == "mosi"))
    primary_metric = str(cfg.get("primary_checkpoint_metric", "acc1"))
    if spec.dataset_alias == "mosi":
        checkpoint_metrics = parse_checkpoint_metrics(
            cfg.get("checkpoint_metrics", "all"),
            default=("acc1",),
        )
    else:
        checkpoint_metrics = parse_checkpoint_metrics(
            cfg.get("checkpoint_metrics", ["acc1"]),
            default=("acc1",),
        )
    if primary_metric not in checkpoint_metrics:
        checkpoint_metrics = [primary_metric, *checkpoint_metrics]
    for m in checkpoint_metrics:
        if m not in MOSI_CHECKPOINT_METRIC_SPECS and m != "acc1":
            raise ValueError(
                f"Unknown checkpoint metric {m!r}; "
                f"known={sorted(MOSI_CHECKPOINT_METRIC_SPECS)}"
            )

    probe_cb = Stage2LinearProbeCallback(
        train_adapter,
        val_adapter,
        batch_size=int(cfg.get("probe_batch_size", batch_size)),
        seed=int(cfg.seed),
        run_on_fit_start=True,
        fastsearch=bool(cfg.get("probe_fastsearch", False)),
        max_iter=int(cfg.get("probe_max_iter", 100)),
        full_mosi=mosi_full if spec.dataset_alias == "mosi" else False,
        track_metrics=checkpoint_metrics,
    )
    logger = TensorBoardLogger(str(output_dir), name="logs")
    ckpt_root = os.path.join(logger.log_dir, "checkpoints")
    ckpt_cbs: Dict[str, ModelCheckpoint] = {}
    for metric in checkpoint_metrics:
        mode = metric_mode(metric) if metric in MOSI_CHECKPOINT_METRIC_SPECS else "max"
        # Filename must include the monitored metric for Lightning formatting.
        ckpt_cbs[metric] = ModelCheckpoint(
            dirpath=os.path.join(ckpt_root, sanitize_metric_filename(metric)),
            filename="{epoch:02d}-{" + metric + ":.4f}",
            monitor=metric,
            mode=mode,
            save_top_k=1 if metric != primary_metric else 3,
            save_last=(metric == primary_metric),
        )
    ckpt_cb = ckpt_cbs[primary_metric]
    callbacks = [probe_cb, *ckpt_cbs.values()]
    patience = cfg.get("early_stopping_patience")
    es_monitor = str(cfg.get("early_stopping_monitor", primary_metric))
    if patience is not None and int(patience) > 0:
        es_mode = (
            metric_mode(es_monitor)
            if es_monitor in MOSI_CHECKPOINT_METRIC_SPECS
            else "max"
        )
        callbacks.append(
            EarlyStopping(
                monitor=es_monitor,
                mode=es_mode,
                patience=int(patience),
                check_on_train_epoch_end=True,
            )
        )

    trainer: pl.Trainer = instantiate(
        cfg.trainer,
        default_root_dir=str(output_dir),
        logger=[logger],
        callbacks=callbacks,
    )

    if cfg.mode == "train":
        # Save initialization fusion as a selectable candidate before training.
        init_fusion_path = output_dir / "init_fusion_transformer.pt"
        torch.save(backend.encoder.fusion_transformer.state_dict(), init_fusion_path)

        fit_kwargs = {}
        resume = cfg.get("resume_stage2_checkpoint") or cfg.model.get(
            "resume_stage2_checkpoint"
        )
        if resume:
            fit_kwargs["ckpt_path"] = resume
        trainer.fit(module, train_dataloaders=train_loader, **fit_kwargs)

        selection = _select_and_persist_multi_metric(
            output_dir=output_dir,
            probe_cb=probe_cb,
            ckpt_cbs=ckpt_cbs,
            init_fusion_path=init_fusion_path,
            checkpoint_metrics=checkpoint_metrics,
            primary_metric=primary_metric,
        )

        # Retain final-epoch snapshot, but test must not prefer it over selection.
        last_fusion_path = output_dir / "last_fusion_transformer.pt"
        torch.save(backend.encoder.fusion_transformer.state_dict(), last_fusion_path)

        selected_fusion_path = Path(selection["selected_fusion_transformer_path"])

        meta = {
            "seed": int(cfg.seed),
            "benchmark": spec.display_name,
            "dataset_alias": spec.dataset_alias,
            "variant": str(cfg.get("variant", _direction_label(objective))),
            "stage1": stage1_meta,
            "stage1_checkpoint": stage1_init,
            "stage1_checkpoint_sha256": ckpt_sha,
            "asset_path": str(assets_path),
            "direction": _direction_label(objective),
            "sampler": geometry.sampler.value,
            "objective": OmegaConf.to_container(cfg.get("objective"), resolve=True),
            "geometry": {
                "M": geometry.M,
                "K": geometry.K,
                "ess_target": geometry.ess_target,
            },
            "n_train_after_filtering": len(train_adapter),
            "valid_anchor_coverage": {
                "union": len(module.valid_anchor_indices) / max(len(train_adapter), 1),
                "n_valid_anchors": len(module.valid_anchor_indices),
            },
            "length_histogram": train_adapter.length_histogram(),
            **selection,
            "last_fusion_transformer_path": str(last_fusion_path),
            "selected_fusion_transformer_path": str(selected_fusion_path),
            # Backward-compatible keys for older eval scripts.
            "fusion_transformer_path": str(selected_fusion_path),
            "best_model_path": selection.get("best_model_path"),
            "probe_full_mosi": bool(probe_cb.full_mosi),
            "primary_checkpoint_metric": primary_metric,
            "early_stopping_monitor": es_monitor
            if patience is not None and int(patience) > 0
            else None,
        }
        if probe_cb.mosi_coarse:
            meta["probe_label_scheme"] = "mosi_coarse"
            meta["probe_coarse_ns"] = list(MOSI_COARSE_NS)
            meta["probe_selection_n"] = int(MOSI_SELECTION_N)
            meta["initial_val_coarse"] = probe_cb.initial_coarse
            meta["best_trained_val_coarse"] = probe_cb.best_trained_coarse
            meta["probe_history"] = probe_cb.history
            meta["initial_val_metrics"] = probe_cb.initial_metrics
            meta["best_trained_val_metrics"] = probe_cb.best_trained_metrics
            meta["best_trained_epochs_by_metric"] = probe_cb.best_trained_epochs
            # For MOSI, acc1 in selection/checkpoints is 7-class accuracy.
            meta["acc1_means"] = f"acc{MOSI_SELECTION_N}"
        (output_dir / "train_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        if probe_cb.mosi_coarse:
            print(
                f"Selected stage-two checkpoint (primary={primary_metric}): "
                f"type={selection['selected_type']} "
                f"epoch={selection['best_epoch']} "
                f"metrics={checkpoint_metrics}"
            )
            for metric, sel in selection.get("selected_by_metric", {}).items():
                print(
                    f"  [{metric}] type={sel['selected_type']} "
                    f"epoch={sel['best_epoch']} "
                    f"val={sel['best_val']:.4f} "
                    f"path={sel['selected_fusion_path']}"
                )
        else:
            print(
                f"Selected stage-two checkpoint: type={selection['selected_type']} "
                f"epoch={selection['best_epoch']} "
                f"initial_val_acc1={selection['initial_val_acc1']:.4f} "
                f"best_val_acc1={selection['best_val_acc1']:.4f}"
            )
        return

    if cfg.mode == "test":
        train_meta_path = output_dir / "train_meta.json"
        train_meta = {}
        if train_meta_path.is_file():
            train_meta = json.loads(train_meta_path.read_text())

        selected_type = train_meta.get("selected_type")
        selected_checkpoint = (
            cfg.get("stage2_test_checkpoint")
            or train_meta.get("selected_checkpoint")
            or train_meta.get("selected_fusion_transformer_path")
            or train_meta.get("best_model_path")
        )
        # Never prefer last_fusion_transformer.pt / final-epoch snapshot.
        if not selected_checkpoint:
            candidates = list(
                Path(output_dir).glob("logs/version_*/checkpoints/*.ckpt")
            )
            if not candidates:
                raise FileNotFoundError(
                    f"No stage-two validation-selected checkpoint under {output_dir}"
                )
            scored = [(p, parse_ckpt_acc1(p)) for p in candidates]
            scored = [(p, a) for p, a in scored if a is not None]
            selected_checkpoint = str(
                max(scored, key=lambda pa: pa[1])[0]
                if scored
                else max(candidates, key=lambda p: p.stat().st_mtime)
            )
            selected_type = "trained"

        if selected_type is None:
            # Infer from path: init snapshot vs lightning / selected fusion.
            p = Path(str(selected_checkpoint))
            if "init_fusion" in p.name:
                selected_type = "init"
            else:
                selected_type = "trained"

        loaded2 = load_affect_stage1_checkpoint(stage1_init, spec, strict=True)
        backend2 = loaded2["backend"]
        _load_fusion_into_backend(backend2, str(selected_type), str(selected_checkpoint))
        backend2.freeze_for_stage2()
        module2 = Stage2SynFoNCEModule(
            backend2,
            train_adapter,
            str(assets_path),
            objective_cfg=objective,
            geometry_K=geometry.K,
            sampler=geometry.sampler,
            experiment_seed=int(cfg.seed),
            optim_kwargs=dict(cfg.optim),
            assert_optimizer_params=False,
            expected_checkpoint_sha256=ckpt_sha,
        )
        module2.eval()

        test_adapter = _build_affect_adapter(cfg, spec, split="test")
        probe_bs = int(cfg.get("probe_batch_size", 32))
        train_loader_sup = make_supervised_loader(
            train_adapter, batch_size=probe_bs, seed=int(cfg.seed)
        )
        val_loader_sup = make_supervised_loader(
            val_adapter, batch_size=probe_bs, seed=int(cfg.seed) + 1
        )
        test_loader = make_supervised_loader(
            test_adapter,
            batch_size=probe_bs,
            seed=int(cfg.seed) + 2,
        )

        # Matched stage-one baseline under the same exact-length loaders.
        loaded_s1 = load_affect_stage1_checkpoint(stage1_init, spec, strict=True)
        backend_s1 = loaded_s1["backend"]
        backend_s1.freeze_for_stage2()
        s1_module = loaded_s1["module"]
        s1_module.eval()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        s1_module.to(device)

        def _extract_s1(loader):
            return s1_module.extract_features(loader)

        # Final testing: official validation features choose probe regularization.
        mosi_coarse = spec.dataset_alias == "mosi"
        probe_fn = run_mosi_coarse_probes if mosi_coarse else run_linear_probe
        stage1_scores = probe_fn(
            _extract_s1,
            train_loader_sup,
            test_loader,
            probe_val_loader=val_loader_sup,
            fastsearch=False,
        )
        stage2_scores = probe_fn(
            module2.extract_features,
            train_loader_sup,
            test_loader,
            probe_val_loader=val_loader_sup,
            fastsearch=False,
        )

        row = Stage2ResultRow(
            seed=int(cfg.seed),
            variant=str(cfg.get("variant", _direction_label(objective))),
            stage1_checkpoint=stage1_init,
            stage1_checkpoint_sha256=ckpt_sha,
            stage2_checkpoint=str(selected_checkpoint),
            asset_path=str(assets_path),
            direction=_direction_label(objective),
            sampler=geometry.sampler.value,
            M=geometry.M,
            K=geometry.K,
            ESS_target=geometry.ess_target,
            temperature=objective.temperature,
            lambda_base=objective.lambda_base,
            lambda_syn=objective.lambda_syn,
            beta_keep=objective.beta_keep,
            learning_rate=float(cfg.optim.lr),
            best_epoch=int(train_meta.get("best_epoch", -1)),
            initial_val_acc1=float(train_meta.get("initial_val_acc1", float("nan"))),
            best_val_acc1=float(train_meta.get("best_val_acc1", float("nan"))),
            stage1_test_acc1_matched_loader=float(stage1_scores["acc1"]),
            stage2_test_acc1=float(stage2_scores["acc1"]),
        )
        out_jsonl = output_dir / "test_result.jsonl"
        write_results_jsonl([row], out_jsonl)
        write_results_csv([row], output_dir / "test_result.csv")
        if mosi_coarse:
            coarse_payload = {
                "probe_label_scheme": "mosi_coarse",
                "probe_coarse_ns": list(MOSI_COARSE_NS),
                "probe_selection_n": int(MOSI_SELECTION_N),
                "note": (
                    "acc1 in test_result.* is 7-class accuracy; "
                    "see stage1_test_coarse / stage2_test_coarse for all n."
                ),
                "stage1_test_coarse": stage1_scores,
                "stage2_test_coarse": stage2_scores,
                "deltas": {
                    f"acc{n}": float(stage2_scores.get(f"acc{n}", float("nan")))
                    - float(stage1_scores.get(f"acc{n}", float("nan")))
                    for n in MOSI_COARSE_NS
                },
            }
            (output_dir / "coarse_probe_test.json").write_text(
                json.dumps(coarse_payload, indent=2) + "\n"
            )
            print(json.dumps(coarse_payload, indent=2))
        print(json.dumps(row.to_dict(), indent=2))
        return

    raise ValueError(f"Unknown mode: {cfg.mode}")


def _run_synthetic(cfg: DictConfig) -> None:
    output_dir = _resolve_output_dir(cfg)
    output_dir.mkdir(parents=True, exist_ok=True)

    adapter, backend = _build_synthetic(cfg)
    geometry = _geometry_from_cfg(cfg)
    objective = _objective_from_cfg(cfg)

    stage1_init = cfg.get("stage1_init_checkpoint") or cfg.model.get("stage1_init_checkpoint")
    resume_stage2 = cfg.get("resume_stage2_checkpoint") or cfg.model.get(
        "resume_stage2_checkpoint"
    )
    assets_path = cfg.get("stage2_assets_path") or cfg.model.get("stage2_assets_path")
    if assets_path is None:
        assets_path = str(output_dir / "stage2_assets.pt")
    assets_path = Path(assets_path)

    if stage1_init is None:
        stage1_init = str(output_dir / "synthetic_stage1_init.pt")
        if not Path(stage1_init).is_file():
            backend.save_checkpoint(stage1_init)

    ckpt_sha = sha256_file(stage1_init)

    if cfg.mode == "preprocess" or not assets_path.is_file():
        load_report = backend.load_stage1_checkpoint(stage1_init, strict=True)
        print("preprocess stage1 load report:", load_report)
        backend.freeze_for_stage2()
        state_sha = state_dict_sha256(backend)
        build_stage2_assets(
            adapter,
            backend,
            assets_path,
            stage1_checkpoint_path=stage1_init,
            geometry=geometry,
            batch_size=int(cfg.preprocess.get("batch_size", 8)),
            device="cpu",
            cache_Z0=bool(cfg.preprocess.get("cache_Z0", True)),
            repo_root=Path(__file__).resolve().parent.parent,
            require_loaded_weights=True,
            backend_state_sha256=state_sha,
        )
        if cfg.mode == "preprocess":
            print(f"Wrote stage-two assets to {assets_path}")
            return

    backend2 = SyntheticFusionBackend(
        dim1=int(cfg.synthetic.dim1),
        dim2=int(cfg.synthetic.dim2),
        embed_dim=int(cfg.synthetic.embed_dim),
    )
    load_report = backend2.load_stage1_checkpoint(stage1_init, strict=True)
    freeze_report = backend2.freeze_for_stage2()
    print("stage1 load report:", load_report)
    print("trainable:", freeze_report.trainable_names)

    module = Stage2SynFoNCEModule(
        backend2,
        adapter,
        str(assets_path),
        objective_cfg=objective,
        geometry_K=geometry.K,
        sampler=geometry.sampler,
        experiment_seed=int(cfg.seed),
        optim_kwargs=dict(cfg.optim),
        assert_optimizer_params=True,
        expected_checkpoint_sha256=ckpt_sha,
    )

    logger = TensorBoardLogger(str(output_dir), name="logs")
    ckpt_cb = ModelCheckpoint(
        dirpath=os.path.join(logger.log_dir, "checkpoints"),
        filename="{epoch:02d}-{step}",
        save_top_k=-1,
        save_last=True,
        every_n_epochs=1,
    )
    trainer: pl.Trainer = instantiate(
        cfg.trainer,
        default_root_dir=str(output_dir),
        logger=[logger],
        callbacks=[ckpt_cb],
    )
    train_loader = _make_train_loader(
        adapter, module, int(cfg.synthetic.batch_size), int(cfg.seed)
    )

    if cfg.mode == "train":
        fit_kwargs = {}
        if resume_stage2:
            fit_kwargs["ckpt_path"] = resume_stage2
        trainer.fit(module, train_dataloaders=train_loader, **fit_kwargs)
    elif cfg.mode == "test":
        print("Synthetic mode=test: extracting features smoke")
        feats, _ = module.extract_features(
            DataLoader(
                AnchorIndexDataset(valid_indices=list(range(min(4, len(adapter))))),
                batch_size=2,
                collate_fn=collate_anchor_indices,
            )
        )
        print("features", tuple(feats.shape))
    else:
        raise ValueError(f"Unknown mode: {cfg.mode}")


@hydra.main(version_base=None, config_name="train_synfonce_stage2", config_path="./configs")
def main(cfg: DictConfig):
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    if cfg.get("use_synthetic", True):
        _run_synthetic(cfg)
        return

    benchmark = str(cfg.get("benchmark", "urfunny")).lower()
    try:
        spec = get_affect_spec(benchmark)
    except KeyError as e:
        raise NotImplementedError(
            f"Unknown benchmark={benchmark!r}. "
            "Supported: urfunny|humor, mosi, mustard|sarcasm."
        ) from e
    _run_affect_benchmark(cfg, spec)


if __name__ == "__main__":
    main()
