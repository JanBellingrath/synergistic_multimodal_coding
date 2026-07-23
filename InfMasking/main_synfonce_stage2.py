"""Stage-two SynFoNCE entry point.

Checkpoint concepts (do not conflate):
  - stage1_init_checkpoint: initialize a *new* stage-two optimization
    (strict weight load, freeze, fresh optimizer, epoch 0). Never pass this
    as Lightning ``trainer.fit(..., ckpt_path=...)``.
  - resume_stage2_checkpoint: resume an interrupted stage-two run.

Outputs go under a separate directory and must not overwrite stage-one
checkpoints or preprocessing assets.
"""

from __future__ import annotations

import os
from pathlib import Path

import hydra
import numpy as np
import pytorch_lightning as pl
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader

from synfonce.stage2.contracts import (
    CandidateMode,
    ContrastSpace,
    PoolingConfig,
    SamplerBackend,
    Stage2GeometryConfig,
    Stage2ObjectiveConfig,
)
from synfonce.stage2.module import (
    AnchorIndexDataset,
    Stage2SynFoNCEModule,
    collate_anchor_indices,
)
from synfonce.stage2.preprocess import build_stage2_assets
from synfonce.stage2.synthetic import SyntheticFusionBackend, SyntheticPairedAdapter


def _objective_from_cfg(cfg: DictConfig) -> Stage2ObjectiveConfig:
    obj = cfg.model.get("objective", {})
    mode = CandidateMode(str(obj.get("candidate_mode", "copy_anchor")))
    contrast = ContrastSpace(str(obj.get("contrast_space", "pre_projection")))
    dirs = tuple(int(d) for d in obj.get("enabled_directions", [1, 2]))
    return Stage2ObjectiveConfig(
        lambda_base=float(obj.get("lambda_base", 0.0)),
        lambda_syn=float(obj.get("lambda_syn", 1.0)),
        beta_keep=float(obj.get("beta_keep", 0.0)),
        lambda_syn_warmup_epochs=int(obj.get("lambda_syn_warmup_epochs", 0)),
        lambda_syn_start=float(obj.get("lambda_syn_start", 0.0)),
        temperature=float(obj.get("temperature", 0.1)),
        enabled_directions=dirs,
        candidate_mode=mode,
        contrast_space=contrast,
    )


def _geometry_from_cfg(cfg: DictConfig) -> Stage2GeometryConfig:
    g = cfg.get("preprocess", {})
    mg = cfg.model.get("geometry", {})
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


@hydra.main(version_base=None, config_name="train_synfonce_stage2", config_path="./configs")
def main(cfg: DictConfig):
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    output_dir = Path(cfg.get("output_dir", "./stage2_runs"))
    output_dir.mkdir(parents=True, exist_ok=True)

    if not cfg.get("use_synthetic", True):
        raise NotImplementedError(
            "Benchmark-specific adapters are intentionally out of scope for "
            "this phase. Use use_synthetic=true or plug a PairedDatasetAdapter "
            "into the stage2 API."
        )

    adapter, backend = _build_synthetic(cfg)
    geometry = _geometry_from_cfg(cfg)
    objective = _objective_from_cfg(cfg)

    stage1_init = cfg.get("stage1_init_checkpoint") or cfg.model.get("stage1_init_checkpoint")
    resume_stage2 = cfg.get("resume_stage2_checkpoint") or cfg.model.get("resume_stage2_checkpoint")
    assets_path = cfg.get("stage2_assets_path") or cfg.model.get("stage2_assets_path")
    if assets_path is None:
        assets_path = str(output_dir / "stage2_assets.pt")

    # Ensure a stage-one checkpoint exists for synthetic runs.
    if stage1_init is None:
        stage1_init = str(output_dir / "synthetic_stage1_init.pt")
        if not Path(stage1_init).is_file():
            backend.save_checkpoint(stage1_init)

    if cfg.mode == "preprocess" or not Path(assets_path).is_file():
        # Load stage-one weights strictly into backend before encoding.
        backend.load_stage1_checkpoint(stage1_init, strict=False)
        backend.freeze_for_stage2()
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
        )
        if cfg.mode == "preprocess":
            print(f"Wrote stage-two assets to {assets_path}")
            return

    # Fresh stage-two module: strict-ish load + freeze + new optimizer.
    backend2 = SyntheticFusionBackend(
        dim1=int(cfg.synthetic.dim1),
        dim2=int(cfg.synthetic.dim2),
        embed_dim=int(cfg.synthetic.embed_dim),
    )
    load_report = backend2.load_stage1_checkpoint(stage1_init, strict=False)
    freeze_report = backend2.freeze_for_stage2()
    print("stage1 load report:", load_report)
    print("trainable:", freeze_report.trainable_names)

    module = Stage2SynFoNCEModule(
        backend2,
        adapter,
        assets_path,
        objective_cfg=objective,
        geometry_K=geometry.K,
        sampler=geometry.sampler,
        experiment_seed=int(cfg.seed),
        optim_kwargs=dict(cfg.optim),
        assert_optimizer_params=True,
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

    train_ds = AnchorIndexDataset(len(adapter))
    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg.synthetic.batch_size),
        shuffle=True,
        collate_fn=collate_anchor_indices,
        num_workers=0,
    )

    if cfg.mode == "train":
        # CRITICAL: resume_stage2 uses ckpt_path; stage1_init must not.
        fit_kwargs = {}
        if resume_stage2:
            fit_kwargs["ckpt_path"] = resume_stage2
        trainer.fit(module, train_dataloaders=train_loader, **fit_kwargs)
    else:
        raise ValueError(f"Unknown mode: {cfg.mode}")


if __name__ == "__main__":
    main()
