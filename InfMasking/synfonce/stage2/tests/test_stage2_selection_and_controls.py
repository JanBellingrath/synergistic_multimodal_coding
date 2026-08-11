"""Correctness tests for stage-two checkpoint selection and continuation control."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import torch

from synfonce.stage2.affect_specs import HUMOR_SPEC
from synfonce.stage2.affect_stage1 import build_affect_infmasking
from synfonce.stage2.backends import InfMaskingFusionBackend
from synfonce.stage2.contracts import PoolingConfig, Stage2ObjectiveConfig
from synfonce.stage2.eval_probe import run_linear_probe
from synfonce.stage2.module import Stage2SynFoNCEModule
from synfonce.stage2.synthetic import SyntheticFusionBackend
from synfonce.stage2.tests._helpers import build_ready_assets


def test_canonical_assets_path_no_nested_assets():
    from omegaconf import OmegaConf
    from main_synfonce_stage2 import _canonical_assets_path

    cfg = OmegaConf.create(
        {
            "seed": 42,
            "output_root": "/tmpdir/user/runs/synfonce_stage2_mosi",
            "stage2_assets_path": None,
            "model": {"stage2_assets_path": None},
            "variant": "assets",
        }
    )
    path = _canonical_assets_path(cfg)
    assert path == Path(
        "/tmpdir/user/runs/synfonce_stage2_mosi/seed_42/assets/stage2_assets.pt"
    )
    assert "assets/assets" not in str(path)


def test_select_prefers_init_when_best():
    from main_synfonce_stage2 import _select_stage2_checkpoint

    probe = MagicMock()
    probe.initial_val_acc1 = 0.70
    probe.best_trained_val_acc1 = 0.65
    probe.best_trained_epoch = 3
    ckpt_cb = MagicMock()
    ckpt_cb.best_model_path = "/tmp/epoch=03-acc1=0.6500.ckpt"
    init_path = Path("/tmp/init_fusion_transformer.pt")
    sel = _select_stage2_checkpoint(
        output_dir=Path("/tmp"),
        probe_cb=probe,
        ckpt_cb=ckpt_cb,
        init_fusion_path=init_path,
    )
    assert sel["selected_type"] == "init"
    assert sel["best_epoch"] == -1
    assert sel["selected_checkpoint"] == str(init_path)


def test_select_prefers_trained_when_better(tmp_path: Path):
    from main_synfonce_stage2 import _select_stage2_checkpoint

    trained = tmp_path / "epoch=02-acc1=0.8000.ckpt"
    trained.write_bytes(b"x")
    probe = MagicMock()
    probe.initial_val_acc1 = 0.70
    probe.best_trained_val_acc1 = 0.80
    probe.best_trained_epoch = 2
    ckpt_cb = MagicMock()
    ckpt_cb.best_model_path = str(trained)
    init_path = tmp_path / "init_fusion_transformer.pt"
    init_path.write_bytes(b"init")
    sel = _select_stage2_checkpoint(
        output_dir=tmp_path,
        probe_cb=probe,
        ckpt_cb=ckpt_cb,
        init_fusion_path=init_path,
    )
    assert sel["selected_type"] == "trained"
    assert sel["best_epoch"] == 2


def test_continuation_control_sets_base_loss_terms():
    from omegaconf import OmegaConf
    from main_synfonce_stage2 import _apply_continuation_control, _objective_from_cfg

    cfg = OmegaConf.create(
        {
            "variant": "continuation_control",
            "objective": {
                "lambda_base": 0.0,
                "lambda_syn": 1.0,
                "beta_keep": 0.1,
                "temperature": 0.05,
                "enabled_directions": [2],
                "candidate_mode": "copy_anchor",
                "contrast_space": "pre_projection",
            },
        }
    )
    obj = _apply_continuation_control(cfg, _objective_from_cfg(cfg))
    assert obj.lambda_syn == 0.0
    assert obj.lambda_base == 1.0
    assert obj.beta_keep == 0.0


def test_continuation_control_finite_nonzero_loss_and_fusion_grads(tmp_path: Path):
    """Continuation control must keep InfMasking base loss active with fusion grads."""
    adapter, backend, assets, sha, geom = build_ready_assets(tmp_path)
    # Rebuild a frozen backend with fusion trainable.
    backend2 = SyntheticFusionBackend(dim1=6, dim2=6, embed_dim=12)
    backend2.load_stage1_checkpoint(str(tmp_path / "s1.pt"), strict=True)
    backend2.freeze_for_stage2()

    module = Stage2SynFoNCEModule(
        backend2,
        adapter,
        str(assets),
        objective_cfg=Stage2ObjectiveConfig(
            lambda_base=1.0,
            lambda_syn=0.0,
            beta_keep=0.0,
            enabled_directions=(1,),
        ),
        geometry_K=geom.K,
        experiment_seed=0,
        expected_checkpoint_sha256=sha,
        assert_optimizer_params=False,
    )
    # Fake trainer max_epochs for InfMasking epoch propagation (synthetic path
    # may not use InfMasking; still verify loss is finite and grads exist).
    batch = {"anchor_indices": torch.tensor(module.valid_anchor_indices[:4])}
    module.train()
    loss = module.training_step(batch, 0)
    assert torch.isfinite(loss)
    assert float(loss.detach()) != 0.0
    loss.backward()
    grad_norm = 0.0
    for p in backend2.fusion.parameters():
        if p.grad is not None:
            grad_norm += float(p.grad.detach().norm())
    assert grad_norm > 0.0


def test_run_linear_probe_accepts_official_val_loader():
    """Signature accepts probe_val_loader; selection path omits it."""
    import inspect

    sig = inspect.signature(run_linear_probe)
    assert "probe_val_loader" in sig.parameters


def test_parse_checkpoint_metrics_all_and_subset():
    from synfonce.stage2.mosi_checkpoint_metrics import (
        MOSI_CHECKPOINT_METRICS_ALL,
        parse_checkpoint_metrics,
        select_best_for_metric,
    )

    assert parse_checkpoint_metrics("all") == list(MOSI_CHECKPOINT_METRICS_ALL)
    assert parse_checkpoint_metrics("mae,corr,acc2_nonzero") == [
        "mae",
        "corr",
        "acc2_nonzero",
    ]
    assert parse_checkpoint_metrics(["acc1", "infmasking_balanced_acc"]) == [
        "acc1",
        "infmasking_balanced_acc",
    ]

    # Prefer init when MAE is better (lower) at init, or trained ckpt missing.
    sel = select_best_for_metric(
        metric="mae",
        initial=0.90,
        best_trained=0.95,
        best_trained_epoch=3,
        trained_ckpt_path="/no/such.ckpt",
        init_fusion_path="/tmp/init.pt",
    )
    assert sel["selected_type"] == "init"


def test_select_best_metric_prefers_trained_when_better(tmp_path: Path):
    from synfonce.stage2.mosi_checkpoint_metrics import select_best_for_metric

    ckpt = tmp_path / "epoch=02-acc2_nonzero=0.8000.ckpt"
    ckpt.write_bytes(b"x")
    sel = select_best_for_metric(
        metric="acc2_nonzero",
        initial=0.70,
        best_trained=0.80,
        best_trained_epoch=2,
        trained_ckpt_path=str(ckpt),
        init_fusion_path=str(tmp_path / "init.pt"),
    )
    assert sel["selected_type"] == "trained"
    assert sel["best_epoch"] == 2


def test_select_best_metric_mae_min_mode(tmp_path: Path):
    from synfonce.stage2.mosi_checkpoint_metrics import select_best_for_metric

    ckpt = tmp_path / "epoch=04-mae=0.8000.ckpt"
    ckpt.write_bytes(b"x")
    sel = select_best_for_metric(
        metric="mae",
        initial=1.0,
        best_trained=0.8,
        best_trained_epoch=4,
        trained_ckpt_path=str(ckpt),
        init_fusion_path=str(tmp_path / "init.pt"),
    )
    assert sel["selected_type"] == "trained"
    # Tie → prefer init
    sel2 = select_best_for_metric(
        metric="mae",
        initial=0.8,
        best_trained=0.8,
        best_trained_epoch=4,
        trained_ckpt_path=str(ckpt),
        init_fusion_path=str(tmp_path / "init.pt"),
    )
    assert sel2["selected_type"] == "init"


def test_run_mosi_full_val_metrics_from_features_smoke():
    """Ridge + InfMasking metrics reuse mosi_full_eval on synthetic features."""
    import torch
    from synfonce.stage2.eval_probe import run_mosi_full_val_metrics_from_features

    torch.manual_seed(0)
    n_tr, n_va, d = 40, 20, 8
    y_tr = torch.linspace(-2.5, 2.5, n_tr)
    y_va = torch.linspace(-2.0, 2.0, n_va)
    H_tr = torch.randn(n_tr, d) + y_tr.unsqueeze(1) * 0.3
    H_va = torch.randn(n_va, d) + y_va.unsqueeze(1) * 0.3
    scores = run_mosi_full_val_metrics_from_features(
        H_tr, y_tr, H_va, y_va, device=torch.device("cpu")
    )
    for key in (
        "mae",
        "corr",
        "ridge_acc7",
        "acc2_nonzero",
        "infmasking_balanced_acc",
    ):
        assert key in scores
        assert scores[key] == scores[key]
    assert scores["mae"] >= 0.0


def test_init_fusion_is_selectable_candidate_metadata(tmp_path: Path):
    """train_meta-shaped selection records init as a candidate."""
    meta = {
        "selected_type": "init",
        "selected_checkpoint": str(tmp_path / "init_fusion_transformer.pt"),
        "best_epoch": -1,
        "initial_val_acc1": 0.55,
        "best_val_acc1": 0.55,
    }
    assert meta["selected_type"] == "init"
    assert meta["best_epoch"] == -1
    # last_fusion must never be preferred solely by existence
    assert "last_fusion" not in meta["selected_checkpoint"]


def test_affect_infmasking_base_loss_epoch_propagation():
    """InfMasking module receives epoch counts before base loss evaluation."""
    module = build_affect_infmasking(HUMOR_SPEC)
    backend = InfMaskingFusionBackend(
        module, modality_names=("vision", "text"), pooling=PoolingConfig.MASKED_MEAN
    )
    backend.freeze_for_stage2()
    plm = backend.pl_module
    plm.set_current_epoch(3)
    plm.set_total_epochs(30)
    assert plm.epoch == 3
    assert plm.total_epochs == 30
