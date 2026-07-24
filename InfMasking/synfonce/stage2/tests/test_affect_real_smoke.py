"""Real-data smoke: preprocess + 1 epoch + selection reload per Affect benchmark."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from synfonce.stage2.adapters.multibench_affect import resolve_affect_data_path
from synfonce.stage2.affect_specs import HUMOR_SPEC, MOSI_SPEC, SARCASM_SPEC, get_affect_spec
from synfonce.stage2.affect_stage1 import build_affect_infmasking, load_affect_stage1_checkpoint


def _available(spec) -> bool:
    try:
        return resolve_affect_data_path(spec.dataset_alias).is_file()
    except Exception:
        return False


@pytest.mark.parametrize(
    "spec",
    [
        pytest.param(HUMOR_SPEC, marks=pytest.mark.skipif(not _available(HUMOR_SPEC), reason="no humor")),
        pytest.param(MOSI_SPEC, marks=pytest.mark.skipif(not _available(MOSI_SPEC), reason="no mosi")),
        pytest.param(
            SARCASM_SPEC, marks=pytest.mark.skipif(not _available(SARCASM_SPEC), reason="no sarcasm")
        ),
    ],
)
def test_real_data_smoke_preprocess_train_reload(tmp_path: Path, spec):
    """Preprocess, one training epoch, validation probe, checkpoint selection reload."""
    from main_synfonce_stage2 import _run_affect_benchmark

    data_path = resolve_affect_data_path(spec.dataset_alias)
    module = build_affect_infmasking(spec)
    stage1 = tmp_path / f"{spec.dataset_alias}_stage1.ckpt"
    torch.save({"state_dict": module.state_dict()}, stage1)

    root = tmp_path / "runs"
    assets = root / "seed_0" / "assets" / "stage2_assets.pt"
    cfg = OmegaConf.create(
        {
            "seed": 0,
            "mode": "preprocess",
            "use_synthetic": False,
            "benchmark": spec.dataset_alias,
            "stage1_init_checkpoint": str(stage1),
            "stage1_baseline_root": None,
            "resume_stage2_checkpoint": None,
            "stage2_assets_path": str(assets),
            "data_path": str(data_path),
            "overwrite_assets": True,
            "cache_Z0": True,
            "output_root": str(root),
            "variant": "smoke",
            "output_dir": None,
            "max_train_samples": 32,
            "smoke": True,
            "batch_size": 8,
            "probe_batch_size": 8,
            "probe_fastsearch": True,
            "probe_max_iter": 50,
            "early_stopping_patience": 0,
            "trainer": {
                "_target_": "pytorch_lightning.Trainer",
                "accelerator": "gpu" if torch.cuda.is_available() else "cpu",
                "devices": 1,
                "max_epochs": 1,
                "enable_checkpointing": True,
                "logger": False,
                "enable_progress_bar": False,
                "num_sanity_val_steps": 0,
            },
            "optim": {"lr": 1.0e-4, "weight_decay": 0.0},
            "model": {
                "stage1_init_checkpoint": str(stage1),
                "resume_stage2_checkpoint": None,
                "stage2_assets_path": str(assets),
            },
            "objective": {
                "lambda_base": 0.0,
                "lambda_syn": 1.0,
                "beta_keep": 0.1,
                "temperature": 0.05,
                "enabled_directions": [2],
                "direction_weights": [1.0, 1.0],
                "candidate_mode": "copy_anchor",
                "contrast_space": "pre_projection",
            },
            "geometry": {
                "M": 8,
                "K": 3,
                "ess_target": 4.0,
                "block_size": 256,
                "sampler": "adaptive_kernel",
                "pooling": "masked_mean",
            },
            "preprocess": {
                "batch_size": 8,
                "cache_Z0": True,
                "M": 8,
                "K": 3,
                "ess_target": 4.0,
            },
        }
    )

    _run_affect_benchmark(cfg, spec)
    assert assets.is_file()
    assert "assets/assets" not in str(assets)
    report = json.loads(assets.with_suffix(".preprocess_report.json").read_text())
    assert report["proof_train_split_only"] is True
    assert report["n_samples_after_filtering"] <= 32

    cfg.mode = "train"
    cfg.overwrite_assets = False
    _run_affect_benchmark(cfg, get_affect_spec(spec.dataset_alias))
    out_dir = root / "seed_0" / "smoke"
    meta_path = out_dir / "train_meta.json"
    assert meta_path.is_file()
    meta = json.loads(meta_path.read_text())
    assert meta["selected_type"] in {"init", "trained"}
    assert Path(meta["selected_checkpoint"]).is_file()
    assert meta.get("last_fusion_transformer_path")
    # Selection must not be the last-epoch snapshot merely because it exists.
    assert Path(meta["selected_checkpoint"]).name != "last_fusion_transformer.pt"

    # Reload selected fusion into a fresh backend.
    loaded = load_affect_stage1_checkpoint(stage1, spec, strict=True)
    backend = loaded["backend"]
    ft = torch.load(meta["selected_fusion_transformer_path"], map_location="cpu", weights_only=True)
    backend.encoder.fusion_transformer.load_state_dict(ft, strict=True)
    backend.freeze_for_stage2()


def test_explicit_stage1_checkpoint_priority(tmp_path: Path):
    from main_synfonce_stage2 import _resolve_stage1_checkpoint

    # Create a fake baseline discovery target that would win if discovery ran.
    run_dir = (
        tmp_path / "baseline" / "InfMasking" / "mosi" / "seed_42"
        / "logs" / "version_0" / "checkpoints"
    )
    run_dir.mkdir(parents=True)
    (run_dir / "epoch=01-acc1=0.9999.ckpt").write_bytes(b"discovered")

    explicit = tmp_path / "explicit.ckpt"
    explicit.write_bytes(b"explicit")

    cfg = OmegaConf.create(
        {
            "seed": 42,
            "stage1_init_checkpoint": str(explicit),
            "stage1_baseline_root": str(tmp_path / "baseline"),
            "model": {"stage1_init_checkpoint": str(explicit)},
            "output_root": str(tmp_path / "out"),
        }
    )
    path, meta = _resolve_stage1_checkpoint(cfg, MOSI_SPEC, tmp_path / "out")
    assert path == str(explicit)
    assert meta["source"] == "explicit"
