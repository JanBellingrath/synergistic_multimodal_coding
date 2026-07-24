"""Gradient and freezing tests for stage-two SynFoNCE."""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch

from synfonce.stage2.assets import load_stage2_assets
from synfonce.stage2.candidates import fuse_candidates_for_direction
from synfonce.stage2.contracts import CandidateMode, Stage2ObjectiveConfig
from synfonce.stage2.loss import StructuredSynFoNCELoss
from synfonce.stage2.module import Stage2SynFoNCEModule
from synfonce.stage2.sampling import sample_candidate_ids
from synfonce.stage2.synthetic import SyntheticFusionBackend
from synfonce.stage2.tests._helpers import build_ready_assets


def _ready(tmp: Path):
    adapter, backend, assets, sha, geom = build_ready_assets(tmp)
    backend2 = SyntheticFusionBackend(dim1=6, dim2=6, embed_dim=12)
    backend2.load_stage1_checkpoint(str(tmp / "s1.pt"), strict=True)
    report = backend2.freeze_for_stage2()
    return adapter, backend2, assets, report, geom, sha


def test_freeze_eval_and_optimizer_set():
    with tempfile.TemporaryDirectory() as td:
        adapter, backend, assets, report, geom, sha = _ready(Path(td))
        for name, p in backend.named_parameters():
            if name.startswith("fusion"):
                assert p.requires_grad
            else:
                assert not p.requires_grad
        assert backend.encoders.training is False
        assert backend.head.training is False
        backend.train()
        assert backend.encoders.training is False
        assert backend.head.training is False
        assert backend.fusion.training is True

        bn = backend.head[1]
        assert isinstance(bn, torch.nn.BatchNorm1d)
        running = bn.running_mean.clone()
        x = torch.randn(4, backend.embed_dim)
        with torch.no_grad():
            _ = backend.head(x)
        assert torch.equal(running, bn.running_mean)

        module = Stage2SynFoNCEModule(
            backend,
            adapter,
            str(assets),
            objective_cfg=Stage2ObjectiveConfig(lambda_base=0, lambda_syn=1, beta_keep=0),
            geometry_K=geom.K,
            experiment_seed=0,
            expected_checkpoint_sha256=sha,
        )
        opt = module.configure_optimizers()
        opt_ids = {id(p) for g in opt.param_groups for p in g["params"]}
        assert opt_ids == set(report.trainable_param_ids)
        assert opt_ids.issubset(set(report.fusion_param_ids))


def test_fusion_grads_and_negatives_contribute():
    with tempfile.TemporaryDirectory() as td:
        adapter, backend, assets, report, geom, sha = _ready(Path(td))
        loaded = load_stage2_assets(assets, required_K=2)
        anchors = [0, 1]
        raw = sample_candidate_ids(
            loaded["tables_mod1"],
            anchors,
            K=2,
            experiment_seed=0,
            epoch=0,
            sample_ids=anchors,
            conditioning_direction=1,
        )
        batch = fuse_candidates_for_direction(
            adapter,
            backend,
            anchors=anchors,
            candidate_ids_raw=raw,
            conditioning_direction=1,
            mode=CandidateMode.COPY_ANCHOR,
            experiment_seed=0,
            epoch=0,
            sample_ids=anchors,
        )
        loss_mod = StructuredSynFoNCELoss(enabled_directions=(1,))
        out = loss_mod({
            1: {
                "z_view1": batch.z_view1,
                "z_view2": batch.z_view2,
                "positive_index": batch.positive_index,
            }
        })
        backend.zero_grad(set_to_none=True)
        out["loss"].backward()
        fusion_grad_norm = 0.0
        for p in backend.fusion.parameters():
            assert p.grad is not None
            fusion_grad_norm += float(p.grad.detach().norm())
        assert fusion_grad_norm > 0

        for p in backend.encoders.parameters():
            assert p.grad is None
        for p in backend.head.parameters():
            assert p.grad is None

        backend.zero_grad(set_to_none=True)
        batch2 = fuse_candidates_for_direction(
            adapter,
            backend,
            anchors=anchors,
            candidate_ids_raw=raw,
            conditioning_direction=1,
            mode=CandidateMode.COPY_ANCHOR,
            experiment_seed=0,
            epoch=0,
            sample_ids=anchors,
        )
        B, C, D = batch2.z_view1.shape
        mask_full = torch.ones(B, C, dtype=torch.bool)
        mask_pos = torch.zeros(B, C, dtype=torch.bool)
        mask_pos[torch.arange(B), batch2.positive_index] = True
        out_full = loss_mod({
            1: {
                "z_view1": batch2.z_view1,
                "z_view2": batch2.z_view2,
                "positive_index": batch2.positive_index,
                "candidate_mask": mask_full,
            }
        })
        out_full["loss"].backward(retain_graph=True)
        grads_full = [p.grad.detach().clone() for p in backend.fusion.parameters()]

        backend.zero_grad(set_to_none=True)
        out_pos = loss_mod({
            1: {
                "z_view1": batch2.z_view1,
                "z_view2": batch2.z_view2,
                "positive_index": batch2.positive_index,
                "candidate_mask": mask_pos,
            }
        })
        out_pos["loss"].backward()
        grads_pos = [p.grad.detach().clone() for p in backend.fusion.parameters()]

        differ = any(not torch.allclose(a, b, atol=1e-8) for a, b in zip(grads_full, grads_pos))
        assert differ, "Negative candidates did not change fusion gradients"


if __name__ == "__main__":
    test_freeze_eval_and_optimizer_set()
    test_fusion_grads_and_negatives_contribute()
    print("test_gradients OK")
