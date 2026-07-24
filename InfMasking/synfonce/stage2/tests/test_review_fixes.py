"""Regression tests for the stage-two review blocking fixes."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from synfonce.stage2.assets import sha256_file
from synfonce.stage2.contracts import (
    BatchInvariancePolicy,
    CheckpointProvenanceError,
    SamplerBackend,
    Stage2GeometryConfig,
    Stage2ObjectiveConfig,
)
from synfonce.stage2.geometry import build_neighborhood_tables, fit_bandwidth_ess, tied_minimum_count
from synfonce.stage2.loss import structured_synfonce_direction
from synfonce.stage2.module import Stage2SynFoNCEModule
from synfonce.stage2.preprocess import build_stage2_assets, encode_conditioners, state_dict_sha256
from synfonce.stage2.sampling import sample_negatives_for_anchor
from synfonce.stage2.synthetic import SyntheticFusionBackend, SyntheticPairedAdapter


class ExactLengthAdapter(SyntheticPairedAdapter):
    """Synthetic adapter with heterogeneous batch_compatibility keys."""

    def __init__(self, keys: Sequence[str], **kwargs):
        super().__init__(n=len(keys), **kwargs)
        self._keys = list(keys)
        self.batch_invariance_policy = BatchInvariancePolicy.EXACT_LENGTH_HOMOGENEOUS_BATCHES

    def batch_compatibility_key(self, index: int) -> Optional[Any]:
        return self._keys[index]


def test_preprocess_scatters_to_original_order():
    """Grouping by key must not reorder stored C_d / Z0 relative to sample ids.

    For indices [0,1,2] with keys [a,b,a], a naive group-concat stores [0,2,1].
    Scatter-back must keep dataset order [0,1,2].
    """
    keys = ["a", "b", "a", "c"]
    adapter = ExactLengthAdapter(keys, dim1=4, dim2=4, seed=0)
    backend = SyntheticFusionBackend(dim1=4, dim2=4, embed_dim=8)
    backend.eval()

    from synfonce.stage2.geometry import pool_and_normalize

    gold = []
    for i in range(len(adapter)):
        x1, x2 = adapter.load_unaugmented(i)
        h1 = backend.encode_modality(0, x1.unsqueeze(0))
        gold.append(pool_and_normalize(h1))
    gold_C1 = torch.cat(gold, dim=0)

    # batch_size=3 includes indices [0,1,2] with keys [a,b,a] in one window.
    encoded = encode_conditioners(adapter, backend, batch_size=3, device="cpu", cache_Z0=True)
    assert encoded["C1"].shape[0] == 4
    assert torch.allclose(encoded["C1"], gold_C1, atol=1e-5)
    # Naive group order for the first window would place sample 2 at row 1.
    assert not torch.allclose(encoded["C1"][1], gold_C1[2], atol=1e-5)


def test_valid_anchor_requires_at_least_K():
    torch.manual_seed(0)
    C = F.normalize(torch.randn(6, 4), dim=-1)
    # Two eligibility groups of size 3 → each anchor has 2 eligible neighbors.
    groups = [0, 0, 0, 1, 1, 1]
    cfg = Stage2GeometryConfig(M=2, K=2, ess_target=2.0)
    tables = build_neighborhood_tables(C, cfg, eligibility_groups=groups)
    assert bool(tables.valid_anchor_mask.all())

    cfg_k3 = Stage2GeometryConfig(M=2, K=3, ess_target=2.0)
    tables_k3 = build_neighborhood_tables(C, cfg_k3, eligibility_groups=groups)
    assert not bool(tables_k3.valid_anchor_mask.any())


def test_ess_clips_to_tied_minimum_bound():
    # Two neighbors at min distance, one farther → r_i = 2, m_i = 3.
    delta = torch.tensor([0.1, 0.1, 0.5])
    r_i = tied_minimum_count(delta)
    assert r_i == 2
    # Request below r_i → effective = r_i.
    tau, q, ess, status, req, eff, r = fit_bandwidth_ess(delta, ess_target=1.0)
    assert req == 1.0
    assert eff == float(r_i)
    assert r == float(r_i)
    # Request above m_i → effective = m_i.
    _, _, _, _, req2, eff2, _ = fit_bandwidth_ess(delta, ess_target=10.0)
    assert req2 == 10.0
    assert eff2 == 3.0


def test_checkpoint_sha_enforced():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        adapter = SyntheticPairedAdapter(n=10, dim1=6, dim2=6, seed=0)
        backend = SyntheticFusionBackend(dim1=6, dim2=6, embed_dim=12)
        ckpt = td / "s1.pt"
        backend.save_checkpoint(ckpt)
        sha = sha256_file(ckpt)
        assets = td / "a.pt"
        build_stage2_assets(
            adapter,
            backend,
            assets,
            stage1_checkpoint_path=ckpt,
            geometry=Stage2GeometryConfig(M=4, K=2, ess_target=2.0),
            require_loaded_weights=True,
            backend_state_sha256=state_dict_sha256(backend),
        )
        backend2 = SyntheticFusionBackend(dim1=6, dim2=6, embed_dim=12)
        backend2.load_stage1_checkpoint(str(ckpt), strict=True)
        backend2.freeze_for_stage2()
        try:
            Stage2SynFoNCEModule(
                backend2,
                adapter,
                str(assets),
                objective_cfg=Stage2ObjectiveConfig(lambda_syn=1.0),
                geometry_K=2,
                expected_checkpoint_sha256=None,
            )
            raise AssertionError("expected CheckpointProvenanceError")
        except CheckpointProvenanceError:
            pass
        try:
            Stage2SynFoNCEModule(
                backend2,
                adapter,
                str(assets),
                objective_cfg=Stage2ObjectiveConfig(lambda_syn=1.0),
                geometry_K=2,
                expected_checkpoint_sha256="0" * 64,
            )
            raise AssertionError("expected AssetValidationError on SHA mismatch")
        except Exception as e:
            assert "sha" in str(e).lower() or "mismatch" in str(e).lower()

        mod = Stage2SynFoNCEModule(
            backend2,
            adapter,
            str(assets),
            objective_cfg=Stage2ObjectiveConfig(lambda_syn=1.0, beta_keep=0.0),
            geometry_K=2,
            expected_checkpoint_sha256=sha,
        )
        assert len(mod.valid_anchor_indices) > 0


def test_beta_keep_requires_Z0():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        adapter = SyntheticPairedAdapter(n=10, dim1=6, dim2=6, seed=0)
        backend = SyntheticFusionBackend(dim1=6, dim2=6, embed_dim=12)
        ckpt = td / "s1.pt"
        backend.save_checkpoint(ckpt)
        assets = td / "a.pt"
        build_stage2_assets(
            adapter,
            backend,
            assets,
            stage1_checkpoint_path=ckpt,
            geometry=Stage2GeometryConfig(M=4, K=2, ess_target=2.0),
            cache_Z0=False,
            require_loaded_weights=True,
            backend_state_sha256=state_dict_sha256(backend),
        )
        backend2 = SyntheticFusionBackend(dim1=6, dim2=6, embed_dim=12)
        backend2.load_stage1_checkpoint(str(ckpt), strict=True)
        backend2.freeze_for_stage2()
        try:
            Stage2SynFoNCEModule(
                backend2,
                adapter,
                str(assets),
                objective_cfg=Stage2ObjectiveConfig(lambda_syn=1.0, beta_keep=0.1),
                geometry_K=2,
                expected_checkpoint_sha256=sha256_file(ckpt),
            )
            raise AssertionError("expected ValueError for missing Z0")
        except ValueError as e:
            assert "Z0" in str(e) or "beta_keep" in str(e)


def test_uniform_eligible_requires_indices():
    C = F.normalize(torch.randn(8, 4), dim=-1)
    tables = build_neighborhood_tables(C, Stage2GeometryConfig(M=3, K=2, ess_target=2.0))
    try:
        sample_negatives_for_anchor(
            tables,
            0,
            2,
            backend=SamplerBackend.UNIFORM_ELIGIBLE,
            experiment_seed=0,
            epoch=0,
            anchor_sample_id=0,
            conditioning_direction=1,
            eligible_indices=None,
        )
        raise AssertionError("expected ValueError")
    except ValueError as e:
        assert "eligible" in str(e).lower()


def test_loss_rejects_masked_positive_and_uses_true_neg_inf():
    z1 = torch.randn(1, 3, 4)
    z2 = torch.randn(1, 3, 4)
    pos = torch.tensor([1])
    mask = torch.tensor([[True, False, True]])  # positive masked invalid
    try:
        structured_synfonce_direction(z1, z2, pos, 0.1, candidate_mask=mask)
        raise AssertionError("expected ValueError for masked positive")
    except ValueError as e:
        assert "positive" in str(e).lower() or "masked" in str(e).lower()

    # True −∞ path: masked candidate must not affect FP16 logsumexp.
    mask_ok = torch.tensor([[True, True, False]])
    pos0 = torch.tensor([0])
    z1h = z1.half()
    z2h = z2.half()
    out = structured_synfonce_direction(
        z1h, z2h, pos0, 0.1, candidate_mask=mask_ok, prefix="h"
    )
    assert torch.isfinite(out["loss"].float())


def test_build_assets_requires_backend_state_sha():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        adapter = SyntheticPairedAdapter(n=8, dim1=4, dim2=4, seed=0)
        backend = SyntheticFusionBackend(dim1=4, dim2=4, embed_dim=8)
        ckpt = td / "s1.pt"
        backend.save_checkpoint(ckpt)
        try:
            build_stage2_assets(
                adapter,
                backend,
                td / "a.pt",
                stage1_checkpoint_path=ckpt,
                require_loaded_weights=True,
                backend_state_sha256=None,
            )
            raise AssertionError("expected CheckpointProvenanceError")
        except CheckpointProvenanceError:
            pass


if __name__ == "__main__":
    test_preprocess_scatters_to_original_order()
    test_valid_anchor_requires_at_least_K()
    test_ess_clips_to_tied_minimum_bound()
    test_checkpoint_sha_enforced()
    test_beta_keep_requires_Z0()
    test_uniform_eligible_requires_indices()
    test_loss_rejects_masked_positive_and_uses_true_neg_inf()
    test_build_assets_requires_backend_state_sha()
    print("test_review_fixes OK")
