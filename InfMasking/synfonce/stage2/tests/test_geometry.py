"""Geometry / neighborhood / ESS / fingerprint tests."""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

from synfonce.stage2.assets import load_stage2_assets, save_stage2_assets, sha256_file
from synfonce.stage2.contracts import (
    SCHEMA_VERSION,
    Stage2AssetMeta,
    Stage2GeometryConfig,
)
from synfonce.stage2.geometry import build_knn_blockwise, build_neighborhood_tables, fit_bandwidth_ess
from synfonce.stage2.sampling import sample_candidate_ids, sample_negatives_for_anchor
from synfonce.stage2.contracts import SamplerBackend


def test_no_self_neighbors():
    torch.manual_seed(0)
    C = F.normalize(torch.randn(20, 8), dim=-1)
    idx, sim = build_knn_blockwise(C, M=5)
    for i in range(20):
        assert i not in idx[i].tolist()


def test_topm_hand_geometry():
    # Anchor 0 closest to 1, then 2; far from 3.
    C = torch.tensor([
        [1.0, 0.0],
        [0.9, 0.1],
        [0.8, 0.2],
        [-1.0, 0.0],
    ], dtype=torch.float32)
    C = F.normalize(C, dim=-1)
    idx, sim = build_knn_blockwise(C, M=2)
    assert idx[0, 0].item() == 1
    assert idx[0, 1].item() == 2


def test_eligibility_respected():
    torch.manual_seed(1)
    C = F.normalize(torch.randn(10, 4), dim=-1)
    groups = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
    idx, _ = build_knn_blockwise(C, M=3, eligibility_groups=groups)
    for i in range(5):
        for j in idx[i].tolist():
            if j >= 0:
                assert groups[j] == 0
                assert j != i
    for i in range(5, 10):
        for j in idx[i].tolist():
            if j >= 0:
                assert groups[j] == 1


def test_ess_solver_reaches_target():
    delta = torch.tensor([0.01, 0.05, 0.1, 0.2, 0.4, 0.5, 0.7, 0.9])
    tau, q, ess, status, req, eff, r_i = fit_bandwidth_ess(delta, ess_target=4.0, tol=0.1)
    assert status in {"ok", "unattainable_high", "unattainable_low", "clipped"}
    assert torch.isfinite(q).all()
    assert req == 4.0
    assert r_i >= 1.0
    assert abs(ess - eff) < 0.5 or status.startswith("unattainable")


def test_tied_distances_finite():
    delta = torch.ones(5)
    tau, q, ess, status, req, eff, r_i = fit_bandwidth_ess(delta, ess_target=3.0)
    assert status == "tied_uniform"
    assert torch.isfinite(q).all()
    assert abs(ess - 5.0) < 1e-5
    assert r_i == 5.0
    assert eff == 5.0


def test_sampling_without_replacement_and_determinism():
    torch.manual_seed(0)
    C = F.normalize(torch.randn(30, 6), dim=-1)
    cfg = Stage2GeometryConfig(M=10, K=4, ess_target=5.0, seed=0)
    tables = build_neighborhood_tables(C, cfg)
    a = sample_negatives_for_anchor(
        tables, 0, 4, experiment_seed=7, epoch=0, anchor_sample_id=0, conditioning_direction=1
    )
    b = sample_negatives_for_anchor(
        tables, 0, 4, experiment_seed=7, epoch=0, anchor_sample_id=0, conditioning_direction=1
    )
    c = sample_negatives_for_anchor(
        tables, 0, 4, experiment_seed=7, epoch=1, anchor_sample_id=0, conditioning_direction=1
    )
    assert torch.equal(a, b)
    assert a.unique().numel() == a.numel()
    assert 0 not in a.tolist()
    # Epoch change should alter samples when alternatives exist
    assert not torch.equal(a, c)


def test_asset_fingerprint_rejects_reorder(tmp_path: Path | None = None):
    base = Path(tempfile.mkdtemp()) if tmp_path is None else Path(tmp_path)
    ckpt = base / "ckpt.pt"
    torch.save({"w": 1}, ckpt)
    C = F.normalize(torch.randn(8, 4), dim=-1)
    cfg = Stage2GeometryConfig(M=3, K=2, ess_target=2.0)
    t1 = build_neighborhood_tables(C, cfg)
    t2 = build_neighborhood_tables(C, cfg)
    sigs = [f"s{i}" for i in range(8)]
    meta = Stage2AssetMeta(
        schema_version=SCHEMA_VERSION,
        repo_commit="deadbeef",
        stage1_checkpoint_sha256=sha256_file(ckpt),
        adapter_identity={"name": "t"},
        dataset_fingerprint="fp1",
        sample_ids=list(range(8)),
        sample_signatures=sigs,
        modality_names=["a", "b"],
        pooling="masked_mean",
        geometry={"M": 3, "K": 2},
        batch_invariance_policy="fixed_shape_no_padding",
        seeds={"geometry": 0},
        tolerances={"ess_tol": 0.05},
    )
    path = base / "assets.pt"
    save_stage2_assets(path, meta=meta, C1=C, C2=C, tables_mod1=t1, tables_mod2=t2)
    load_stage2_assets(path, expected_sample_signatures=sigs, required_K=2)
    reordered = list(reversed(sigs))
    try:
        load_stage2_assets(path, expected_sample_signatures=reordered)
        raise AssertionError("Expected AssetValidationError")
    except Exception as e:
        assert "mismatch" in str(e).lower() or "signature" in str(e).lower()


if __name__ == "__main__":
    test_no_self_neighbors()
    test_topm_hand_geometry()
    test_eligibility_respected()
    test_ess_solver_reaches_target()
    test_tied_distances_finite()
    test_sampling_without_replacement_and_determinism()
    test_asset_fingerprint_rejects_reorder()
    print("test_geometry OK")
