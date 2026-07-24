"""Candidate construction tests."""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch

from synfonce.stage2.candidates import fuse_candidates_for_direction, permute_candidates
from synfonce.stage2.contracts import CandidateMode, Stage2GeometryConfig
from synfonce.stage2.preprocess import build_stage2_assets, state_dict_sha256
from synfonce.stage2.sampling import sample_candidate_ids
from synfonce.stage2.synthetic import SyntheticFusionBackend, SyntheticPairedAdapter
from synfonce.stage2.assets import load_stage2_assets


def _setup(tmp: Path):
    adapter = SyntheticPairedAdapter(n=16, dim1=6, dim2=6, seed=0)
    backend = SyntheticFusionBackend(dim1=6, dim2=6, embed_dim=12)
    ckpt = tmp / "s1.pt"
    backend.save_checkpoint(ckpt)
    assets = tmp / "assets.pt"
    geom = Stage2GeometryConfig(M=5, K=2, ess_target=3.0, seed=0)
    build_stage2_assets(
        adapter,
        backend,
        assets,
        stage1_checkpoint_path=ckpt,
        geometry=geom,
        device="cpu",
        require_loaded_weights=True,
        backend_state_sha256=state_dict_sha256(backend),
    )
    loaded = load_stage2_assets(assets, required_K=2)
    return adapter, backend, loaded


def test_copy_anchor_repeats_condition():
    with tempfile.TemporaryDirectory() as td:
        adapter, backend, loaded = _setup(Path(td))
        anchors = [0, 1]
        raw = sample_candidate_ids(
            loaded["tables_mod1"], anchors, K=2,
            experiment_seed=0, epoch=0, sample_ids=anchors, conditioning_direction=1,
        )
        batch = fuse_candidates_for_direction(
            adapter, backend, anchors=anchors, candidate_ids_raw=raw,
            conditioning_direction=1, mode=CandidateMode.COPY_ANCHOR,
            experiment_seed=0, epoch=0, sample_ids=anchors,
        )
        assert batch.conditioned_tokens_view1 is not None
        ref = batch.conditioned_tokens_view1[:, :1]
        assert torch.allclose(batch.conditioned_tokens_view1, ref.expand_as(batch.conditioned_tokens_view1))


def test_real_pair_uses_own_condition_and_shared_ids():
    with tempfile.TemporaryDirectory() as td:
        adapter, backend, loaded = _setup(Path(td))
        anchors = [2]
        raw = sample_candidate_ids(
            loaded["tables_mod1"], anchors, K=2,
            experiment_seed=1, epoch=0, sample_ids=anchors, conditioning_direction=1,
        )
        b_copy = fuse_candidates_for_direction(
            adapter, backend, anchors=anchors, candidate_ids_raw=raw,
            conditioning_direction=1, mode=CandidateMode.COPY_ANCHOR,
            experiment_seed=1, epoch=0, sample_ids=anchors,
        )
        b_real = fuse_candidates_for_direction(
            adapter, backend, anchors=anchors, candidate_ids_raw=raw,
            conditioning_direction=1, mode=CandidateMode.REAL_PAIR,
            experiment_seed=1, epoch=0, sample_ids=anchors,
        )
        # Same candidate IDs (same seed/permutation inputs)
        assert torch.equal(b_copy.candidate_ids, b_real.candidate_ids)
        assert torch.equal(b_copy.positive_index, b_real.positive_index)
        # Views share IDs by construction; z tensors differ across views due to aug
        assert b_copy.z_view1.shape == b_copy.z_view2.shape
        assert not torch.allclose(b_copy.z_view1, b_copy.z_view2)


def test_permutation_tracks_positive():
    ids = torch.tensor([[10, 11, 12], [20, 21, 22]])
    perm, pos = permute_candidates(
        ids, experiment_seed=0, epoch=0, sample_ids=[0, 1], conditioning_direction=1
    )
    for b in range(2):
        assert perm[b, pos[b]].item() == ids[b, 0].item()
        assert set(perm[b].tolist()) == set(ids[b].tolist())


def test_modality_order_switch_direction():
    with tempfile.TemporaryDirectory() as td:
        adapter, backend, loaded = _setup(Path(td))
        anchors = [0]
        for d, tables in ((1, loaded["tables_mod1"]), (2, loaded["tables_mod2"])):
            raw = sample_candidate_ids(
                tables, anchors, K=2,
                experiment_seed=0, epoch=0, sample_ids=anchors, conditioning_direction=d,
            )
            batch = fuse_candidates_for_direction(
                adapter, backend, anchors=anchors, candidate_ids_raw=raw,
                conditioning_direction=d, mode=CandidateMode.COPY_ANCHOR,
                experiment_seed=0, epoch=0, sample_ids=anchors,
            )
            assert batch.conditioning_direction == d
            assert batch.z_view1.shape[0] == 1


if __name__ == "__main__":
    test_copy_anchor_repeats_condition()
    test_real_pair_uses_own_condition_and_shared_ids()
    test_permutation_tracks_positive()
    test_modality_order_switch_direction()
    print("test_candidates OK")
