"""UR-FUNNY / humor adapter and integration tests.

Most tests use an in-memory fixture (no humor.pkl I/O). Real-data tests skip
cleanly when humor.pkl is unavailable.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from synfonce.stage2.adapters.multibench_affect import (
    URFunnyPairedAdapter,
    URFunnySupervisedDataset,
    _drop_noise_augment,
    humor_pkl_path,
)
from synfonce.stage2.backends import InfMaskingFusionBackend
from synfonce.stage2.candidates import fuse_candidates_for_direction
from synfonce.stage2.checkpoint_discovery import (
    HUMOR_STAGE1_MODEL_CONFIG,
    parse_ckpt_acc1,
)
from synfonce.stage2.contracts import BatchInvariancePolicy, CandidateMode, PoolingConfig
from synfonce.stage2.geometry import build_neighborhood_tables, pool_and_normalize
from synfonce.stage2.humor_stage1 import build_humor_infmasking
from synfonce.stage2.preprocess import encode_conditioners
from synfonce.stage2.contracts import Stage2GeometryConfig
from synfonce.stage2.sampling import sample_candidate_ids


def _humor_available() -> bool:
    try:
        return humor_pkl_path().is_file()
    except Exception:
        return False


requires_humor = pytest.mark.skipif(
    not _humor_available(),
    reason="humor.pkl unavailable; skipping UR-FUNNY real-data test",
)


def _fixture_adapter(n: int = 12, lengths=(5, 5, 7, 7, 9, 9, 5, 7, 9, 5, 7, 9)):
    """Variable-length vision/text fixture with humor feature dims."""
    Ls = list(lengths)[:n]
    while len(Ls) < n:
        Ls.append(5 + (len(Ls) % 3) * 2)
    vision, text, labels = [], [], []
    rng = np.random.RandomState(0)
    for i, L in enumerate(Ls):
        vision.append(rng.randn(L, 371).astype(np.float32))
        text.append(rng.randn(L, 300).astype(np.float32))
        labels.append(int(i % 2))
    return URFunnyPairedAdapter.from_arrays(vision, text, labels, split="train")


def test_drop_noise_deterministic_and_preserves_length():
    x = np.random.randn(17, 8).astype(np.float32)
    a = _drop_noise_augment(x, seed=123)
    b = _drop_noise_augment(x, seed=123)
    c = _drop_noise_augment(x, seed=124)
    assert a.shape == x.shape
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_humor_stage1_config_matches_spec():
    cfg = HUMOR_STAGE1_MODEL_CONFIG
    assert cfg["modalities"] == ["vision", "text"]
    assert cfg["vision_input_dim"] == 371
    assert cfg["text_input_dim"] == 300
    assert cfg["fusion"] == "concat"
    assert cfg["fusion_pool"] == "cls"
    assert cfg["fusion_dropout"] == 0
    assert cfg["num_mask"] == 4
    assert cfg["mask_ratio"] == 0.5


def test_build_humor_infmasking_structure():
    m = build_humor_infmasking()
    assert m.encoder.num_modalities == 2
    assert m.encoder.fusion_transformer.fusion == "concat"
    assert m.encoder.fusion_transformer.pool == "cls"
    assert len(m.encoder.encoders) == 2


def test_parse_ckpt_acc1():
    p = Path("epoch=12-acc1=0.6543.ckpt")
    assert parse_ckpt_acc1(p) == pytest.approx(0.6543)


def test_adapter_modality_order_and_no_audio():
    adapter = _fixture_adapter()
    assert adapter.modality_names == ("vision", "text")
    assert "audio" not in adapter.modality_names
    v, t = adapter.load_unaugmented(0)
    assert v.shape[1] == 371 and t.shape[1] == 300
    assert v.shape[0] == t.shape[0]
    assert not hasattr(adapter, "labels")
    assert adapter.eligibility_key(0) is None
    assert adapter.batch_invariance_policy == BatchInvariancePolicy.EXACT_LENGTH_HOMOGENEOUS_BATCHES
    assert adapter.batch_compatibility_key(0) == adapter.sequence_length(0)


def test_fingerprint_stable_and_split_in_sample_id():
    a = _fixture_adapter()
    b = URFunnyPairedAdapter.from_arrays(
        [a._vision[i] for i in range(len(a))],
        [a._text[i] for i in range(len(a))],
        a._labels,
        split="train",
        file_sha="fixture",
    )
    assert a.dataset_fingerprint() == b.dataset_fingerprint()
    assert a.sample_signature(0) == b.sample_signature(0)
    assert a.sample_id(0).startswith("humor:train:")


def test_augmentation_isolated_rng():
    adapter = _fixture_adapter()
    v, _ = adapter.load_unaugmented(0)
    src = v.copy()
    a1 = adapter.augment_modality(0, v, seed=7)
    a2 = adapter.augment_modality(0, v, seed=7)
    assert np.array_equal(a1, a2)
    assert np.array_equal(v, src)
    assert a1.shape[0] == src.shape[0]


def test_supervised_dataset_has_labels_adapter_does_not_export():
    adapter = _fixture_adapter()
    ds = URFunnySupervisedDataset(adapter)
    (x, y) = ds[0]
    assert len(x) == 2
    assert int(y.item()) in (0, 1)
    assert not hasattr(adapter, "labels")


def test_exact_length_single_sample_parity():
    adapter = _fixture_adapter()
    L0 = adapter.sequence_length(0)
    mates = [i for i in range(len(adapter)) if adapter.sequence_length(i) == L0][:3]
    assert len(mates) >= 2

    module = build_humor_infmasking()
    backend = InfMaskingFusionBackend(
        module, modality_names=("vision", "text"), pooling=PoolingConfig.MASKED_MEAN
    )
    backend.eval()

    v0, t0 = adapter.load_unaugmented(mates[0])
    h1 = backend.encode_modality(0, adapter.collate_modality(0, [v0]))
    h2 = backend.encode_modality(1, adapter.collate_modality(1, [t0]))
    c1_s = pool_and_normalize(h1)
    z_s = backend.fuse_encoded(h1, h2)

    vs = [adapter.load_unaugmented(i)[0] for i in mates]
    ts = [adapter.load_unaugmented(i)[1] for i in mates]
    H1 = backend.encode_modality(0, adapter.collate_modality(0, vs))
    H2 = backend.encode_modality(1, adapter.collate_modality(1, ts))
    assert torch.allclose(c1_s, pool_and_normalize(H1)[0:1], atol=1e-5)
    assert torch.allclose(z_s, backend.fuse_encoded(H1, H2)[0:1], atol=1e-5)


def test_preprocess_preserves_order_after_length_grouping():
    adapter = _fixture_adapter(n=10)
    module = build_humor_infmasking()
    backend = InfMaskingFusionBackend(
        module, modality_names=("vision", "text"), pooling=PoolingConfig.MASKED_MEAN
    )
    backend.eval()
    gold = []
    for i in range(len(adapter)):
        v, t = adapter.load_unaugmented(i)
        h1 = backend.encode_modality(0, adapter.collate_modality(0, [v]))
        gold.append(pool_and_normalize(h1))
    gold_C1 = torch.cat(gold, dim=0)
    enc = encode_conditioners(
        adapter, backend, batch_size=4, device="cpu", cache_Z0=False
    )
    assert torch.allclose(enc["C1"], gold_C1, atol=1e-5)


def test_direction2_fixes_text_copy_anchor():
    adapter = _fixture_adapter(n=16)
    module = build_humor_infmasking()
    backend = InfMaskingFusionBackend(
        module, modality_names=("vision", "text"), pooling=PoolingConfig.MASKED_MEAN
    )
    backend.eval()
    enc = encode_conditioners(adapter, backend, batch_size=4, device="cpu", cache_Z0=False)
    tables = build_neighborhood_tables(
        enc["C2"], Stage2GeometryConfig(M=4, K=2, ess_target=2.0)
    )
    valid = tables.valid_anchor_mask.nonzero(as_tuple=False).view(-1).tolist()
    assert valid
    anchors = valid[:1]
    raw = sample_candidate_ids(
        tables,
        anchors,
        K=2,
        experiment_seed=0,
        epoch=0,
        sample_ids=anchors,
        conditioning_direction=2,
    )
    batch = fuse_candidates_for_direction(
        adapter,
        backend,
        anchors=anchors,
        candidate_ids_raw=raw,
        conditioning_direction=2,
        mode=CandidateMode.COPY_ANCHOR,
        experiment_seed=0,
        epoch=0,
        sample_ids=anchors,
    )
    assert batch.conditioned_tokens_view1 is not None
    ref = batch.conditioned_tokens_view1[:, :1]
    assert torch.allclose(
        batch.conditioned_tokens_view1, ref.expand_as(batch.conditioned_tokens_view1)
    )


def test_missing_pkl_raises_without_download(tmp_path: Path):
    missing = tmp_path / "nope.pkl"
    with pytest.raises(FileNotFoundError):
        URFunnyPairedAdapter(data_path=missing, split="train")


@requires_humor
def test_real_humor_split_shapes():
    adapter = URFunnyPairedAdapter(
        split="train", max_samples=8, full_file_hash=False
    )
    assert adapter.modality_names == ("vision", "text")
    v, t = adapter.load_unaugmented(0)
    assert v.shape[1] == 371 and t.shape[1] == 300
    assert len(adapter) == 8


if __name__ == "__main__":
    test_drop_noise_deterministic_and_preserves_length()
    test_humor_stage1_config_matches_spec()
    test_build_humor_infmasking_structure()
    test_parse_ckpt_acc1()
    test_adapter_modality_order_and_no_audio()
    test_fingerprint_stable_and_split_in_sample_id()
    test_augmentation_isolated_rng()
    test_supervised_dataset_has_labels_adapter_does_not_export()
    test_exact_length_single_sample_parity()
    test_preprocess_preserves_order_after_length_grouping()
    test_direction2_fixes_text_copy_anchor()
    print("test_urfunny_adapter OK")
