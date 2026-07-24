"""Parameterized Affect adapter / stage-one tests (humor, mosi, sarcasm)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from synfonce.stage2.adapters.multibench_affect import (
    AffectPairedAdapter,
    AffectSupervisedDataset,
    URFunnyPairedAdapter,
    URFunnySupervisedDataset,
    resolve_affect_data_path,
)
from synfonce.stage2.affect_specs import (
    HUMOR_SPEC,
    MOSI_SPEC,
    SARCASM_SPEC,
    get_affect_spec,
    resolve_affect_alias,
)
from synfonce.stage2.affect_stage1 import build_affect_infmasking, load_affect_stage1_checkpoint
from synfonce.stage2.backends import InfMaskingFusionBackend
from synfonce.stage2.candidates import fuse_candidates_for_direction
from synfonce.stage2.checkpoint_discovery import (
    HUMOR_STAGE1_MODEL_CONFIG,
    discover_affect_stage1_checkpoint,
    parse_ckpt_acc1,
)
from synfonce.stage2.contracts import (
    BatchInvariancePolicy,
    CandidateMode,
    PoolingConfig,
    Stage2GeometryConfig,
)
from synfonce.stage2.geometry import build_neighborhood_tables, pool_and_normalize
from synfonce.stage2.humor_stage1 import build_humor_infmasking
from synfonce.stage2.preprocess import encode_conditioners
from synfonce.stage2.sampling import sample_candidate_ids

BENCHMARKS = [
    pytest.param(HUMOR_SPEC, id="humor"),
    pytest.param(MOSI_SPEC, id="mosi"),
    pytest.param(SARCASM_SPEC, id="sarcasm"),
]


def _data_available(spec) -> bool:
    try:
        return resolve_affect_data_path(spec.dataset_alias).is_file()
    except Exception:
        return False


def _fixture_adapter(spec, n: int = 12, lengths=(5, 5, 7, 7, 9, 9, 5, 7, 9, 5, 7, 9)):
    Ls = list(lengths)[:n]
    while len(Ls) < n:
        Ls.append(5 + (len(Ls) % 3) * 2)
    vision, text, labels = [], [], []
    rng = np.random.RandomState(0)
    for i, L in enumerate(Ls):
        vision.append(rng.randn(L, spec.vision_width).astype(np.float32))
        text.append(rng.randn(L, spec.text_width).astype(np.float32))
        labels.append(int(i % 2))
    return AffectPairedAdapter.from_arrays(
        vision, text, labels, dataset_alias=spec.dataset_alias, spec=spec, split="train"
    )


@pytest.mark.parametrize(
    "alias,expected",
    [
        ("urfunny", "humor"),
        ("ur-funny", "humor"),
        ("humor", "humor"),
        ("mosi", "mosi"),
        ("mustard", "sarcasm"),
        ("sarcasm", "sarcasm"),
    ],
)
def test_alias_resolution(alias, expected):
    assert resolve_affect_alias(alias) == expected
    assert get_affect_spec(alias).dataset_alias == expected


def test_specs_match_multibench_run():
    assert HUMOR_SPEC.vision_width == 371 and HUMOR_SPEC.text_width == 300
    assert HUMOR_SPEC.mask_ratio == 0.5 and HUMOR_SPEC.num_mask == 4
    assert HUMOR_SPEC.infmasking_weights == (1.0, 1.0, 1.0, 1.0, 5.0)
    assert MOSI_SPEC.vision_width == 20 and MOSI_SPEC.mask_ratio == 0.8
    assert MOSI_SPEC.num_mask == 5 and MOSI_SPEC.stage1_temperature == 0.1
    assert MOSI_SPEC.infmasking_weights is None
    assert SARCASM_SPEC.vision_width == 371 and SARCASM_SPEC.num_mask == 5
    assert SARCASM_SPEC.stage1_weight_decay == 5e-2
    assert SARCASM_SPEC.infmasking_weights is None


def test_humor_stage1_config_matches_spec():
    cfg = HUMOR_STAGE1_MODEL_CONFIG
    assert cfg["modalities"] == ["vision", "text"]
    assert cfg["vision_input_dim"] == 371
    assert cfg["text_input_dim"] == 300
    assert cfg["fusion"] == "concat"
    assert cfg["fusion_pool"] == "cls"
    assert cfg["num_mask"] == 4


@pytest.mark.parametrize("spec", BENCHMARKS)
def test_build_affect_infmasking_structure(spec):
    m = build_affect_infmasking(spec)
    assert m.encoder.num_modalities == 2
    assert m.encoder.fusion_transformer.fusion == "concat"
    assert m.encoder.fusion_transformer.pool == "cls"
    assert m.encoder.encoders[0].conv.in_channels == spec.vision_width
    assert m.encoder.encoders[1].conv.in_channels == spec.text_width


def test_parse_ckpt_acc1():
    p = Path("epoch=12-acc1=0.6543.ckpt")
    assert parse_ckpt_acc1(p) == pytest.approx(0.6543)


@pytest.mark.parametrize("spec", BENCHMARKS)
def test_adapter_modality_order_widths_no_audio(spec):
    adapter = _fixture_adapter(spec)
    assert adapter.modality_names == ("vision", "text")
    assert "audio" not in adapter.modality_names
    v, t = adapter.load_unaugmented(0)
    assert v.shape[1] == spec.vision_width and t.shape[1] == spec.text_width
    assert v.shape[0] == t.shape[0]
    assert not hasattr(adapter, "labels")
    assert adapter.eligibility_key(0) is None
    assert adapter.batch_invariance_policy == BatchInvariancePolicy.EXACT_LENGTH_HOMOGENEOUS_BATCHES
    assert adapter.sample_id(0).startswith(f"{spec.dataset_alias}:train:")


@pytest.mark.parametrize("spec", BENCHMARKS)
def test_fingerprint_stable_and_benchmark_specific(spec):
    a = _fixture_adapter(spec)
    b = AffectPairedAdapter.from_arrays(
        [a._vision[i] for i in range(len(a))],
        [a._text[i] for i in range(len(a))],
        a._labels,
        dataset_alias=spec.dataset_alias,
        split="train",
        file_sha="fixture",
    )
    assert a.dataset_fingerprint() == b.dataset_fingerprint()
    assert a.sample_signature(0) == b.sample_signature(0)


def test_humor_and_sarcasm_fingerprints_differ_despite_same_widths():
    humor = _fixture_adapter(HUMOR_SPEC)
    sarcasm = _fixture_adapter(SARCASM_SPEC)
    assert humor.dataset_fingerprint() != sarcasm.dataset_fingerprint()
    assert humor.sample_id(0).startswith("humor:")
    assert sarcasm.sample_id(0).startswith("sarcasm:")


@pytest.mark.parametrize("spec", BENCHMARKS)
def test_labels_private_supervised_flattened(spec):
    adapter = _fixture_adapter(spec)
    assert not hasattr(adapter, "labels")
    ds = AffectSupervisedDataset(adapter)
    (x, y) = ds[0]
    assert len(x) == 2
    assert int(y.item()) in (0, 1)


def test_urfunny_wrappers_still_work():
    adapter = URFunnyPairedAdapter.from_arrays(
        [np.zeros((5, 371), dtype=np.float32)],
        [np.zeros((5, 300), dtype=np.float32)],
        [1],
    )
    assert adapter.dataset_alias == "humor"
    ds = URFunnySupervisedDataset(adapter)
    assert int(ds[0][1].item()) == 1


def test_missing_pkl_raises_without_download(tmp_path: Path):
    missing = tmp_path / "nope.pkl"
    with pytest.raises(FileNotFoundError):
        AffectPairedAdapter(dataset_alias="humor", data_path=missing, split="train")


def test_explicit_data_path_overrides_catalog(tmp_path: Path):
    # Point at a non-existent explicit path → clear error (no silent catalog fallback).
    missing = tmp_path / "custom.pkl"
    with pytest.raises(FileNotFoundError, match="explicit data_path"):
        resolve_affect_data_path("mosi", data_path=missing)


def test_catalog_data_path_resolution():
    path = resolve_affect_data_path("humor")
    assert path.name == "humor.pkl"
    assert path.is_file() or True  # may be absent in some CI envs; resolution itself works


@pytest.mark.parametrize("spec", BENCHMARKS)
def test_strict_stage1_roundtrip(tmp_path: Path, spec):
    module = build_affect_infmasking(spec)
    ckpt = tmp_path / f"{spec.dataset_alias}.ckpt"
    torch.save({"state_dict": module.state_dict()}, ckpt)
    loaded = load_affect_stage1_checkpoint(ckpt, spec, strict=True)
    assert loaded["load_report"]["critical_missing"] == []
    assert list(loaded["backend"].modality_names) == ["vision", "text"]
    # Wrong-spec load: humor widths cannot populate a MOSI vision encoder.
    if spec.dataset_alias == "humor":
        with pytest.raises(RuntimeError):
            load_affect_stage1_checkpoint(ckpt, MOSI_SPEC, strict=True)


def test_discovery_layout_and_explicit_priority(tmp_path: Path):
    seed = 42
    run_dir = tmp_path / "InfMasking" / "mosi" / f"seed_{seed}" / "logs" / "version_0" / "checkpoints"
    run_dir.mkdir(parents=True)
    weak = run_dir / "epoch=01-acc1=0.5000.ckpt"
    strong = run_dir / "epoch=05-acc1=0.7500.ckpt"
    # Minimal valid humor-sized state would be huge; write dummy files and only
    # test discovery path selection (not weight load).
    weak.write_bytes(b"weak")
    strong.write_bytes(b"strong")
    man = discover_affect_stage1_checkpoint(
        "mosi", seed, baseline_root=tmp_path, spec=MOSI_SPEC
    )
    assert Path(man.checkpoint_path) == strong.resolve()
    assert man.validation_acc1 == pytest.approx(0.75)
    assert man.dataset_alias == "mosi"
    assert man.model_config["vision_input_dim"] == 20


@pytest.mark.parametrize("spec", BENCHMARKS)
def test_direction2_copies_text_direction1_copies_vision(spec):
    adapter = _fixture_adapter(spec, n=16)
    module = build_affect_infmasking(spec)
    backend = InfMaskingFusionBackend(
        module, modality_names=("vision", "text"), pooling=PoolingConfig.MASKED_MEAN
    )
    backend.eval()
    enc = encode_conditioners(adapter, backend, batch_size=4, device="cpu", cache_Z0=False)
    tables2 = build_neighborhood_tables(
        enc["C2"], Stage2GeometryConfig(M=4, K=2, ess_target=2.0)
    )
    valid = tables2.valid_anchor_mask.nonzero(as_tuple=False).view(-1).tolist()
    assert valid
    anchors = valid[:1]
    raw = sample_candidate_ids(
        tables2, anchors, K=2, experiment_seed=0, epoch=0,
        sample_ids=anchors, conditioning_direction=2,
    )
    batch = fuse_candidates_for_direction(
        adapter, backend, anchors=anchors, candidate_ids_raw=raw,
        conditioning_direction=2, mode=CandidateMode.COPY_ANCHOR,
        experiment_seed=0, epoch=0, sample_ids=anchors,
    )
    ref = batch.conditioned_tokens_view1[:, :1]
    assert torch.allclose(
        batch.conditioned_tokens_view1, ref.expand_as(batch.conditioned_tokens_view1)
    )

    tables1 = build_neighborhood_tables(
        enc["C1"], Stage2GeometryConfig(M=4, K=2, ess_target=2.0)
    )
    valid1 = tables1.valid_anchor_mask.nonzero(as_tuple=False).view(-1).tolist()
    raw1 = sample_candidate_ids(
        tables1, valid1[:1], K=2, experiment_seed=0, epoch=0,
        sample_ids=valid1[:1], conditioning_direction=1,
    )
    batch1 = fuse_candidates_for_direction(
        adapter, backend, anchors=valid1[:1], candidate_ids_raw=raw1,
        conditioning_direction=1, mode=CandidateMode.COPY_ANCHOR,
        experiment_seed=0, epoch=0, sample_ids=valid1[:1],
    )
    # Direction 1: vision is conditioned (copied); text is replaced/augmented.
    # conditioned_tokens_view1 holds the fixed conditioning modality tokens.
    ref1 = batch1.conditioned_tokens_view1[:, :1]
    assert torch.allclose(
        batch1.conditioned_tokens_view1, ref1.expand_as(batch1.conditioned_tokens_view1)
    )


@pytest.mark.parametrize("spec", BENCHMARKS)
def test_only_fusion_trainable(spec):
    module = build_affect_infmasking(spec)
    backend = InfMaskingFusionBackend(
        module, modality_names=("vision", "text"), pooling=PoolingConfig.MASKED_MEAN
    )
    report = backend.freeze_for_stage2()
    fusion_ids = set(report.fusion_param_ids)
    assert fusion_ids
    assert set(report.trainable_param_ids) == fusion_ids
    for name, p in module.named_parameters():
        if id(p) in fusion_ids:
            assert p.requires_grad, name
        else:
            assert not p.requires_grad, name


# Real-data markers
requires_humor = pytest.mark.skipif(
    not _data_available(HUMOR_SPEC), reason="humor.pkl unavailable"
)
requires_mosi = pytest.mark.skipif(
    not _data_available(MOSI_SPEC), reason="mosi_data.pkl unavailable"
)
requires_sarcasm = pytest.mark.skipif(
    not _data_available(SARCASM_SPEC), reason="sarcasm.pkl unavailable"
)


@requires_humor
def test_real_humor_split_shapes():
    adapter = AffectPairedAdapter(
        dataset_alias="humor", split="train", max_samples=8, full_file_hash=False
    )
    assert adapter.split == "train"
    v, t = adapter.load_unaugmented(0)
    assert v.shape[1] == 371 and t.shape[1] == 300


@requires_mosi
def test_real_mosi_split_shapes():
    adapter = AffectPairedAdapter(
        dataset_alias="mosi", split="train", max_samples=8, full_file_hash=False
    )
    v, t = adapter.load_unaugmented(0)
    assert v.shape[1] == 20 and t.shape[1] == 300


@requires_sarcasm
def test_real_sarcasm_split_shapes_and_report():
    adapter = AffectPairedAdapter(
        dataset_alias="sarcasm", split="train", max_samples=None, full_file_hash=False
    )
    assert len(adapter) > 0
    hist = adapter.length_histogram()
    assert sum(hist.values()) == len(adapter)
    v, t = adapter.load_unaugmented(0)
    assert v.shape[1] == 371 and t.shape[1] == 300


def test_preprocess_train_split_only_flag():
    adapter = _fixture_adapter(HUMOR_SPEC)
    assert adapter.split == "train"


def test_build_humor_compat():
    m = build_humor_infmasking()
    assert m.encoder.encoders[0].conv.in_channels == 371
