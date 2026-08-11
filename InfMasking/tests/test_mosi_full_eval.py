"""Unit and compatibility tests for ``evaluation.mosi_full_eval``."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from evaluation.mosi_full_eval import (
    RIDGE_ALPHAS,
    FeatureCache,
    aggregate_seed_results,
    compute_mosi_metrics,
    evaluate_cached,
    extract_feature_cache,
    fit_ridge_predict,
    parse_score_splits,
    run_infmasking_binary_probe,
    run_ridge_probe,
    select_ridge_alpha,
)


# ---------------------------------------------------------------------------
# 1. Perfect predictions
# ---------------------------------------------------------------------------


def test_perfect_predictions():
    y = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float64)
    m = compute_mosi_metrics(y, y.copy(), ridge_alpha=1.0, ridge_val_mae=0.0)
    assert m["mae"] == 0.0
    assert m["corr"] == pytest.approx(1.0)
    assert m["acc7"] == pytest.approx(1.0)
    assert m["acc2_nonzero"] == pytest.approx(1.0)
    assert m["f1_nonzero_weighted"] == pytest.approx(1.0)
    assert m["acc2_haszero"] == pytest.approx(1.0)
    assert m["f1_haszero_weighted"] == pytest.approx(1.0)
    assert m["n_test"] == 5
    assert m["n_zero"] == 1
    assert m["n_nonzero"] == 4


# ---------------------------------------------------------------------------
# 2. Acc-7 clipping at ±3
# ---------------------------------------------------------------------------


def test_acc7_clipping_extremes():
    y_true = np.array([-3.0, 3.0], dtype=np.float64)
    # Predictions beyond the clip range still map to ±3 after clip+rint.
    y_pred = np.array([-10.0, 10.0], dtype=np.float64)
    m = compute_mosi_metrics(y_true, y_pred, ridge_alpha=1.0, ridge_val_mae=0.0)
    assert m["acc7"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 3. NumPy ties-to-even at half-points
# ---------------------------------------------------------------------------


def test_acc7_ties_to_even():
    # np.rint uses bankers' rounding: 0.5 → 0, 1.5 → 2, -0.5 → 0, -1.5 → -2.
    assert np.rint(0.5) == 0.0
    assert np.rint(1.5) == 2.0
    assert np.rint(-0.5) == 0.0
    assert np.rint(-1.5) == -2.0

    y_true = np.array([0.5, 1.5, -0.5, -1.5], dtype=np.float64)
    y_pred = y_true.copy()
    m = compute_mosi_metrics(y_true, y_pred, ridge_alpha=1.0, ridge_val_mae=0.0)
    assert m["acc7"] == pytest.approx(1.0)

    # Mismatch if a different rounding convention were used (always-away-from-zero).
    y_pred_bad = np.array([1.0, 2.0, -1.0, -2.0], dtype=np.float64)
    m_bad = compute_mosi_metrics(y_true, y_pred_bad, ridge_alpha=1.0, ridge_val_mae=0.0)
    assert m_bad["acc7"] < 1.0


# ---------------------------------------------------------------------------
# 4–5. Zero handling: nonzero / Has0 / InfMasking; y_pred == 0
# ---------------------------------------------------------------------------


def test_zero_true_label_conventions():
    """y_true == 0: excluded from nonzero; Has0 → class 1; InfMasking → class 0."""
    y_true = np.array([0.0, 1.0, -1.0], dtype=np.float64)
    # Predictions: treat the zero example as non-positive (pred=0).
    y_pred = np.array([0.0, 1.0, -1.0], dtype=np.float64)
    m = compute_mosi_metrics(y_true, y_pred, ridge_alpha=1.0, ridge_val_mae=0.0)

    # Nonzero ignores the neutral: remaining two are perfect.
    assert m["acc2_nonzero"] == pytest.approx(1.0)
    assert m["n_zero"] == 1
    assert m["n_nonzero"] == 2

    # Has0: gold = [1, 1, 0] because 0 → positive side; pred = [1, 1, 0].
    assert m["acc2_haszero"] == pytest.approx(1.0)

    # InfMasking binary: gold = (y > 0) → [0, 1, 0] (neutral stays class 0).
    from evaluation.mosi_full_eval import _to_infmasking_binary

    assert list(_to_infmasking_binary(y_true).numpy()) == [0, 1, 0]


def test_y_pred_zero_under_both_conventions():
    """y_pred == 0 is negative under >0 and non-negative under >=0."""
    y_true = np.array([1.0, -1.0], dtype=np.float64)
    y_pred = np.array([0.0, 0.0], dtype=np.float64)
    m = compute_mosi_metrics(y_true, y_pred, ridge_alpha=1.0, ridge_val_mae=0.0)
    # nonzero: true=[1,0], pred=[0,0] → 1/2 accuracy
    assert m["acc2_nonzero"] == pytest.approx(0.5)
    # Has0: true=[1,0], pred=[1,1] → 1/2 accuracy
    assert m["acc2_haszero"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# 6. Weighted F1 with unequal frequencies; gold first
# ---------------------------------------------------------------------------


def test_weighted_f1_gold_first_unequal():
    # Unequal classes: 3 positive, 1 negative nonzero.
    y_true = np.array([2.0, 1.0, 0.5, -1.0], dtype=np.float64)
    # Predict all positive.
    y_pred = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    m = compute_mosi_metrics(y_true, y_pred, ridge_alpha=1.0, ridge_val_mae=0.0)

    true_nz = np.array([1, 1, 1, 0], dtype=np.int64)
    pred_nz = np.array([1, 1, 1, 1], dtype=np.int64)
    from sklearn.metrics import f1_score

    expected = f1_score(true_nz, pred_nz, labels=[0, 1], average="weighted", zero_division=0)
    swapped = f1_score(pred_nz, true_nz, labels=[0, 1], average="weighted", zero_division=0)
    assert m["f1_nonzero_weighted"] == pytest.approx(expected)
    assert expected != pytest.approx(swapped)  # order matters with unequal support
    assert m["acc2_nonzero"] == pytest.approx(0.75)


# ---------------------------------------------------------------------------
# 7. Constant predictions → corr = NaN
# ---------------------------------------------------------------------------


def test_constant_predictions_corr_nan():
    y_true = np.array([-1.0, 0.0, 1.0, 2.0], dtype=np.float64)
    y_pred = np.ones_like(y_true)
    with pytest.warns(RuntimeWarning, match="Zero variance"):
        m = compute_mosi_metrics(y_true, y_pred, ridge_alpha=1.0, ridge_val_mae=0.0)
    assert np.isnan(m["corr"])


# ---------------------------------------------------------------------------
# 8. No test data in hyperparameter search (ridge + InfMasking)
# ---------------------------------------------------------------------------


def test_ridge_alpha_search_never_sees_test():
    rng = np.random.default_rng(0)
    H_tr = rng.normal(size=(40, 4))
    y_tr = H_tr[:, 0] + rng.normal(scale=0.1, size=40)
    H_va = rng.normal(size=(20, 4))
    y_va = H_va[:, 0] + rng.normal(scale=0.1, size=20)
    H_te = rng.normal(size=(15, 4))
    # Poison test labels / features with NaNs — search must not touch them.
    y_te = np.full(15, np.nan)

    seen_shapes: List[Tuple[int, int]] = []

    from sklearn.pipeline import Pipeline as SkPipeline

    original_fit = SkPipeline.fit

    def tracking_fit(self, X, y=None, **kwargs):
        X = np.asarray(X)
        seen_shapes.append(X.shape)
        if not np.isfinite(X).all():
            raise AssertionError("non-finite features passed to ridge fit during search/refit")
        if y is not None and not np.isfinite(np.asarray(y)).all():
            raise AssertionError("non-finite labels passed to ridge fit")
        return original_fit(self, X, y, **kwargs)

    with patch.object(SkPipeline, "fit", tracking_fit):
        alpha, val_mae = select_ridge_alpha(H_tr, y_tr, H_va, y_va, alphas=RIDGE_ALPHAS[:5])
        y_pred = fit_ridge_predict(
            np.concatenate([H_tr, H_va]),
            np.concatenate([y_tr, y_va]),
            H_te,
            alpha,
        )

    assert np.isfinite(alpha)
    assert np.isfinite(val_mae)
    assert y_pred.shape == (15,)
    # Fits during search: train (40); never test (15) as fit X.
    for shape in seen_shapes:
        assert shape[0] != 15, f"test-sized batch used in fit: {seen_shapes}"


def test_infmasking_probe_passes_official_val_not_test_as_val():
    """evaluate_linear_probe must receive val features, not test, for cost search."""
    H_tr = torch.randn(30, 8)
    H_va = torch.randn(10, 8)
    H_te = torch.randn(12, 8)
    y_tr = torch.tensor([-1.0, 0.0, 1.0] * 10)
    y_va = torch.tensor([-2.0, 0.5, 1.5, -0.5, 0.0, 2.0, -1.0, 0.2, 1.0, -0.1])
    y_te = torch.tensor([1.0, -1.0] * 6)

    captured: Dict[str, Any] = {}

    def fake_eval(**kwargs):
        captured.update(kwargs)
        return {"acc1": 0.75, "acc5": 1.0, "roc_auc": 0.8}

    fake_clf = MagicMock()
    fake_clf.predict.return_value = torch.zeros(12, dtype=torch.long)

    with patch("evaluation.mosi_full_eval.evaluate_linear_probe", side_effect=fake_eval), patch(
        "evaluation.mosi_full_eval.train_linear_probe", return_value=fake_clf
    ):
        out = run_infmasking_binary_probe(H_tr, y_tr, H_va, y_va, H_te, y_te, device=torch.device("cpu"))

    assert captured["val_feats"].shape[0] == 10
    assert captured["test_feats"].shape[0] == 12
    assert captured["combine_trainval"] is True
    assert captured["use_sklearn"] is False
    assert captured["fastsearch"] is False
    assert captured["use_mean_accuracy"] is True
    assert out["infmasking_balanced_acc"] == pytest.approx(0.75)


# ---------------------------------------------------------------------------
# 9. Exactly one feature-extraction call per split
# ---------------------------------------------------------------------------


def test_exactly_one_extract_per_split():
    calls = {"n": 0, "by_loader": []}

    def extract_fn(loader):
        calls["n"] += 1
        calls["by_loader"].append(id(loader))
        n = len(loader.dataset) if hasattr(loader, "dataset") else 4
        # Fake loader length via a marker attribute.
        n = getattr(loader, "_fake_n", 4)
        H = torch.randn(n, 3)
        y = torch.linspace(-2, 2, n)
        return H, y

    class FakeLoader:
        def __init__(self, n):
            self._fake_n = n

    tr, va, te = FakeLoader(5), FakeLoader(3), FakeLoader(4)
    cache = extract_feature_cache(extract_fn, tr, va, te)
    assert cache.extract_counts == {"train": 1, "val": 1, "test": 1}
    assert calls["n"] == 3
    assert len(set(calls["by_loader"])) == 3


# ---------------------------------------------------------------------------
# 10. Deterministic repeated evaluation on cached features
# ---------------------------------------------------------------------------


def test_deterministic_repeated_cached_eval():
    rng = np.random.default_rng(1)
    H_tr = torch.tensor(rng.normal(size=(40, 6)), dtype=torch.float32)
    H_va = torch.tensor(rng.normal(size=(20, 6)), dtype=torch.float32)
    H_te = torch.tensor(rng.normal(size=(15, 6)), dtype=torch.float32)
    w = rng.normal(size=(6,))
    y_tr = H_tr.numpy() @ w
    y_va = H_va.numpy() @ w
    y_te = H_te.numpy() @ w
    cache = FeatureCache(
        H_train=H_tr, y_train=y_tr, H_val=H_va, y_val=y_va, H_test=H_te, y_test=y_te
    )

    # Stub InfMasking branch for speed / determinism of this unit test.
    def inf_stub(*args, score_split="test", **kwargs):
        n = 20 if score_split == "val" else 15
        return {
            "infmasking_balanced_acc": 0.6,
            "infmasking_plain_acc": 0.7,
            "infmasking_recall_positive": 0.5,
            "infmasking_recall_nonpositive": 0.7,
            "infmasking_confusion_matrix": [[1, 0], [0, 1]],
            "infmasking_y_pred": np.zeros(n, dtype=np.int64),
            "scored_split": score_split,
        }

    with patch("evaluation.mosi_full_eval.run_infmasking_binary_probe", side_effect=inf_stub):
        r1 = evaluate_cached(cache, method="toy", seed=0, device=torch.device("cpu"))
        r2 = evaluate_cached(cache, method="toy", seed=0, device=torch.device("cpu"))

    for key in (
        "mae",
        "corr",
        "acc7",
        "acc2_nonzero",
        "f1_nonzero_weighted",
        "acc2_haszero",
        "f1_haszero_weighted",
        "ridge_alpha",
    ):
        assert r1[key] == pytest.approx(r2[key], nan_ok=True)
    np.testing.assert_allclose(r1["_y_pred_ridge"], r2["_y_pred_ridge"])


# ---------------------------------------------------------------------------
# Aggregate helpers
# ---------------------------------------------------------------------------


def test_aggregate_single_seed_std_null():
    row = {k: 0.5 for k in (
        "mae", "corr", "acc7", "acc2_nonzero", "f1_nonzero_weighted",
        "acc2_haszero", "f1_haszero_weighted", "infmasking_balanced_acc",
        "infmasking_plain_acc",
    )}
    row.update({"method": "m", "seed": 42})
    agg = aggregate_seed_results([row])
    assert agg["mae"]["std"] is None
    assert agg["mae"]["mean"] == pytest.approx(0.5)


def test_aggregate_multi_seed_sample_std():
    rows = []
    for seed, mae in ((42, 0.8), (43, 1.0)):
        row = {k: 0.5 for k in (
            "mae", "corr", "acc7", "acc2_nonzero", "f1_nonzero_weighted",
            "acc2_haszero", "f1_haszero_weighted", "infmasking_balanced_acc",
            "infmasking_plain_acc",
        )}
        row["mae"] = mae
        row["method"] = "m"
        row["seed"] = seed
        rows.append(row)
    agg = aggregate_seed_results(rows)
    assert agg["mae"]["mean"] == pytest.approx(0.9)
    assert agg["mae"]["std"] == pytest.approx(np.std([0.8, 1.0], ddof=1))


# ---------------------------------------------------------------------------
# 11. Compatibility: InfMasking balanced acc == repository acc1
# ---------------------------------------------------------------------------


def _default_infmasking_ckpt() -> Path:
    return Path(
        "/home/janerik/runs/infmasking_multibench_affective_baseline_masked_pad/"
        "InfMasking/mosi/seed_42/logs/version_4/checkpoints/epoch=42-acc1=0.7032.ckpt"
    )


@pytest.mark.slow
def test_infmasking_balanced_acc_matches_repository_acc1():
    """On a real InfMasking MOSI checkpoint, new score == existing ``acc1``."""
    ckpt = _default_infmasking_ckpt()
    if not ckpt.is_file():
        pytest.skip(f"InfMasking checkpoint not found: {ckpt}")

    from evaluation.linear_probe import evaluate_linear_probe
    from evaluation.mosi_full_eval import (
        build_mosi_adapters,
        build_mosi_loaders,
        extract_feature_cache,
        load_representation_module,
        run_infmasking_binary_probe,
        _to_infmasking_binary,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    module = load_representation_module(stage1_checkpoint=ckpt, device=device)
    adapters = build_mosi_adapters()
    loaders = build_mosi_loaders(adapters, batch_size=32, seed=42)

    def extract_fn(loader):
        with torch.inference_mode():
            return module.extract_features(loader)

    cache = extract_feature_cache(
        extract_fn, loaders["train"], loaders["val"], loaders["test"]
    )
    new = run_infmasking_binary_probe(
        cache.H_train,
        cache.y_train,
        cache.H_val,
        cache.y_val,
        cache.H_test,
        cache.y_test,
        device=device,
    )

    # Direct repository call (same tensors / settings).
    tr_x = cache.H_train.to(device)
    va_x = cache.H_val.to(device)
    te_x = cache.H_test.to(device)
    tr_y = _to_infmasking_binary(cache.y_train).to(device)
    va_y = _to_infmasking_binary(cache.y_val).to(device)
    te_y = _to_infmasking_binary(cache.y_test).to(device)
    ref = evaluate_linear_probe(
        train_feats=tr_x,
        train_labels=tr_y,
        test_feats=te_x,
        test_labels=te_y,
        val_feats=va_x,
        val_labels=va_y,
        use_mean_accuracy=True,
        use_sklearn=False,
        fastsearch=False,
        max_iter=100,
        combine_trainval=True,
        logging_level="WARNING",
    )
    assert new["infmasking_balanced_acc"] == pytest.approx(float(ref["acc1"]), abs=1e-6)


def test_continuous_label_assertion_rejects_binary():
    from evaluation.mosi_full_eval import _assert_continuous_labels

    with pytest.raises(AssertionError, match="binary"):
        _assert_continuous_labels(np.array([0.0, 1.0, 0.0, 1.0]), "train")


def test_parse_score_splits():
    assert parse_score_splits("test") == ("test",)
    assert parse_score_splits("val") == ("val",)
    assert parse_score_splits("both") == ("val", "test")
    assert parse_score_splits("val,test") == ("val", "test")


def test_ridge_val_scoring_does_not_use_test_or_official_val_for_fit():
    """Val protocol: alpha from train holdout; fit on train only; score val."""
    rng = np.random.default_rng(0)
    H_tr = rng.normal(size=(50, 4))
    y_tr = H_tr[:, 0]
    H_va = rng.normal(size=(20, 4))
    y_va = H_va[:, 0]
    H_te = np.full((10, 4), np.nan)  # poison test
    y_te = np.full(10, np.nan)

    from sklearn.pipeline import Pipeline as SkPipeline

    original_fit = SkPipeline.fit
    fit_sizes = []

    def tracking_fit(self, X, y=None, **kwargs):
        X = np.asarray(X)
        fit_sizes.append(X.shape[0])
        assert np.isfinite(X).all()
        assert y is None or np.isfinite(np.asarray(y)).all()
        return original_fit(self, X, y, **kwargs)

    with patch.object(SkPipeline, "fit", tracking_fit):
        metrics, pred = run_ridge_probe(
            H_tr, y_tr, H_va, y_va, H_va, y_va, score_split="val", alphas=RIDGE_ALPHAS[:4]
        )

    assert metrics["scored_split"] == "val"
    assert pred.shape == (20,)
    # Fits are on train subsets / full train (50), never test (10) or val (20) alone as fit set
    # after selection (final fit is full train=50). Selection fits are < 50.
    assert 50 in fit_sizes
    assert 10 not in fit_sizes


def test_evaluate_cached_both_splits():
    rng = np.random.default_rng(2)
    H_tr = torch.tensor(rng.normal(size=(40, 5)), dtype=torch.float32)
    H_va = torch.tensor(rng.normal(size=(15, 5)), dtype=torch.float32)
    H_te = torch.tensor(rng.normal(size=(12, 5)), dtype=torch.float32)
    w = rng.normal(size=(5,))
    cache = FeatureCache(
        H_train=H_tr,
        y_train=H_tr.numpy() @ w,
        H_val=H_va,
        y_val=H_va.numpy() @ w,
        H_test=H_te,
        y_test=H_te.numpy() @ w,
    )
    inf_stub = {
        "infmasking_balanced_acc": 0.55,
        "infmasking_plain_acc": 0.6,
        "infmasking_recall_positive": 0.5,
        "infmasking_recall_nonpositive": 0.6,
        "infmasking_confusion_matrix": [[1, 0], [0, 1]],
        "infmasking_y_pred": np.zeros(12, dtype=np.int64),
        "scored_split": "test",
    }

    def fake_inf(*args, score_split="test", **kwargs):
        out = dict(inf_stub)
        out["scored_split"] = score_split
        n = 15 if score_split == "val" else 12
        out["infmasking_y_pred"] = np.zeros(n, dtype=np.int64)
        out["infmasking_balanced_acc"] = 0.7 if score_split == "val" else 0.55
        return out

    with patch("evaluation.mosi_full_eval.run_infmasking_binary_probe", side_effect=fake_inf):
        row = evaluate_cached(
            cache, method="toy", seed=0, device=torch.device("cpu"), score_splits="both"
        )

    assert row["score_splits"] == ["val", "test"]
    assert "val" in row["by_split"] and "test" in row["by_split"]
    assert row["scored_split"] == "test"  # primary prefers test
    assert row["by_split"]["val"]["infmasking_balanced_acc"] == pytest.approx(0.7)
    assert "mae_val" in row and "mae_test" in row


def test_multibench_stage1_probe_calls_linear_probing_callback():
    """Stage-one path must call LinearProbingCallback, not a rewritten probe."""
    from evaluation.mosi_full_eval import run_multibench_stage1_probe

    module = MagicMock()
    module.training = False
    module.eval = MagicMock()
    module.train = MagicMock()

    calls = {"val": 0, "test": 0}

    class FakeCB:
        def __init__(self, *args, **kwargs):
            self.kwargs = kwargs
            assert kwargs.get("use_sklearn") is False
            assert kwargs.get("fastsearch") is False
            assert kwargs.get("max_iter") == 100

        def val_linear_probing(self, trainer, pl_module, log=True):
            calls["val"] += 1
            pl_module.log_dict({"acc1": 0.7032, "acc5": 1.0, "roc_auc": 0.8})

        def linear_probing(self, trainer, pl_module, log=True):
            calls["test"] += 1
            pl_module.log_dict({"acc1": 0.6910, "acc5": 1.0, "roc_auc": 0.79})

    fake_dm = MagicMock()
    with patch("dataset.multibench.MultiBenchDataModule", return_value=fake_dm) as dm_cls, patch(
        "evaluation.linear_probe.LinearProbingCallback", FakeCB
    ):
        out = run_multibench_stage1_probe(module, batch_size=64, seed=42)

    dm_cls.assert_called_once()
    kwargs = dm_cls.call_args.kwargs
    assert kwargs["dataset"] == "mosi"
    assert kwargs["model"] == "Sup"
    assert kwargs["task"] == "classification"
    assert kwargs["batch_size"] == 64
    assert calls == {"val": 1, "test": 1}
    assert out["multibench_val_acc1"] == pytest.approx(0.7032)
    assert out["multibench_test_acc1"] == pytest.approx(0.6910)
    assert "LinearProbingCallback" in out["multibench_path"]
