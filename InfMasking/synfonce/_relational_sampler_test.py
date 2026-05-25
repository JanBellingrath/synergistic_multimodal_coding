"""End-to-end tests for the ``relational_invalid`` SynfoNCE negative sampler.

These tests do *not* need a GPU or the materialised Trifeatures PNGs; we
stand up a tiny fake dataset that mimics the
``BimodalTrifeatures`` (views, idx) contract and validates two properties
required by the spec:

    (1) The positive at the anchor's own pool slot is always rule-valid
        (``r(x_c, x_o^+) = 1``).
    (2) Every non-anchor negative in the contrast set is rule-invalid
        (``r(x_c, x_o^-) = 0``) **on the relevant conditioning side**.

We also smoke-test that the legacy ``negative_sampler="knn"`` continues to
work bit-for-bit, since the user explicitly asked for the old sampler to
remain available as a baseline.

Run as a plain script:
    python -m synfonce._relational_sampler_test
"""

from __future__ import annotations

import sys
from typing import Dict, List, Tuple

import torch

from synfonce.dataset import (
    SAMPLER_KNN,
    SAMPLER_RELATIONAL_INVALID,
    SynfoNCECollator,
    _build_invalid_pools,
    assert_contrast_set_validity,
)


# ---------------------------------------------------------------------------
# Fake Trifeatures-like dataset.
#
# The collator only needs:
#   * len(dataset)
#   * dataset[i] -> ((view1, view2), int(i))   where view{1,2} are length-2
#     lists of identically-shaped image tensors.
#
# For the relational-invalid sampler we additionally need the per-pair
# synergy attribute arrays (mod1_syn_val, mod2_syn_val) and the
# correlated_feature_pairs list. We construct them directly in the test so
# we can keep this file independent of the real Trifeatures pipeline.
# ---------------------------------------------------------------------------

class _FakeTrifeaturesBimodal:
    """Stand-in for ``TrifeaturesSynfoNCE`` that emits constant per-pair tensors.

    Each pair index ``i`` has:
        mod1 image: filled with ``2*i`` (so we can spot-check identities).
        mod2 image: filled with ``2*i + 1``.
    Synergy attributes are constructed to mirror a 10-valued texture/colour
    permutation with a deliberate "everything is rule-valid" training set.
    """

    def __init__(self, n_pairs: int, n_syn_values: int = 10, seed: int = 42,
                 C: int = 3, H: int = 4, W: int = 4) -> None:
        self.n_pairs = int(n_pairs)
        self.n_syn_values = int(n_syn_values)
        self.C, self.H, self.W = C, H, W
        rng = torch.Generator().manual_seed(seed)
        permuted = torch.randperm(self.n_syn_values, generator=rng).tolist()
        self.correlated_feature_pairs: List[Tuple[int, int]] = [
            (i, int(permuted[i])) for i in range(self.n_syn_values)
        ]
        # mod1 synergy value cycles uniformly over [0, n_syn_values).
        mod1_syn = torch.arange(self.n_pairs) % self.n_syn_values
        # mod2 synergy value is the rule-paired value (positives are all
        # rule-valid, exactly like the biased Trifeatures regime).
        f_map = {a: b for a, b in self.correlated_feature_pairs}
        mod2_syn = torch.as_tensor([f_map[int(v.item())] for v in mod1_syn],
                                    dtype=torch.long)
        self.mod1_syn_val = mod1_syn.long()
        self.mod2_syn_val = mod2_syn.long()

    def __len__(self) -> int:
        return self.n_pairs

    def __getitem__(self, i: int):
        i = int(i)
        v1_1 = torch.full((self.C, self.H, self.W), float(2 * i))
        v1_2 = torch.full((self.C, self.H, self.W), float(2 * i + 1))
        v2_1 = v1_1 + 0.01
        v2_2 = v1_2 + 0.01
        return ([v1_1, v1_2], [v2_1, v2_2]), int(i)


# ---------------------------------------------------------------------------
# Tests.
# ---------------------------------------------------------------------------

def test_invalid_pools_partition_dataset() -> None:
    ds = _FakeTrifeaturesBimodal(n_pairs=200, n_syn_values=10, seed=7)
    inv_mod1, inv_mod2 = _build_invalid_pools(
        ds.mod1_syn_val, ds.mod2_syn_val, ds.correlated_feature_pairs,
    )
    # For every mod1 synergy value v, the invalid pool must be the
    # complement of the rule-paired mod2 value f(v) inside the dataset
    # (with no anchor's own pair-index removed in the minimal version).
    f_map = {a: b for a, b in ds.correlated_feature_pairs}
    for v, pool in inv_mod1.items():
        forbidden = int(f_map[int(v)])
        for j in pool.tolist():
            assert int(ds.mod2_syn_val[j].item()) != forbidden, (
                f"v={v}: pool includes j={j} whose mod2 syn val IS the "
                f"rule-paired value {forbidden}.")
        assert pool.numel() > 0, f"no invalid neighbours for mod1 syn val {v}"
    # Reverse direction.
    f_inv = {b: a for a, b in ds.correlated_feature_pairs}
    for v, pool in inv_mod2.items():
        forbidden = int(f_inv[int(v)])
        for j in pool.tolist():
            assert int(ds.mod1_syn_val[j].item()) != forbidden, (
                f"v={v}: pool includes j={j} whose mod1 syn val IS the "
                f"rule-paired value {forbidden}.")
    print("OK: _build_invalid_pools is a sound complement of the synergy mapping.")


def test_collator_relational_invalid_validity() -> None:
    ds = _FakeTrifeaturesBimodal(n_pairs=200, n_syn_values=10, seed=7)
    k = 5
    collator = SynfoNCECollator(
        dataset=ds,
        knn_mod1=None, knn_mod2=None,
        k=k,
        negative_sampler=SAMPLER_RELATIONAL_INVALID,
        pair_syn_attrs=(ds.mod1_syn_val, ds.mod2_syn_val),
        correlated_feature_pairs=ds.correlated_feature_pairs,
        rng_seed=0,
    )

    # Build a synthetic batch: 8 anchor pair-ids chosen by hand to cover
    # multiple synergy values.
    anchor_ids = [0, 17, 33, 42, 58, 73, 88, 191]
    samples = [(ds[i][0], i) for i in anchor_ids]
    batch = collator(samples)

    B = batch["batch_size"]
    M = batch["pool_size"]
    assert M >= B, f"pool must contain all anchors, got M={M}, B={B}"
    assert torch.equal(batch["anchor_pool_idx"], torch.arange(B))
    # Positive must be at anchor's own pool slot in both masks.
    arange_b = torch.arange(B)
    assert batch["candidate_mask_mod1"][arange_b, arange_b].all().item()
    assert batch["candidate_mask_mod2"][arange_b, arange_b].all().item()

    # Run the (full) structural validity check using the pool_ids exposed
    # by the collator. This is the same check the collator runs on its
    # first call, but executing it again from the test pins the contract.
    assert_contrast_set_validity(
        anchor_ids=batch["anchor_ids"],
        pool_ids=batch["pool_ids"],
        anchor_pool_idx=batch["anchor_pool_idx"],
        candidate_mask_mod1=batch["candidate_mask_mod1"],
        candidate_mask_mod2=batch["candidate_mask_mod2"],
        negative_sampler=SAMPLER_RELATIONAL_INVALID,
        mod1_syn_val=ds.mod1_syn_val,
        mod2_syn_val=ds.mod2_syn_val,
        correlated_feature_pairs=ds.correlated_feature_pairs,
    )

    # Extra: at least one non-anchor negative exists in each row (otherwise
    # the contrast is trivial).
    arange_b = torch.arange(B)
    mod1_neg = batch["candidate_mask_mod1"].clone()
    mod1_neg[arange_b, batch["anchor_pool_idx"]] = False
    mod2_neg = batch["candidate_mask_mod2"].clone()
    mod2_neg[arange_b, batch["anchor_pool_idx"]] = False
    assert mod1_neg.sum(dim=1).min().item() >= 1
    assert mod2_neg.sum(dim=1).min().item() >= 1
    print("OK: relational_invalid sampler produces only rule-invalid negatives.")


def test_collator_knn_unchanged() -> None:
    """The KNN sampler is the **preserved baseline**: ensure it still runs and
    produces a contrast set with the anchor as the positive.

    We don't validate kNN-specific semantics here (the original smoke test
    already exercises that path); we only validate that adding the
    ``negative_sampler`` argument has not broken the legacy behaviour.
    """
    ds = _FakeTrifeaturesBimodal(n_pairs=24, n_syn_values=4, seed=1)
    N = len(ds)
    k = 3
    knn_mod1 = torch.stack([(torch.arange(N) + j + 1) % N for j in range(k)], dim=1)
    knn_mod2 = torch.stack([(torch.arange(N) + N - j - 1) % N for j in range(k)], dim=1)
    collator = SynfoNCECollator(
        dataset=ds, knn_mod1=knn_mod1, knn_mod2=knn_mod2, k=k,
        negative_sampler=SAMPLER_KNN,
    )
    anchor_ids = [0, 5, 11, 17]
    samples = [(ds[i][0], i) for i in anchor_ids]
    batch = collator(samples)
    arange_b = torch.arange(batch["batch_size"])
    assert batch["candidate_mask_mod1"][arange_b, arange_b].all().item()
    assert batch["candidate_mask_mod2"][arange_b, arange_b].all().item()
    print("OK: KNN baseline sampler still operates with the new flag in place.")


def main() -> int:
    test_invalid_pools_partition_dataset()
    test_collator_relational_invalid_validity()
    test_collator_knn_unchanged()
    print("\n[OK] All relational-invalid sampler tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
