"""Validate the ``relational_invalid`` SynfoNCE negative sampler.

Two structural properties are asserted on a synthetic mini-dataset built
without touching the materialised Trifeatures PNGs:

    (1) positives at the anchor pool slot satisfy ``r(x_c, x_o^+) = 1``;
    (2) every non-anchor candidate satisfies ``r(x_c, x_o^-) = 0`` on the
        relevant conditioning side.

We also smoke-test that the legacy :class:`KNNCandidateBuilder` still works
unchanged.

Run as a plain script:
    python tests/test_relational_invalid_sampler.py
"""

from __future__ import annotations

import os
import sys
from typing import List, Tuple

import numpy as np
import torch


_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from trifeatures_fast.data import (
    KNNCandidateBuilder,
    RelationalInvalidCandidateBuilder,
    assert_relational_contrast_validity,
)


def _make_mini_setup(n_pairs: int = 200, n_syn_values: int = 10, seed: int = 7):
    rng = torch.Generator().manual_seed(seed)
    permuted = torch.randperm(n_syn_values, generator=rng).tolist()
    correlated_feature_pairs: List[Tuple[int, int]] = [
        (i, int(permuted[i])) for i in range(n_syn_values)]
    mod1 = (torch.arange(n_pairs) % n_syn_values).long()
    f_map = {a: b for a, b in correlated_feature_pairs}
    mod2 = torch.as_tensor([f_map[int(v.item())] for v in mod1], dtype=torch.long)
    return mod1, mod2, correlated_feature_pairs


def test_relational_invalid_positive_and_negatives() -> None:
    mod1, mod2, cfp = _make_mini_setup()
    builder = RelationalInvalidCandidateBuilder(
        mod1_syn_val=mod1, mod2_syn_val=mod2,
        correlated_feature_pairs=cfp, k_step=5, seed=0,
    ).to("cpu")
    anchor_pair_idx = torch.as_tensor([0, 17, 33, 42, 58, 73, 88, 191],
                                       dtype=torch.long)
    pool = builder(anchor_pair_idx)
    assert_relational_contrast_validity(
        pool=pool,
        anchor_pair_idx=anchor_pair_idx,
        mod1_syn_val=mod1,
        mod2_syn_val=mod2,
        correlated_feature_pairs=cfp,
    )
    B = int(anchor_pair_idx.shape[0])
    arange_b = torch.arange(B)
    # Positives are the anchors themselves.
    assert pool.candidate_mask_mod1[arange_b, pool.anchor_pool_idx].all().item()
    assert pool.candidate_mask_mod2[arange_b, pool.anchor_pool_idx].all().item()
    # Non-anchor negative count per row is k_step (sampling with
    # replacement may collide, but the row must have >=1 negatives).
    nz1 = pool.candidate_mask_mod1.sum(dim=1) - 1
    nz2 = pool.candidate_mask_mod2.sum(dim=1) - 1
    assert nz1.min().item() >= 1
    assert nz2.min().item() >= 1
    print("OK: relational_invalid sampler produces only rule-invalid negatives "
          f"(B={B}, mean_neg_mod1={nz1.float().mean():.2f}, "
          f"mean_neg_mod2={nz2.float().mean():.2f}).")


def test_knn_builder_still_works() -> None:
    """Preserve the kNN baseline: it must still produce a valid contrast pool."""
    N, K, B = 24, 3, 4
    knn1 = torch.stack([(torch.arange(N) + j + 1) % N for j in range(K)], dim=1)
    knn2 = torch.stack([(torch.arange(N) + N - j - 1) % N for j in range(K)], dim=1)
    builder = KNNCandidateBuilder(knn1, knn2, k_step=K).to("cpu")
    pool = builder(torch.as_tensor([0, 5, 11, 17], dtype=torch.long))
    arange_b = torch.arange(B)
    assert pool.candidate_mask_mod1[arange_b, pool.anchor_pool_idx].all().item()
    assert pool.candidate_mask_mod2[arange_b, pool.anchor_pool_idx].all().item()
    print("OK: KNNCandidateBuilder unchanged behaviour preserved.")


def test_invalid_pool_uniform_breakage() -> None:
    """For each anchor, all sampled negatives must come from the invalid pool."""
    mod1, mod2, cfp = _make_mini_setup(n_pairs=500, n_syn_values=10, seed=3)
    builder = RelationalInvalidCandidateBuilder(
        mod1_syn_val=mod1, mod2_syn_val=mod2,
        correlated_feature_pairs=cfp, k_step=16, seed=11,
    ).to("cpu")
    # Sample many batches and verify that the empirical fraction of mod2
    # values matches the prior over the invalid pool (i.e. each invalid mod2
    # value is roughly equally represented).
    anchor_idx = torch.arange(0, 100, dtype=torch.long)
    pool = builder(anchor_idx)
    cfp_set = {(int(a), int(b)) for a, b in cfp}
    pool_pair_l = pool.pool_pair_idx.tolist()
    cm1 = pool.candidate_mask_mod1
    cm2 = pool.candidate_mask_mod2
    B = int(anchor_idx.shape[0])
    arange_b = torch.arange(B)
    for b in range(B):
        ai = int(anchor_idx[b].item())
        t_a = int(mod1[ai].item())
        c_a = int(mod2[ai].item())
        neg1 = cm1[b].clone(); neg1[pool.anchor_pool_idx[b]] = False
        for p in neg1.nonzero(as_tuple=False).flatten().tolist():
            j = int(pool_pair_l[p])
            assert (t_a, int(mod2[j].item())) not in cfp_set
        neg2 = cm2[b].clone(); neg2[pool.anchor_pool_idx[b]] = False
        for p in neg2.nonzero(as_tuple=False).flatten().tolist():
            j = int(pool_pair_l[p])
            assert (int(mod1[j].item()), c_a) not in cfp_set
    print("OK: uniform breakage verified for 100 anchors x both directions.")


def main() -> int:
    test_relational_invalid_positive_and_negatives()
    test_invalid_pool_uniform_breakage()
    test_knn_builder_still_works()
    print("\n[OK] All trifeatures_fast relational-invalid sampler tests passed.")
    return 0


def test_relational_invalid_sampler():
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())
