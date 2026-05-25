"""Validate the ``synthetic_relational`` SynfoNCE negative sampler.

Structural properties asserted on a synthetic dataset:

  1. Positives at the anchor pool slot are byte-identical to the anchor.
  2. mod1-cond candidates: mod1 image index == anchor's; mod2 marginals
     (shape, ``synergy_attr[0]``) match the anchor; mod2 ``synergy_attr[1]``
     != ``f(t1_a)`` (relation broken).
  3. mod2-cond candidates: symmetric.
  4. **Balance**: aggregated across anchors with a given mod1-texture ``t``,
     the negative-side colors are exactly ``{c : c != f(t)}`` (each color
     used once per anchor, all 9 non-positive colors present).

Run as:
    python tests/test_synthetic_relational_sampler.py
"""

from __future__ import annotations

import os
import sys
from collections import defaultdict
from typing import List, Tuple

import numpy as np
import torch


_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from trifeatures_fast.data import (  # noqa: E402
    ATTR_TO_ID,
    BASE_COLORS,
    BASE_SHAPES,
    BASE_TEXTURES,
    SyntheticRelationalCandidateBuilder,
    assert_synthetic_relational_validity,
    build_image_attr_index,
    labels_from_filenames,
)


def _make_synthetic_dataset(
    num_per_combination: int = 3, seed: int = 7,
) -> Tuple[List[str], np.ndarray, List[Tuple[int, int]]]:
    """Build a synthetic Trifeatures-like filename list covering all
    (shape, color, texture) tuples ``num_per_combination`` times each, plus a
    random ``correlated_feature_pairs`` mapping for synergy=(texture, color).
    """
    rng = np.random.default_rng(seed)
    names: List[str] = []
    for s in BASE_SHAPES:
        for c in BASE_COLORS:
            for t in BASE_TEXTURES:
                for k in range(num_per_combination):
                    names.append(f"{s}_{t}_{c}_{k}.png")
    # Random permutation of color values for the synergy mapping
    # ``f: texture -> color``.
    permuted = rng.permutation(len(BASE_COLORS))
    cfp = [(int(t), int(c)) for t, c in zip(range(len(BASE_TEXTURES)), permuted)]
    return names, labels_from_filenames(names), cfp


def _make_idx_pairs_biased(
    img_attrs: np.ndarray, cfp: List[Tuple[int, int]], n_pairs: int,
    seed: int = 11,
) -> torch.Tensor:
    """Construct biased bimodal pairs: same shape, ``(t1, c2) in cfp``."""
    f_map = {a: b for a, b in cfp}
    rng = np.random.default_rng(seed)
    # Group images by attributes.
    by_attr: dict = defaultdict(list)
    for i in range(img_attrs.shape[0]):
        by_attr[(int(img_attrs[i, 0]),
                 int(img_attrs[i, 1]),
                 int(img_attrs[i, 2]))].append(i)
    # Sample n_pairs pairs.
    shapes = sorted({int(v[0]) for v in by_attr.keys()})
    textures = sorted({int(v[2]) for v in by_attr.keys()})
    colors = sorted({int(v[1]) for v in by_attr.keys()})
    pairs: List[Tuple[int, int]] = []
    while len(pairs) < n_pairs:
        s = int(rng.choice(shapes))
        t1 = int(rng.choice(textures))
        c1 = int(rng.choice(colors))  # arbitrary mod1 color
        t2 = int(rng.choice(textures))
        c2 = f_map[t1]                 # synergy-correlated mod2 color
        mod1_pool = by_attr.get((s, c1, t1), [])
        mod2_pool = by_attr.get((s, c2, t2), [])
        if not mod1_pool or not mod2_pool:
            continue
        i = int(rng.choice(mod1_pool))
        j = int(rng.choice(mod2_pool))
        pairs.append((i, j))
    return torch.as_tensor(pairs, dtype=torch.long)


def test_synthetic_relational_validity() -> None:
    names, img_attrs, cfp = _make_synthetic_dataset()
    idx_pairs = _make_idx_pairs_biased(img_attrs, cfp, n_pairs=300)
    builder = SyntheticRelationalCandidateBuilder(
        name_images=names,
        idx_pairs=idx_pairs,
        correlated_feature_pairs=cfp,
        synergy_attr=("texture", "color"),
        share_attr="shape",
        directions="both",
        seed=0,
    ).to("cpu")
    anchor_pair_idx = torch.as_tensor(
        [0, 5, 17, 33, 42, 58, 73, 88, 191, 250], dtype=torch.long)
    pool = builder(anchor_pair_idx)
    # Structural validity.
    assert_synthetic_relational_validity(
        pool=pool,
        anchor_pair_idx=anchor_pair_idx,
        img_attrs=img_attrs,
        correlated_feature_pairs=cfp,
        idx_pairs=idx_pairs,
        synergy_attr=("texture", "color"),
        share_attr="shape",
    )
    # Each anchor has (n_colors - 1) + (n_textures - 1) = 18 negatives.
    B = int(anchor_pair_idx.shape[0])
    M = int(pool.candidate_mask_mod1.shape[1])
    expected_M = B + B * (len(BASE_COLORS) - 1) + B * (len(BASE_TEXTURES) - 1)
    assert M == expected_M, (
        f"M={M} != expected {expected_M} for both-directions builder.")
    # Mask row sums: 1 anchor + 9 (n_vals - 1) negatives per direction.
    cm1_sums = pool.candidate_mask_mod1.sum(dim=1).tolist()
    cm2_sums = pool.candidate_mask_mod2.sum(dim=1).tolist()
    assert all(s == len(BASE_COLORS) for s in cm1_sums), cm1_sums
    assert all(s == len(BASE_TEXTURES) for s in cm2_sums), cm2_sums


def test_balance_across_anchors() -> None:
    """For each mod1-texture ``t``, mod1-cond negative colors cover
    exactly ``{c : c != f(t)}`` (each color appears 9 times as
    negative-color across the 10 textures it doesn't correspond to)."""
    names, img_attrs, cfp = _make_synthetic_dataset()
    f_map = {a: b for a, b in cfp}
    idx_pairs = _make_idx_pairs_biased(img_attrs, cfp, n_pairs=200)
    builder = SyntheticRelationalCandidateBuilder(
        name_images=names, idx_pairs=idx_pairs,
        correlated_feature_pairs=cfp,
        directions="mod1", seed=1,
    ).to("cpu")
    # Pick one anchor per mod1-texture so every t is represented.
    mod1_pair_t = idx_pairs[:, 0].numpy()
    chosen_per_t: dict = {}
    for i in range(idx_pairs.shape[0]):
        t_i = int(img_attrs[mod1_pair_t[i], ATTR_TO_ID["texture"]])
        if t_i not in chosen_per_t:
            chosen_per_t[t_i] = i
        if len(chosen_per_t) == len(BASE_TEXTURES):
            break
    assert len(chosen_per_t) == len(BASE_TEXTURES), (
        f"only {len(chosen_per_t)} textures represented; "
        f"increase n_pairs or seed.")
    anchor_pair_idx = torch.as_tensor(
        [chosen_per_t[t] for t in range(len(BASE_TEXTURES))],
        dtype=torch.long,
    )
    pool = builder(anchor_pair_idx)
    pmi2 = pool.pool_image_idx_mod2.cpu().tolist()
    cm1 = pool.candidate_mask_mod1.cpu()
    apool = pool.anchor_pool_idx.cpu().tolist()

    # Per anchor: colors of its mod1-cond negatives, sorted.
    for b, t_a in enumerate(range(len(BASE_TEXTURES))):
        ap = apool[b]
        cols = []
        for p in cm1[b].nonzero(as_tuple=False).flatten().tolist():
            if p == ap:
                continue
            c_p = int(img_attrs[pmi2[p], ATTR_TO_ID["color"]])
            cols.append(c_p)
        expected = sorted({c for c in range(len(BASE_COLORS)) if c != f_map[t_a]})
        assert sorted(cols) == expected, (
            f"texture t={t_a}: neg colors {sorted(cols)} != expected {expected}")

    # Aggregate: across all 10 anchors, each color appears exactly 9 times
    # as a negative (it's negative for 9 textures, positive for 1).
    color_neg_counts = defaultdict(int)
    for b in range(len(BASE_TEXTURES)):
        ap = apool[b]
        for p in cm1[b].nonzero(as_tuple=False).flatten().tolist():
            if p == ap:
                continue
            c_p = int(img_attrs[pmi2[p], ATTR_TO_ID["color"]])
            color_neg_counts[c_p] += 1
    assert all(v == len(BASE_TEXTURES) - 1 for v in color_neg_counts.values()), (
        f"color negative counts are not balanced: {dict(color_neg_counts)}")
    # Total negative occurrences == 10 * 9 = 90.
    assert sum(color_neg_counts.values()) == len(BASE_TEXTURES) * (len(BASE_COLORS) - 1)


def test_pool_image_indices_are_dense() -> None:
    """Anchor's mod1 should appear at the anchor slot AND once at each of
    its mod1-cond negative slots. Same logic for mod2 in mod2-cond."""
    names, img_attrs, cfp = _make_synthetic_dataset()
    idx_pairs = _make_idx_pairs_biased(img_attrs, cfp, n_pairs=200)
    builder = SyntheticRelationalCandidateBuilder(
        name_images=names, idx_pairs=idx_pairs,
        correlated_feature_pairs=cfp, directions="both", seed=2,
    ).to("cpu")
    anchor_pair_idx = torch.as_tensor([0, 1, 2, 3], dtype=torch.long)
    pool = builder(anchor_pair_idx)
    pmi1 = pool.pool_image_idx_mod1.cpu().tolist()
    pmi2 = pool.pool_image_idx_mod2.cpu().tolist()
    B = 4
    n_mod1_neg = len(BASE_COLORS) - 1
    n_mod2_neg = len(BASE_TEXTURES) - 1
    for b in range(B):
        anchor_mod1_idx = int(idx_pairs[b, 0])
        anchor_mod2_idx = int(idx_pairs[b, 1])
        # Anchor slot.
        assert pmi1[b] == anchor_mod1_idx and pmi2[b] == anchor_mod2_idx
        # mod1-cond block.
        s = B + b * n_mod1_neg
        e = s + n_mod1_neg
        for p in range(s, e):
            assert pmi1[p] == anchor_mod1_idx, f"mod1-cond neg p={p}: mod1 not pinned"
        # mod2-cond block.
        s = B + B * n_mod1_neg + b * n_mod2_neg
        e = s + n_mod2_neg
        for p in range(s, e):
            assert pmi2[p] == anchor_mod2_idx, f"mod2-cond neg p={p}: mod2 not pinned"


def test_synthetic_relational_sampler() -> None:
    """Aggregated entry-point used by ``test_cpu_smoke.py``."""
    test_synthetic_relational_validity()
    test_balance_across_anchors()
    test_pool_image_indices_are_dense()


def main() -> int:
    test_synthetic_relational_sampler()
    print("[test_synthetic_relational_sampler] all assertions passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
