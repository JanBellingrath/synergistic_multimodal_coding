"""Check that our `build_idx_pairs` matches upstream `BimodalTrifeatures._get_idx_pairs`.

The test runs only when:
* the upstream repo is locatable (env `INFMASKING_REPO` or ``~/InfMasking``);
* the trifeatures dataset is materialised at the path recorded in
  ``InfMasking/dataset/catalog.json`` (or ``TRIFEAT_ROOT`` env var).

In other environments the test self-skips.  This matters because the upstream
``BimodalTrifeatures.__init__`` reads PNGs from disk and (worse) re-renders
the dataset if missing.

Usage:
    python -m pytest -xvs tests/test_idx_pairs_equivalence.py
    # or, as a plain script:
    python tests/test_idx_pairs_equivalence.py
"""

from __future__ import annotations

import os
import sys

import numpy as np


_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tests._upstream import add_upstream_to_path, upstream_trifeatures_root


def _try_setup_upstream():
    try:
        add_upstream_to_path()
    except FileNotFoundError as exc:
        print(f"[SKIP] {exc}")
        return None
    try:
        root = os.environ.get("TRIFEAT_ROOT") or upstream_trifeatures_root()
    except Exception as exc:  # noqa: BLE001
        print(f"[SKIP] cannot resolve trifeatures root: {exc!r}")
        return None
    if not os.path.isdir(os.path.join(root, "train")):
        print(f"[SKIP] trifeatures data not found at {root}")
        return None
    return root


def main() -> int:
    root = _try_setup_upstream()
    if root is None:
        return 0

    from dataset.trifeatures import BimodalTrifeatures
    from torchvision import transforms

    # Build the upstream pair index using the canonical SynfoNCE config.
    transform = transforms.Compose([
        transforms.Resize(224),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
    ])
    upstream = BimodalTrifeatures(
        root=root,
        split="train",
        task="share",
        share_attr="shape",
        unique_attr="texture",
        synergy_attr=("texture", "color"),
        biased=True,
        max_size=10000,
        num_per_combination=3,
        transform=transform,
        seed=42,
    )
    upstream_idx_pairs = np.asarray(upstream.idx_pairs, dtype=np.int64)
    upstream_corr_pairs = list(upstream.correlated_feature_pairs)

    # Build ours.
    from trifeatures_fast.data import build_idx_pairs, list_images
    name_images = list_images(root, "train")
    ours_idx_pairs, ours_corr_pairs = build_idx_pairs(
        name_images,
        share_attr="shape",
        synergy_attr=("texture", "color"),
        biased=True,
        max_size=10000,
        seed=42,
    )

    # Both arrays must be element-equal in the same order (same rng path).
    ok_shape = ours_idx_pairs.shape == upstream_idx_pairs.shape
    ok_eq = np.array_equal(ours_idx_pairs, upstream_idx_pairs) if ok_shape else False
    ok_corr = [tuple(int(v) for v in p) for p in ours_corr_pairs] == \
              [tuple(int(v) for v in p) for p in upstream_corr_pairs]
    print(f"upstream.shape={upstream_idx_pairs.shape}  ours.shape={ours_idx_pairs.shape}")
    print(f"correlated_pairs match: {ok_corr}")
    print(f"idx_pairs match:        {ok_eq}")
    assert ok_corr, (
        f"correlated_feature_pairs differ:\n  upstream={upstream_corr_pairs}\n"
        f"  ours    ={ours_corr_pairs}")
    assert ok_shape, f"shape mismatch: {ours_idx_pairs.shape} vs {upstream_idx_pairs.shape}"
    assert ok_eq, "idx_pairs differ"
    print("OK: idx_pairs are bit-equal with upstream BimodalTrifeatures.")
    return 0


def test_idx_pairs_equivalence():
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())
