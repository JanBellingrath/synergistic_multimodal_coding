"""Linear probes for the four Trifeatures downstream tasks.

For each of ``share`` / ``unique1`` / ``unique2`` / ``synergy``, we:

1. Build the unbiased bimodal pair index set (same algorithm as
   ``BimodalTrifeatures._get_idx_pairs`` with ``biased=False``) for train and
   test splits, using the same seed as the main run.
2. Compute the pre-projection fused features for every pair (one batched
   forward).
3. Fit a ``sklearn.linear_model.LogisticRegression(solver='liblinear')`` and
   report test accuracy.

This is functionally equivalent to ``InfMasking/evaluation/linear_probe.py``
but drops the SGD logreg path and the per-iter cost scheduling because the
problem is tiny (~3800 test pairs * 10 classes).
"""

from __future__ import annotations

import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from trifeatures_fast.data import (
    ATTR_TO_ID,
    build_idx_pairs,
    center_crop_resize,
    labels_from_filenames,
    list_images,
    normalize_imagenet,
)


# ---------------------------------------------------------------------------
# Feature extraction.
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_pair_features(
    model: torch.nn.Module,
    images: torch.Tensor,
    pair_image_idx: np.ndarray,
    image_size: int,
    normalize: bool = True,
    batch_size: int = 512,
    feature_space: str = "pre_projection",
) -> np.ndarray:
    """Compute ``(N, D)`` features for every (im1, im2) pair.

    ``pair_image_idx`` is ``(N, 2)`` integer numpy array of image indices into
    the GPU image cache ``images``.

    ``feature_space``:
      - ``pre_projection``: ``model.encode_features`` (fused CLS before MLP).
      - ``projected``: ``model.encode_all_modal``, L2-normalized (SynfoNCE z).

    Images go through the eval-time pipeline (no augmentation):
        center_crop_resize -> [optional] ImageNet normalize.
    This mirrors ``TrifeaturesDataModule.img_transform`` which is the eval
    transform attached to ``self.train_dataset`` / ``self.val_dataset`` in
    ``InfMasking/dataset/trifeatures.py`` (RandomResizedCrop(scale=(0.5, 1))
    + ToTensor + Normalize); we simplify the crop to a deterministic resize
    since augmentation at probe time is not part of the math.
    """
    model.eval()
    device = images.device
    pair_idx_t = torch.as_tensor(pair_image_idx, dtype=torch.long, device=device)
    N = pair_idx_t.shape[0]
    feats: List[np.ndarray] = []
    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        ip = pair_idx_t[s:e]
        im1 = images.index_select(0, ip[:, 0]).float()
        im2 = images.index_select(0, ip[:, 1]).float()
        im1 = center_crop_resize(im1, image_size)
        im2 = center_crop_resize(im2, image_size)
        if normalize:
            im1 = normalize_imagenet(im1)
            im2 = normalize_imagenet(im2)
        if feature_space == "pre_projection":
            out = model.encode_features([im1, im2])
        elif feature_space == "projected":
            out = model.encode_all_modal([im1, im2])
            out = torch.nn.functional.normalize(out, p=2, dim=-1)
        else:
            raise ValueError(
                f"feature_space must be 'pre_projection' or 'projected', "
                f"got {feature_space!r}")
        feats.append(out.detach().cpu().float().numpy())
    return np.concatenate(feats, axis=0)


# ---------------------------------------------------------------------------
# Task label construction.
# ---------------------------------------------------------------------------

def build_task_labels(
    idx_pairs: np.ndarray,
    targets: np.ndarray,
    task: str,
    share_attr: str,
    unique_attr: str,
    synergy_attr: Tuple[str, str],
    correlated_feature_pairs: Sequence[Tuple[int, int]],
) -> np.ndarray:
    """Return ``(N,)`` int label per pair.

    Mirrors ``BimodalTrifeatures.__getitem__`` label semantics.
    """
    a = ATTR_TO_ID
    t1 = targets[idx_pairs[:, 0]]  # (N, 3): shape, color, texture
    t2 = targets[idx_pairs[:, 1]]
    if task == "share":
        return t1[:, a[share_attr]].astype(np.int64)
    if task == "unique1":
        return t1[:, a[unique_attr]].astype(np.int64)
    if task == "unique2":
        return t2[:, a[unique_attr]].astype(np.int64)
    if task == "synergy":
        # 10x10 boolean mask of permitted (v0, v1) pairs.
        n_val = max(np.max(targets[:, a[synergy_attr[0]]]) + 1,
                    np.max(targets[:, a[synergy_attr[1]]]) + 1, 10)
        ok = np.zeros((n_val, n_val), dtype=bool)
        for v0, v1 in correlated_feature_pairs:
            ok[int(v0), int(v1)] = True
        s0 = t1[:, a[synergy_attr[0]]].astype(np.int64)
        s1 = t2[:, a[synergy_attr[1]]].astype(np.int64)
        return ok[s0, s1].astype(np.int64)
    raise ValueError(f"Unknown task: {task!r}")


# ---------------------------------------------------------------------------
# Per-task probe fit + eval.
# ---------------------------------------------------------------------------

def fit_eval_probe(
    train_X: np.ndarray, train_y: np.ndarray,
    test_X: np.ndarray, test_y: np.ndarray,
    C: float = 1.0, max_iter: int = 1000, seed: int = 0,
) -> Dict[str, float]:
    """Fit liblinear logreg and return both micro and macro accuracy.

    Upstream ``InfMasking/evaluation/linear_probe.py`` uses
    ``MulticlassAccuracy(average='macro')``, i.e. class-balanced accuracy.
    This matters for the binary ``synergy`` task, which is ~10%/90%
    class-imbalanced (a constant predictor gets ~0.9 micro acc for free).
    For the 3 ten-class tasks (share / unique1 / unique2) the train and
    test distributions are uniform across classes, so micro == macro.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, balanced_accuracy_score
    clf = LogisticRegression(C=C, solver="liblinear",
                              max_iter=max_iter, random_state=seed)
    clf.fit(train_X, train_y)
    pred = clf.predict(test_X)
    return {
        "acc1_macro": float(balanced_accuracy_score(test_y, pred)),
        "acc1_micro": float(accuracy_score(test_y, pred)),
    }


# ---------------------------------------------------------------------------
# Main probing entry point.
# ---------------------------------------------------------------------------

def run_probes(
    model: torch.nn.Module,
    images_train: torch.Tensor,
    images_test: torch.Tensor,
    labels_train: np.ndarray,
    labels_test: np.ndarray,
    idx_pairs_train: np.ndarray,                 # unused; kept for API stability
    correlated_feature_pairs: Sequence[Tuple[int, int]],
    synergy_attr: Tuple[str, str] = ("texture", "color"),
    unique_attr: str = "texture",
    share_attr: str = "shape",
    cfg=None,
    tasks: Sequence[str] = ("share", "unique1", "unique2", "synergy"),
    probe_max_size_train: int = 10000,
    probe_max_size_test: int = 10000,
) -> Dict[str, float]:
    """Run all four linear probes and return ``{task: acc_in_[0,1]}``.

    The probing pair index sets are unbiased (``biased=False``) bimodal pairs
    drawn from the train and test splits, exactly as upstream
    ``InfMasking/dataset/trifeatures.py::BimodalTrifeatures`` constructs them
    in the ``LinearProbingCallback`` data modules.
    """
    from trifeatures_fast.configs import TrainConfig  # avoid cycle
    if cfg is None:
        cfg = TrainConfig()

    # Build unbiased probing idx_pairs.  We need the names_train / names_test
    # again; the simplest is to re-list them once.  In a sweep, this is cheap.
    names_train = list_images(cfg.root, "train")
    names_test = list_images(cfg.root, "test")
    probe_train_pairs, train_corr_pairs = build_idx_pairs(
        names_train,
        share_attr=share_attr,
        synergy_attr=tuple(synergy_attr),
        biased=False,
        max_size=probe_max_size_train,
        seed=cfg.seed,
    )
    probe_test_pairs, _ = build_idx_pairs(
        names_test,
        share_attr=share_attr,
        synergy_attr=tuple(synergy_attr),
        biased=False,
        max_size=probe_max_size_test,
        seed=cfg.seed,
    )

    # The synergy task needs *some* set of correlated pairs.  The argument
    # ``correlated_feature_pairs`` defaults to the one stored alongside the
    # SynfoNCE asset, but the per-split rng can differ; we prefer the asset
    # (or the canonical seed) for the binary synergy label.  Both upstream
    # and us use the *train-split* correlated pairs everywhere.
    corr_pairs = list(correlated_feature_pairs) if correlated_feature_pairs else train_corr_pairs

    # ----- feature spaces to probe -----
    space = getattr(cfg, "probe_feature_space", "pre_projection")
    if space == "both":
        spaces: List[Tuple[str, str]] = [
            ("pre_projection", ""),
            ("projected", "proj_"),
        ]
    elif space == "projected":
        spaces = [("projected", "")]
    else:
        spaces = [("pre_projection", "")]

    scores: Dict[str, float] = {}
    feat_t = 0.0
    fit_t = 0.0
    for feat_space, prefix in spaces:
        t0 = time.time()
        train_X = extract_pair_features(
            model, images_train, probe_train_pairs,
            image_size=cfg.image_size, normalize=cfg.aug_normalize,
            feature_space=feat_space)
        test_X = extract_pair_features(
            model, images_test, probe_test_pairs,
            image_size=cfg.image_size, normalize=cfg.aug_normalize,
            feature_space=feat_space)
        feat_t += time.time() - t0

        for task in tasks:
            train_y = build_task_labels(probe_train_pairs, labels_train, task,
                                         share_attr, unique_attr, synergy_attr,
                                         corr_pairs)
            test_y = build_task_labels(probe_test_pairs, labels_test, task,
                                        share_attr, unique_attr, synergy_attr,
                                        corr_pairs)
            tF = time.time()
            accs = fit_eval_probe(train_X, train_y, test_X, test_y,
                                  C=cfg.probe_C, max_iter=cfg.probe_max_iter,
                                  seed=cfg.seed)
            fit_t += time.time() - tF
            scores[f"{prefix}acc1_{task}"] = accs["acc1_macro"]
            scores[f"{prefix}acc1_micro_{task}"] = accs["acc1_micro"]

    scores["probe_feature_extract_s"] = feat_t
    scores["probe_fit_s"] = fit_t
    return scores
