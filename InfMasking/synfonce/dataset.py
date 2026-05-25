"""Dataset and collate function for SynfoNCE with an explicit neighbor fetcher.

The wrapper subclasses the existing ``BimodalTrifeaturesMMSSL`` so that:

    1. ``__getitem__(i)`` returns ``(views, i)`` where ``views`` is exactly the
       same two-view augmented bimodal pair the original dataset would return.
    2. A custom collate function expands each minibatch with the (k) conditional
       neighbours for each modality, fetched explicitly from the dataset
       (i.e. **not** in-batch KNN). The neighbours' augmentations are drawn
       fresh, just like ordinary samples.

The result of collation matches the spec in Section 8.3:

    x1                       : view 1 list  [mod1_view1, mod2_view1], shape (M, ...)
    x2                       : view 2 list  [mod1_view2, mod2_view2], shape (M, ...)
    anchor_pool_idx          : LongTensor(B,), where the b-th anchor lives in the pool
    anchor_ids               : LongTensor(B,), the dataset-level pair index of each anchor
    candidate_mask_mod1      : BoolTensor(B, M)
    candidate_mask_mod2      : BoolTensor(B, M)

The first ``B`` slots of the pool are guaranteed to be the anchor samples,
in the same order as ``samples``. This means base-loss computation can simply
slice the first ``B`` rows from the encoder output (preserving the original
CoMM/InfMasking semantics when ``lambda_syn = 0``).
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from dataset.trifeatures import BimodalTrifeatures, BimodalTrifeaturesMMSSL


class TrifeaturesSynfoNCE(BimodalTrifeaturesMMSSL):
    """Bimodal Trifeatures dataset that additionally returns the sample index ``i``.

    The index ``i`` must align row-by-row with the rows of the saved
    ``U1``/``U2``/``knn_mod1``/``knn_mod2`` tensors produced by
    :mod:`synfonce.preprocess`. We enforce this by re-using the exact same
    underlying ``BimodalTrifeatures`` construction (same ``idx_pairs``).

    Performance note (`preload_images`):
        SynfoNCE training builds a pool of ``~B*(1 + 2k)`` images per step
        (e.g. 16 anchors x (1 + 2*64) = ~2000 candidates), every step. With
        the upstream ``Trifeatures.__getitem__`` path, that means ~3600 PIL
        decodes per training step per rank, even though there are only ~2400
        unique training files. ``preload_images=True`` (the default) reads
        every PNG once at construction time and caches the decoded PIL image
        in RAM (~50-100 MB for the full Trifeatures train split).
        ``__getitem__`` then bypasses ``Image.open`` and feeds the cached
        ``PIL.Image`` straight into the SAME ``augment`` pipeline, in the
        SAME order, so torch's per-worker RNG advances identically and the
        produced tensors are bit-for-bit identical to the un-cached path.
    """

    def __init__(self, *args: Any, preload_images: bool = True, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._pil_cache: Optional[Dict[int, Any]] = None
        if preload_images:
            self._pil_cache = self._build_pil_cache()

    def _build_pil_cache(self) -> Dict[int, Any]:
        from PIL import Image as PILImage
        cache: Dict[int, PILImage.Image] = {}
        for idx in range(len(self.name_images)):
            path = os.path.join(self.root, self.name_images[idx])
            with PILImage.open(path) as fp:
                cache[idx] = fp.copy()
        return cache

    def __getitem__(self, i: int):
        if self._pil_cache is None:
            views = super().__getitem__(i)
            return views, int(i)

        idx1, idx2 = self.idx_pairs[i]
        img1 = self._pil_cache[int(idx1)]
        img2 = self._pil_cache[int(idx2)]
        if isinstance(self.augment, list):
            aug11 = self.augment[0](img1)
            aug12 = self.augment[0](img1)
            aug21 = self.augment[1](img2)
            aug22 = self.augment[1](img2)
        else:
            aug11 = self.augment(img1)
            aug12 = self.augment(img1)
            aug21 = self.augment(img2)
            aug22 = self.augment(img2)
        return ([aug11, aug21], [aug12, aug22]), int(i)


# ---------------------------------------------------------------------------
# Relational synergy metadata.
#
# For each bimodal pair index ``i`` we record the synergy attribute value on
# each modality side (e.g. ``synergy_attr=("texture", "color")`` means
# ``mod1_syn_val[i] = texture(name_images[idx_pairs[i,0]])`` and
# ``mod2_syn_val[i] = color(name_images[idx_pairs[i,1]])``).
#
# Combined with ``correlated_feature_pairs`` (the rng-permuted synergy mapping
# ``f``) these arrays let us, for any anchor ``i``, sample pair indices ``j``
# such that the synergy relation breaks across modalities:
#   * mod1-conditioning negatives:  ``(mod1_syn_val[i], mod2_syn_val[j])
#                                    NOT in correlated_feature_pairs``
#   * mod2-conditioning negatives:  ``(mod1_syn_val[j], mod2_syn_val[i])
#                                    NOT in correlated_feature_pairs``
#
# Positives (anchor paired with itself) always satisfy the relation in the
# ``biased=True`` regime because ``BimodalTrifeatures._get_idx_pairs`` only
# emits pairs whose synergy attributes are ``f``-paired.
# ---------------------------------------------------------------------------

def compute_pair_synergy_attrs(
    dataset: BimodalTrifeatures,
) -> Tuple[torch.LongTensor, torch.LongTensor]:
    """Return ``(mod1_syn_val, mod2_syn_val)`` LongTensors of length ``len(dataset)``.

    Both arrays are indexed by *pair* index (not image index) and store the
    synergy attribute value of each side. The attribute identity is read off
    ``dataset.synergy_attr`` and the per-image lookups go through the
    upstream ``Trifeatures.target_transform``.
    """
    attr_to_id = {"shape": 0, "color": 1, "texture": 2}
    syn0 = attr_to_id[dataset.synergy_attr[0]]
    syn1 = attr_to_id[dataset.synergy_attr[1]]
    idx_pairs = np.asarray(dataset.idx_pairs, dtype=np.int64)
    name_images = dataset.name_images
    targets_per_img = np.array(
        [dataset.target_transform(n) for n in name_images], dtype=np.int64,
    )  # (N_imgs, 3)
    mod1_syn = targets_per_img[idx_pairs[:, 0], syn0]
    mod2_syn = targets_per_img[idx_pairs[:, 1], syn1]
    return (
        torch.as_tensor(mod1_syn, dtype=torch.long),
        torch.as_tensor(mod2_syn, dtype=torch.long),
    )


def _group_indices_by_value(values: torch.LongTensor) -> Dict[int, torch.LongTensor]:
    """Inverted index: ``value -> LongTensor of pair indices where val==value``."""
    out: Dict[int, torch.LongTensor] = {}
    for v in torch.unique(values).tolist():
        out[int(v)] = torch.nonzero(values == v, as_tuple=False).flatten().long()
    return out


def _build_invalid_pools(
    mod1_syn_val: torch.LongTensor,
    mod2_syn_val: torch.LongTensor,
    correlated_feature_pairs: Sequence[Tuple[int, int]],
) -> Tuple[Dict[int, torch.LongTensor], Dict[int, torch.LongTensor]]:
    """Pre-compute, per anchor synergy value, the pool of pair indices that
    break the synergy relation in the corresponding direction.

    Returns:
        invalid_for_mod1[v]: pair indices ``j`` such that ``(v, mod2_syn_val[j])
            NOT in correlated_feature_pairs`` (negatives for mod1-conditioning).
        invalid_for_mod2[v]: pair indices ``j`` such that ``(mod1_syn_val[j], v)
            NOT in correlated_feature_pairs`` (negatives for mod2-conditioning).
    """
    pair_set = {(int(a), int(b)) for a, b in correlated_feature_pairs}
    by_mod2 = _group_indices_by_value(mod2_syn_val)
    by_mod1 = _group_indices_by_value(mod1_syn_val)

    invalid_for_mod1: Dict[int, torch.LongTensor] = {}
    for v in torch.unique(mod1_syn_val).tolist():
        v = int(v)
        invalid_vals = [c for c in by_mod2.keys() if (v, int(c)) not in pair_set]
        if invalid_vals:
            invalid_for_mod1[v] = torch.cat([by_mod2[int(c)] for c in invalid_vals])
        else:
            invalid_for_mod1[v] = torch.empty(0, dtype=torch.long)

    invalid_for_mod2: Dict[int, torch.LongTensor] = {}
    for v in torch.unique(mod2_syn_val).tolist():
        v = int(v)
        invalid_vals = [t for t in by_mod1.keys() if (int(t), v) not in pair_set]
        if invalid_vals:
            invalid_for_mod2[v] = torch.cat([by_mod1[int(t)] for t in invalid_vals])
        else:
            invalid_for_mod2[v] = torch.empty(0, dtype=torch.long)
    return invalid_for_mod1, invalid_for_mod2


# ---------------------------------------------------------------------------
# Collator with explicit neighbour fetching.
# ---------------------------------------------------------------------------

def _slice_knn(knn: torch.Tensor, k: int) -> torch.Tensor:
    if k > knn.shape[1]:
        raise ValueError(
            f"Requested k={k} but precomputed table only has {knn.shape[1]} columns. "
            f"Re-run synfonce.preprocess with a larger --k."
        )
    return knn[:, :k].contiguous().clone()


# Recognised negative-sampler names.
SAMPLER_KNN = "knn"
SAMPLER_RELATIONAL_INVALID = "relational_invalid"
KNOWN_SAMPLERS = (SAMPLER_KNN, SAMPLER_RELATIONAL_INVALID)


class SynfoNCECollator:
    """Build a single batch with explicit conditional neighbour expansion.

    Workers may receive *separate* copies of the dataset (PyTorch pickles the
    collate_fn into workers). The metadata cost is small for Trifeatures, so
    this trade-off is acceptable. If you need to scale to larger datasets,
    swap ``dataset.__getitem__(j)`` for an image-only lazy loader.

    Two negative-sampler regimes are supported:

    - ``negative_sampler="knn"`` (default; **preserved baseline**): use the
      precomputed KNN tables (``knn_mod1`` / ``knn_mod2``) to draw the
      conditional neighbour set. Bit-for-bit equivalent to the original
      collator behaviour.
    - ``negative_sampler="relational_invalid"``: draw the conditional
      neighbour set from the *valid invalid* pool, i.e. pair indices ``j``
      whose synergy attribute on the opposite side breaks the synergy
      relation with the anchor's conditioning side
      (``r(x_c, x_o-) = 0`` while ``r(x_c, x_o+) = 1``). This gives the
      contrast actual relational signal on the bimodal Trifeatures setup
      where positives all satisfy the deterministic synergy mapping. The
      ``knn_mod{1,2}`` tables are ignored in this mode (they may be ``None``);
      the caller must instead provide ``pair_syn_attrs`` and
      ``correlated_feature_pairs``.

    Args:
        dataset: The training dataset (used to fetch non-anchor neighbour
            samples on the fly).
        knn_mod1, knn_mod2: KNN tables of shape ``(N, K)``. Required for the
            ``knn`` sampler; may be ``None`` when using ``relational_invalid``.
        k: Number of conditional neighbours per modality per anchor.
        negative_sampler: Either ``"knn"`` or ``"relational_invalid"``.
        pair_syn_attrs: Tuple ``(mod1_syn_val, mod2_syn_val)`` of LongTensors
            of length ``N`` (one entry per pair index) holding the synergy-
            attribute value of each modality side. Required for
            ``relational_invalid``; ignored otherwise. Use
            :func:`compute_pair_synergy_attrs` to obtain these from the
            underlying ``BimodalTrifeatures`` instance.
        correlated_feature_pairs: The dataset's ``correlated_feature_pairs``
            list (the synergy mapping ``f``). Required for
            ``relational_invalid``; ignored otherwise.
        rng_seed: Optional seed for the relational-invalid sampler's internal
            ``torch.Generator``. ``None`` uses the global default RNG.
    """

    def __init__(
        self,
        dataset: TrifeaturesSynfoNCE,
        knn_mod1: Optional[torch.Tensor],
        knn_mod2: Optional[torch.Tensor],
        k: int,
        negative_sampler: str = SAMPLER_KNN,
        pair_syn_attrs: Optional[Tuple[torch.LongTensor, torch.LongTensor]] = None,
        correlated_feature_pairs: Optional[Sequence[Tuple[int, int]]] = None,
        rng_seed: Optional[int] = None,
    ) -> None:
        if negative_sampler not in KNOWN_SAMPLERS:
            raise ValueError(
                f"Unknown negative_sampler={negative_sampler!r}; "
                f"expected one of {KNOWN_SAMPLERS}."
            )
        self.dataset = dataset
        self.k = int(k)
        self.negative_sampler = str(negative_sampler)

        if self.negative_sampler == SAMPLER_KNN:
            assert knn_mod1 is not None and knn_mod2 is not None, (
                "negative_sampler='knn' requires precomputed knn_mod1/knn_mod2 tables."
            )
            assert knn_mod1.shape == knn_mod2.shape, "KNN tables must have the same shape"
            assert knn_mod1.shape[0] == len(dataset), (
                f"KNN table row count ({knn_mod1.shape[0]}) must equal dataset size "
                f"({len(dataset)}). Did the preprocessing config and the training config "
                f"diverge?"
            )
            self.knn_mod1 = _slice_knn(knn_mod1.long(), self.k)
            self.knn_mod2 = _slice_knn(knn_mod2.long(), self.k)
            self.mod1_syn_val = None
            self.mod2_syn_val = None
            self.invalid_for_mod1 = None
            self.invalid_for_mod2 = None
        else:  # SAMPLER_RELATIONAL_INVALID
            assert pair_syn_attrs is not None, (
                "negative_sampler='relational_invalid' requires pair_syn_attrs "
                "(use synfonce.dataset.compute_pair_synergy_attrs)."
            )
            assert correlated_feature_pairs is not None, (
                "negative_sampler='relational_invalid' requires correlated_feature_pairs."
            )
            mod1_syn_val, mod2_syn_val = pair_syn_attrs
            assert mod1_syn_val.shape[0] == len(dataset) and \
                mod2_syn_val.shape[0] == len(dataset), (
                    f"pair_syn_attrs length {mod1_syn_val.shape[0]} != "
                    f"dataset size {len(dataset)}."
                )
            self.mod1_syn_val = mod1_syn_val.long()
            self.mod2_syn_val = mod2_syn_val.long()
            self.correlated_feature_pairs = tuple(
                (int(a), int(b)) for a, b in correlated_feature_pairs
            )
            self._cfp_set = set(self.correlated_feature_pairs)
            self.invalid_for_mod1, self.invalid_for_mod2 = _build_invalid_pools(
                self.mod1_syn_val, self.mod2_syn_val, self.correlated_feature_pairs,
            )
            # Sanity: every anchor must have at least one relationally-invalid
            # candidate per direction, otherwise the contrast collapses.
            for v, pool in self.invalid_for_mod1.items():
                if pool.numel() == 0:
                    raise RuntimeError(
                        f"relational_invalid sampler: no invalid mod1->mod2 pool for "
                        f"mod1 synergy value {v}; correlated_feature_pairs is fully covering."
                    )
            for v, pool in self.invalid_for_mod2.items():
                if pool.numel() == 0:
                    raise RuntimeError(
                        f"relational_invalid sampler: no invalid mod2->mod1 pool for "
                        f"mod2 synergy value {v}; correlated_feature_pairs is fully covering."
                    )
            self.knn_mod1 = None
            self.knn_mod2 = None

        self._gen = torch.Generator()
        if rng_seed is not None:
            self._gen.manual_seed(int(rng_seed))

        # Guards the one-shot per-call structural assertion below.
        self._asserted_once: bool = False

    # ------------------------------------------------------------------
    # Diagnostics helpers used by the loss module's logger.
    # ------------------------------------------------------------------
    def k(self) -> int:  # noqa: F811 - intentional alias
        return self.k

    # ------------------------------------------------------------------
    # Candidate-set sampling (per anchor batch).
    # ------------------------------------------------------------------
    def _sample_neighbors(self, anchor_ids_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(nbr_mod1, nbr_mod2)`` of shape ``(B, k)`` each.

        For ``negative_sampler="knn"`` this is a deterministic table lookup.
        For ``negative_sampler="relational_invalid"`` we sample with
        replacement from the per-anchor invalid pool on each call (negatives
        are drawn fresh every step, just like augmentations).
        """
        if self.negative_sampler == SAMPLER_KNN:
            return self.knn_mod1[anchor_ids_t], self.knn_mod2[anchor_ids_t]

        B = int(anchor_ids_t.shape[0])
        k = self.k
        nbr_mod1 = torch.empty(B, k, dtype=torch.long)
        nbr_mod2 = torch.empty(B, k, dtype=torch.long)
        for b in range(B):
            ai = int(anchor_ids_t[b].item())
            t = int(self.mod1_syn_val[ai].item())
            c = int(self.mod2_syn_val[ai].item())
            pool1 = self.invalid_for_mod1[t]
            pool2 = self.invalid_for_mod2[c]
            # Sample with replacement: the invalid pool is ~90% of the dataset
            # so collisions are rare but allowed (matches kNN semantics where
            # we also don't dedupe within an anchor row).
            sel1 = torch.randint(0, int(pool1.numel()), (k,), generator=self._gen)
            sel2 = torch.randint(0, int(pool2.numel()), (k,), generator=self._gen)
            nbr_mod1[b] = pool1[sel1]
            nbr_mod2[b] = pool2[sel2]
        return nbr_mod1, nbr_mod2

    # ------------------------------------------------------------------
    # Main collate entry point.
    # ------------------------------------------------------------------
    def __call__(self, samples: List[Tuple]) -> Dict[str, object]:
        B = len(samples)
        anchor_ids: List[int] = [int(s[1]) for s in samples]
        anchor_views: List[Tuple] = [s[0] for s in samples]

        # Look up neighbour entries per anchor: (B, k) per modality.
        anchor_ids_t = torch.as_tensor(anchor_ids, dtype=torch.long)
        nbr_mod1, nbr_mod2 = self._sample_neighbors(anchor_ids_t)

        # Build pool: anchors first, then unique neighbour IDs not already
        # present in the anchor set. Preserving the anchor block at the front
        # of the pool lets the base loss simply take the first-B rows.
        anchor_set = set(anchor_ids)
        seen = set(anchor_ids)
        non_anchor_neighbours: List[int] = []
        for row in (nbr_mod1.tolist(), nbr_mod2.tolist()):
            for nbr_list in row:
                for j in nbr_list:
                    if j in seen:
                        continue
                    seen.add(j)
                    non_anchor_neighbours.append(j)
        pool_ids: List[int] = anchor_ids + non_anchor_neighbours
        M = len(pool_ids)

        # Pool position lookup: dataset-id -> pool-position.
        pool_id_to_pos: Dict[int, int] = {pid: p for p, pid in enumerate(pool_ids)}

        # Per-modality x per-view storage. Recall that the parent dataset
        # returns ([aug11, aug21], [aug12, aug22]) where
        #     aug11 = view 1 of mod 1, aug21 = view 1 of mod 2,
        #     aug12 = view 2 of mod 1, aug22 = view 2 of mod 2.
        mod1_v1, mod1_v2 = [], []
        mod2_v1, mod2_v2 = [], []
        for x1_list, x2_list in anchor_views:
            mod1_v1.append(x1_list[0]); mod2_v1.append(x1_list[1])
            mod1_v2.append(x2_list[0]); mod2_v2.append(x2_list[1])

        # Fetch every non-anchor neighbour from the underlying dataset.
        # Each call applies fresh two-view augmentation, matching ordinary
        # samples (Section 7 of the specification).
        for j in non_anchor_neighbours:
            (x1_list, x2_list), _ = self.dataset[j]
            mod1_v1.append(x1_list[0]); mod2_v1.append(x1_list[1])
            mod1_v2.append(x2_list[0]); mod2_v2.append(x2_list[1])

        # Stack to tensors of shape (M, ...).
        mod1_v1 = torch.stack(mod1_v1, dim=0)
        mod1_v2 = torch.stack(mod1_v2, dim=0)
        mod2_v1 = torch.stack(mod2_v1, dim=0)
        mod2_v2 = torch.stack(mod2_v2, dim=0)
        x1 = [mod1_v1, mod2_v1]          # CoMM/InfMasking-style view 1 list
        x2 = [mod1_v2, mod2_v2]          # view 2 list

        # Anchor positions in the pool: first B by construction.
        anchor_pool_idx = torch.arange(B, dtype=torch.long)

        # Candidate masks: S_d(b) = {b's anchor pool slot} U {pool slots of N_k^d(b)}.
        # Vectorized: build a (max_id+1,) lookup table mapping every dataset
        # ID present in this pool to its position, then scatter the per-row
        # candidate sets in two ops. By construction every kNN ID was added
        # to ``pool_ids`` (anchors first, then non-anchor neighbours), so the
        # lookup never falls back to -1 for nbr_mod{1,2}.
        pool_ids_t = torch.as_tensor(pool_ids, dtype=torch.long)
        max_id = int(pool_ids_t.max()) + 1
        id_to_pos = torch.full((max_id,), -1, dtype=torch.long)
        id_to_pos[pool_ids_t] = torch.arange(M, dtype=torch.long)

        pos_nbr_mod1 = id_to_pos[nbr_mod1]  # (B, k)
        pos_nbr_mod2 = id_to_pos[nbr_mod2]  # (B, k)

        candidate_mask_mod1 = torch.zeros(B, M, dtype=torch.bool)
        candidate_mask_mod2 = torch.zeros(B, M, dtype=torch.bool)
        arange_b = torch.arange(B, dtype=torch.long)
        candidate_mask_mod1[arange_b, arange_b] = True  # anchor self-slot
        candidate_mask_mod2[arange_b, arange_b] = True
        true_like_pos = torch.ones_like(pos_nbr_mod1, dtype=torch.bool)
        candidate_mask_mod1.scatter_(1, pos_nbr_mod1, true_like_pos)
        candidate_mask_mod2.scatter_(1, pos_nbr_mod2, true_like_pos)

        # One-shot structural assertion: every contrast set contains a valid
        # positive (the anchor's own pool slot) and -- under the
        # ``relational_invalid`` sampler -- only relationally-invalid
        # negatives. This is the operational contract requested for the new
        # sampler; running it once per Collator instance keeps overhead
        # negligible while still catching wiring mistakes early.
        if not self._asserted_once:
            assert_contrast_set_validity(
                anchor_ids=anchor_ids_t,
                pool_ids=pool_ids_t,
                anchor_pool_idx=anchor_pool_idx,
                candidate_mask_mod1=candidate_mask_mod1,
                candidate_mask_mod2=candidate_mask_mod2,
                negative_sampler=self.negative_sampler,
                mod1_syn_val=self.mod1_syn_val,
                mod2_syn_val=self.mod2_syn_val,
                correlated_feature_pairs=getattr(self, "correlated_feature_pairs", None),
            )
            self._asserted_once = True

        return {
            "x1": x1,
            "x2": x2,
            "anchor_pool_idx": anchor_pool_idx,
            "anchor_ids": anchor_ids_t,
            "pool_ids": pool_ids_t,
            "candidate_mask_mod1": candidate_mask_mod1,
            "candidate_mask_mod2": candidate_mask_mod2,
            # Diagnostics (cheap to compute here; useful for logging).
            "pool_size": M,
            "batch_size": B,
            "k": self.k,
        }


# ---------------------------------------------------------------------------
# Contrast-set validity assertion.
# ---------------------------------------------------------------------------

def assert_contrast_set_validity(
    anchor_ids: torch.Tensor,
    pool_ids: torch.Tensor,
    anchor_pool_idx: torch.Tensor,
    candidate_mask_mod1: torch.Tensor,
    candidate_mask_mod2: torch.Tensor,
    negative_sampler: str,
    mod1_syn_val: Optional[torch.LongTensor] = None,
    mod2_syn_val: Optional[torch.LongTensor] = None,
    correlated_feature_pairs: Optional[Sequence[Tuple[int, int]]] = None,
) -> None:
    """Structural check for a single contrast batch.

    Always verifies:
        1. ``anchor_pool_idx[b]`` is True in both masks (positive at the
           anchor's pool slot).

    Additionally for ``negative_sampler="relational_invalid"`` verifies:
        2. Every non-anchor candidate j in ``candidate_mask_mod1[b]`` has
           ``(mod1_syn_val[anchor_b], mod2_syn_val[j]) NOT IN cfp``.
        3. Every non-anchor candidate j in ``candidate_mask_mod2[b]`` has
           ``(mod1_syn_val[j], mod2_syn_val[anchor_b]) NOT IN cfp``.

    Raises ``AssertionError`` on any violation, with a precise pointer to the
    offending ``(anchor, neighbour)`` pair to make debugging cheap.
    """
    B, M = candidate_mask_mod1.shape
    arange_b = torch.arange(B, dtype=torch.long)
    pos_ok_1 = candidate_mask_mod1[arange_b, anchor_pool_idx].all().item()
    pos_ok_2 = candidate_mask_mod2[arange_b, anchor_pool_idx].all().item()
    assert pos_ok_1 and pos_ok_2, (
        "Contrast set does not contain the anchor as a positive in "
        f"every row: mod1_ok={pos_ok_1}, mod2_ok={pos_ok_2}."
    )
    if negative_sampler != SAMPLER_RELATIONAL_INVALID:
        return
    assert mod1_syn_val is not None and mod2_syn_val is not None and \
        correlated_feature_pairs is not None, (
            "relational_invalid validity check requires pair_syn_attrs and "
            "correlated_feature_pairs to be set on the collator."
        )
    cfp = {(int(a), int(b)) for a, b in correlated_feature_pairs}
    anchor_ids_l = anchor_ids.tolist()
    pool_ids_l = pool_ids.tolist()
    for b in range(B):
        ai = int(anchor_ids_l[b])
        t_a = int(mod1_syn_val[ai].item())
        c_a = int(mod2_syn_val[ai].item())
        # mod1-conditioning: anchor's mod1 (t) vs j's mod2 (c'); must be r=0.
        mod1_neg = candidate_mask_mod1[b].clone()
        mod1_neg[anchor_pool_idx[b]] = False
        for p in mod1_neg.nonzero(as_tuple=False).flatten().tolist():
            j = int(pool_ids_l[p])
            c_j = int(mod2_syn_val[j].item())
            assert (t_a, c_j) not in cfp, (
                f"relational_invalid sampler: anchor {ai} (mod1 syn={t_a}) is "
                f"contrasted against neighbour {j} (mod2 syn={c_j}) under mod1 "
                f"conditioning, but (t={t_a}, c={c_j}) IS in "
                f"correlated_feature_pairs (r=1)."
            )
        # mod2-conditioning: j's mod1 (t') vs anchor's mod2 (c); must be r=0.
        mod2_neg = candidate_mask_mod2[b].clone()
        mod2_neg[anchor_pool_idx[b]] = False
        for p in mod2_neg.nonzero(as_tuple=False).flatten().tolist():
            j = int(pool_ids_l[p])
            t_j = int(mod1_syn_val[j].item())
            assert (t_j, c_a) not in cfp, (
                f"relational_invalid sampler: anchor {ai} (mod2 syn={c_a}) is "
                f"contrasted against neighbour {j} (mod1 syn={t_j}) under mod2 "
                f"conditioning, but (t={t_j}, c={c_a}) IS in "
                f"correlated_feature_pairs (r=1)."
            )


# ---------------------------------------------------------------------------
# Helper to load the preprocessed assets and validate alignment.
# ---------------------------------------------------------------------------

def load_synfonce_assets(path: str) -> Dict[str, object]:
    """Load the .pt artifact produced by ``synfonce.preprocess``."""
    obj = torch.load(path, map_location="cpu")
    expected = {"U1", "U2", "knn_mod1", "knn_mod2", "dist_mod1", "dist_mod2",
                "idx_pairs", "metadata"}
    missing = expected - set(obj.keys())
    if missing:
        raise ValueError(f"Asset file {path} is missing keys: {sorted(missing)}")
    return obj


def assert_idx_pairs_aligned(dataset: BimodalTrifeaturesMMSSL,
                              asset_idx_pairs: torch.Tensor) -> None:
    """Critical safety check: idx_pairs of the (live) dataset must match the
    preprocessed file. Otherwise sample index ``i`` would point to a different
    bimodal pair than the one used to compute ``U_d`` and the KNN tables.
    """
    live = torch.as_tensor(dataset.idx_pairs, dtype=torch.long)
    if live.shape != asset_idx_pairs.shape or not torch.equal(live, asset_idx_pairs):
        raise RuntimeError(
            "SynfoNCE asset/idx_pairs misalignment: the live BimodalTrifeatures "
            "dataset does not have the same `idx_pairs` as the preprocessing "
            "artifact. Re-run synfonce.preprocess with the EXACT same dataset "
            "kwargs (seed, biased, max_size, share_attr, unique_attr, "
            "synergy_attr, num_per_combination)."
        )
