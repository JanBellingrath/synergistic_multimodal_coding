"""Trifeatures data loading on a single GPU.

Three responsibilities, kept deliberately small:

1. Replicate the bimodal-pair index construction (`build_idx_pairs`) of
   `InfMasking/dataset/trifeatures.py::BimodalTrifeatures._get_idx_pairs` so the
   conditional-asset pair-index space is bit-identical (see
   ``tests/test_idx_pairs_equivalence.py``).

2. Preload every Trifeatures PNG into a single GPU tensor cache (``ImageCache``)
   and apply GPU-side RandomResizedCrop + horizontal flip when training.

3. Expose a ``KNNCandidateBuilder`` that, given a batch of anchor pair indices,
   samples K_step out of K stored neighbours per modality and returns the
   SynfoNCE pool layout exactly as in
   ``InfMasking/synfonce/dataset.py::SynfoNCECollator``.

The upstream attribute orderings are reproduced verbatim. Filenames have the
form ``{shape}_{texture}_{color}_{i}.png``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


# ---------------------------------------------------------------------------
# Upstream attribute orderings (DO NOT REORDER).
# ---------------------------------------------------------------------------
# Copied from `InfMasking/dataset/trifeatures.py:160-178`; the *ordering*
# matters because upstream `shape_to_index` / `color_to_index` /
# `texture_to_index` are built by `enumerate` over these sequences, and the
# rng-driven biasing in `_get_idx_pairs` depends on the resulting integer
# values.

BASE_SHAPES: List[str] = [
    "triangle", "square", "plus", "circle", "tee",
    "rhombus", "pentagon", "star", "fivesquare", "trapezoid",
]
BASE_COLORS: List[str] = [
    "red", "green", "blue", "yellow", "pink",
    "cyan", "purple", "ocean", "orange", "white",
]
BASE_TEXTURES: List[str] = [
    "solid", "stripes", "grid", "hexgrid", "dots", "noise",
    "triangles", "zigzags", "rain", "pluses",
]

SHAPE_TO_IDX: Dict[str, int] = {s: i for i, s in enumerate(BASE_SHAPES)}
COLOR_TO_IDX: Dict[str, int] = {c: i for i, c in enumerate(BASE_COLORS)}
TEXTURE_TO_IDX: Dict[str, int] = {t: i for i, t in enumerate(BASE_TEXTURES)}

# Upstream `target_transform` returns `(shape_idx, color_idx, texture_idx)`,
# so `attr_to_id` in `_get_idx_pairs` is `dict(shape=0, color=1, texture=2)`.
ATTR_TO_ID: Dict[str, int] = {"shape": 0, "color": 1, "texture": 2}


def parse_filename(fname: str) -> Tuple[int, int, int]:
    """Parse ``{shape}_{texture}_{color}_{i}.png`` into ``(shape, color, texture)`` ints.

    The returned tuple uses the upstream attribute *order*: shape, color, texture.
    Filenames have no internal underscores in any of the attribute tokens
    (shape/texture/color are all single-word), so we just ``split('_')``.
    """
    base = fname[:-4] if fname.lower().endswith(".png") else fname
    parts = base.split("_")
    if len(parts) < 3:
        raise ValueError(f"Cannot parse Trifeatures filename: {fname!r}")
    shape, texture, color = parts[0], parts[1], parts[2]
    return SHAPE_TO_IDX[shape], COLOR_TO_IDX[color], TEXTURE_TO_IDX[texture]


def list_images(root: str, split: str) -> List[str]:
    """List PNG filenames under ``root/split`` in sorted order (matches upstream)."""
    d = os.path.join(root, split)
    return [f for f in sorted(os.listdir(d)) if f.endswith(".png")]


def labels_from_filenames(name_images: Sequence[str]) -> np.ndarray:
    """Return ``(N, 3)`` int array of ``(shape, color, texture)`` per upstream order."""
    return np.array([parse_filename(f) for f in name_images], dtype=np.int64)


# ---------------------------------------------------------------------------
# Bimodal pair index construction.
# ---------------------------------------------------------------------------

def build_idx_pairs(
    name_images: Sequence[str],
    share_attr: str = "shape",
    synergy_attr: Tuple[str, str] = ("texture", "color"),
    biased: bool = True,
    max_size: int = 10_000,
    seed: int = 42,
) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    """Replicate ``BimodalTrifeatures._get_idx_pairs`` exactly.

    The order of rng calls is the same as upstream:
        1. ``rng = np.random.default_rng(seed)``
        2. ``rng.permutation(sorted_values_of_synergy_attr_1)`` to build
           ``correlated_feature_pairs`` (see
           ``InfMasking/dataset/trifeatures.py:636``).
        3. ``rng.choice(n_allowed, size=max_size, replace=False)`` to sub-sample
           the allowed pair set.

    Returns:
        idx_pairs (N, 2) int64 array of image indices into ``name_images``.
        correlated_feature_pairs: the upstream ``self.correlated_feature_pairs``
            (used by the synergy probe at test time).
    """
    assert share_attr in ATTR_TO_ID
    for a in synergy_attr:
        assert a in ATTR_TO_ID

    rng = np.random.default_rng(seed)

    # Step 1: correlated_feature_pairs. Upstream uses:
    #   synergy_attr_enc = (sorted(attrs[synergy_attr[0]].values()),
    #                       sorted(attrs[synergy_attr[1]].values()))
    # For any attribute the values are {0, 1, ..., 9}, hence sorted->[0..9].
    syn0_vals = sorted(range(len(BASE_SHAPES)))  # always [0..9]
    syn1_vals = sorted(range(len(BASE_SHAPES)))
    permuted = rng.permutation(syn1_vals)
    correlated_feature_pairs: List[Tuple[int, int]] = list(zip(syn0_vals, permuted.tolist()))

    n = len(name_images)
    targets = labels_from_filenames(name_images)  # (n, 3)

    share_col = ATTR_TO_ID[share_attr]
    share = targets[:, share_col]
    share_eq = (share.reshape(n, 1) == share.reshape(1, n))

    if biased:
        s0 = targets[:, ATTR_TO_ID[synergy_attr[0]]]
        s1 = targets[:, ATTR_TO_ID[synergy_attr[1]]]
        synergy_eq = np.zeros_like(share_eq, dtype=bool)
        for v0, v1 in correlated_feature_pairs:
            m1 = np.repeat((s0.reshape(n, 1) == v0), n, axis=1)
            m2 = np.repeat((s1.reshape(1, n) == v1), n, axis=0)
            synergy_eq |= (m1 & m2)
    else:
        synergy_eq = np.ones_like(share_eq, dtype=bool)

    allowed_pairs = np.nonzero(share_eq & synergy_eq)
    n_allowed = len(allowed_pairs[0])
    eff_max = int(max_size) if int(max_size) <= n_allowed else n_allowed
    subsampling = rng.choice(n_allowed, size=eff_max, replace=False)
    idx_pairs = np.array(allowed_pairs).T[subsampling].astype(np.int64)
    return idx_pairs, correlated_feature_pairs


# ---------------------------------------------------------------------------
# GPU image cache.
# ---------------------------------------------------------------------------

def load_image_cache(
    root: str,
    split: str,
    image_size: int = 224,
    device: str = "cuda",
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, List[str]]:
    """Decode every PNG into a single tensor on ``device``.

    Returns:
        images: ``(M, 3, image_size, image_size)`` tensor in ``[0, 1]``.
            Normalisation (ImageNet stats by default) is applied per-step in
            train.py after augmentation, exactly as in
            ``InfMasking/dataset/trifeatures.py::TrifeaturesDataModule`` which
            uses ``ToTensor`` -> ``Normalize`` *after* the random augment.
        name_images: filename list in the same order.

    The upstream original is 224x224 at full resolution; smaller ``image_size``
    values are an explicit efficiency knob (see DEVIATIONS.md).
    """
    name_images = list_images(root, split)
    arrs = np.empty((len(name_images), 3, image_size, image_size), dtype=np.float32)
    for i, f in enumerate(name_images):
        with Image.open(os.path.join(root, split, f)) as im:
            im = im.convert("RGB").resize((image_size, image_size), Image.BILINEAR)
            arr = np.asarray(im, dtype=np.float32) / 255.0  # (H, W, 3) in [0,1]
            arrs[i] = arr.transpose(2, 0, 1)
    images = torch.from_numpy(arrs).to(device=device, dtype=dtype, non_blocking=False)
    return images, name_images


# ---------------------------------------------------------------------------
# ImageNet normalization (applied *after* augmentation).
# ---------------------------------------------------------------------------

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def normalize_imagenet(x: torch.Tensor,
                       mean: Tuple[float, float, float] = IMAGENET_MEAN,
                       std: Tuple[float, float, float] = IMAGENET_STD) -> torch.Tensor:
    """Per-channel normalization matching ``torchvision.transforms.Normalize``.

    ``x`` is ``(B, 3, H, W)`` in [0, 1].
    """
    m = torch.tensor(mean, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    s = torch.tensor(std, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - m) / s


# ---------------------------------------------------------------------------
# GPU-side augmentations.
# ---------------------------------------------------------------------------

def random_resized_crop_flip(
    x: torch.Tensor,
    out_size: int,
    scale: Tuple[float, float] = (0.08, 1.0),
    ratio: Tuple[float, float] = (0.75, 1.3333),
    flip_p: float = 0.5,
) -> torch.Tensor:
    """Batched GPU RandomResizedCrop + horizontal flip.

    ``x`` is ``(B, C, H, W)`` in any range (we don't touch normalisation).
    The crop is sampled per-sample, mirroring torchvision semantics.

    This is a *building block* of ``simclr_augment`` (which is the upstream-
    faithful pipeline) but can also be used standalone when colour-jitter is
    deliberately disabled.
    """
    B, C, H, W = x.shape
    device = x.device
    dtype = x.dtype

    # Sample area-scale and aspect ratio per image, as in torchvision.
    s = torch.empty(B, device=device).uniform_(scale[0], scale[1])
    log_r = torch.empty(B, device=device).uniform_(
        float(np.log(ratio[0])), float(np.log(ratio[1])))
    r = log_r.exp()
    h_frac = (s * r).sqrt().clamp(max=1.0)
    w_frac = (s / r).sqrt().clamp(max=1.0)
    cy = torch.empty(B, device=device).uniform_(0.0, 1.0) * (1.0 - h_frac)
    cx = torch.empty(B, device=device).uniform_(0.0, 1.0) * (1.0 - w_frac)

    # Affine theta for `F.affine_grid` with align_corners=False.
    # Output pixel (gy, gx) in normalized [-1, 1] should map to
    # input pixel  (cy + (gy*0.5+0.5)*h_frac, cx + (gx*0.5+0.5)*w_frac)
    # which becomes theta = [[w_frac, 0, 2*cx + w_frac - 1],
    #                       [0, h_frac, 2*cy + h_frac - 1]]
    theta = torch.zeros(B, 2, 3, device=device, dtype=dtype)
    theta[:, 0, 0] = w_frac.to(dtype)
    theta[:, 1, 1] = h_frac.to(dtype)
    theta[:, 0, 2] = (2.0 * cx + w_frac - 1.0).to(dtype)
    theta[:, 1, 2] = (2.0 * cy + h_frac - 1.0).to(dtype)

    grid = F.affine_grid(theta, (B, C, out_size, out_size), align_corners=False)
    # ``reflection`` padding is robust when the crop slightly exceeds the image
    # at the edges due to fp accumulation.
    out = F.grid_sample(x, grid, mode="bilinear",
                        padding_mode="reflection", align_corners=False)

    flips = (torch.rand(B, device=device) < flip_p)
    if flips.any():
        flipped = out.flip(-1)
        out = torch.where(flips.view(-1, 1, 1, 1), flipped, out)
    return out


def center_crop_resize(x: torch.Tensor, out_size: int) -> torch.Tensor:
    """Deterministic eval-time resize (no crop)."""
    if x.shape[-1] == out_size and x.shape[-2] == out_size:
        return x
    return F.interpolate(x, size=(out_size, out_size),
                         mode="bilinear", align_corners=False)


# ---------------------------------------------------------------------------
# Per-sample colour / blur augmentations on GPU.
#
# Each operation mirrors a torchvision transform that the upstream pipeline
# applies CPU-side after the per-image PIL decode (see
# ``InfMasking/dataset/trifeatures.py::TrifeaturesDataModule.augment``):
#
#     transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8)
#     transforms.RandomGrayscale(p=0.2)
#     transforms.RandomApply([GaussianBlur([.1, 2.])], p=0.5)
#
# The implementations below are batched GPU equivalents.  Each `apply_*`
# function returns a new tensor (same shape as input) in [0, 1].
# ---------------------------------------------------------------------------

def _per_sample_gate(B: int, p: float, device) -> torch.Tensor:
    """``(B,)`` boolean mask: True at probability ``p``."""
    return torch.rand(B, device=device) < p


def color_jitter_batch(
    x: torch.Tensor,
    brightness: float = 0.4,
    contrast: float = 0.4,
    saturation: float = 0.4,
    hue: float = 0.1,
) -> torch.Tensor:
    """Batched GPU port of ``torchvision.transforms.ColorJitter`` semantics.

    The four sub-transforms are applied in a fresh random order *per sample*
    (matching torchvision >= 0.10 ColorJitter semantics).  Adjustments use:

        brightness factor in [max(0, 1-b), 1+b]
        contrast factor   in [max(0, 1-c), 1+c]
        saturation factor in [max(0, 1-s), 1+s]
        hue factor        in [-h, h]   (h in [0, 0.5])
    """
    if x.numel() == 0:
        return x
    B = x.shape[0]
    device = x.device

    # Sample factors once; permutation order then determines apply sequence.
    b_factor = torch.empty(B, device=device).uniform_(max(0.0, 1.0 - brightness), 1.0 + brightness)
    c_factor = torch.empty(B, device=device).uniform_(max(0.0, 1.0 - contrast), 1.0 + contrast)
    s_factor = torch.empty(B, device=device).uniform_(max(0.0, 1.0 - saturation), 1.0 + saturation)
    h_factor = torch.empty(B, device=device).uniform_(-hue, hue)

    # Per-sample fresh permutation of the four sub-transforms.  Permutation
    # order is sampled on CPU (small) and indexes a fixed function table.
    orders = torch.stack([torch.randperm(4) for _ in range(B)], dim=0)  # (B, 4)

    def apply_brightness(y, f):
        return (y * f.view(-1, 1, 1, 1)).clamp(0.0, 1.0)

    def apply_contrast(y, f):
        gray = (0.2989 * y[:, 0:1] + 0.5870 * y[:, 1:2] + 0.1140 * y[:, 2:3])
        mean = gray.mean(dim=(-1, -2), keepdim=True)
        return ((y - mean) * f.view(-1, 1, 1, 1) + mean).clamp(0.0, 1.0)

    def apply_saturation(y, f):
        gray = (0.2989 * y[:, 0:1] + 0.5870 * y[:, 1:2] + 0.1140 * y[:, 2:3])
        return ((y - gray) * f.view(-1, 1, 1, 1) + gray).clamp(0.0, 1.0)

    def apply_hue(y, f):
        # Hue shift via approximate RGB rotation (Rodrigues-like, fast).
        # Exact torchvision uses HSV conversion; the closed-form rotation
        # below is within ~1e-3 of it for these tiny shifts and is far
        # faster on GPU.  Hue knob is small (0.1).
        c = torch.cos(f * 2.0 * torch.pi).view(-1, 1, 1, 1)
        s_ = torch.sin(f * 2.0 * torch.pi).view(-1, 1, 1, 1)
        # Constants for the YIQ rotation matrix.
        cosA = c
        sinA = s_
        R, G, B_ = y[:, 0:1], y[:, 1:2], y[:, 2:3]
        ZR = (0.299 + 0.701 * cosA + 0.168 * sinA) * R \
           + (0.587 - 0.587 * cosA + 0.330 * sinA) * G \
           + (0.114 - 0.114 * cosA - 0.497 * sinA) * B_
        ZG = (0.299 - 0.299 * cosA - 0.328 * sinA) * R \
           + (0.587 + 0.413 * cosA + 0.035 * sinA) * G \
           + (0.114 - 0.114 * cosA + 0.292 * sinA) * B_
        ZB = (0.299 - 0.300 * cosA + 1.250 * sinA) * R \
           + (0.587 - 0.588 * cosA - 1.050 * sinA) * G \
           + (0.114 + 0.886 * cosA - 0.203 * sinA) * B_
        return torch.cat([ZR, ZG, ZB], dim=1).clamp(0.0, 1.0)

    fn_table = [apply_brightness, apply_contrast, apply_saturation, apply_hue]
    factor_table = [b_factor, c_factor, s_factor, h_factor]

    # Loop over the 4 application slots.  At each slot, for each sample we
    # apply whichever sub-transform sits at that position in its permutation.
    # We start from a fresh clone so the caller's tensor is not modified.
    out = x.clone()
    for slot in range(4):
        active_idx = orders[:, slot]  # (B,) which transform to apply
        for k in range(4):
            mask = (active_idx == k)
            if not mask.any():
                continue
            sub = out[mask]
            f = factor_table[k][mask]
            out_sub = fn_table[k](sub, f)
            out[mask] = out_sub
    return out


def random_grayscale_batch(x: torch.Tensor, p: float = 0.2) -> torch.Tensor:
    """Per-sample random grayscale.

    Equivalent to ``torchvision.transforms.RandomGrayscale(p=p)``: with prob
    ``p`` the image is replaced by its 3-channel luminance.
    """
    if p <= 0.0:
        return x
    B = x.shape[0]
    gate = _per_sample_gate(B, p, x.device).view(-1, 1, 1, 1)
    gray = (0.2989 * x[:, 0:1] + 0.5870 * x[:, 1:2] + 0.1140 * x[:, 2:3])
    gray3 = gray.expand_as(x)
    return torch.where(gate, gray3, x)


def gaussian_blur_batch(x: torch.Tensor,
                        sigma_range: Tuple[float, float] = (0.1, 2.0),
                        kernel_size: Optional[int] = None,
                        p: float = 0.5) -> torch.Tensor:
    """Per-sample Gaussian blur.

    Equivalent to ``transforms.RandomApply([GaussianBlur([.1, 2.])], p=p)``
    with a per-sample sigma drawn uniformly from ``sigma_range``.  The kernel
    size defaults to ~ ``2 * ceil(3 sigma_max) + 1`` (covers 99.7%).
    """
    if p <= 0.0:
        return x
    B, C, H, W = x.shape
    device = x.device
    if kernel_size is None:
        sigma_max = float(sigma_range[1])
        kernel_size = max(3, int(2 * (3 * sigma_max + 0.5) + 1) | 1)  # odd
    K = int(kernel_size)
    half = K // 2
    sigmas = torch.empty(B, device=device).uniform_(sigma_range[0], sigma_range[1])
    coords = torch.arange(K, device=device, dtype=x.dtype) - half
    g = torch.exp(-(coords.view(1, K) ** 2) / (2.0 * (sigmas.view(B, 1) ** 2)))
    g = g / g.sum(dim=1, keepdim=True)               # (B, K)
    # Per-sample separable conv via grouped conv with batched kernels.
    weight_h = g.view(B, 1, 1, K).expand(B, C, 1, K).reshape(B * C, 1, 1, K)
    weight_v = g.view(B, 1, K, 1).expand(B, C, K, 1).reshape(B * C, 1, K, 1)
    xx = x.reshape(1, B * C, H, W)
    xx = F.conv2d(xx, weight_h, padding=(0, half), groups=B * C)
    xx = F.conv2d(xx, weight_v, padding=(half, 0), groups=B * C)
    blurred = xx.reshape(B, C, H, W)
    gate = _per_sample_gate(B, p, device).view(-1, 1, 1, 1)
    return torch.where(gate, blurred, x)


# ---------------------------------------------------------------------------
# End-to-end augmentation profiles.
# ---------------------------------------------------------------------------

def simclr_augment(
    x: torch.Tensor,
    out_size: int,
    crop_scale: Tuple[float, float] = (0.08, 1.0),
    color_jitter: float = 0.4,
    color_jitter_p: float = 0.8,
    hue: float = 0.1,
    grayscale_p: float = 0.2,
    gaussian_blur_p: float = 0.5,
    gaussian_blur_sigma: Tuple[float, float] = (0.1, 2.0),
    flip_p: float = 0.5,
    normalize: bool = True,
) -> torch.Tensor:
    """Full SimCLR-style pipeline used by upstream Trifeatures (``augment=all``).

    Mirrors ``TrifeaturesDataModule.augment`` in
    ``InfMasking/dataset/trifeatures.py``:

        RandomResizedCrop(out_size, scale=(0.08, 1.0))
        RandomApply([ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8)
        RandomGrayscale(p=0.2)
        RandomApply([GaussianBlur([.1, 2.])], p=0.5)
        RandomHorizontalFlip(p=0.5)
        ToTensor + Normalize(ImageNet)
    """
    x = random_resized_crop_flip(x, out_size, scale=crop_scale, flip_p=flip_p)

    if color_jitter_p > 0 and color_jitter > 0:
        gate = _per_sample_gate(x.shape[0], color_jitter_p, x.device)
        if gate.any():
            sub = x[gate]
            jittered = color_jitter_batch(
                sub, brightness=color_jitter, contrast=color_jitter,
                saturation=color_jitter, hue=hue,
            )
            x = x.clone()
            x[gate] = jittered

    if grayscale_p > 0:
        x = random_grayscale_batch(x, p=grayscale_p)

    if gaussian_blur_p > 0:
        x = gaussian_blur_batch(x, sigma_range=gaussian_blur_sigma,
                                p=gaussian_blur_p)

    if normalize:
        x = normalize_imagenet(x)
    return x


def crop_flip_augment(
    x: torch.Tensor,
    out_size: int,
    crop_scale: Tuple[float, float] = (0.5, 1.0),
    flip_p: float = 0.5,
    normalize: bool = True,
) -> torch.Tensor:
    """Cheap augmentation: crop+flip only (no colour ops).

    Useful for the small-CNN @ 64x64 efficiency profile and for ablation,
    but **not** equivalent to upstream which uses the full SimCLR pipeline.
    """
    x = random_resized_crop_flip(x, out_size, scale=crop_scale, flip_p=flip_p)
    if normalize:
        x = normalize_imagenet(x)
    return x


# ---------------------------------------------------------------------------
# Per-pair synergy attributes (used by the relational-invalid sampler).
# ---------------------------------------------------------------------------

def pair_synergy_values(
    idx_pairs: np.ndarray,
    name_images: Sequence[str],
    synergy_attr: Tuple[str, str] = ("texture", "color"),
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-pair synergy attribute values on each modality side.

    Returns ``(mod1_syn_val, mod2_syn_val)`` int64 arrays of length
    ``len(idx_pairs)``. ``mod1_syn_val[i]`` is the value of
    ``synergy_attr[0]`` on the mod1 image of pair ``i``;
    ``mod2_syn_val[i]`` is the value of ``synergy_attr[1]`` on the mod2 image
    of pair ``i``.
    """
    targets = labels_from_filenames(name_images)  # (N_imgs, 3): shape, color, texture
    a0 = ATTR_TO_ID[synergy_attr[0]]
    a1 = ATTR_TO_ID[synergy_attr[1]]
    mod1 = targets[idx_pairs[:, 0], a0].astype(np.int64)
    mod2 = targets[idx_pairs[:, 1], a1].astype(np.int64)
    return mod1, mod2


# ---------------------------------------------------------------------------
# SynfoNCE candidate-set builder.
# ---------------------------------------------------------------------------

@dataclass
class CandidatePool:
    """The bookkeeping arrays for a SynfoNCE training step.

    ``pool_pair_idx``: ``(M,)`` Long, dataset-level pair indices in the pool.
        For samplers that build *synthetic* pool entries that do not
        correspond to a dataset pair (e.g. :class:`SyntheticRelationalCandidateBuilder`),
        this is a dummy tensor; consumers must instead use
        ``pool_image_idx_mod1`` / ``pool_image_idx_mod2``.
    ``anchor_pool_idx``: ``(B,)`` Long, positions of anchors inside the pool
        (always ``arange(B)`` here, since anchors are first).
    ``candidate_mask_mod1`` / ``_mod2``: ``(B, M)`` bool, ``True`` exactly at
        ``{anchor b} U N_{K_step}^{(d)}(b)`` positions.
    ``pool_image_idx_mod1`` / ``pool_image_idx_mod2``: optional ``(M,)`` Long
        arrays of image indices to look up directly in the GPU image cache
        for each pool position's mod1/mod2 side. Used by samplers that build
        *synthetic* (off-manifold) pairs whose mod1/mod2 image indices are
        not jointly enumerated by ``idx_pairs``. When None, train.py falls
        back to ``idx_pairs[pool_pair_idx]``.
    """
    pool_pair_idx: torch.Tensor
    anchor_pool_idx: torch.Tensor
    candidate_mask_mod1: torch.Tensor
    candidate_mask_mod2: torch.Tensor
    pool_image_idx_mod1: Optional[torch.Tensor] = None
    pool_image_idx_mod2: Optional[torch.Tensor] = None


class KNNCandidateBuilder:
    """Build the per-step SynfoNCE candidate pool from precomputed K=K_pool tables.

    For each anchor we sample ``K_step`` of its K_pool neighbours per modality.
    Anchors are placed at the front of the pool (positions ``0..B-1``).

    Equivalent to ``InfMasking/synfonce/dataset.py::SynfoNCECollator`` except:
        * tables are kept on GPU,
        * neighbour sub-sampling is done online (``K_step`` of ``K_pool``),
        * no PIL decode (we just return pool dataset-pair indices; train.py
          looks up images by index from the GPU cache).
    """

    def __init__(self, knn_mod1: torch.Tensor, knn_mod2: torch.Tensor,
                 k_step: int) -> None:
        assert knn_mod1.shape == knn_mod2.shape
        assert k_step >= 1
        assert k_step <= knn_mod1.shape[1], (
            f"k_step={k_step} > K_pool={knn_mod1.shape[1]}")
        self.knn_mod1 = knn_mod1.long().contiguous()
        self.knn_mod2 = knn_mod2.long().contiguous()
        self.k_pool = int(knn_mod1.shape[1])
        self.k_step = int(k_step)

    def to(self, device) -> "KNNCandidateBuilder":
        self.knn_mod1 = self.knn_mod1.to(device)
        self.knn_mod2 = self.knn_mod2.to(device)
        return self

    def __call__(self, anchor_pair_idx: torch.Tensor) -> CandidatePool:
        device = self.knn_mod1.device
        anchor_pair_idx = anchor_pair_idx.to(device).long()
        B = int(anchor_pair_idx.shape[0])
        K = self.k_step

        if K == self.k_pool:
            nbr1 = self.knn_mod1[anchor_pair_idx]  # (B, K)
            nbr2 = self.knn_mod2[anchor_pair_idx]
        else:
            sel1 = torch.randint(0, self.k_pool, (B, K), device=device)
            sel2 = torch.randint(0, self.k_pool, (B, K), device=device)
            nbr1 = torch.gather(self.knn_mod1[anchor_pair_idx], 1, sel1)
            nbr2 = torch.gather(self.knn_mod2[anchor_pair_idx], 1, sel2)

        # ------------------------------------------------------------------
        # Build the pool: anchors first (in batch order), then unique
        # non-anchor neighbour indices. Done on CPU to keep set logic simple;
        # the pool itself is small (typical M ~ B*(1+2*K_step) before dedup).
        # ------------------------------------------------------------------
        anchor_list: List[int] = anchor_pair_idx.tolist()
        seen = set(anchor_list)
        extras: List[int] = []
        for j in nbr1.flatten().tolist():
            if j in seen:
                continue
            seen.add(j)
            extras.append(j)
        for j in nbr2.flatten().tolist():
            if j in seen:
                continue
            seen.add(j)
            extras.append(j)
        pool_list = anchor_list + extras
        M = len(pool_list)
        pool_pair_idx = torch.as_tensor(pool_list, dtype=torch.long, device=device)

        # dataset-id -> pool-position lookup (vectorised scatter as in upstream).
        max_id = int(pool_pair_idx.max().item()) + 1
        id_to_pos = torch.full((max_id,), -1, dtype=torch.long, device=device)
        id_to_pos[pool_pair_idx] = torch.arange(M, dtype=torch.long, device=device)
        pos_nbr1 = id_to_pos[nbr1]  # (B, K)
        pos_nbr2 = id_to_pos[nbr2]

        cm1 = torch.zeros(B, M, dtype=torch.bool, device=device)
        cm2 = torch.zeros(B, M, dtype=torch.bool, device=device)
        ar = torch.arange(B, dtype=torch.long, device=device)
        cm1[ar, ar] = True
        cm2[ar, ar] = True
        cm1.scatter_(1, pos_nbr1, True)
        cm2.scatter_(1, pos_nbr2, True)

        return CandidatePool(
            pool_pair_idx=pool_pair_idx,
            anchor_pool_idx=torch.arange(B, dtype=torch.long, device=device),
            candidate_mask_mod1=cm1,
            candidate_mask_mod2=cm2,
        )


class RelationalInvalidCandidateBuilder:
    """SynfoNCE candidate pool whose negatives **break** the synergy relation.

    The :class:`KNNCandidateBuilder` draws conditional neighbours via cosine
    KNN in the frozen conditioner's feature space. On biased Trifeatures
    every training pair satisfies the deterministic synergy mapping ``f``
    and the KNN typically retrieves more pairs that also satisfy ``f`` -- so
    positives and negatives are indistinguishable to the contrast, and the
    SynfoNCE term carries no relational signal.

    This builder samples, for each anchor ``i`` and each conditioning side,
    ``k_step`` pair indices ``j`` such that

        * mod1-conditioning: ``(mod1_syn_val[i], mod2_syn_val[j]) NOT in f``;
        * mod2-conditioning: ``(mod1_syn_val[j], mod2_syn_val[i]) NOT in f``.

    Positives (the anchor's own pool slot) keep ``r(x_c, x_o^+) = 1`` because
    the training set is restricted to the biased pair regime.

    Args:
        mod1_syn_val, mod2_syn_val: ``(N_pairs,)`` Long tensors. Use
            :func:`pair_synergy_values` to build them from ``idx_pairs`` and
            ``name_images``.
        correlated_feature_pairs: The synergy mapping
            ``[(mod1_val, mod2_val), ...]`` as returned by
            :func:`build_idx_pairs`.
        k_step: Number of conditional negatives drawn per anchor per modality
            on every call. Sampling is with replacement to keep the cost
            negligible (the invalid pool is ~90% of the dataset in the
            default 10-value setup).
        seed: Optional seed for an internal generator on the chosen device,
            so step-to-step variation is reproducible.
    """

    def __init__(
        self,
        mod1_syn_val: torch.Tensor,
        mod2_syn_val: torch.Tensor,
        correlated_feature_pairs: Sequence[Tuple[int, int]],
        k_step: int,
        seed: Optional[int] = None,
    ) -> None:
        assert mod1_syn_val.shape == mod2_syn_val.shape
        assert k_step >= 1
        self.mod1_syn_val = mod1_syn_val.long().contiguous()
        self.mod2_syn_val = mod2_syn_val.long().contiguous()
        self.k_step = int(k_step)
        self.correlated_feature_pairs = tuple(
            (int(a), int(b)) for a, b in correlated_feature_pairs)
        self._cfp_set = set(self.correlated_feature_pairs)

        # For each mod1 synergy value v, ``invalid_for_mod1[v]`` is a Long
        # tensor of pair indices j whose mod2 synergy value c is NOT
        # f-paired with v (i.e. r(v, c) = 0). Same logic for the reverse
        # direction.
        invalid_for_mod1: Dict[int, torch.Tensor] = {}
        invalid_for_mod2: Dict[int, torch.Tensor] = {}
        mod1_vals = torch.unique(self.mod1_syn_val).tolist()
        mod2_vals = torch.unique(self.mod2_syn_val).tolist()
        for v in mod1_vals:
            v = int(v)
            mask = torch.ones_like(self.mod2_syn_val, dtype=torch.bool)
            for c in mod2_vals:
                c = int(c)
                if (v, c) in self._cfp_set:
                    mask &= (self.mod2_syn_val != c)
            invalid_for_mod1[v] = torch.nonzero(mask, as_tuple=False).flatten().long()
            if invalid_for_mod1[v].numel() == 0:
                raise RuntimeError(
                    f"RelationalInvalidCandidateBuilder: empty invalid pool "
                    f"for mod1 synergy value {v}; correlated_feature_pairs is "
                    f"fully covering."
                )
        for v in mod2_vals:
            v = int(v)
            mask = torch.ones_like(self.mod1_syn_val, dtype=torch.bool)
            for t in mod1_vals:
                t = int(t)
                if (t, v) in self._cfp_set:
                    mask &= (self.mod1_syn_val != t)
            invalid_for_mod2[v] = torch.nonzero(mask, as_tuple=False).flatten().long()
            if invalid_for_mod2[v].numel() == 0:
                raise RuntimeError(
                    f"RelationalInvalidCandidateBuilder: empty invalid pool "
                    f"for mod2 synergy value {v}; correlated_feature_pairs is "
                    f"fully covering."
                )
        self.invalid_for_mod1 = invalid_for_mod1
        self.invalid_for_mod2 = invalid_for_mod2
        self._gen: Optional[torch.Generator] = None
        self._seed = seed

    def to(self, device) -> "RelationalInvalidCandidateBuilder":
        self.mod1_syn_val = self.mod1_syn_val.to(device)
        self.mod2_syn_val = self.mod2_syn_val.to(device)
        self.invalid_for_mod1 = {k: v.to(device) for k, v in self.invalid_for_mod1.items()}
        self.invalid_for_mod2 = {k: v.to(device) for k, v in self.invalid_for_mod2.items()}
        if self._seed is not None:
            self._gen = torch.Generator(device=device)
            self._gen.manual_seed(int(self._seed))
        return self

    def __call__(self, anchor_pair_idx: torch.Tensor) -> CandidatePool:
        device = self.mod1_syn_val.device
        anchor_pair_idx = anchor_pair_idx.to(device).long()
        B = int(anchor_pair_idx.shape[0])
        K = self.k_step

        # Per-anchor conditioning-side synergy values.
        anchor_mod1 = self.mod1_syn_val[anchor_pair_idx]  # (B,)
        anchor_mod2 = self.mod2_syn_val[anchor_pair_idx]

        # Sample K invalid neighbours per anchor per direction. Looping
        # over the unique conditioning values (at most ~10) and gathering
        # the matching anchors keeps this O(|values| * B*K) and avoids
        # building a (B, max_pool_size) intermediate.
        nbr1 = torch.empty(B, K, dtype=torch.long, device=device)
        nbr2 = torch.empty(B, K, dtype=torch.long, device=device)
        gen = self._gen
        for v, pool in self.invalid_for_mod1.items():
            sel = (anchor_mod1 == v).nonzero(as_tuple=False).flatten()
            if sel.numel() == 0:
                continue
            n = int(pool.numel())
            r = torch.randint(0, n, (int(sel.numel()), K),
                              device=device, generator=gen)
            nbr1[sel] = pool[r]
        for v, pool in self.invalid_for_mod2.items():
            sel = (anchor_mod2 == v).nonzero(as_tuple=False).flatten()
            if sel.numel() == 0:
                continue
            n = int(pool.numel())
            r = torch.randint(0, n, (int(sel.numel()), K),
                              device=device, generator=gen)
            nbr2[sel] = pool[r]

        # Build the pool: anchors first, then unique non-anchor neighbours.
        anchor_list: List[int] = anchor_pair_idx.tolist()
        seen = set(anchor_list)
        extras: List[int] = []
        for j in nbr1.flatten().tolist():
            if j in seen:
                continue
            seen.add(j); extras.append(j)
        for j in nbr2.flatten().tolist():
            if j in seen:
                continue
            seen.add(j); extras.append(j)
        pool_list = anchor_list + extras
        M = len(pool_list)
        pool_pair_idx = torch.as_tensor(pool_list, dtype=torch.long, device=device)

        # Scatter masks (identical to KNNCandidateBuilder).
        max_id = int(pool_pair_idx.max().item()) + 1
        id_to_pos = torch.full((max_id,), -1, dtype=torch.long, device=device)
        id_to_pos[pool_pair_idx] = torch.arange(M, dtype=torch.long, device=device)
        pos_nbr1 = id_to_pos[nbr1]
        pos_nbr2 = id_to_pos[nbr2]
        cm1 = torch.zeros(B, M, dtype=torch.bool, device=device)
        cm2 = torch.zeros(B, M, dtype=torch.bool, device=device)
        ar = torch.arange(B, dtype=torch.long, device=device)
        cm1[ar, ar] = True
        cm2[ar, ar] = True
        cm1.scatter_(1, pos_nbr1, True)
        cm2.scatter_(1, pos_nbr2, True)

        return CandidatePool(
            pool_pair_idx=pool_pair_idx,
            anchor_pool_idx=torch.arange(B, dtype=torch.long, device=device),
            candidate_mask_mod1=cm1,
            candidate_mask_mod2=cm2,
        )


# ---------------------------------------------------------------------------
# Synthetic-pair sampler (`negative_sampler="synthetic_relational"`).
# ---------------------------------------------------------------------------
#
# Key idea (issue #?? in `DEVIATIONS.md`): given a positive pair
# ``(x_a^1, x_a^2)`` with attributes ``(s_a, c1_a, t1_a)`` on mod1 and
# ``(s_a, c2_a, t2_a)`` on mod2 (under ``share_attr=shape``,
# ``synergy_attr=("texture","color")``, ``c2_a = f(t1_a)``), build the
# negatives so that **every attribute except the synergy-constituting one is
# byte-pinned to the anchor**.
#
# * mod1-cond negatives: keep mod1 byte-identical to ``x_a^1`` and pair with
#   a mod2 image that has the same shape ``s_a`` and texture ``t2_a`` as the
#   anchor's mod2 but a *different* color ``c != f(t1_a)``. There are at
#   most ``num_colors - 1 = 9`` such colors. Multiple image instances per
#   ``(s_a, c, t2_a)`` exist in the dataset (3 per attribute tuple); we
#   randomly draw one per step so over many steps every instance is used.
# * mod2-cond negatives: symmetric -- mod2 byte-identical to ``x_a^2`` and
#   mod1 picked with attrs ``(s_a, c1_a, t)`` for ``t != t1_a``.
#
# This yields exactly ``num_vals - 1`` negatives per anchor per direction
# (default 9), and across all anchors with a given mod1 texture ``t`` the
# negative-side color set is ``{c : c != f(t)}``: every color is used as
# negative for the 9 anchors whose mod1-texture is not ``f^{-1}(c)``, and as
# positive for the 1 anchor whose mod1-texture *is* ``f^{-1}(c)``. So
# **across anchors each color appears equally often as positive and
# negative**, which forces the model to use the *conditional* mapping rather
# than a marginal color prior.
#
# Implementation notes:
# * The pool's mod1-side / mod2-side image indices are returned via the
#   ``CandidatePool.pool_image_idx_mod{1,2}`` extra fields. Each anchor's
#   mod1 image appears at multiple pool positions (anchor + mod1-cond
#   negatives), enabling train.py to dedupe per-modality encoder forwards
#   when running the efficient image-based encoding path.


def build_image_attr_index(
    name_images: Sequence[str],
) -> Dict[Tuple[int, int, int], np.ndarray]:
    """Map ``(shape, color, texture)`` -> array of image indices.

    Used by :class:`SyntheticRelationalCandidateBuilder` to look up image
    instances matching a given attribute tuple in O(1).
    """
    attrs = labels_from_filenames(name_images)
    idx_by_attr: Dict[Tuple[int, int, int], List[int]] = {}
    for i in range(attrs.shape[0]):
        key = (int(attrs[i, 0]), int(attrs[i, 1]), int(attrs[i, 2]))
        idx_by_attr.setdefault(key, []).append(i)
    return {k: np.asarray(v, dtype=np.int64) for k, v in idx_by_attr.items()}


class SyntheticRelationalCandidateBuilder:
    """SynfoNCE candidate pool whose negatives are **synthetic** pairs with
    every marginal pinned to the anchor and only the synergy-constitutive
    feature varying.

    Compared to :class:`RelationalInvalidCandidateBuilder` -- which picks an
    *existing* training pair ``j`` whose synergy attrs break the relation
    with the anchor's synergy attrs -- this builder constructs *off-manifold*
    pairs where:

      * mod1-cond negatives are ``(x_a^1, x^2)`` with ``x^2`` chosen so that
        its shape and ``synergy_attr[0]`` are equal to the anchor's mod2,
        and its ``synergy_attr[1]`` is anything *except* the anchor's. In
        the default Trifeatures setup that means mod2 shape and texture are
        pinned to the anchor and only mod2 *color* varies.
      * mod2-cond negatives are symmetric: ``(x^1, x_a^2)`` with ``x^1``'s
        shape and ``synergy_attr[1]`` pinned and only ``synergy_attr[0]``
        varying.

    Two consequences:
      1. *Within* each anchor's contrast set, **no unique attribute other
         than the synergy-constitutive one differs**, so the model cannot
         minimise SynfoNCE by exploiting marginal-information shortcuts.
      2. *Across* anchors, the negative-side synergy values are balanced
         (each of the 10 values acts as "wrong" for 9 anchors and "right"
         for 1), so the model cannot exploit marginal frequencies either.

    Args:
        name_images: ``self.name_images`` from train data.
        idx_pairs: ``(N_pairs, 2)`` Long tensor of dataset pair indices
            (mod1_image_idx, mod2_image_idx). Used to look up the anchor
            pair's mod1 / mod2 image indices and attributes.
        correlated_feature_pairs: The synergy mapping
            ``[(syn0_val, syn1_val), ...]``; ``syn0`` is on mod1, ``syn1`` on mod2.
        synergy_attr: e.g. ``("texture", "color")``.
        share_attr: e.g. ``"shape"``.
        directions: Which negatives to construct. One of:
            * ``"mod1"``: only mod1-cond negatives (mod1 pinned, mod2 varied).
            * ``"mod2"``: only mod2-cond negatives.
            * ``"both"``: both kinds (default; gives ``2 * (num_vals - 1)``
              negatives per anchor and the strongest signal).
        pin_marginals: If True (default, the original behaviour), the
            non-conditioning side's marginal attributes
            (``share_attr`` and ``synergy_attr[0]`` for mod1-cond,
             ``share_attr`` and ``synergy_attr[1]`` for mod2-cond) are
            byte-pinned to the anchor's values; only the
            synergy-constitutive attribute on the varying side changes,
            with one negative per "wrong" synergy value. If False, those
            marginals are allowed to vary uniformly across the dataset:
            for each ``c != f(t1_a)`` (mod1-cond) the mod2 negative image
            is drawn uniformly from all images with that color, regardless
            of shape and texture (and symmetrically for mod2-cond). The
            number of negatives per anchor per direction stays the same
            (``num_vals - 1``), only the marginal-pinning constraint is
            lifted. False negatives (negatives whose synergy attribute on
            the varying side equals the relation-required value) are still
            excluded by construction, so positives remain unique.
        seed: Optional seed for the internal ``numpy`` rng (instance pick
            per step).
    """

    def __init__(
        self,
        name_images: Sequence[str],
        idx_pairs: torch.Tensor,
        correlated_feature_pairs: Sequence[Tuple[int, int]],
        synergy_attr: Tuple[str, str] = ("texture", "color"),
        share_attr: str = "shape",
        directions: str = "both",
        pin_marginals: bool = True,
        seed: Optional[int] = None,
    ) -> None:
        if directions not in ("mod1", "mod2", "both"):
            raise ValueError(
                f"directions must be one of 'mod1' / 'mod2' / 'both', got {directions!r}")
        self.name_images = list(name_images)
        self.idx_pairs = idx_pairs.long().detach().cpu().contiguous()
        self.img_attrs = labels_from_filenames(self.name_images)  # (N_imgs, 3): shape, color, texture
        self.correlated_feature_pairs = tuple(
            (int(a), int(b)) for a, b in correlated_feature_pairs)
        self.synergy_attr = tuple(synergy_attr)
        self.share_attr = str(share_attr)
        self.directions = directions
        self.pin_marginals = bool(pin_marginals)

        self._syn0_col = ATTR_TO_ID[synergy_attr[0]]
        self._syn1_col = ATTR_TO_ID[synergy_attr[1]]
        self._share_col = ATTR_TO_ID[share_attr]

        self._f_map = {int(a): int(b) for a, b in self.correlated_feature_pairs}
        self._finv_map = {int(b): int(a) for a, b in self.correlated_feature_pairs}

        # Per-attribute-tuple image-index lookup.
        self._idx_by_attr = build_image_attr_index(self.name_images)

        # All possible synergy-attribute values (typically [0..9]).
        self._syn0_vals = sorted({int(a) for a, b in self.correlated_feature_pairs})
        self._syn1_vals = sorted({int(b) for a, b in self.correlated_feature_pairs})

        # Pre-compute, for every anchor pair index i, the lists of candidate
        # image indices for each (negative-side synergy attribute value).
        # This lets ``__call__`` be O(B * num_vals) instead of O(B * num_vals * N).
        # mod1_neg_per_pair[i] is a dict {color c -> array of mod2 image indices
        #   with attrs (s_i, c, t2_i) for c != f(t1_i)}.
        # mod2_neg_per_pair[i] is a dict {texture t -> array of mod1 image indices
        #   with attrs (s_i, c1_i, t) for t != t1_i}.
        N = int(self.idx_pairs.shape[0])
        mod1_a = self.idx_pairs[:, 0].numpy()
        mod2_a = self.idx_pairs[:, 1].numpy()
        attrs_mod1 = self.img_attrs[mod1_a]  # (N, 3): shape, color, texture
        attrs_mod2 = self.img_attrs[mod2_a]

        self._mod1_neg_per_pair: List[Dict[int, np.ndarray]] = []
        self._mod2_neg_per_pair: List[Dict[int, np.ndarray]] = []
        # Global per-synergy-value image-index lookups, used by the
        # unpinned-marginals path (``pin_marginals=False``). Each entry maps
        # a synergy-attribute value to all image indices in the dataset that
        # carry that value, regardless of shape / other-synergy-attribute.
        # Cheap to materialise (typically 10 keys, ~300 ints each on
        # Trifeatures), so we always build it when needed.
        self._images_by_syn1: Dict[int, np.ndarray] = {}
        self._images_by_syn0: Dict[int, np.ndarray] = {}
        if not self.pin_marginals:
            syn1_col = self.img_attrs[:, self._syn1_col]
            syn0_col_vec = self.img_attrs[:, self._syn0_col]
            for v in self._syn1_vals:
                arr = np.nonzero(syn1_col == v)[0].astype(np.int64)
                if arr.size == 0:
                    raise RuntimeError(
                        f"SyntheticRelationalCandidateBuilder(pin_marginals=False): "
                        f"no image in the dataset has {synergy_attr[1]}={v}.")
                self._images_by_syn1[v] = arr
            for v in self._syn0_vals:
                arr = np.nonzero(syn0_col_vec == v)[0].astype(np.int64)
                if arr.size == 0:
                    raise RuntimeError(
                        f"SyntheticRelationalCandidateBuilder(pin_marginals=False): "
                        f"no image in the dataset has {synergy_attr[0]}={v}.")
                self._images_by_syn0[v] = arr

        missing_mod1 = 0   # (s, c, t) tuples missing for mod1-cond direction
        missing_mod2 = 0
        empty_mod1_anchors: List[int] = []
        empty_mod2_anchors: List[int] = []
        if self.pin_marginals:
            for i in range(N):
                s_i = int(attrs_mod1[i, self._share_col])
                c1_i = int(attrs_mod1[i, self._syn1_col])
                t1_i = int(attrs_mod1[i, self._syn0_col])
                c2_i = int(attrs_mod2[i, self._syn1_col])
                t2_i = int(attrs_mod2[i, self._syn0_col])
                forbidden_c = self._f_map[t1_i]
                forbidden_t = t1_i

                mod1_dict: Dict[int, np.ndarray] = {}
                if directions in ("mod1", "both"):
                    # mod2-side candidates: attrs (s_i, c, t2_i) for c != f(t1_i).
                    for c in self._syn1_vals:
                        if c == forbidden_c:
                            continue
                        attr_tuple = [0, 0, 0]
                        attr_tuple[self._share_col] = s_i
                        attr_tuple[self._syn1_col] = c
                        attr_tuple[self._syn0_col] = t2_i
                        lk = (attr_tuple[0], attr_tuple[1], attr_tuple[2])
                        arr = self._idx_by_attr.get(lk)
                        if arr is None or arr.size == 0:
                            missing_mod1 += 1
                        else:
                            mod1_dict[c] = arr
                    if not mod1_dict:
                        empty_mod1_anchors.append(i)
                self._mod1_neg_per_pair.append(mod1_dict)

                mod2_dict: Dict[int, np.ndarray] = {}
                if directions in ("mod2", "both"):
                    for t in self._syn0_vals:
                        if t == forbidden_t:
                            continue
                        attr_tuple = [0, 0, 0]
                        attr_tuple[self._share_col] = s_i
                        attr_tuple[self._syn1_col] = c1_i
                        attr_tuple[self._syn0_col] = t
                        lk = (attr_tuple[0], attr_tuple[1], attr_tuple[2])
                        arr = self._idx_by_attr.get(lk)
                        if arr is None or arr.size == 0:
                            missing_mod2 += 1
                        else:
                            mod2_dict[t] = arr
                    if not mod2_dict:
                        empty_mod2_anchors.append(i)
                self._mod2_neg_per_pair.append(mod2_dict)

            # The Trifeatures dataset enumerates only a subset of all
            # (shape, color, texture) combinations (~80%): some required tuples
            # for the pinned-marginal negatives simply don't exist. We *skip*
            # those rather than fail, and report coverage. We DO fail if some
            # anchor has zero available negatives in a needed direction (an
            # empty contrast set is unrecoverable).
            if empty_mod1_anchors:
                raise RuntimeError(
                    f"SyntheticRelationalCandidateBuilder: {len(empty_mod1_anchors)} "
                    f"anchors have ZERO mod1-cond negative candidates (no image "
                    f"with attrs (shape_a, c, texture_a) exists for any "
                    f"c != f(t1_a)). Try directions='mod2' or relax pinning."
                )
            if empty_mod2_anchors:
                raise RuntimeError(
                    f"SyntheticRelationalCandidateBuilder: {len(empty_mod2_anchors)} "
                    f"anchors have ZERO mod2-cond negative candidates. Try "
                    f"directions='mod1' or relax pinning."
                )
            # Coverage report (info only).
            total_required_mod1 = (
                N * (len(self._syn1_vals) - 1) if directions in ("mod1", "both") else 0)
            total_required_mod2 = (
                N * (len(self._syn0_vals) - 1) if directions in ("mod2", "both") else 0)
            if missing_mod1 or missing_mod2:
                print(
                    f"[SyntheticRelationalCandidateBuilder] coverage: "
                    f"mod1-cond {total_required_mod1 - missing_mod1}/"
                    f"{total_required_mod1} pinned-marginal negatives available "
                    f"({missing_mod1} missing); mod2-cond "
                    f"{total_required_mod2 - missing_mod2}/{total_required_mod2} "
                    f"({missing_mod2} missing). Missing tuples are skipped per "
                    f"anchor; per-anchor negative counts vary slightly."
                )

        self._device: torch.device = torch.device("cpu")
        self._rng = np.random.default_rng(seed)

    # NOTE: ``mod1_syn_val`` / ``mod2_syn_val`` / ``correlated_feature_pairs``
    # are exposed so that train.py can also call
    # :func:`assert_synthetic_relational_validity` with the same handles as
    # for :class:`RelationalInvalidCandidateBuilder`. They're computed lazily
    # from ``self.img_attrs``.
    @property
    def mod1_syn_val(self) -> torch.Tensor:
        v = self.img_attrs[self.idx_pairs[:, 0].numpy(), self._syn0_col].astype(np.int64)
        return torch.from_numpy(v).to(self._device)

    @property
    def mod2_syn_val(self) -> torch.Tensor:
        v = self.img_attrs[self.idx_pairs[:, 1].numpy(), self._syn1_col].astype(np.int64)
        return torch.from_numpy(v).to(self._device)

    def to(self, device) -> "SyntheticRelationalCandidateBuilder":
        self._device = torch.device(device)
        return self

    def __call__(self, anchor_pair_idx: torch.Tensor) -> CandidatePool:
        device = self._device
        anchor_pair_idx_cpu = anchor_pair_idx.detach().cpu().long()
        B = int(anchor_pair_idx_cpu.shape[0])
        anchor_pairs_np = self.idx_pairs[anchor_pair_idx_cpu].numpy()  # (B, 2)
        mod1_a_idx = anchor_pairs_np[:, 0]
        mod2_a_idx = anchor_pairs_np[:, 1]

        n_mod1_neg = (len(self._syn1_vals) - 1) if self.directions in ("mod1", "both") else 0
        n_mod2_neg = (len(self._syn0_vals) - 1) if self.directions in ("mod2", "both") else 0

        # Build flat pool image-index lists (mod1 side / mod2 side).
        # Positions 0..B-1: anchors.
        # Positions B..B + B*n_mod1_neg - 1: mod1-cond negatives, grouped by anchor.
        # Positions B + B*n_mod1_neg ... : mod2-cond negatives.
        pool_mod1 = list(map(int, mod1_a_idx))
        pool_mod2 = list(map(int, mod2_a_idx))

        # We'll record candidate-mask row-offsets per anchor for mod1-cond / mod2-cond.
        mod1_offsets: List[List[int]] = []  # per anchor: pool positions of mod1-cond negs
        mod2_offsets: List[List[int]] = []

        if n_mod1_neg > 0:
            for b in range(B):
                ai = int(anchor_pair_idx_cpu[b].item())
                base = len(pool_mod1)
                if self.pin_marginals:
                    cand_dict = self._mod1_neg_per_pair[ai]
                    colors = sorted(cand_dict.keys())
                    for c in colors:
                        arr = cand_dict[c]
                        sel = int(arr[self._rng.integers(0, arr.size)])
                        pool_mod1.append(int(mod1_a_idx[b]))  # mod1 stays = anchor's mod1
                        pool_mod2.append(sel)
                    n = len(colors)
                else:
                    # Unpinned: mod1 still = anchor's mod1 (the conditioning
                    # side), but mod2 marginals (shape + synergy_attr[0])
                    # vary freely. For each c != f(t1_a) draw one image
                    # uniformly from all images with that color.
                    t1_a = int(self.img_attrs[int(mod1_a_idx[b]), self._syn0_col])
                    forbidden_c = self._f_map[t1_a]
                    n = 0
                    for c in self._syn1_vals:
                        if c == forbidden_c:
                            continue
                        arr = self._images_by_syn1[c]
                        sel = int(arr[self._rng.integers(0, arr.size)])
                        pool_mod1.append(int(mod1_a_idx[b]))
                        pool_mod2.append(sel)
                        n += 1
                mod1_offsets.append(list(range(base, base + n)))
        else:
            mod1_offsets = [[] for _ in range(B)]

        if n_mod2_neg > 0:
            for b in range(B):
                ai = int(anchor_pair_idx_cpu[b].item())
                base = len(pool_mod1)
                if self.pin_marginals:
                    cand_dict = self._mod2_neg_per_pair[ai]
                    texs = sorted(cand_dict.keys())
                    for t in texs:
                        arr = cand_dict[t]
                        sel = int(arr[self._rng.integers(0, arr.size)])
                        pool_mod1.append(sel)                       # mod1 = synthetic-alt
                        pool_mod2.append(int(mod2_a_idx[b]))         # mod2 stays = anchor's mod2
                    n = len(texs)
                else:
                    # Unpinned: mod2 still = anchor's mod2 (the conditioning
                    # side), but mod1 marginals (shape + synergy_attr[1])
                    # vary freely. For each t != t1_a (the texture that
                    # would form a true positive with anchor's mod2 color)
                    # draw one image uniformly from all images with that
                    # texture.
                    t1_a = int(self.img_attrs[int(mod1_a_idx[b]), self._syn0_col])
                    forbidden_t = t1_a
                    n = 0
                    for t in self._syn0_vals:
                        if t == forbidden_t:
                            continue
                        arr = self._images_by_syn0[t]
                        sel = int(arr[self._rng.integers(0, arr.size)])
                        pool_mod1.append(sel)
                        pool_mod2.append(int(mod2_a_idx[b]))
                        n += 1
                mod2_offsets.append(list(range(base, base + n)))
        else:
            mod2_offsets = [[] for _ in range(B)]

        M = len(pool_mod1)
        cm1 = torch.zeros(B, M, dtype=torch.bool)
        cm2 = torch.zeros(B, M, dtype=torch.bool)
        for b in range(B):
            cm1[b, b] = True
            cm2[b, b] = True
            for p in mod1_offsets[b]:
                cm1[b, p] = True
            for p in mod2_offsets[b]:
                cm2[b, p] = True

        pool_image_idx_mod1 = torch.as_tensor(pool_mod1, dtype=torch.long, device=device)
        pool_image_idx_mod2 = torch.as_tensor(pool_mod2, dtype=torch.long, device=device)
        cm1 = cm1.to(device)
        cm2 = cm2.to(device)
        # ``pool_pair_idx`` is a dummy (-1) for synthetic positions; only the
        # anchor block (first B) carries a real dataset pair index, which we
        # still set for any consumer that needs it.
        pool_pair_idx = torch.full((M,), -1, dtype=torch.long, device=device)
        pool_pair_idx[:B] = anchor_pair_idx_cpu.to(device)

        return CandidatePool(
            pool_pair_idx=pool_pair_idx,
            anchor_pool_idx=torch.arange(B, dtype=torch.long, device=device),
            candidate_mask_mod1=cm1,
            candidate_mask_mod2=cm2,
            pool_image_idx_mod1=pool_image_idx_mod1,
            pool_image_idx_mod2=pool_image_idx_mod2,
        )


def assert_synthetic_relational_validity(
    pool: CandidatePool,
    anchor_pair_idx: torch.Tensor,
    img_attrs: np.ndarray,
    correlated_feature_pairs: Sequence[Tuple[int, int]],
    idx_pairs: torch.Tensor,
    synergy_attr: Tuple[str, str] = ("texture", "color"),
    share_attr: str = "shape",
    pin_marginals: bool = True,
) -> None:
    """Assert the SyntheticRelationalCandidateBuilder contract on a sample.

    For each anchor ``b`` in the batch:

      * ``pool.pool_image_idx_mod{1,2}[anchor_pool_idx[b]]`` equals the
        anchor's (mod1, mod2) image indices (positives are byte-identical).
      * for every mod1-cond candidate (``candidate_mask_mod1[b, p]`` True
        and ``p != anchor_pool_idx[b]``):
            - ``pool_image_idx_mod1[p] == anchor_mod1_idx`` (mod1 pinned)
            - if ``pin_marginals``: ``shape(x_p^2) == s_a`` and
              ``synergy_attr[0](x_p^2) == t2_a`` (mod2 marginals pinned)
            - ``synergy_attr[1](x_p^2) != f(t1_a)`` (relation broken)
      * for every mod2-cond candidate: symmetric.

    With ``pin_marginals=False`` the marginal-pinning checks are skipped;
    only the conditioning-side pinning and the false-negative-exclusion
    (relation broken) checks remain. This matches the
    ``pin_marginals=False`` mode of
    :class:`SyntheticRelationalCandidateBuilder`.
    """
    cfp_set = {(int(a), int(b)) for a, b in correlated_feature_pairs}
    f_map = {int(a): int(b) for a, b in correlated_feature_pairs}
    assert pool.pool_image_idx_mod1 is not None and pool.pool_image_idx_mod2 is not None, (
        "assert_synthetic_relational_validity: pool must carry pool_image_idx_mod{1,2}")
    cm1 = pool.candidate_mask_mod1.cpu()
    cm2 = pool.candidate_mask_mod2.cpu()
    pmi1 = pool.pool_image_idx_mod1.cpu().tolist()
    pmi2 = pool.pool_image_idx_mod2.cpu().tolist()
    apool = pool.anchor_pool_idx.cpu().tolist()
    anchor_pair_l = anchor_pair_idx.cpu().tolist()
    idx_pairs_l = idx_pairs.cpu().tolist()

    syn0_col = ATTR_TO_ID[synergy_attr[0]]
    syn1_col = ATTR_TO_ID[synergy_attr[1]]
    share_col = ATTR_TO_ID[share_attr]

    B = int(cm1.shape[0])
    for b in range(B):
        ai = int(anchor_pair_l[b])
        mod1_a_idx, mod2_a_idx = idx_pairs_l[ai]
        a_attr_mod1 = img_attrs[mod1_a_idx]
        a_attr_mod2 = img_attrs[mod2_a_idx]
        s_a = int(a_attr_mod1[share_col])
        c1_a = int(a_attr_mod1[syn1_col])
        t1_a = int(a_attr_mod1[syn0_col])
        c2_a = int(a_attr_mod2[syn1_col])
        t2_a = int(a_attr_mod2[syn0_col])

        ap = int(apool[b])
        # Positive is byte-identical to anchor pair.
        assert pmi1[ap] == mod1_a_idx, (
            f"anchor b={b}: positive pool position {ap} has mod1 image "
            f"{pmi1[ap]} != anchor's mod1 image {mod1_a_idx}.")
        assert pmi2[ap] == mod2_a_idx, (
            f"anchor b={b}: positive pool position {ap} has mod2 image "
            f"{pmi2[ap]} != anchor's mod2 image {mod2_a_idx}.")
        assert (t1_a, c2_a) in cfp_set, (
            f"anchor b={b}: positive pair (t1={t1_a}, c2={c2_a}) is not in "
            f"correlated_feature_pairs (the training set is supposed to be "
            f"biased)."
        )

        # mod1-cond candidates: candidate_mask_mod1[b] True, excluding anchor.
        for p in cm1[b].nonzero(as_tuple=False).flatten().tolist():
            if p == ap:
                continue
            assert pmi1[p] == mod1_a_idx, (
                f"anchor b={b}, mod1-cond neg p={p}: mod1 image {pmi1[p]} "
                f"!= anchor mod1 {mod1_a_idx} (conditioning side NOT pinned).")
            neg_attr_mod2 = img_attrs[pmi2[p]]
            if pin_marginals:
                assert int(neg_attr_mod2[share_col]) == s_a, (
                    f"anchor b={b}, mod1-cond neg p={p}: shape mismatch.")
                assert int(neg_attr_mod2[syn0_col]) == t2_a, (
                    f"anchor b={b}, mod1-cond neg p={p}: mod2 synergy_attr[0] "
                    f"(texture) {int(neg_attr_mod2[syn0_col])} != anchor t2={t2_a}.")
            c_neg = int(neg_attr_mod2[syn1_col])
            assert c_neg != f_map[t1_a], (
                f"anchor b={b}, mod1-cond neg p={p}: mod2 color {c_neg} "
                f"matches f(t1={t1_a})={f_map[t1_a]} -- relation NOT broken.")

        # mod2-cond candidates.
        for p in cm2[b].nonzero(as_tuple=False).flatten().tolist():
            if p == ap:
                continue
            assert pmi2[p] == mod2_a_idx, (
                f"anchor b={b}, mod2-cond neg p={p}: mod2 image {pmi2[p]} "
                f"!= anchor mod2 {mod2_a_idx} (conditioning side NOT pinned).")
            neg_attr_mod1 = img_attrs[pmi1[p]]
            if pin_marginals:
                assert int(neg_attr_mod1[share_col]) == s_a, (
                    f"anchor b={b}, mod2-cond neg p={p}: shape mismatch.")
                assert int(neg_attr_mod1[syn1_col]) == c1_a, (
                    f"anchor b={b}, mod2-cond neg p={p}: mod1 synergy_attr[1] "
                    f"(color) {int(neg_attr_mod1[syn1_col])} != anchor c1={c1_a}.")
            t_neg = int(neg_attr_mod1[syn0_col])
            assert t_neg != t1_a, (
                f"anchor b={b}, mod2-cond neg p={p}: mod1 texture {t_neg} "
                f"matches anchor t1={t1_a} -- relation NOT broken.")


def assert_relational_contrast_validity(
    pool: CandidatePool,
    anchor_pair_idx: torch.Tensor,
    mod1_syn_val: torch.Tensor,
    mod2_syn_val: torch.Tensor,
    correlated_feature_pairs: Sequence[Tuple[int, int]],
) -> None:
    """Assert positives are rule-valid and all non-anchor candidates are rule-invalid.

    Used by :func:`trifeatures_fast.train.train` (one-shot, on the first
    SynfoNCE training step) and by ``tests/test_relational_invalid_sampler.py``.
    """
    cfp = {(int(a), int(b)) for a, b in correlated_feature_pairs}
    device = pool.candidate_mask_mod1.device
    anchor_pair_idx = anchor_pair_idx.to(device).long()
    B = int(anchor_pair_idx.shape[0])
    arange_b = torch.arange(B, device=device)
    assert pool.candidate_mask_mod1[arange_b, pool.anchor_pool_idx].all().item()
    assert pool.candidate_mask_mod2[arange_b, pool.anchor_pool_idx].all().item()

    pool_pair_l = pool.pool_pair_idx.tolist()
    anchor_pair_l = anchor_pair_idx.tolist()
    cm1 = pool.candidate_mask_mod1.cpu()
    cm2 = pool.candidate_mask_mod2.cpu()
    anchor_pool_idx_l = pool.anchor_pool_idx.tolist()
    mod1_cpu = mod1_syn_val.cpu()
    mod2_cpu = mod2_syn_val.cpu()
    for b in range(B):
        ai = int(anchor_pair_l[b])
        t_a = int(mod1_cpu[ai].item())
        c_a = int(mod2_cpu[ai].item())
        row1 = cm1[b].clone()
        row1[anchor_pool_idx_l[b]] = False
        for p in row1.nonzero(as_tuple=False).flatten().tolist():
            j = int(pool_pair_l[p])
            c_j = int(mod2_cpu[j].item())
            assert (t_a, c_j) not in cfp, (
                f"relational_invalid: anchor {ai} mod1={t_a} contrasted "
                f"against neighbour {j} mod2={c_j} but (t,c) in correlated "
                f"feature pairs (r=1).")
        row2 = cm2[b].clone()
        row2[anchor_pool_idx_l[b]] = False
        for p in row2.nonzero(as_tuple=False).flatten().tolist():
            j = int(pool_pair_l[p])
            t_j = int(mod1_cpu[j].item())
            assert (t_j, c_a) not in cfp, (
                f"relational_invalid: anchor {ai} mod2={c_a} contrasted "
                f"against neighbour {j} mod1={t_j} but (t,c) in correlated "
                f"feature pairs (r=1).")


# ---------------------------------------------------------------------------
# Convenience: gather images for a (B, 2) pair-index tensor.
# ---------------------------------------------------------------------------

def gather_pair_images(images: torch.Tensor,
                       idx_pairs_subset: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return ``(im_mod1, im_mod2)`` of shape ``(B, 3, H, W)`` each.

    ``images`` is the GPU image cache; ``idx_pairs_subset`` is ``(B, 2)`` of
    image indices into ``images``.
    """
    im1 = images.index_select(0, idx_pairs_subset[:, 0])
    im2 = images.index_select(0, idx_pairs_subset[:, 1])
    return im1, im2
