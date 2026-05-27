"""Pre-augmented latent cache for the frozen pretrained encoder.

When the unimodal image encoder is frozen (``freeze_encoder=True`` and a
``pretrained_encoder_path`` checkpoint loaded), every training step would
otherwise re-run the (expensive) AlexNet forward on the same images.  This
module factors that work out: we

1. Pre-augment each train image ``K_aug`` times under the configured pipeline
   (e.g. SimCLR), encode each augmented view through the frozen encoder, and
   store the resulting spatial feature maps ``(N, K_aug, C, H, W)`` on disk.
2. At training time, load the cache to GPU and look up two random view
   indices per image as the (v1, v2) feature maps.  Anchor / synthetic
   negatives that share an image index automatically share the picked view
   index, so augmentation pinning across pool positions is preserved.

A separate ``test_features`` slot stores a single deterministic
centre-crop view per test image -- used by the linear probe so the same
frozen encoder is also reused at evaluation time.

File layout
-----------
The saved ``.pt`` is a dict::

    {
      "train_features": Tensor(N_train, K_aug, C, H, W),
      "test_features":  Tensor(N_test, 1, C, H, W),
      "train_names":    [str, ...] (sorted, matches load_image_cache),
      "test_names":     [str, ...],
      "image_size":     int,
      "encoder_name":   str,
      "encoder_kwargs": dict,
      "encoder_ckpt":   str (path to the .pt the cache was built from),
      "metadata":       {k_aug, aug_pipeline, aug_normalize, dtype, ...},
    }

Disk size for the default Trifeatures setup::

    2400 train * 16 views * 256 * 6 * 6 * 2 B (bf16) ~= 700 MB
    200  test  *  1 view  * 256 * 6 * 6 * 2 B        ~= 1.4 MB
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from trifeatures_fast.data import (
    center_crop_resize,
    crop_flip_augment,
    list_images,
    load_image_cache,
    normalize_imagenet,
    simclr_augment,
)


# ---------------------------------------------------------------------------
# Cache build config (separate from TrainConfig: a one-off precompute step).
# ---------------------------------------------------------------------------

@dataclass
class LatentCacheConfig:
    root: str = field(default_factory=lambda: os.environ.get(
        "TRIFEAT_ROOT",
        f"/tmpdir/{os.environ.get('USER', 'user')}/data/trifeatures_3combi"))
    encoder_path: str = ""                  # required: pretrained encoder .pt
    save_path: str = field(default_factory=lambda:
        f"/tmpdir/{os.environ.get('USER', 'user')}/cache/trifeatures_fast/latent_cache.pt")
    log_dir: str = "./runs/latent_cache"

    image_size: int = 224
    k_aug: int = 16
    batch_size: int = 256
    seed: int = 42
    device: str = "cuda"
    dtype: str = "bf16"                     # storage dtype: bf16 / fp16 / fp32

    # ----- augmentation (mirrors PretrainConfig defaults) -----
    aug_pipeline: str = "simclr"
    aug_scale_min: float = 0.08
    aug_scale_max: float = 1.0
    aug_flip_p: float = 0.5
    aug_color_jitter: float = 0.4
    aug_color_jitter_p: float = 0.8
    aug_hue: float = 0.1
    aug_grayscale_p: float = 0.2
    aug_gaussian_blur_p: float = 0.5
    aug_gaussian_blur_sigma: Tuple[float, float] = (0.1, 2.0)
    aug_normalize: bool = True


def _augment_single_view(images: torch.Tensor, cfg: LatentCacheConfig) -> torch.Tensor:
    if cfg.aug_pipeline == "simclr":
        return simclr_augment(
            images, cfg.image_size,
            crop_scale=(cfg.aug_scale_min, cfg.aug_scale_max),
            color_jitter=cfg.aug_color_jitter,
            color_jitter_p=cfg.aug_color_jitter_p,
            hue=cfg.aug_hue,
            grayscale_p=cfg.aug_grayscale_p,
            gaussian_blur_p=cfg.aug_gaussian_blur_p,
            gaussian_blur_sigma=cfg.aug_gaussian_blur_sigma,
            flip_p=cfg.aug_flip_p,
            normalize=cfg.aug_normalize,
        )
    if cfg.aug_pipeline == "crop_flip":
        return crop_flip_augment(
            images, cfg.image_size,
            crop_scale=(cfg.aug_scale_min, cfg.aug_scale_max),
            flip_p=cfg.aug_flip_p,
            normalize=cfg.aug_normalize,
        )
    if cfg.aug_pipeline == "none":
        v = center_crop_resize(images, cfg.image_size)
        if cfg.aug_normalize:
            v = normalize_imagenet(v)
        return v
    raise ValueError(f"Unknown aug_pipeline: {cfg.aug_pipeline!r}")


def _str_to_dtype(s: str) -> torch.dtype:
    return {"bf16": torch.bfloat16, "fp16": torch.float16,
            "fp32": torch.float32}[s]


# ---------------------------------------------------------------------------
# Cache builder.
# ---------------------------------------------------------------------------

def build_latent_cache(cfg: LatentCacheConfig) -> Dict:
    """Pre-augment + encode every train/test image; save to disk.

    Returns the metadata dict (also stored at ``cfg.save_path``).
    """
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    os.makedirs(cfg.log_dir, exist_ok=True)
    os.makedirs(os.path.dirname(cfg.save_path) or ".", exist_ok=True)

    from trifeatures_fast.pretrain_encoder import load_pretrained_encoder

    device = cfg.device
    storage_dtype = _str_to_dtype(cfg.dtype)
    print(f"[latent_cache] loading pretrained encoder from {cfg.encoder_path}")
    enc_obj = torch.load(cfg.encoder_path, map_location="cpu")
    enc_name = enc_obj.get("encoder_name", "alexnet")
    enc_kwargs = dict(enc_obj.get("encoder_kwargs", {}))
    encoder = load_pretrained_encoder(cfg.encoder_path,
                                      map_location=device).to(device)
    for p in encoder.parameters():
        p.requires_grad_(False)
    encoder.eval()

    print(f"[latent_cache] loading data from {cfg.root}")
    images_train, names_train = load_image_cache(
        cfg.root, "train", image_size=cfg.image_size,
        device=device, dtype=torch.float32)
    images_test, names_test = load_image_cache(
        cfg.root, "test", image_size=cfg.image_size,
        device=device, dtype=torch.float32)
    N_tr = images_train.shape[0]
    N_te = images_test.shape[0]
    C = int(encoder.out_channels)
    S = int(encoder.out_size)
    print(f"[latent_cache] N_tr={N_tr} N_te={N_te} feat_shape=({C}, {S}, {S}) "
          f"K_aug={cfg.k_aug} dtype={cfg.dtype}")

    # ------------------------------------------------------------------
    # Train: K_aug augmented views per image, encoded.
    # We allocate the output on CPU (large tensor) and fill in batches.
    # ------------------------------------------------------------------
    train_features = torch.empty(
        (N_tr, cfg.k_aug, C, S, S), dtype=storage_dtype, pin_memory=False)

    t0 = time.time()
    for k in range(cfg.k_aug):
        # Same RNG-friendly torch rng is fine; augmentations differ across k.
        torch.manual_seed(cfg.seed * 100003 + k)
        for s in range(0, N_tr, cfg.batch_size):
            e = min(s + cfg.batch_size, N_tr)
            x = images_train[s:e].float()
            v = _augment_single_view(x, cfg)
            with torch.no_grad():
                feats = encoder(v).to(storage_dtype)
            train_features[s:e, k] = feats.cpu()
        print(f"[latent_cache] train view {k+1}/{cfg.k_aug} done "
              f"(elapsed {time.time() - t0:.1f}s)")

    # ------------------------------------------------------------------
    # Test: 1 deterministic centre-crop view per image.
    # ------------------------------------------------------------------
    test_features = torch.empty(
        (N_te, 1, C, S, S), dtype=storage_dtype, pin_memory=False)
    for s in range(0, N_te, cfg.batch_size):
        e = min(s + cfg.batch_size, N_te)
        x = images_test[s:e].float()
        v = center_crop_resize(x, cfg.image_size)
        if cfg.aug_normalize:
            v = normalize_imagenet(v)
        with torch.no_grad():
            feats = encoder(v).to(storage_dtype)
        test_features[s:e, 0] = feats.cpu()

    metadata = {
        "k_aug": int(cfg.k_aug),
        "aug_pipeline": cfg.aug_pipeline,
        "aug_normalize": bool(cfg.aug_normalize),
        "dtype": cfg.dtype,
        "feat_C": C,
        "feat_S": S,
        "N_train": N_tr,
        "N_test": N_te,
        "wallclock_s": time.time() - t0,
        "encoder_ckpt": str(cfg.encoder_path),
    }
    payload = {
        "train_features": train_features,
        "test_features": test_features,
        "train_names": names_train,
        "test_names": names_test,
        "image_size": int(cfg.image_size),
        "encoder_name": enc_name,
        "encoder_kwargs": enc_kwargs,
        "encoder_ckpt": str(cfg.encoder_path),
        "metadata": metadata,
        "config": asdict(cfg),
    }
    torch.save(payload, cfg.save_path)
    with open(os.path.join(cfg.log_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"[latent_cache] saved {cfg.save_path} "
          f"(train_features={tuple(train_features.shape)} dtype={train_features.dtype})")
    return metadata


# ---------------------------------------------------------------------------
# Runtime cache: GPU-resident (or pinned) tensors with O(1) lookup.
# ---------------------------------------------------------------------------

class LatentCache:
    """Wraps a saved cache and exposes per-step gather operations.

    Usage::

        cache = LatentCache.load(path, device="cuda")
        # During training:
        feats_v1, feats_v2 = cache.gather_two_views(unique_image_idx, k_pair)

    The picked view index ``k_pair`` is an ``(N_unique, 2)`` Long tensor with
    independent picks for v1 / v2 per image.  When two anchors share an
    image index, the same v1 / v2 indices are deterministically reused so
    augmentation pinning across pool positions is preserved.
    """

    def __init__(
        self,
        train_features: torch.Tensor,         # (N_tr, K, C, H, W)
        test_features: torch.Tensor,          # (N_te, 1, C, H, W)
        train_names: List[str],
        test_names: List[str],
        image_size: int,
        encoder_name: str,
        encoder_kwargs: dict,
        encoder_ckpt: str,
        metadata: Optional[dict] = None,
        device: str = "cuda",
        keep_on_cpu: bool = False,
    ) -> None:
        self.image_size = int(image_size)
        self.encoder_name = str(encoder_name)
        self.encoder_kwargs = dict(encoder_kwargs)
        self.encoder_ckpt = str(encoder_ckpt)
        self.metadata = dict(metadata or {})
        self.train_names = list(train_names)
        self.test_names = list(test_names)
        # Storage dtype is whatever was saved (bf16 by default).  We keep it
        # on GPU during training; the per-step cast to the training dtype
        # happens implicitly in the adapter's Conv1x1 forward (input dtype
        # promotes to the conv weight's dtype during AMP autocast).
        if keep_on_cpu:
            self.train_features = train_features.contiguous()
            self.test_features = test_features.contiguous()
        else:
            self.train_features = train_features.to(device).contiguous()
            self.test_features = test_features.to(device).contiguous()
        self.device = device
        self.k_aug = int(self.train_features.shape[1])
        self.feat_C = int(self.train_features.shape[2])
        self.feat_S = int(self.train_features.shape[3])

    @classmethod
    def load(cls, path: str, device: str = "cuda",
             keep_on_cpu: bool = False) -> "LatentCache":
        obj = torch.load(path, map_location="cpu")
        return cls(
            train_features=obj["train_features"],
            test_features=obj["test_features"],
            train_names=obj["train_names"],
            test_names=obj["test_names"],
            image_size=obj["image_size"],
            encoder_name=obj["encoder_name"],
            encoder_kwargs=obj.get("encoder_kwargs", {}),
            encoder_ckpt=obj.get("encoder_ckpt", ""),
            metadata=obj.get("metadata", {}),
            device=device,
            keep_on_cpu=keep_on_cpu,
        )

    def gather_two_views(
        self,
        image_idx: torch.Tensor,
        gen: Optional[torch.Generator] = None,
        cast_to: Optional[torch.dtype] = torch.float32,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(feat_v1, feat_v2)`` of shape ``(N, C, H, W)`` each.

        For each image in ``image_idx`` we draw two independent view indices
        in ``[0, k_aug)``.  ``feat_v1`` and ``feat_v2`` are then the cached
        features for those views.

        ``image_idx`` is the dataset-level image index (matches the ordering
        of :func:`list_images(root, "train")` -- which is also what the GPU
        image cache used at pretraining time returns).

        ``cast_to``: dtype to cast the gathered features to before returning
        (default fp32 so the adapter Conv1x1 always sees a compatible dtype
        even when AMP autocast is disabled).  Pass ``None`` to keep the
        cache's native storage dtype.
        """
        device = self.train_features.device
        image_idx = image_idx.to(device).long()
        N = int(image_idx.shape[0])
        if self.k_aug == 1:
            v1 = torch.zeros(N, dtype=torch.long, device=device)
            v2 = torch.zeros(N, dtype=torch.long, device=device)
        else:
            v1 = torch.randint(0, self.k_aug, (N,), device=device, generator=gen)
            v2 = torch.randint(0, self.k_aug, (N,), device=device, generator=gen)
        # Index with ``advanced indexing``: train_features[idx, v_k]
        # gives (N, C, H, W).
        feat_v1 = self.train_features[image_idx, v1]
        feat_v2 = self.train_features[image_idx, v2]
        if cast_to is not None and feat_v1.dtype != cast_to:
            feat_v1 = feat_v1.to(cast_to)
            feat_v2 = feat_v2.to(cast_to)
        return feat_v1, feat_v2

    def gather_test(
        self,
        image_idx: torch.Tensor,
        cast_to: Optional[torch.dtype] = torch.float32,
    ) -> torch.Tensor:
        """Return ``(N, C, H, W)`` test-cache features (single deterministic view)."""
        device = self.test_features.device
        image_idx = image_idx.to(device).long()
        out = self.test_features[image_idx, 0]
        if cast_to is not None and out.dtype != cast_to:
            out = out.to(cast_to)
        return out
