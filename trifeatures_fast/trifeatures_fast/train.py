"""Single-GPU training loop for trifeatures-fast.

Flow per step (matches ``InfMasking/synfonce/pl_modules.py::_synfonce_training_step``
semantics but on a single process with all images on GPU and stop-grad on
the neighbour branch always on):

    1. Sample B anchor pair indices.
    2. Build the candidate pool (anchors + K_step neighbours per modality, deduped).
    3. Look up images in the GPU cache for both modalities and apply two
       GPU-side augmentations per modality.
    4. Encode the anchors with gradients (full mask-config + num_mask outputs).
    5. Encode the non-anchor pool no-grad as the SynfoNCE neighbour bank.
    6. Compute the combined loss (base on anchors + lambda_syn * SynfoNCE on the pool).
    7. Step the optimiser; log to JSONL.

Probing runs every ``probe_every`` epochs (plus a final one).  Probes are
implemented in :mod:`trifeatures_fast.probe`.
"""

from __future__ import annotations

import json
import math
import os
import time
from contextlib import nullcontext
from dataclasses import asdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from trifeatures_fast.combined_loss import CombinedLoss
from trifeatures_fast.comm_loss import CoMMLoss
from trifeatures_fast.configs import TrainConfig, maybe_make_run_dir
from trifeatures_fast.data import (
    KNNCandidateBuilder,
    RelationalInvalidCandidateBuilder,
    SyntheticRelationalCandidateBuilder,
    assert_relational_contrast_validity,
    assert_synthetic_relational_validity,
    build_idx_pairs,
    crop_flip_augment,
    labels_from_filenames,
    list_images,
    load_image_cache,
    normalize_imagenet,
    pair_synergy_values,
    simclr_augment,
)
from trifeatures_fast.fusion import build_default_bimodal_encoder
from trifeatures_fast.infmasking_loss import InfMaskingLoss
from trifeatures_fast.preprocess import load_synfonce_asset
from trifeatures_fast.synfonce_loss import SynfoNCELoss


# ---------------------------------------------------------------------------
# Augmentation helper: two distinct random views per modality.
# ---------------------------------------------------------------------------

def _augment_two_views(images: torch.Tensor, cfg: TrainConfig) -> Tuple[torch.Tensor, torch.Tensor]:
    """Two SimCLR-style augmentation draws of ``images``.

    Defaults to the upstream-faithful ``simclr`` pipeline (RRC scale=(0.08, 1.0)
    + ColorJitter@p=0.8 + RandomGrayscale@p=0.2 + GaussianBlur@p=0.5 + Flip
    + ImageNet normalize); switch ``aug_pipeline='crop_flip'`` for the fast
    iteration profile, or ``'none'`` for no augmentation.
    """
    if cfg.aug_pipeline == "simclr":
        v1 = simclr_augment(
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
        v2 = simclr_augment(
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
        return v1, v2
    if cfg.aug_pipeline == "crop_flip":
        v1 = crop_flip_augment(
            images, cfg.image_size,
            crop_scale=(cfg.aug_scale_min, cfg.aug_scale_max),
            flip_p=cfg.aug_flip_p,
            normalize=cfg.aug_normalize,
        )
        v2 = crop_flip_augment(
            images, cfg.image_size,
            crop_scale=(cfg.aug_scale_min, cfg.aug_scale_max),
            flip_p=cfg.aug_flip_p,
            normalize=cfg.aug_normalize,
        )
        return v1, v2
    if cfg.aug_pipeline == "none":
        # Eval-time pipeline: resize to image_size, optionally normalize.
        from trifeatures_fast.data import center_crop_resize
        v = center_crop_resize(images, cfg.image_size)
        if cfg.aug_normalize:
            v = normalize_imagenet(v)
        return v, v.clone()
    raise ValueError(f"Unknown aug_pipeline: {cfg.aug_pipeline!r}")


# ---------------------------------------------------------------------------
# Weight-decay-per-param-group split (matches upstream ``BaseModel``).
# ---------------------------------------------------------------------------

def _param_groups_for_optimizer(model: nn.Module, weight_decay: float):
    """Port of ``InfMasking/utils.py::set_weight_decay_per_param``.

    BatchNorm, LayerNorm, and bias parameters are placed in a weight-decay-0
    group (matching SimCLR / MAE / etc. best practice).  Everything else
    gets the configured weight decay.
    """
    p_wd, p_non_wd = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "bias" in n or "ln" in n or "bn" in n:
            p_non_wd.append(p)
        else:
            p_wd.append(p)
    return [
        {"params": p_wd, "weight_decay": float(weight_decay)},
        {"params": p_non_wd, "weight_decay": 0.0},
    ]


# ---------------------------------------------------------------------------
# AMP autocast helper.
# ---------------------------------------------------------------------------

def _device_has_bf16_hw() -> bool:
    """True only on Ampere or later (compute capability >= 8.0).

    PyTorch's ``torch.cuda.is_bf16_supported()`` returns True via software
    emulation on V100, which is *very* slow.  We gate on real hardware
    support so the default ``amp_dtype='bf16'`` falls back to fp16 on V100.
    """
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(0)
    return major >= 8


def _make_autocast(cfg: TrainConfig):
    """Return ``(factory, needs_grad_scaler)``.

    ``factory()`` yields a fresh autocast context for *each* training step,
    because ``torch.cuda.amp.autocast(...)`` instances are not safely
    reusable across multiple ``with`` blocks on older PyTorch.
    """
    if not cfg.amp or cfg.amp_dtype == "off":
        return (lambda: nullcontext()), False
    if cfg.amp_dtype == "bf16":
        if not _device_has_bf16_hw():
            return (lambda: torch.cuda.amp.autocast(dtype=torch.float16)), True
        return (lambda: torch.cuda.amp.autocast(dtype=torch.bfloat16)), False
    if cfg.amp_dtype == "fp16":
        return (lambda: torch.cuda.amp.autocast(dtype=torch.float16)), True
    raise ValueError(f"Unknown amp_dtype: {cfg.amp_dtype!r}")


# ---------------------------------------------------------------------------
# Dummy candidate pool when SynfoNCE is off.
# ---------------------------------------------------------------------------

def _trivial_candidate_pool(anchor_pair_idx: torch.Tensor):
    B = anchor_pair_idx.shape[0]
    device = anchor_pair_idx.device
    cm = torch.eye(B, dtype=torch.bool, device=device)

    class _P:
        pool_pair_idx = anchor_pair_idx.long()
        anchor_pool_idx = torch.arange(B, dtype=torch.long, device=device)
        candidate_mask_mod1 = cm
        candidate_mask_mod2 = cm.clone()

    return _P()


# ---------------------------------------------------------------------------
# Main training entry point.
# ---------------------------------------------------------------------------

def train(cfg: TrainConfig) -> Dict[str, float]:
    """Train one config end-to-end. Returns the final probe scores."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    run_dir = maybe_make_run_dir(cfg)
    cfg_path = os.path.join(run_dir, "config.json")
    with open(cfg_path, "w") as f:
        json.dump(asdict(cfg), f, default=str, indent=2)

    device = cfg.device

    # ------------------------------------------------------------------
    # Data loading.
    # ------------------------------------------------------------------
    print(f"[train] loading data from {cfg.root}")
    images_train, names_train = load_image_cache(
        cfg.root, "train", image_size=cfg.image_size,
        device=device, dtype=torch.float32)
    images_test, names_test = load_image_cache(
        cfg.root, "test", image_size=cfg.image_size,
        device=device, dtype=torch.float32)

    # Bimodal pair indices (canonical config; must match the asset if any).
    correlated_feature_pairs: Optional[List[Tuple[int, int]]] = None
    asset: Optional[Dict] = None
    if cfg.asset_path is not None:
        asset = load_synfonce_asset(cfg.asset_path)
        idx_pairs_t = asset["idx_pairs"].long().to(device)
        correlated_feature_pairs = asset.get("correlated_feature_pairs", None)
    else:
        idx_pairs_np, corr_pairs_local = build_idx_pairs(
            names_train,
            share_attr=cfg.share_attr,
            synergy_attr=tuple(cfg.synergy_attr),
            biased=cfg.biased,
            max_size=cfg.max_size,
            seed=cfg.seed,
        )
        idx_pairs_t = torch.from_numpy(idx_pairs_np).long().to(device)
        correlated_feature_pairs = corr_pairs_local

    # Pick the candidate builder according to the configured negative_sampler.
    knn_builder = None
    if cfg.synfonce_enabled:
        if cfg.negative_sampler == "knn":
            if asset is None:
                print("[train] WARNING: synfonce_enabled=True and "
                      "negative_sampler='knn' but no asset_path; falling back "
                      "to SynfoNCE-off (pool = anchors only).")
                cfg = TrainConfig(**{**cfg.__dict__, "synfonce_enabled": False})
            else:
                k_pool_t = int(asset["knn_mod1"].shape[1])
                eff_k_step = cfg.k_step if cfg.k_step is not None else k_pool_t
                knn_builder = KNNCandidateBuilder(
                    asset["knn_mod1"], asset["knn_mod2"], eff_k_step).to(device)
                print(f"[train] loaded asset {cfg.asset_path} K_pool={knn_builder.k_pool} "
                      f"K_step={knn_builder.k_step} N_pairs={idx_pairs_t.shape[0]} "
                      f"sampler=knn")
        elif cfg.negative_sampler == "relational_invalid":
            if correlated_feature_pairs is None:
                raise RuntimeError(
                    "negative_sampler='relational_invalid' requires "
                    "correlated_feature_pairs (recomputed from cfg.seed when "
                    "no asset is given). This should not happen.")
            mod1_syn, mod2_syn = pair_synergy_values(
                idx_pairs_t.cpu().numpy(),
                names_train,
                synergy_attr=tuple(cfg.synergy_attr),
            )
            mod1_syn_t = torch.from_numpy(mod1_syn).long()
            mod2_syn_t = torch.from_numpy(mod2_syn).long()
            eff_k_step = cfg.k_step if cfg.k_step is not None else 8
            knn_builder = RelationalInvalidCandidateBuilder(
                mod1_syn_val=mod1_syn_t,
                mod2_syn_val=mod2_syn_t,
                correlated_feature_pairs=correlated_feature_pairs,
                k_step=eff_k_step,
                seed=cfg.seed,
            ).to(device)
            print(f"[train] sampler=relational_invalid K_step={knn_builder.k_step} "
                  f"N_pairs={idx_pairs_t.shape[0]} "
                  f"(asset KNN tables ignored if any)")
        elif cfg.negative_sampler == "synthetic_relational":
            if correlated_feature_pairs is None:
                raise RuntimeError(
                    "negative_sampler='synthetic_relational' requires "
                    "correlated_feature_pairs (recomputed from cfg.seed when "
                    "no asset is given). This should not happen.")
            knn_builder = SyntheticRelationalCandidateBuilder(
                name_images=names_train,
                idx_pairs=idx_pairs_t.cpu(),
                correlated_feature_pairs=correlated_feature_pairs,
                synergy_attr=tuple(cfg.synergy_attr),
                share_attr=cfg.share_attr,
                directions=cfg.synthetic_directions,
                pin_marginals=cfg.synthetic_pin_marginals,
                seed=cfg.seed,
            ).to(device)
            print(f"[train] sampler=synthetic_relational "
                  f"directions={cfg.synthetic_directions} "
                  f"pin_marginals={cfg.synthetic_pin_marginals} "
                  f"N_pairs={idx_pairs_t.shape[0]} "
                  f"(asset KNN tables ignored if any)")
        else:
            raise ValueError(
                f"Unknown negative_sampler={cfg.negative_sampler!r}; expected "
                "one of {'knn', 'relational_invalid', 'synthetic_relational'}.")

    N_pairs = idx_pairs_t.shape[0]
    print(f"[train] N_pairs={N_pairs}")

    # ------------------------------------------------------------------
    # Optional latent cache: skip the (frozen) encoder forward at training
    # time by looking up pre-augmented + pre-encoded feature maps.  Built
    # once via ``scripts/build_latent_cache.py``; requires a
    # ``pretrained_encoder_path`` and (typically) ``freeze_encoder=True``.
    # ------------------------------------------------------------------
    latent_cache = None
    if cfg.latent_cache_path is not None:
        from trifeatures_fast.latent_cache import LatentCache
        latent_cache = LatentCache.load(cfg.latent_cache_path, device=device)
        # Sanity-check the cache against this run's image_size / image set.
        if latent_cache.image_size != int(cfg.image_size):
            raise RuntimeError(
                f"latent_cache image_size={latent_cache.image_size} != "
                f"cfg.image_size={cfg.image_size}.")
        if latent_cache.train_names != list(names_train):
            raise RuntimeError(
                "latent_cache train_names do not match this run's "
                "list_images(root, 'train'). Rebuild the cache against the "
                "correct dataset root.")
        print(f"[train] loaded latent cache from {cfg.latent_cache_path}: "
              f"K_aug={latent_cache.k_aug} feat=({latent_cache.feat_C}, "
              f"{latent_cache.feat_S}, {latent_cache.feat_S}) "
              f"dtype={latent_cache.train_features.dtype}")

    # ------------------------------------------------------------------
    # Model + losses + optimiser.
    # ------------------------------------------------------------------
    encoder_kwargs = dict(image_size=cfg.image_size)
    if cfg.encoder_name == "small_cnn":
        encoder_kwargs.update(width=cfg.encoder_width, depth=cfg.encoder_depth)

    model = build_default_bimodal_encoder(
        image_size=cfg.image_size,
        encoder_name=cfg.encoder_name,
        encoder_kwargs=encoder_kwargs,
        embed_dim=cfg.embed_dim,
        n_heads=cfg.n_heads,
        n_layers=cfg.n_layers,
        num_mask=cfg.num_mask,
        mask_ratio=cfg.mask_ratio,
        proj_hidden=cfg.proj_hidden,
        proj_out=cfg.proj_out,
        fusion_dropout=cfg.fusion_dropout,
        pretrained_encoder_path=cfg.pretrained_encoder_path,
        share_encoder=cfg.share_encoder,
        freeze_encoder=cfg.freeze_encoder,
    ).to(device)
    if cfg.pretrained_encoder_path is not None:
        n_total = sum(p.numel() for p in model.parameters())
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[train] loaded pretrained encoder from "
              f"{cfg.pretrained_encoder_path} (share_encoder={cfg.share_encoder}, "
              f"freeze_encoder={cfg.freeze_encoder}); model params total={n_total} "
              f"trainable={n_train}")
    else:
        print(f"[train] model params = {sum(p.numel() for p in model.parameters())}")

    if cfg.infmasking_enabled:
        base_loss: nn.Module = InfMaskingLoss(temperature=cfg.temperature,
                                              mask_lambda=cfg.mask_lambda)
        base_name = "InfMaskingLoss"
    else:
        # Real CoMMLoss (3-term average over mask-config slots).  Matches
        # ``InfMasking/losses/comm_loss.py::CoMMLoss`` bit-for-bit on a
        # single-process run (see tests/test_comm_loss_equivalence.py).
        base_loss = CoMMLoss(temperature=cfg.temperature)
        base_name = "CoMMLoss"
    print(f"[train] base loss = {base_name} (infmasking_enabled={cfg.infmasking_enabled})")

    syn_temp = cfg.synfonce_temperature if cfg.synfonce_temperature is not None \
        else cfg.temperature
    syn_loss = SynfoNCELoss(temperature=syn_temp)
    combined = CombinedLoss(
        base_loss=base_loss,
        synfonce_loss=syn_loss,
        lambda_syn=cfg.lambda_syn if cfg.synfonce_enabled else 0.0,
        lambda_syn_warmup_epochs=cfg.lambda_syn_warmup_epochs,
        lambda_syn_start=cfg.lambda_syn_start,
        base_loss_weight=0.0 if cfg.disable_base_loss else 1.0,
    ).to(device)
    if cfg.disable_base_loss:
        print("[train] disable_base_loss=True: training on SynfoNCE only "
              "(skipping mask-config forward, base_loss_weight=0).")

    # ``_param_groups_for_optimizer`` already drops parameters with
    # ``requires_grad=False``, so a frozen pretrained encoder is naturally
    # excluded.  When ``optimizer_param_groups=False`` we still filter
    # explicitly so AdamW does not waste state on frozen tensors.
    if cfg.optimizer_param_groups:
        opt_params = _param_groups_for_optimizer(model, cfg.weight_decay)
    else:
        opt_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(opt_params,
                            lr=cfg.lr, weight_decay=cfg.weight_decay)
    make_autocast, use_scaler = _make_autocast(cfg)
    scaler = torch.cuda.amp.GradScaler() if use_scaler else None

    # ------------------------------------------------------------------
    # Probing setup (deferred import to avoid circular deps in tests).
    # ------------------------------------------------------------------
    from trifeatures_fast.probe import run_probes

    labels_train_np = labels_from_filenames(names_train)
    labels_test_np = labels_from_filenames(names_test)

    log_path = os.path.join(run_dir, "metrics.jsonl")
    log_fp = open(log_path, "w", buffering=1)

    def log_event(d: Dict, step: int, ep: int) -> None:
        rec = {"step": int(step), "epoch": int(ep), **{
            k: (float(v) if isinstance(v, (int, float, torch.Tensor)) else v)
            for k, v in d.items()
        }}
        log_fp.write(json.dumps(rec) + "\n")

    # ------------------------------------------------------------------
    # Training loop.
    # ------------------------------------------------------------------
    final_scores: Dict[str, float] = {}
    last_probe_scores: Dict[str, float] = {}
    n_pairs = idx_pairs_t.shape[0]
    steps_per_epoch = max(1, n_pairs // cfg.batch_size)
    global_step = 0
    t_train_start = time.time()
    asserted_relational_once = False
    asserted_synthetic_once = False
    img_attrs_train = labels_train_np  # shorthand for the synthetic-sampler assert
    for ep in range(cfg.epochs):
        combined.set_current_epoch(ep)
        model.train()
        perm = torch.randperm(n_pairs, device=device)
        epoch_loss = 0.0
        epoch_base = 0.0
        epoch_syn = 0.0
        for step in range(steps_per_epoch):
            s = step * cfg.batch_size
            e = s + cfg.batch_size
            anchor_pair_idx = perm[s:e]
            if anchor_pair_idx.numel() == 0:
                continue

            if knn_builder is not None and cfg.synfonce_enabled:
                pool = knn_builder(anchor_pair_idx)
                # One-shot structural assertion for the relational-invalid
                # sampler: every contrast set contains a rule-valid positive
                # (the anchor itself) and only rule-invalid negatives. This
                # is exactly the contract requested for the new sampler.
                if (not asserted_relational_once and
                        cfg.negative_sampler == "relational_invalid"):
                    assert_relational_contrast_validity(
                        pool=pool,
                        anchor_pair_idx=anchor_pair_idx,
                        mod1_syn_val=knn_builder.mod1_syn_val,
                        mod2_syn_val=knn_builder.mod2_syn_val,
                        correlated_feature_pairs=knn_builder.correlated_feature_pairs,
                    )
                    asserted_relational_once = True
                if (not asserted_synthetic_once and
                        cfg.negative_sampler == "synthetic_relational"):
                    assert_synthetic_relational_validity(
                        pool=pool,
                        anchor_pair_idx=anchor_pair_idx,
                        img_attrs=img_attrs_train,
                        correlated_feature_pairs=correlated_feature_pairs,
                        idx_pairs=idx_pairs_t,
                        synergy_attr=tuple(cfg.synergy_attr),
                        share_attr=cfg.share_attr,
                        pin_marginals=cfg.synthetic_pin_marginals,
                    )
                    asserted_synthetic_once = True
            else:
                pool = _trivial_candidate_pool(anchor_pair_idx)

            B = int(anchor_pair_idx.shape[0])
            M = int(pool.candidate_mask_mod1.shape[1])

            use_synthetic_path = pool.pool_image_idx_mod1 is not None

            if use_synthetic_path:
                # --------------------------------------------------------
                # Efficient image-index path: encode each unique image once,
                # then broadcast tokens to pool positions. See
                # SyntheticRelationalCandidateBuilder docstring.
                #
                # When a ``latent_cache`` is configured, we skip the
                # (frozen) encoder forward entirely and gather the
                # pre-computed feature maps for two random view indices
                # per unique image.  Anchor + synthetic negatives sharing
                # the same image_idx automatically share the picked view,
                # so augmentation pinning across pool positions is
                # preserved by construction (lookup is deterministic in
                # image_idx for any given draw).
                # --------------------------------------------------------
                u_mod1_idx, inv_mod1 = torch.unique(
                    pool.pool_image_idx_mod1, return_inverse=True)
                u_mod2_idx, inv_mod2 = torch.unique(
                    pool.pool_image_idx_mod2, return_inverse=True)

                with make_autocast():
                    if latent_cache is not None:
                        # Gather (N_unique, C, H, W) feature maps; let the
                        # adapter's Conv1x1 promote dtype during AMP.
                        f1_v1, f1_v2 = latent_cache.gather_two_views(u_mod1_idx)
                        f2_v1, f2_v2 = latent_cache.gather_two_views(u_mod2_idx)
                        toks_v1_mod1_u = model.adapters[0](f1_v1)
                        toks_v2_mod1_u = model.adapters[0](f1_v2)
                        toks_v1_mod2_u = model.adapters[1](f2_v1)
                        toks_v2_mod2_u = model.adapters[1](f2_v2)
                    else:
                        im1_u = images_train.index_select(0, u_mod1_idx)
                        im2_u = images_train.index_select(0, u_mod2_idx)
                        # One augmentation per (image, view); broadcast to
                        # all pool positions sharing that image.
                        x1_mod1_u, x2_mod1_u = _augment_two_views(im1_u, cfg)
                        x1_mod2_u, x2_mod2_u = _augment_two_views(im2_u, cfg)
                        toks_v1_mod1_u = model.adapters[0](
                            model.encoders[0](x1_mod1_u))
                        toks_v2_mod1_u = model.adapters[0](
                            model.encoders[0](x2_mod1_u))
                        toks_v1_mod2_u = model.adapters[1](
                            model.encoders[1](x1_mod2_u))
                        toks_v2_mod2_u = model.adapters[1](
                            model.encoders[1](x2_mod2_u))

                    toks_v1_m1 = toks_v1_mod1_u.index_select(0, inv_mod1)
                    toks_v2_m1 = toks_v2_mod1_u.index_select(0, inv_mod1)
                    toks_v1_m2 = toks_v1_mod2_u.index_select(0, inv_mod2)
                    toks_v2_m2 = toks_v2_mod2_u.index_select(0, inv_mod2)

                    anchor_toks_v1 = [toks_v1_m1[:B], toks_v1_m2[:B]]
                    anchor_toks_v2 = [toks_v2_m1[:B], toks_v2_m2[:B]]

                    if not cfg.disable_base_loss:
                        all_masks = model.gen_all_possible_masks(2)
                        z1_a, m_out1_a = model.fuse_from_tokens(
                            anchor_toks_v1, mask_modalities=all_masks)
                        z2_a, m_out2_a = model.fuse_from_tokens(
                            anchor_toks_v2, mask_modalities=all_masks)
                        z_view1_a = z1_a[-1]
                        z_view2_a = z2_a[-1]
                    else:
                        z1_a = m_out1_a = z2_a = m_out2_a = None
                        z_view1_a = model.encode_all_modal_from_tokens(anchor_toks_v1)
                        z_view2_a = model.encode_all_modal_from_tokens(anchor_toks_v2)

                    if M > B:
                        neg_toks_v1 = [toks_v1_m1[B:], toks_v1_m2[B:]]
                        neg_toks_v2 = [toks_v2_m1[B:], toks_v2_m2[B:]]
                        with torch.no_grad():
                            z_view1_n = model.encode_all_modal_from_tokens(neg_toks_v1)
                            z_view2_n = model.encode_all_modal_from_tokens(neg_toks_v2)
                        z_view1 = torch.cat([z_view1_a, z_view1_n], dim=0)
                        z_view2 = torch.cat([z_view2_a, z_view2_n], dim=0)
                    else:
                        z_view1 = z_view1_a
                        z_view2 = z_view2_a
            else:
                # --------------------------------------------------------
                # Legacy pair-index path (KNN / relational_invalid samplers).
                # Unchanged from before the synthetic_relational addition.
                # --------------------------------------------------------
                pool_idx_pairs = idx_pairs_t.index_select(0, pool.pool_pair_idx)
                im1 = images_train.index_select(0, pool_idx_pairs[:, 0])
                im2 = images_train.index_select(0, pool_idx_pairs[:, 1])
                x1_mod1, x2_mod1 = _augment_two_views(im1, cfg)
                x1_mod2, x2_mod2 = _augment_two_views(im2, cfg)

                with make_autocast():
                    anchor_views_v1 = [x1_mod1[:B], x1_mod2[:B]]
                    anchor_views_v2 = [x2_mod1[:B], x2_mod2[:B]]
                    all_masks = model.gen_all_possible_masks(2)
                    z1_a, m_out1_a = model(anchor_views_v1, mask_modalities=all_masks)
                    z2_a, m_out2_a = model(anchor_views_v2, mask_modalities=all_masks)

                    if cfg.synfonce_enabled and M > B:
                        with torch.no_grad():
                            z1_n = model.encode_all_modal(
                                [x1_mod1[B:], x1_mod2[B:]])
                            z2_n = model.encode_all_modal(
                                [x2_mod1[B:], x2_mod2[B:]])
                        z_view1 = torch.cat([z1_a[-1], z1_n], dim=0)
                        z_view2 = torch.cat([z2_a[-1], z2_n], dim=0)
                    else:
                        z_view1 = z1_a[-1]
                        z_view2 = z2_a[-1]

            with make_autocast():
                base_outputs = None if cfg.disable_base_loss else {
                    "aug1_embed": z1_a,
                    "aug2_embed": z2_a,
                    "mask_out1": m_out1_a,
                    "mask_out2": m_out2_a,
                    "prototype": -1,
                    "epoch": ep,
                    "max_epochs": cfg.epochs,
                }
                syn_outputs = {
                    "z_view1": z_view1,
                    "z_view2": z_view2,
                    "anchor_pool_idx": pool.anchor_pool_idx,
                    "candidate_mask_mod1": pool.candidate_mask_mod1,
                    "candidate_mask_mod2": pool.candidate_mask_mod2,
                } if cfg.synfonce_enabled else None

                out = combined(base_outputs, syn_outputs)
                loss = out["loss"]

            if not torch.isfinite(loss):
                print(f"[train] non-finite loss at step={global_step}, exiting.")
                raise RuntimeError("non-finite loss")

            opt.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()

            epoch_loss += float(loss.item())
            epoch_base += float(out.get("base_loss", loss).item())
            if "syn_loss" in out:
                epoch_syn += float(out["syn_loss"].item())

            if global_step % cfg.log_every == 0:
                snap = {k: float(v.item()) if torch.is_tensor(v) else float(v)
                        for k, v in out.items()
                        if torch.is_tensor(v) and v.ndim == 0}
                log_event(snap, global_step, ep)
            global_step += 1

        avg_loss = epoch_loss / max(steps_per_epoch, 1)
        print(f"[train] ep={ep:03d} avg_loss={avg_loss:.4f} "
              f"base={epoch_base / max(steps_per_epoch, 1):.4f} "
              f"syn={epoch_syn / max(steps_per_epoch, 1):.4f}")

        # ----- probing -----
        is_final = (ep == cfg.epochs - 1)
        if cfg.probe_only_final:
            do_probe = is_final
        else:
            do_probe = ((ep + 1) % cfg.probe_every == 0) or is_final
        if do_probe:
            t0 = time.time()
            scores = run_probes(
                model=model,
                images_train=images_train,
                images_test=images_test,
                labels_train=labels_train_np,
                labels_test=labels_test_np,
                idx_pairs_train=idx_pairs_t.cpu().numpy(),
                correlated_feature_pairs=_load_correlated_pairs(cfg, asset_or_none(cfg))
                    or _default_correlated_pairs(names_train, cfg),
                synergy_attr=tuple(cfg.synergy_attr),
                unique_attr=cfg.unique_attr,
                share_attr=cfg.share_attr,
                cfg=cfg,
            )
            last_probe_scores = scores
            log_event({"probe": scores, "probe_elapsed_s": time.time() - t0},
                      global_step, ep)
            msg = " ".join(f"{k}={v:.3f}" for k, v in scores.items())
            print(f"[train] ep={ep:03d} probe: {msg}  "
                  f"(probe_t={time.time() - t0:.2f}s)")

    final_scores = dict(last_probe_scores)
    final_scores["wallclock_s"] = time.time() - t_train_start
    with open(os.path.join(run_dir, "final.json"), "w") as f:
        json.dump(final_scores, f, indent=2)

    if cfg.save_model:
        torch.save({"model_state_dict": model.state_dict(),
                    "config": asdict(cfg)},
                   os.path.join(run_dir, "model.pt"))

    log_fp.close()
    return final_scores


# ---------------------------------------------------------------------------
# Helpers around the correlated-feature pairs (used by the synergy probe).
# ---------------------------------------------------------------------------

def asset_or_none(cfg: TrainConfig) -> Optional[dict]:
    if cfg.asset_path is None:
        return None
    return load_synfonce_asset(cfg.asset_path)


def _load_correlated_pairs(cfg: TrainConfig, asset: Optional[dict]):
    if asset is None:
        return None
    return asset.get("correlated_feature_pairs", None)


def _default_correlated_pairs(name_images, cfg: TrainConfig):
    """Recompute correlated_feature_pairs from cfg.seed when no asset is given."""
    _, pairs = build_idx_pairs(
        name_images,
        share_attr=cfg.share_attr,
        synergy_attr=tuple(cfg.synergy_attr),
        biased=cfg.biased,
        max_size=cfg.max_size,
        seed=cfg.seed,
    )
    return pairs
