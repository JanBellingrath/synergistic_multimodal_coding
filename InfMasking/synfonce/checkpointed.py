"""Gradient-checkpointing helpers for the SynfoNCE pipeline.

We avoid touching any upstream file: at runtime we *patch* the ``forward``
method of the existing encoders / fusion transformer so they call
``torch.utils.checkpoint.checkpoint_sequential`` on their long sub-sequences.

Two reasons for runtime patching vs subclassing:

  * the upstream model is instantiated by Hydra from
    ``models.alexnet.AlexNetEncoder`` and ``models.mmfusion.MMFusion``; we want
    the SAME params/state-dict layout as the baseline so checkpoints stay
    cross-loadable.
  * subclassing would mean adding another Hydra config family. Patching keeps
    the Hydra surface identical to the baseline and lets us toggle
    checkpointing with a single boolean.

What we checkpoint
------------------

* ``AlexNetEncoder.features`` (5 conv blocks + relus + maxpools = 13 layers,
  the dominant activation cost in this model) -> split into ``segments``
  groups via ``checkpoint_sequential``.
* ``FusionTransformer.resblocks`` (1 self-attn block at n_layers=1) -> wrap
  the single block in ``checkpoint``.

What we deliberately do NOT checkpoint
---------------------------------------

* AlexNet classifier (1 Linear, 2 MiB activations, not worth it).
* Input adapters (~256-dim x 6x6 patches, also small).
* SynfoNCE / base loss (loss matrices are tiny; no checkpointing here).

Semantics
---------

We use ``use_reentrant=False`` (PyTorch 2.x default-recommended path), which
preserves dropout RNG state and works with autograd properly through DDP.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint, checkpoint_sequential
from einops import repeat


# ---------------------------------------------------------------------------
# AlexNetEncoder patcher
# ---------------------------------------------------------------------------

def _enable_alexnet_checkpointing(alexnet, segments: int = 4) -> None:
    """Patch an AlexNetEncoder instance in place to use grad checkpointing.

    Mirrors ``models.alexnet.AlexNetEncoder.forward``: branches on
    ``global_pool`` and uses ``checkpoint_sequential`` to slice the
    ``features`` Sequential into ``segments`` groups.
    """
    orig_forward = alexnet.__class__.forward

    def new_forward(self, x):
        # `x` comes from the dataloader and typically does NOT have
        # `requires_grad=True`. We still want checkpointing in training, so
        # we key off the autograd-enabled state, not on `x.requires_grad`.
        if (not self.training) or (not torch.is_grad_enabled()):
            return orig_forward(self, x)
        if getattr(self, "global_pool", "") == "avg":
            x = checkpoint_sequential(self.features, segments=segments,
                                      input=x, use_reentrant=False)
            x = self.avgpool(x)
            x = torch.flatten(x, 1)
            return self.classifier(x)
        return checkpoint_sequential(self.features, segments=segments,
                                     input=x, use_reentrant=False)

    alexnet.forward = new_forward.__get__(alexnet, alexnet.__class__)


# ---------------------------------------------------------------------------
# FusionTransformer / FusionTransformerInf patcher
# ---------------------------------------------------------------------------

def _enable_fusion_checkpointing(fusion_transformer) -> None:
    """Checkpoint FusionTransformer attention blocks to reduce activation RAM.

    We patch ``FusionTransformer.forward`` directly for the ``fusion=="concat"``
    path, checkpointing each ``for layer in self.resblocks: ...`` call.
    """
    orig_forward = fusion_transformer.__class__.forward

    # InfFusion uses ``models.inffusion.FusionTransformer``, which returns
    # ``(pooled, mask_outputs)``. CoMM's ``models.mmfusion.FusionTransformer``
    # returns a single tensor. The patch must preserve that contract.
    returns_tuple = hasattr(fusion_transformer, "num_mask")

    def patched_forward(self, x, key_padding_mask=None):
        if (not self.training) or (not torch.is_grad_enabled()):
            return orig_forward(self, x, key_padding_mask=key_padding_mask)

        # Only the "concat" fusion variant is used in our SynfoNCE experiments.
        if self.fusion != "concat":
            return orig_forward(self, x, key_padding_mask=key_padding_mask)

        # --- InfFusion masked views (must run before concat) ----------------
        mask_outputs = []
        if returns_tuple and getattr(self, "random_mask", False):
            mask_outputs = [
                self.get_mask_no_cross(x, key_padding_mask)
                for _ in range(self.num_mask)
            ]

        # --- Copy of FusionTransformer.forward (concat branch) -------------
        x = torch.cat(x, dim=self.token_dim)
        if key_padding_mask is not None:
            key_padding_mask = torch.cat(key_padding_mask, dim=self.token_dim)
        if self.pool == "cls":
            cls_token = repeat(self.cls_token, '1 1 d -> b 1 d', b=x.shape[0])
            x = torch.cat((cls_token, x), dim=self.token_dim)
            if key_padding_mask is not None:
                key_padding_mask = torch.cat(
                    (torch.zeros_like(cls_token[:, :, 0]), key_padding_mask),
                    dim=self.token_dim,
                )

        if key_padding_mask is not None:
            key_padding_mask = key_padding_mask.masked_fill(
                key_padding_mask.bool(), float("-inf")
            ).float()

        # --- Checkpoint each attention block call ---------------------------
        for layer in self.resblocks:
            # layer.forward signature: (x, key_padding_mask=None)
            x = checkpoint(
                layer,
                x,
                key_padding_mask,
                use_reentrant=False,
            )

        x = self.norm(x)

        if self.pool == "cls":
            x = x[:, 0] if self.token_dim == 1 else x[0]
        else:
            x = x.mean(dim=self.token_dim)
        if returns_tuple:
            return x, mask_outputs
        return x

    fusion_transformer.forward = patched_forward.__get__(
        fusion_transformer, fusion_transformer.__class__
    )


# ---------------------------------------------------------------------------
# Top-level helper: enable for the whole MMFusion / InfFusion model.
# ---------------------------------------------------------------------------

def enable_grad_checkpointing(encoder: nn.Module,
                              alexnet_segments: int = 4) -> nn.Module:
    """Enable gradient checkpointing in every encoder / fusion sub-module.

    Args:
        encoder: an ``MMFusion`` or ``InfFusion`` instance.
        alexnet_segments: how many segments to split AlexNet.features into.

    Returns:
        The same encoder (patched in place), for chaining.
    """
    # Patch each AlexNet sub-encoder.
    if hasattr(encoder, "encoders"):
        for sub in encoder.encoders:
            if hasattr(sub, "features") and isinstance(sub.features, nn.Sequential):
                _enable_alexnet_checkpointing(sub, segments=alexnet_segments)
    # Patch the fusion transformer.
    if hasattr(encoder, "fusion_transformer"):
        _enable_fusion_checkpointing(encoder.fusion_transformer)
    return encoder
