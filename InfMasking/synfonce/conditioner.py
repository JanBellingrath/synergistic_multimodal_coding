"""Frozen pretrained AlexNet conditioner used to build the static u_d geometry.

The SynfoNCE specification requires the KNN graph used to draw conditional
negatives to be built from a **frozen pretrained** encoder per modality (not an
untrained AlexNet, and not the online encoder). This module exposes a small,
self-contained feature extractor that wraps `torchvision.models.alexnet` with
ImageNet-1k pretrained weights and exposes one of the layer outputs:

    - ``avgpool``    : 256x6x6 = 9216-d feature map flattened (default)
    - ``classifier3``: 4096-d (the second fully-connected output)
    - ``classifier5``: 4096-d (the final pre-logits feature)

The encoder is kept in eval mode and all gradients are disabled. It is *only*
used in the offline `preprocess` script; it is never instantiated inside the
training loop, so no AlexNet weights are added to the trained model.
"""

from __future__ import annotations

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

try:
    from torchvision.models import alexnet, AlexNet_Weights
    _HAS_WEIGHT_ENUM = True
except ImportError:  # pragma: no cover - older torchvision
    from torchvision.models import alexnet  # type: ignore
    AlexNet_Weights = None
    _HAS_WEIGHT_ENUM = False


_FEATURE_LAYERS = {"avgpool", "classifier3", "classifier5"}


class FrozenAlexNetConditioner(nn.Module):
    """A frozen, eval-mode AlexNet feature extractor.

    The output is L2-normalized by default so that cosine KNN reduces to a
    matrix product.

    Two weight sources are supported:

    1. ``weights="IMAGENET1K_V1"`` (default, also acceptable: ``"DEFAULT"``):
       loads the standard torchvision pretrained AlexNet trained on
       ImageNet-1k.
    2. ``weights_path=<path/to/.pt>``: loads a torchvision-shape AlexNet
       state-dict from disk. Use this to load a checkpoint trained
       *on Trifeatures* by ``synfonce/train_conditioner.py``. The file
       may store either the raw ``state_dict`` directly, or a wrapping
       dict ``{"backbone_state_dict": ..., "metadata": ...}`` (as produced
       by our trainer). Any extra keys (e.g. unused 1000-class final
       Linear or the supervised heads) are loaded with ``strict=False``.
    """

    def __init__(
        self,
        feature_layer: str = "avgpool",
        weights: Optional[str] = "IMAGENET1K_V1",
        normalize: bool = True,
        weights_path: Optional[str] = None,
    ) -> None:
        super().__init__()
        assert feature_layer in _FEATURE_LAYERS, (
            f"feature_layer must be one of {_FEATURE_LAYERS}, got {feature_layer}"
        )
        self.feature_layer = feature_layer
        self.normalize = normalize
        self.weights_path = weights_path

        if weights_path is not None:
            # Build a randomly initialised torchvision AlexNet, then overwrite
            # weights from disk. We deliberately ignore the ``weights`` enum in
            # this path so the user can't accidentally mix pretrained init with
            # a custom checkpoint.
            if _HAS_WEIGHT_ENUM:
                self._backbone = alexnet(weights=None)
            else:
                self._backbone = alexnet(pretrained=False)
            obj = torch.load(weights_path, map_location="cpu")
            if isinstance(obj, dict) and "backbone_state_dict" in obj:
                state_dict = obj["backbone_state_dict"]
            elif isinstance(obj, dict) and "state_dict" in obj:
                state_dict = obj["state_dict"]
            else:
                state_dict = obj
            # ``strict=False`` allows the file to also carry the supervised
            # heads / metadata without choking the load. We still warn loudly
            # if any AlexNet parameter is missing (would silently leave that
            # parameter at random init -> very wrong KNN).
            missing, unexpected = self._backbone.load_state_dict(
                state_dict, strict=False)
            critical = [k for k in missing
                        if k.startswith("features.") or k.startswith("classifier.")]
            if critical:
                raise RuntimeError(
                    f"FrozenAlexNetConditioner: checkpoint at {weights_path} "
                    f"is missing AlexNet backbone parameters: {critical[:8]}"
                    f"{'...' if len(critical) > 8 else ''}"
                )
            print(f"[FrozenAlexNetConditioner] loaded backbone from "
                  f"{weights_path} (missing={len(missing)} non-critical, "
                  f"unexpected={len(unexpected)} skipped)")
        else:
            if _HAS_WEIGHT_ENUM:
                w = None if weights is None else getattr(AlexNet_Weights, weights)
                self._backbone = alexnet(weights=w)
            else:
                self._backbone = alexnet(pretrained=(weights is not None))

            if weights is None:
                raise ValueError(
                    "Untrained AlexNet conditioner is disabled by spec; use "
                    "weights='IMAGENET1K_V1' or pass weights_path=<ckpt> from "
                    "synfonce/train_conditioner.py."
                )

        # Freeze and switch to eval. Lightning may flip .train(), so we lock it.
        for p in self._backbone.parameters():
            p.requires_grad_(False)
        self._backbone.eval()

    def train(self, mode: bool = True):  # noqa: D401 - keep frozen
        return super().train(False)

    @property
    def out_dim(self) -> int:
        if self.feature_layer == "avgpool":
            return 256 * 6 * 6
        return 4096

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a batch of pre-transformed images of shape (B, 3, H, W)."""
        feats = self._backbone.features(x)
        feats = self._backbone.avgpool(feats)
        feats = torch.flatten(feats, 1)  # (B, 9216)
        if self.feature_layer == "avgpool":
            out = feats
        else:
            # classifier = [Dropout, Linear(9216, 4096), ReLU, Dropout,
            #               Linear(4096, 4096), ReLU, Linear(4096, 1000)]
            h = self._backbone.classifier[0](feats)  # dropout (no-op in eval)
            h = self._backbone.classifier[1](h)
            h = self._backbone.classifier[2](h)
            if self.feature_layer == "classifier3":
                out = h
            else:  # classifier5
                h = self._backbone.classifier[3](h)
                h = self._backbone.classifier[4](h)
                h = self._backbone.classifier[5](h)
                out = h
        if self.normalize:
            out = F.normalize(out, p=2, dim=-1)
        return out


def conditioner_transform(image_size: int = 224) -> transforms.Compose:
    """Deterministic transform applied to images before passing them to AlexNet.

    Uses ImageNet normalization since the conditioner is pretrained on ImageNet.
    """
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
