"""Small-CNN supervised conditioner used by SynfoNCE preprocessing.

Architecture: the same ``SmallCNN`` backbone we use as the online encoder,
plus three 10-way classification heads (shape / color / texture).  Training
the conditioner is a one-off ~30 s job on a V100 (see
``scripts/train_conditioner.py``); the result is a frozen feature extractor
whose ``encode(x)`` is then used by ``preprocess.py`` to compute the SynfoNCE
KNN tables.

Why this design vs the upstream ImageNet-pretrained AlexNet?
* The original conditioner sits on 224x224 input and is a 57M-param AlexNet.
  Its KNN signal is dominated by low-level statistics that are unrelated to
  the discrete Trifeatures attributes (shape / color / texture).
* Training a tiny CNN on the actual Trifeatures attribute labels gives a
  feature space that explicitly clusters samples by attribute, which is what
  SynfoNCE needs for the conditional candidate set.
* This is the same simplification the upstream's
  ``synfonce/train_conditioner.py`` makes (just with an AlexNet);  we use
  the small CNN architecture instead.  Identity of the conditioner is
  recorded in the asset metadata so caches never alias.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from trifeatures_fast.encoder import SmallCNN


# ---------------------------------------------------------------------------
# Training-time supervised model.
# ---------------------------------------------------------------------------

class TrifeaturesSupervisedCNN(nn.Module):
    """SmallCNN backbone with three 10-way attribute heads."""

    NUM_CLASSES_PER_HEAD = 10

    def __init__(self, width: int = 64, depth: int = 4,
                 image_size: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        self.backbone = SmallCNN(width=width, depth=depth,
                                 image_size=image_size, norm="bn")
        self.pool = nn.AdaptiveAvgPool2d(1)
        feat_dim = self.backbone.out_channels
        self.dropout = nn.Dropout(dropout)
        self.shape_head = nn.Linear(feat_dim, self.NUM_CLASSES_PER_HEAD)
        self.color_head = nn.Linear(feat_dim, self.NUM_CLASSES_PER_HEAD)
        self.texture_head = nn.Linear(feat_dim, self.NUM_CLASSES_PER_HEAD)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        z = self.backbone(x)              # (B, C, H, W)
        z = self.pool(z).flatten(1)       # (B, C)
        return z

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.features(x)
        z = self.dropout(z)
        return self.shape_head(z), self.color_head(z), self.texture_head(z)


# ---------------------------------------------------------------------------
# Frozen feature extractor used by preprocess.py.
# ---------------------------------------------------------------------------

class FrozenSmallCNNConditioner(nn.Module):
    """Reload a trained ``TrifeaturesSupervisedCNN`` backbone, frozen + eval.

    The ``avgpool``-equivalent feature is L2-normalised by default so cosine
    KNN reduces to a matrix product (same convention as
    ``InfMasking/synfonce/conditioner.py``).
    """

    def __init__(self, weights_path: str, width: int = 64, depth: int = 4,
                 image_size: int = 64, normalize: bool = True) -> None:
        super().__init__()
        self.normalize = bool(normalize)
        self.weights_path = str(weights_path)
        model = TrifeaturesSupervisedCNN(width=width, depth=depth,
                                         image_size=image_size)
        obj = torch.load(weights_path, map_location="cpu")
        if isinstance(obj, dict) and "model_state_dict" in obj:
            state_dict = obj["model_state_dict"]
        elif isinstance(obj, dict) and "state_dict" in obj:
            state_dict = obj["state_dict"]
        else:
            state_dict = obj
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        critical = [k for k in missing if k.startswith("backbone.")]
        if critical:
            raise RuntimeError(
                f"FrozenSmallCNNConditioner: checkpoint at {weights_path} "
                f"is missing backbone parameters: {critical[:8]}"
            )
        for p in model.parameters():
            p.requires_grad_(False)
        model.eval()
        self._model = model

    @property
    def out_dim(self) -> int:
        return int(self._model.backbone.out_channels)

    def train(self, mode: bool = True):  # always stay in eval mode
        return super().train(False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self._model.features(x)
        if self.normalize:
            feats = F.normalize(feats, p=2, dim=-1)
        return feats


# ---------------------------------------------------------------------------
# Config dataclass + factory.
# ---------------------------------------------------------------------------

@dataclass
class ConditionerConfig:
    width: int = 64
    depth: int = 4
    image_size: int = 64
    dropout: float = 0.2
    epochs: int = 10
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = 42
