"""Encoder backbones.

This module exposes a single configurable small CNN plus a thin factory that
also can return a torchvision AlexNet, so the ``encoder_size`` axis of the
overfitting-hypothesis ablation grid is a one-keyword change.

The encoder returns spatial feature maps ``(B, C, H', W')`` (no global pool);
the per-modality ``PatchAdapter`` in ``fusion.py`` then tokenises them.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class SmallCNN(nn.Module):
    """A configurable small ConvNet feature extractor.

    Architecture (depth = ``len(strides)``):
        Conv(in -> w) -> BN -> ReLU       (stride strides[0])
        Conv(w -> 2w) -> BN -> ReLU       (stride strides[1])
        ...
    For 64x64 inputs with the default ``strides = (2, 2, 2, 2)`` and
    ``width=64``, the output is ``(B, 4w=256, 4, 4)`` ~ matching the upstream
    256x6x6 AlexNet feature map at much lower cost.
    """

    def __init__(
        self,
        in_channels: int = 3,
        width: int = 64,
        depth: int = 4,
        strides: Optional[tuple] = None,
        norm: str = "bn",
        image_size: int = 64,
    ) -> None:
        super().__init__()
        if strides is None:
            strides = (2,) * depth
        assert len(strides) == depth, "strides must have length == depth"

        # Channel progression: w, 2w, 4w, 4w, 4w, ...  (capped at 4x)
        widths = [width * min(4, 2 ** i) for i in range(depth)]
        chans = [in_channels] + widths

        blocks = []
        for i in range(depth):
            blocks.append(nn.Conv2d(chans[i], chans[i + 1], kernel_size=3,
                                    stride=strides[i], padding=1, bias=(norm == "none")))
            if norm == "bn":
                blocks.append(nn.BatchNorm2d(chans[i + 1]))
            elif norm == "gn":
                blocks.append(nn.GroupNorm(min(32, chans[i + 1]), chans[i + 1]))
            elif norm == "none":
                pass
            else:
                raise ValueError(f"Unknown norm: {norm!r}")
            blocks.append(nn.ReLU(inplace=True))

        self.body = nn.Sequential(*blocks)
        self.out_channels = chans[-1]

        # Static output spatial size (assumes square input).
        h = image_size
        for s in strides:
            h = (h + 0) // s  # padding=1, kernel=3 -> "same-ish" with stride s
        self.out_size = int(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class AlexNet(nn.Module):
    """Faithful port of upstream ``models/alexnet.py::AlexNetEncoder``.

    For ``global_pool=""`` (the upstream Trifeatures config) the encoder is
    simply ``torchvision.models.AlexNet.features``: at input size 224 the
    output is ``(B, 256, 6, 6)``.  We expose ``out_channels`` and ``out_size``
    so the patch adapter can be constructed without changes.

    This is the **default production encoder** to faithfully reproduce the
    upstream paper's setup; it is also expensive (~60M params for two
    AlexNets).  Use :class:`SmallCNN` for fast iteration.
    """

    def __init__(self, image_size: int = 224, dropout: float = 0.5) -> None:
        super().__init__()
        from torchvision.models import alexnet
        net = alexnet(weights=None, dropout=dropout)
        self.features = net.features
        self.out_channels = 256
        # AlexNet features on 224x224 input produce a 6x6 map.  For smaller
        # inputs we add an AdaptiveAvgPool2d back to (6, 6) so the patch
        # adapter still sees a 6x6 token grid; this is what
        # ``self.avgpool`` does in the original AlexNet.  We keep it as a
        # safety net but at the production image_size=224 it is a no-op.
        self.pool = nn.AdaptiveAvgPool2d((6, 6))
        self.image_size = int(image_size)
        self.out_size = 6

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.features(x)
        if z.shape[-1] != 6:
            z = self.pool(z)
        return z


def make_encoder(name: str = "small_cnn", **kwargs) -> nn.Module:
    """Factory.

    Names:
      - ``"small_cnn"``    : fast (~few hundred K params).  Default for the
        fast iteration profile.
      - ``"alexnet"``      : upstream production default (matches
        ``models.alexnet.AlexNetEncoder(global_pool="", dropout=0.5)``).
      - ``"alexnet_like"`` : alias for ``"alexnet"`` (back-compat).
    """
    if name == "small_cnn":
        return SmallCNN(**kwargs)
    if name in ("alexnet", "alexnet_like"):
        # Filter to AlexNet kwargs only.
        kw = {k: v for k, v in kwargs.items() if k in ("image_size", "dropout")}
        return AlexNet(**kw)
    raise ValueError(f"Unknown encoder name: {name!r}")
