"""3-layer MLP projection head, BN-free for single-GPU.

Mirrors ``InfMasking/pl_modules/infmasking.py::InfMasking._build_mlp`` but
replaces SyncBatchNorm with plain BatchNorm1d (single GPU).
"""

from __future__ import annotations

from collections import OrderedDict

import torch.nn as nn


def build_projection_mlp(in_dim: int, mlp_dim: int, out_dim: int) -> nn.Module:
    """3-layer MLP: Linear -> BN -> ReLU -> Linear -> BN -> ReLU -> Linear."""
    return nn.Sequential(OrderedDict([
        ("layer1", nn.Linear(in_dim, mlp_dim)),
        ("bn1", nn.BatchNorm1d(mlp_dim)),
        ("relu1", nn.ReLU(inplace=True)),
        ("layer2", nn.Linear(mlp_dim, mlp_dim)),
        ("bn2", nn.BatchNorm1d(mlp_dim)),
        ("relu2", nn.ReLU(inplace=True)),
        ("layer3", nn.Linear(mlp_dim, out_dim)),
    ]))
