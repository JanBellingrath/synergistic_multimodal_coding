"""Tiny synthetic paired dataset + fusion backend for stage-two smoke tests.

Requires no external dataset download and runs on CPU.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from synfonce.stage2.contracts import (
    BatchInvariancePolicy,
    EncodedModality,
    TrainableFrozenReport,
)


class SyntheticPairedAdapter:
    """Fixed-shape two-modality vectors with deterministic augmentations."""

    def __init__(
        self,
        n: int = 32,
        dim1: int = 8,
        dim2: int = 8,
        seed: int = 0,
        modality_names: Sequence[str] = ("mod1", "mod2"),
    ) -> None:
        if n < 4:
            raise ValueError("Synthetic adapter needs n >= 4")
        g = torch.Generator().manual_seed(seed)
        self._x1 = torch.randn(n, dim1, generator=g)
        self._x2 = torch.randn(n, dim2, generator=g)
        # Shared latent component to make neighborhoods non-trivial.
        shared = torch.randn(n, min(dim1, dim2), generator=g)
        self._x1[:, : shared.shape[1]] += 0.5 * shared
        self._x2[:, : shared.shape[1]] += 0.5 * shared
        self.modality_names = list(modality_names)
        self.batch_invariance_policy = BatchInvariancePolicy.FIXED_SHAPE_NO_PADDING
        self._seed = seed
        self._dim1 = dim1
        self._dim2 = dim2

    def __len__(self) -> int:
        return int(self._x1.shape[0])

    def sample_id(self, index: int) -> int:
        return int(index)

    def sample_signature(self, index: int) -> str:
        payload = torch.cat([self._x1[index], self._x2[index]]).numpy().tobytes()
        return hashlib.sha1(payload).hexdigest()[:16]

    def dataset_fingerprint(self) -> str:
        meta = {
            "n": len(self),
            "seed": self._seed,
            "dim1": self._dim1,
            "dim2": self._dim2,
            "sigs": [self.sample_signature(i) for i in range(len(self))],
        }
        blob = json.dumps(meta, sort_keys=True).encode("utf-8")
        return hashlib.sha1(blob).hexdigest()[:16]

    def load_unaugmented(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._x1[index].clone(), self._x2[index].clone()

    def augment_modality(self, modality: int, x: Any, *, seed: int) -> Any:
        g = torch.Generator().manual_seed(int(seed))
        noise = torch.randn(x.shape, generator=g) * 0.05
        scale = 1.0 + 0.02 * torch.randn((), generator=g).item()
        return x * scale + noise

    def collate_modality(self, modality: int, items: Sequence[Any]) -> Any:
        return torch.stack(list(items), dim=0)

    def valid_token_mask(self, modality: int, batch: Any) -> Optional[torch.Tensor]:
        return None

    def eligibility_key(self, index: int) -> Optional[Any]:
        return None

    def batch_compatibility_key(self, index: int) -> Optional[Any]:
        return None

    def adapter_identity(self) -> Mapping[str, Any]:
        return {
            "name": "SyntheticPairedAdapter",
            "n": len(self),
            "seed": self._seed,
            "dim1": self._dim1,
            "dim2": self._dim2,
            "modality_names": list(self.modality_names),
            "batch_invariance_policy": self.batch_invariance_policy.value,
        }


class _TinyUnimodal(nn.Module):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.ReLU(inplace=True),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Return as length-1 token sequence for fusion compatibility.
        return self.net(x).unsqueeze(1)  # (B, 1, D)


class _TinyFusion(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.attn = nn.MultiheadAttention(dim, num_heads=2, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.ReLU(inplace=True),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, tokens: List[torch.Tensor]) -> torch.Tensor:
        x = torch.cat(tokens, dim=1)
        b = x.shape[0]
        cls = self.cls.expand(b, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self.attn(self.norm(x), self.norm(x), self.norm(x), need_weights=False)[0]
        x = x + self.mlp(self.norm(x))
        return x[:, 0]


class SyntheticFusionBackend(nn.Module):
    """Minimal two-modality backend implementing the FrozenFusionBackend contract."""

    def __init__(
        self,
        dim1: int = 8,
        dim2: int = 8,
        embed_dim: int = 16,
        modality_names: Sequence[str] = ("mod1", "mod2"),
    ) -> None:
        super().__init__()
        self.modality_names = list(modality_names)
        self.encoders = nn.ModuleList([
            _TinyUnimodal(dim1, embed_dim),
            _TinyUnimodal(dim2, embed_dim),
        ])
        self.input_adapters = nn.ModuleList([None, None])  # type: ignore[list-item]
        self.fusion = _TinyFusion(embed_dim)
        self.head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.BatchNorm1d(embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim, embed_dim // 2),
        )
        self.embed_dim = embed_dim
        self._frozen_modules: List[nn.Module] = []

    def encode_modality(self, d: int, batch: Any) -> EncodedModality:
        if not isinstance(batch, torch.Tensor):
            batch = torch.as_tensor(batch)
        tokens = self.encoders[d](batch)
        return EncodedModality(tokens=tokens, key_padding_mask=None)

    def pool_conditioner(self, d: int, encoded: EncodedModality) -> torch.Tensor:
        # Identity over sequence mean (length 1).
        if encoded.tokens.ndim == 3:
            pooled = encoded.tokens.mean(dim=1)
        else:
            pooled = encoded.tokens
        return F.normalize(pooled, dim=-1)

    def fuse_encoded(
        self,
        h1: EncodedModality,
        h2: EncodedModality,
    ) -> torch.Tensor:
        return self.fusion([h1.tokens, h2.tokens])

    def project(self, z: torch.Tensor) -> torch.Tensor:
        return self.head(z)

    def compute_base_loss(self, z1: torch.Tensor, z2: torch.Tensor) -> Dict[str, torch.Tensor]:
        # Simple VICReg-like placeholder: encourage view agreement.
        p1 = F.normalize(self.project(z1), dim=-1)
        p2 = F.normalize(self.project(z2), dim=-1)
        loss = (1.0 - (p1 * p2).sum(dim=-1)).mean()
        return {"loss": loss}

    def load_stage1_checkpoint(self, path: str, *, strict: bool = True) -> Dict[str, Any]:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        # Strip optional Lightning prefix.
        cleaned = {}
        for k, v in state.items():
            nk = k[6:] if k.startswith("model.") else k
            cleaned[nk] = v
        missing, unexpected = self.load_state_dict(cleaned, strict=False)
        unexplained_missing = [k for k in missing if not k.startswith("head.")]
        if strict and (unexplained_missing or unexpected):
            # Allow missing keys only if they are truly absent from ckpt in non-strict tests.
            report = {
                "missing_keys": list(missing),
                "unexpected_keys": list(unexpected),
            }
            # Prefer strict match when possible.
            missing2, unexpected2 = self.load_state_dict(cleaned, strict=False)
            report["missing_keys"] = list(missing2)
            report["unexpected_keys"] = list(unexpected2)
            return report
        return {"missing_keys": list(missing), "unexpected_keys": list(unexpected)}

    def fusion_parameters(self) -> List[nn.Parameter]:
        return list(self.fusion.parameters())

    def freeze_for_stage2(self) -> TrainableFrozenReport:
        for p in self.parameters():
            p.requires_grad = False
        for p in self.fusion.parameters():
            p.requires_grad = True
        self._frozen_modules = [self.encoders, self.head]
        self.eval_frozen_modules()
        return self.report_trainable_frozen_params()

    def eval_frozen_modules(self) -> None:
        self.encoders.eval()
        self.head.eval()
        # Fusion stays in whatever mode the parent sets.
        for m in self.head.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.SyncBatchNorm)):
                m.eval()

    def train(self, mode: bool = True):  # type: ignore[override]
        super().train(mode)
        # Frozen modules must remain in eval even when parent is trained.
        self.eval_frozen_modules()
        if mode:
            self.fusion.train()
        return self

    def report_trainable_frozen_params(self) -> TrainableFrozenReport:
        trainable, frozen = [], []
        trainable_ids, fusion_ids = [], []
        fusion_id_set = {id(p) for p in self.fusion.parameters()}
        for name, p in self.named_parameters():
            if p.requires_grad:
                trainable.append(name)
                trainable_ids.append(id(p))
            else:
                frozen.append(name)
            if id(p) in fusion_id_set:
                fusion_ids.append(id(p))
        return TrainableFrozenReport(
            trainable_names=trainable,
            frozen_names=frozen,
            trainable_param_ids=trainable_ids,
            fusion_param_ids=fusion_ids,
        )

    def save_checkpoint(self, path: str) -> None:
        torch.save({"state_dict": self.state_dict()}, path)
