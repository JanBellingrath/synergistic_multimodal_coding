"""Frozen-fusion backends for stage-two SynFoNCE."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import torch
import torch.nn as nn

from synfonce.stage2.contracts import (
    EncodedModality,
    PoolingConfig,
    TrainableFrozenReport,
)
from synfonce.stage2.geometry import pool_and_normalize


class InfMaskingFusionBackend(nn.Module):
    """Wrap an InfMasking Lightning module / InfFusion encoder for stage two.

    Freezes encoders, adapters, and projection head; trains only the fusion
    transformer. Uses non-mutating unmasked fusion for candidates.
    """

    def __init__(
        self,
        pl_module: nn.Module,
        *,
        modality_names: Sequence[str] = ("mod1", "mod2"),
        pooling: PoolingConfig = PoolingConfig.MASKED_MEAN,
    ) -> None:
        super().__init__()
        self.pl_module = pl_module
        self.modality_names = list(modality_names)
        self.pooling = pooling
        if not hasattr(pl_module, "encoder"):
            raise TypeError("pl_module must expose .encoder (InfFusion)")
        if not hasattr(pl_module, "head"):
            raise TypeError("pl_module must expose .head (projection)")

    @property
    def encoder(self):
        return self.pl_module.encoder

    @property
    def head(self):
        return self.pl_module.head

    def encode_modality(self, d: int, batch: Any) -> EncodedModality:
        tokens, mask = self.encoder.encode_modality(d, batch)
        return EncodedModality(tokens=tokens, key_padding_mask=mask)

    def pool_conditioner(self, d: int, encoded: EncodedModality) -> torch.Tensor:
        return pool_and_normalize(encoded, pooling=self.pooling)

    def fuse_encoded(
        self,
        h1: EncodedModality,
        h2: EncodedModality,
    ) -> torch.Tensor:
        masks = [h1.key_padding_mask, h2.key_padding_mask]
        if any(m is None for m in masks):
            # Match InfFusion defaults: all-False masks when missing.
            masks = [
                m if m is not None else torch.zeros_like(t[:, :, 0]).bool()
                for m, t in zip(masks, [h1.tokens, h2.tokens])
            ]
        return self.encoder.fuse_encoded_unmasked(
            [h1.tokens, h2.tokens], key_padding_mask=masks
        )

    def project(self, z: torch.Tensor) -> torch.Tensor:
        return self.head(z)

    def compute_base_loss(self, *args: Any, **kwargs: Any) -> Dict[str, torch.Tensor]:
        if not hasattr(self.pl_module, "loss"):
            raise RuntimeError("Underlying module has no .loss for base objective")
        # Expect caller to pass the same outputs dict as InfMasking.forward
        outputs = kwargs.get("outputs")
        if outputs is None:
            if len(args) == 1 and isinstance(args[0], dict):
                outputs = args[0]
            else:
                raise TypeError("compute_base_loss expects outputs=dict")
        return self.pl_module.loss(outputs)

    def load_stage1_checkpoint(self, path: str, *, strict: bool = True) -> Dict[str, Any]:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        # Lightning modules store encoder.* and head.* at top level.
        missing, unexpected = self.pl_module.load_state_dict(state, strict=False)
        report = {
            "missing_keys": list(missing),
            "unexpected_keys": list(unexpected),
        }
        if strict:
            # Filter known benign keys if any; otherwise require empty.
            unexplained_missing = list(missing)
            unexplained_unexpected = list(unexpected)
            if unexplained_missing or unexplained_unexpected:
                raise RuntimeError(
                    "Strict stage-one load failed: "
                    f"missing={unexplained_missing}, unexpected={unexplained_unexpected}"
                )
        return report

    def fusion_parameters(self) -> List[nn.Parameter]:
        return list(self.encoder.fusion_transformer.parameters())

    def freeze_for_stage2(self) -> TrainableFrozenReport:
        for p in self.pl_module.parameters():
            p.requires_grad = False
        for p in self.encoder.fusion_transformer.parameters():
            p.requires_grad = True
        self.eval_frozen_modules()
        return self.report_trainable_frozen_params()

    def eval_frozen_modules(self) -> None:
        self.encoder.encoders.eval()
        self.encoder.input_adapters.eval()
        self.head.eval()
        for m in self.head.modules():
            if isinstance(
                m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.SyncBatchNorm)
            ):
                m.eval()

    def train(self, mode: bool = True):  # type: ignore[override]
        super().train(mode)
        self.eval_frozen_modules()
        if mode:
            self.encoder.fusion_transformer.train()
        return self

    def report_trainable_frozen_params(self) -> TrainableFrozenReport:
        trainable, frozen = [], []
        trainable_ids, fusion_ids = [], []
        fusion_id_set = {id(p) for p in self.fusion_parameters()}
        for name, p in self.pl_module.named_parameters():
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
