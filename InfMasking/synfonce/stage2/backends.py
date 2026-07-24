"""Frozen-fusion backends for stage-two SynFoNCE."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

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
        require_concat_cls: bool = True,
    ) -> None:
        super().__init__()
        self.pl_module = pl_module
        self.modality_names = list(modality_names)
        self.pooling = pooling
        if not hasattr(pl_module, "encoder"):
            raise TypeError("pl_module must expose .encoder (InfFusion)")
        if not hasattr(pl_module, "head"):
            raise TypeError("pl_module must expose .head (projection)")
        if require_concat_cls:
            ft = self.encoder.fusion_transformer
            fusion = getattr(ft, "fusion", None)
            pool = getattr(ft, "pool", None)
            if fusion is not None and fusion != "concat":
                raise ValueError(
                    f"InfMaskingFusionBackend requires fusion='concat', got {fusion!r}"
                )
            if pool is not None and pool != "cls":
                raise ValueError(
                    f"InfMaskingFusionBackend requires pool='cls', got {pool!r}"
                )
            # Intended stage-two config: zero attention dropout.
            for block in getattr(ft, "resblocks", []):
                attn = getattr(block, "attn", None)
                if attn is None:
                    continue
                p = getattr(attn, "dropout", 0.0)
                if hasattr(p, "p"):  # nn.Dropout
                    p = p.p
                if float(p) != 0.0:
                    raise ValueError(
                        "InfMaskingFusionBackend requires attention dropout=0 "
                        f"(got {p})"
                    )

    @property
    def encoder(self):
        return self.pl_module.encoder

    @property
    def head(self):
        return self.pl_module.head

    def encode_modality(
        self,
        d: int,
        batch: Any,
        *,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> EncodedModality:
        tokens, mask = self.encoder.encode_modality(
            d, batch, key_padding_mask=key_padding_mask
        )
        # Prefer encoder-supplied mask; otherwise keep caller/adapter mask.
        if mask is None:
            mask = key_padding_mask
        if mask is not None and mask.device != tokens.device:
            mask = mask.to(tokens.device)
        return EncodedModality(tokens=tokens, key_padding_mask=mask)

    def pool_conditioner(self, d: int, encoded: EncodedModality) -> torch.Tensor:
        return pool_and_normalize(encoded, pooling=self.pooling)

    def fuse_encoded(
        self,
        h1: EncodedModality,
        h2: EncodedModality,
    ) -> torch.Tensor:
        masks = []
        for enc in (h1, h2):
            if enc.key_padding_mask is None:
                # Match InfFusion.forward default only when truly absent.
                masks.append(torch.zeros_like(enc.tokens[:, :, 0]).bool())
            else:
                m = enc.key_padding_mask
                if m.device != enc.tokens.device:
                    m = m.to(enc.tokens.device)
                masks.append(m)
        return self.encoder.fuse_encoded_unmasked(
            [h1.tokens, h2.tokens], key_padding_mask=masks
        )

    def project(self, z: torch.Tensor) -> torch.Tensor:
        return self.head(z)

    def compute_base_loss(self, *args: Any, **kwargs: Any) -> Dict[str, torch.Tensor]:
        if not hasattr(self.pl_module, "loss"):
            raise RuntimeError("Underlying module has no .loss for base objective")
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
        missing, unexpected = self.pl_module.load_state_dict(state, strict=strict)
        return {
            "missing_keys": list(missing),
            "unexpected_keys": list(unexpected),
        }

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
