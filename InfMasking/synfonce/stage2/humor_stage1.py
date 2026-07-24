"""Reconstruct the exact UR-FUNNY InfMasking stage-one module and load weights."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import torch
import torch.nn as nn

from models.inffusion import InfFusion
from models.transformer import Transformer
from pl_modules.infmasking import InfMasking
from synfonce.stage2.backends import InfMaskingFusionBackend
from synfonce.stage2.checkpoint_discovery import HUMOR_STAGE1_MODEL_CONFIG
from synfonce.stage2.contracts import PoolingConfig


def build_humor_infmasking(
    *,
    mask_ratio: float = 0.5,
    num_mask: int = 4,
    temperature: float = 0.05,
    mask_lambda: float = 2.0,
    weights: Optional[Sequence[float]] = None,
    lr: float = 1e-3,
) -> InfMasking:
    """Construct InfMasking matching the current humor MultiBench experiment."""
    cfg = HUMOR_STAGE1_MODEL_CONFIG
    if weights is None:
        weights = list(cfg["infmasking_weights"])

    encoders: List[nn.Module] = [
        Transformer(
            n_features=int(cfg["vision_input_dim"]),
            dim=int(cfg["unimodal_hidden_dim"]),
            max_seq_length=int(cfg["max_seq_length"]),
            positional_encoding=bool(cfg["positional_encoding"]),
        ),
        Transformer(
            n_features=int(cfg["text_input_dim"]),
            dim=int(cfg["unimodal_hidden_dim"]),
            max_seq_length=int(cfg["max_seq_length"]),
            positional_encoding=bool(cfg["positional_encoding"]),
        ),
    ]
    encoder = InfFusion(
        encoders=encoders,
        input_adapters=[None, None],
        embed_dim=int(cfg["fusion_dim"]),
        fusion=str(cfg["fusion"]),
        pool=str(cfg["fusion_pool"]),
        n_heads=int(cfg["fusion_heads"]),
        n_layers=int(cfg["fusion_layers"]),
        dropout=float(cfg["fusion_dropout"]),
        mask_ratio=float(mask_ratio),
        num_mask=int(num_mask),
        add_bias_kv=False,
        random_mask=True,
    )
    projection = InfMasking._build_mlp(
        in_dim=int(cfg["fusion_dim"]),
        mlp_dim=512,
        out_dim=256,
    )
    loss_kwargs: Dict[str, Any] = {
        "temperature": float(temperature),
        "mask_lambda": float(mask_lambda),
        "weights": [float(w) for w in weights],
    }
    return InfMasking(
        encoder=encoder,
        projection=projection,
        optim_kwargs={"lr": float(lr), "weight_decay": 1e-2},
        loss_kwargs=loss_kwargs,
    )


def _clean_lightning_state_dict(state: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    cleaned = {}
    for k, v in state.items():
        if k.startswith("model."):
            k = k[len("model.") :]
        cleaned[k] = v
    return cleaned


def load_humor_stage1_checkpoint(
    checkpoint_path: Union[str, Path],
    *,
    strict: bool = True,
) -> Dict[str, Any]:
    """Build the humor InfMasking module and strict-load a stage-one checkpoint.

    Returns ``{"module", "backend", "load_report", "missing_keys", "unexpected_keys"}``.
    Fails if ``strict`` and any encoder / fusion / head keys are missing or unexpected.
    """
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(path)

    module = build_humor_infmasking()
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = _clean_lightning_state_dict(ckpt["state_dict"])
    else:
        state = _clean_lightning_state_dict(ckpt)

    # Drop non-model bookkeeping keys that Lightning may embed.
    ignore_prefixes = ("criterion.", "loss.", "trainer.", "optimizer")
    filtered = {
        k: v
        for k, v in state.items()
        if not any(k.startswith(p) for p in ignore_prefixes)
    }

    missing, unexpected = module.load_state_dict(filtered, strict=False)
    critical_missing = [
        k
        for k in missing
        if k.startswith("encoder.") or k.startswith("head.")
    ]
    critical_unexpected = [
        k
        for k in unexpected
        if k.startswith("encoder.") or k.startswith("head.")
    ]
    if strict and (critical_missing or critical_unexpected):
        raise RuntimeError(
            "Strict stage-one load failed for humor InfMasking.\n"
            f"  missing (encoder/head): {critical_missing}\n"
            f"  unexpected (encoder/head): {critical_unexpected}\n"
            f"  other missing: {[k for k in missing if k not in critical_missing]}\n"
            f"  other unexpected: {[k for k in unexpected if k not in critical_unexpected]}"
        )

    backend = InfMaskingFusionBackend(
        module,
        modality_names=("vision", "text"),
        pooling=PoolingConfig.MASKED_MEAN,
        require_concat_cls=True,
    )
    return {
        "module": module,
        "backend": backend,
        "load_report": {
            "missing_keys": list(missing),
            "unexpected_keys": list(unexpected),
            "critical_missing": critical_missing,
            "critical_unexpected": critical_unexpected,
        },
        "missing_keys": list(missing),
        "unexpected_keys": list(unexpected),
    }
