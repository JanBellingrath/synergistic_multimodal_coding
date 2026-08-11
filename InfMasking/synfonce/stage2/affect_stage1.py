"""Reconstruct Affect InfMasking stage-one modules and load checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import torch
import torch.nn as nn

from models.inffusion import InfFusion
from models.transformer import Transformer
from pl_modules.infmasking import InfMasking
from synfonce.stage2.affect_specs import AffectBenchmarkSpec, get_affect_spec
from synfonce.stage2.backends import InfMaskingFusionBackend
from synfonce.stage2.contracts import PoolingConfig


def build_affect_infmasking(
    spec: AffectBenchmarkSpec,
    *,
    pad_value: Optional[float] = None,
) -> InfMasking:
    """Construct InfMasking matching the MultiBench experiment for ``spec``.

    ``pad_value`` mirrors stage-one ``MASK_PADDING=1`` (Affect collate uses 0).
    Default ``None`` preserves the legacy unmasked-pad path.
    """
    encoders: List[nn.Module] = [
        Transformer(
            n_features=int(spec.vision_width),
            dim=int(spec.hidden_width),
            max_seq_length=int(spec.max_seq_length),
            positional_encoding=bool(spec.positional_encoding),
            pad_value=pad_value,
        ),
        Transformer(
            n_features=int(spec.text_width),
            dim=int(spec.hidden_width),
            max_seq_length=int(spec.max_seq_length),
            positional_encoding=bool(spec.positional_encoding),
            pad_value=pad_value,
        ),
    ]
    encoder = InfFusion(
        encoders=encoders,
        input_adapters=[None, None],
        embed_dim=int(spec.fusion_dim),
        fusion=str(spec.fusion),
        pool=str(spec.fusion_pool),
        n_heads=int(spec.fusion_heads),
        n_layers=int(spec.fusion_layers),
        dropout=float(spec.fusion_dropout),
        mask_ratio=float(spec.mask_ratio),
        num_mask=int(spec.num_mask),
        add_bias_kv=False,
        random_mask=True,
    )
    projection = InfMasking._build_mlp(
        in_dim=int(spec.fusion_dim),
        mlp_dim=int(spec.projection_mlp_dim),
        out_dim=int(spec.projection_out_dim),
    )
    loss_kwargs: Dict[str, Any] = {
        "temperature": float(spec.stage1_temperature),
        "mask_lambda": float(spec.stage1_mask_lambda),
    }
    if spec.infmasking_weights is not None:
        loss_kwargs["weights"] = [float(w) for w in spec.infmasking_weights]
    return InfMasking(
        encoder=encoder,
        projection=projection,
        optim_kwargs={
            "lr": float(spec.stage1_lr),
            "weight_decay": float(spec.stage1_weight_decay),
        },
        loss_kwargs=loss_kwargs,
    )


def _clean_lightning_state_dict(state: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    cleaned = {}
    for k, v in state.items():
        if k.startswith("model."):
            k = k[len("model.") :]
        cleaned[k] = v
    return cleaned


def _validate_checkpoint_hparams(
    ckpt: Dict[str, Any],
    spec: AffectBenchmarkSpec,
) -> List[str]:
    """Validate optional Hydra / Lightning hyperparameters when present.

    Older checkpoints without metadata are accepted. Returns warning strings.
    """
    warnings: List[str] = []
    hp = ckpt.get("hyper_parameters") or ckpt.get("hparams")
    if not isinstance(hp, dict):
        return warnings

    # Flatten common nested Hydra shapes.
    candidates: List[Any] = [hp]
    for key in ("data", "data_module", "model", "cfg"):
        if key in hp and isinstance(hp[key], dict):
            candidates.append(hp[key])

    found_dataset = None
    for blob in candidates:
        if not isinstance(blob, dict):
            continue
        for key in ("dataset", "dataset_alias", "data_module.dataset"):
            if key in blob:
                found_dataset = blob[key]
                break
        dm = blob.get("data_module")
        if isinstance(dm, dict) and "dataset" in dm:
            found_dataset = dm["dataset"]
        if found_dataset is not None:
            break

    if found_dataset is not None:
        from synfonce.stage2.affect_specs import resolve_affect_alias

        try:
            resolved = resolve_affect_alias(str(found_dataset))
        except KeyError:
            resolved = str(found_dataset)
        if resolved != spec.dataset_alias:
            raise RuntimeError(
                f"Checkpoint hyper-parameters declare dataset={found_dataset!r}, "
                f"but the chosen specification is {spec.dataset_alias!r} "
                f"({spec.display_name})."
            )

    # Optional architecture checks when encoder feature dims are recorded.
    for blob in candidates:
        if not isinstance(blob, dict):
            continue
        encoders = blob.get("encoders")
        if not isinstance(encoders, (list, tuple)) or len(encoders) < 2:
            continue
        dims = []
        for enc in encoders[:2]:
            if isinstance(enc, dict) and "n_features" in enc:
                dims.append(int(enc["n_features"]))
        if dims == [spec.vision_width, spec.text_width]:
            break
        if len(dims) == 2 and dims != [spec.vision_width, spec.text_width]:
            raise RuntimeError(
                f"Checkpoint encoder widths {dims} do not match "
                f"{spec.display_name} expected "
                f"[{spec.vision_width}, {spec.text_width}]."
            )
    return warnings


def _infer_pad_value_from_ckpt(ckpt: Dict[str, Any]) -> Optional[float]:
    """Read ``pad_value`` from saved Hydra hparams when present."""
    hp = ckpt.get("hyper_parameters") or ckpt.get("hparams")
    if hp is None:
        return None
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(hp):
            hp = OmegaConf.to_container(hp, resolve=True)
    except Exception:
        pass
    if not isinstance(hp, dict):
        return None
    candidates: List[Any] = [hp]
    for key in ("data", "data_module", "model", "cfg"):
        if key in hp and isinstance(hp[key], dict):
            candidates.append(hp[key])
    # Dataset-scoped encoder lists: humor/mosi/sarcasm.encoders.*.pad_value
    for blob in list(candidates):
        if not isinstance(blob, dict):
            continue
        for ds in ("humor", "mosi", "sarcasm", "mosei"):
            encoders = blob.get(ds, {})
            if isinstance(encoders, dict):
                encoders = encoders.get("encoders")
            if not isinstance(encoders, (list, tuple)):
                continue
            for enc in encoders:
                if isinstance(enc, dict) and enc.get("pad_value") is not None:
                    return float(enc["pad_value"])
    return None


def load_affect_stage1_checkpoint(
    checkpoint_path: Union[str, Path],
    spec: Union[AffectBenchmarkSpec, str],
    *,
    strict: bool = True,
    pad_value: Optional[float] = None,
) -> Dict[str, Any]:
    """Build the Affect InfMasking module and strict-load a stage-one checkpoint.

    Returns ``{"module", "backend", "load_report", "missing_keys", "unexpected_keys", "spec"}``.
    Fails if ``strict`` and any encoder / fusion / head keys are missing or unexpected.

    ``pad_value`` defaults to the value stored in checkpoint hparams (masked-pad
    stage-one runs), else ``None`` (legacy unmasked pads).
    """
    if isinstance(spec, str):
        spec = get_affect_spec(spec)
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(path)

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if pad_value is None and isinstance(ckpt, dict):
        pad_value = _infer_pad_value_from_ckpt(ckpt)
    module = build_affect_infmasking(spec, pad_value=pad_value)
    hparam_warnings: List[str] = []
    if isinstance(ckpt, dict):
        hparam_warnings = _validate_checkpoint_hparams(ckpt, spec)
        if "state_dict" in ckpt:
            state = _clean_lightning_state_dict(ckpt["state_dict"])
        else:
            state = _clean_lightning_state_dict(ckpt)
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
            f"Strict stage-one load failed for {spec.display_name} InfMasking "
            f"({spec.dataset_alias}).\n"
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
        "spec": spec,
        "load_report": {
            "dataset_alias": spec.dataset_alias,
            "display_name": spec.display_name,
            "pad_value": pad_value,
            "missing_keys": list(missing),
            "unexpected_keys": list(unexpected),
            "critical_missing": critical_missing,
            "critical_unexpected": critical_unexpected,
            "hparam_warnings": hparam_warnings,
        },
        "missing_keys": list(missing),
        "unexpected_keys": list(unexpected),
    }
