"""Versioned stage-two preprocessing artifact serialization and validation."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import torch

from synfonce.stage2.contracts import (
    SCHEMA_VERSION,
    AssetValidationError,
    NeighborhoodTables,
    Stage2AssetMeta,
)


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def git_commit_or_unknown(repo_root: Optional[str | Path] = None) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root) if repo_root is not None else None,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out
    except Exception:
        return "unknown"


def fingerprint_mapping(obj: Mapping[str, Any]) -> str:
    payload = json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha1(payload).hexdigest()[:16]


def save_stage2_assets(
    path: str | Path,
    *,
    meta: Stage2AssetMeta,
    C1: torch.Tensor,
    C2: torch.Tensor,
    tables_mod1: NeighborhoodTables,
    tables_mod2: NeighborhoodTables,
    Z0: Optional[torch.Tensor] = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "schema_version": meta.schema_version,
        "meta": {
            "schema_version": meta.schema_version,
            "repo_commit": meta.repo_commit,
            "stage1_checkpoint_sha256": meta.stage1_checkpoint_sha256,
            "adapter_identity": meta.adapter_identity,
            "dataset_fingerprint": meta.dataset_fingerprint,
            "sample_ids": meta.sample_ids,
            "sample_signatures": meta.sample_signatures,
            "modality_names": meta.modality_names,
            "pooling": meta.pooling,
            "geometry": meta.geometry,
            "batch_invariance_policy": meta.batch_invariance_policy,
            "seeds": meta.seeds,
            "tolerances": meta.tolerances,
            "diagnostics": meta.diagnostics,
            "extra": meta.extra,
        },
        "C1": C1.detach().cpu().float(),
        "C2": C2.detach().cpu().float(),
        "mod1": _tables_to_dict(tables_mod1),
        "mod2": _tables_to_dict(tables_mod2),
    }
    if Z0 is not None:
        payload["Z0"] = Z0.detach().cpu().float()
    torch.save(payload, path)


def _tables_to_dict(t: NeighborhoodTables) -> Dict[str, Any]:
    return {
        "neighbor_idx": t.neighbor_idx.detach().cpu().long(),
        "neighbor_dist": t.neighbor_dist.detach().cpu().float(),
        "neighbor_sim": t.neighbor_sim.detach().cpu().float(),
        "kernel_probs": t.kernel_probs.detach().cpu().float(),
        "bandwidths": t.bandwidths.detach().cpu().float(),
        "realized_ess": t.realized_ess.detach().cpu().float(),
        "eligible_sizes": t.eligible_sizes.detach().cpu().long(),
        "valid_anchor_mask": t.valid_anchor_mask.detach().cpu().bool(),
        "ess_status": list(t.ess_status),
        "requested_ess_target": t.requested_ess_target.detach().cpu().float(),
        "effective_ess_target": t.effective_ess_target.detach().cpu().float(),
        "ess_lower_bound": t.ess_lower_bound.detach().cpu().float(),
        "ess_upper_bound": t.ess_upper_bound.detach().cpu().float(),
    }


def _dict_to_tables(d: Mapping[str, Any]) -> NeighborhoodTables:
    n = int(d["neighbor_idx"].shape[0])

    def _or_nan(key: str) -> torch.Tensor:
        if key in d:
            return d[key].float()
        return torch.full((n,), float("nan"), dtype=torch.float32)

    return NeighborhoodTables(
        neighbor_idx=d["neighbor_idx"].long(),
        neighbor_dist=d["neighbor_dist"].float(),
        neighbor_sim=d["neighbor_sim"].float(),
        kernel_probs=d["kernel_probs"].float(),
        bandwidths=d["bandwidths"].float(),
        realized_ess=d["realized_ess"].float(),
        eligible_sizes=d["eligible_sizes"].long(),
        valid_anchor_mask=d["valid_anchor_mask"].bool(),
        ess_status=list(d["ess_status"]),
        requested_ess_target=_or_nan("requested_ess_target"),
        effective_ess_target=_or_nan("effective_ess_target"),
        ess_lower_bound=_or_nan("ess_lower_bound"),
        ess_upper_bound=_or_nan("ess_upper_bound"),
    )


def load_stage2_assets(
    path: str | Path,
    *,
    expected_dataset_fingerprint: Optional[str] = None,
    expected_sample_signatures: Optional[Sequence[str]] = None,
    expected_modality_names: Optional[Sequence[str]] = None,
    expected_checkpoint_sha256: Optional[str] = None,
    required_M: Optional[int] = None,
    required_K: Optional[int] = None,
) -> Dict[str, Any]:
    """Load and validate a stage-two asset. Fails loudly on mismatches."""
    path = Path(path)
    if not path.is_file():
        raise AssetValidationError(f"Asset not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise AssetValidationError("Asset root must be a dict")

    schema = payload.get("schema_version") or payload.get("meta", {}).get("schema_version")
    if schema != SCHEMA_VERSION:
        raise AssetValidationError(
            f"Incompatible schema version: {schema!r} != {SCHEMA_VERSION!r}"
        )

    meta = payload.get("meta")
    if not isinstance(meta, dict):
        raise AssetValidationError("Missing meta dict")

    required_meta = [
        "repo_commit",
        "stage1_checkpoint_sha256",
        "adapter_identity",
        "dataset_fingerprint",
        "sample_ids",
        "sample_signatures",
        "modality_names",
        "pooling",
        "geometry",
        "batch_invariance_policy",
        "seeds",
        "tolerances",
    ]
    for key in required_meta:
        if key not in meta:
            raise AssetValidationError(f"Missing required metadata key: {key}")

    for key in ("C1", "C2", "mod1", "mod2"):
        if key not in payload:
            raise AssetValidationError(f"Missing required tensor/table: {key}")

    C1, C2 = payload["C1"], payload["C2"]
    if C1.shape[0] != C2.shape[0]:
        raise AssetValidationError(
            f"Conditioner length mismatch: C1={C1.shape[0]} C2={C2.shape[0]}"
        )
    n = int(C1.shape[0])
    sample_ids = list(meta["sample_ids"])
    sample_sigs = list(meta["sample_signatures"])
    if len(sample_ids) != n or len(sample_sigs) != n:
        raise AssetValidationError(
            f"Sample-order length mismatch: n={n}, "
            f"ids={len(sample_ids)}, sigs={len(sample_sigs)}"
        )

    if expected_dataset_fingerprint is not None:
        if meta["dataset_fingerprint"] != expected_dataset_fingerprint:
            raise AssetValidationError(
                "Dataset fingerprint mismatch: "
                f"{meta['dataset_fingerprint']!r} != {expected_dataset_fingerprint!r}"
            )

    if expected_sample_signatures is not None:
        expected = list(expected_sample_signatures)
        if len(expected) != n:
            raise AssetValidationError(
                f"Expected sample signature length {len(expected)} != asset n={n}"
            )
        if expected != sample_sigs:
            raise AssetValidationError(
                "Sample-order / signature mismatch (dataset reordered or changed)"
            )

    if expected_modality_names is not None:
        if list(meta["modality_names"]) != list(expected_modality_names):
            raise AssetValidationError(
                "Modality-order mismatch: "
                f"{meta['modality_names']} != {list(expected_modality_names)}"
            )

    if expected_checkpoint_sha256 is not None:
        if meta["stage1_checkpoint_sha256"] != expected_checkpoint_sha256:
            raise AssetValidationError(
                "Stage-one checkpoint SHA-256 mismatch: "
                f"{meta['stage1_checkpoint_sha256']!r} != {expected_checkpoint_sha256!r}"
            )

    tables1 = _dict_to_tables(payload["mod1"])
    tables2 = _dict_to_tables(payload["mod2"])
    stored_M = int(tables1.neighbor_idx.shape[1])
    if required_M is not None and required_M > stored_M:
        raise AssetValidationError(
            f"Requested M={required_M} exceeds stored capacity M={stored_M}"
        )
    if required_K is not None and required_K > stored_M:
        raise AssetValidationError(
            f"Requested K={required_K} exceeds stored neighborhood capacity M={stored_M}"
        )

    return {
        "schema_version": schema,
        "meta": meta,
        "C1": C1.float(),
        "C2": C2.float(),
        "tables_mod1": tables1,
        "tables_mod2": tables2,
        "Z0": payload.get("Z0"),
        "path": str(path),
    }


def meta_from_dict(d: Mapping[str, Any]) -> Stage2AssetMeta:
    return Stage2AssetMeta(
        schema_version=str(d.get("schema_version", SCHEMA_VERSION)),
        repo_commit=str(d["repo_commit"]),
        stage1_checkpoint_sha256=str(d["stage1_checkpoint_sha256"]),
        adapter_identity=dict(d["adapter_identity"]),
        dataset_fingerprint=str(d["dataset_fingerprint"]),
        sample_ids=list(d["sample_ids"]),
        sample_signatures=list(d["sample_signatures"]),
        modality_names=list(d["modality_names"]),
        pooling=str(d["pooling"]),
        geometry=dict(d["geometry"]),
        batch_invariance_policy=str(d["batch_invariance_policy"]),
        seeds=dict(d["seeds"]),
        tolerances=dict(d["tolerances"]),
        diagnostics=dict(d.get("diagnostics", {})),
        extra=dict(d.get("extra", {})),
    )
