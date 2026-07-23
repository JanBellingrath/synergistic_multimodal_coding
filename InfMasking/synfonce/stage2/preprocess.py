"""Generic stage-two preprocessing entry point.

Computes frozen unimodal conditioners C_d from a stage-one checkpoint,
builds adaptive-kernel top-M neighborhoods on the training split only,
and writes a versioned self-validating asset.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch

from synfonce.stage2.assets import (
    git_commit_or_unknown,
    save_stage2_assets,
    sha256_file,
)
from synfonce.stage2.contracts import (
    SCHEMA_VERSION,
    BatchInvarianceError,
    BatchInvariancePolicy,
    FrozenFusionBackend,
    PairedDatasetAdapter,
    PoolingConfig,
    Stage2AssetMeta,
    Stage2GeometryConfig,
)
from synfonce.stage2.diagnostics import geometry_report
from synfonce.stage2.geometry import build_neighborhood_tables, pool_and_normalize


@torch.no_grad()
def encode_conditioners(
    adapter: PairedDatasetAdapter,
    backend: FrozenFusionBackend,
    *,
    batch_size: int = 32,
    device: str = "cpu",
    pooling: PoolingConfig = PoolingConfig.MASKED_MEAN,
    cache_Z0: bool = True,
) -> Dict[str, torch.Tensor]:
    """Encode C_1, C_2 and optionally Z^0 for the full adapter (train split)."""
    backend.eval_frozen_modules() if hasattr(backend, "eval_frozen_modules") else None
    if hasattr(backend, "eval"):
        backend.eval()  # type: ignore[operator]

    n = len(adapter)
    C1_list: List[torch.Tensor] = []
    C2_list: List[torch.Tensor] = []
    Z0_list: List[torch.Tensor] = []

    # Enforce batch-invariance policy presence for ragged data.
    policy = adapter.batch_invariance_policy
    if policy is None:
        raise BatchInvarianceError("Adapter must declare batch_invariance_policy")

    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        indices = list(range(start, stop))

        # Homogeneous batching check when required.
        if policy == BatchInvariancePolicy.EXACT_LENGTH_HOMOGENEOUS_BATCHES:
            keys = [adapter.batch_compatibility_key(i) for i in indices]
            if any(k is None for k in keys):
                raise BatchInvarianceError(
                    "exact_length_homogeneous_batches requires batch_compatibility_key"
                )
            if len(set(keys)) != 1:
                # Process per-key sub-batches
                by_key: Dict[Any, List[int]] = {}
                for i, k in zip(indices, keys):
                    by_key.setdefault(k, []).append(i)
                for sub in by_key.values():
                    c1, c2, z0 = _encode_index_batch(
                        adapter, backend, sub, device=device, pooling=pooling, cache_Z0=cache_Z0
                    )
                    C1_list.append(c1)
                    C2_list.append(c2)
                    if z0 is not None:
                        Z0_list.append(z0)
                continue

        c1, c2, z0 = _encode_index_batch(
            adapter, backend, indices, device=device, pooling=pooling, cache_Z0=cache_Z0
        )
        C1_list.append(c1)
        C2_list.append(c2)
        if z0 is not None:
            Z0_list.append(z0)

    out: Dict[str, torch.Tensor] = {
        "C1": torch.cat(C1_list, dim=0).cpu(),
        "C2": torch.cat(C2_list, dim=0).cpu(),
    }
    if cache_Z0 and Z0_list:
        out["Z0"] = torch.cat(Z0_list, dim=0).cpu()
    return out


def _encode_index_batch(
    adapter: PairedDatasetAdapter,
    backend: FrozenFusionBackend,
    indices: Sequence[int],
    *,
    device: str,
    pooling: PoolingConfig,
    cache_Z0: bool,
):
    x1s, x2s = [], []
    for i in indices:
        a, b = adapter.load_unaugmented(i)
        x1s.append(a)
        x2s.append(b)
    batch1 = adapter.collate_modality(0, x1s)
    batch2 = adapter.collate_modality(1, x2s)
    if isinstance(batch1, torch.Tensor):
        batch1 = batch1.to(device)
    if isinstance(batch2, torch.Tensor):
        batch2 = batch2.to(device)

    h1 = backend.encode_modality(0, batch1)
    h2 = backend.encode_modality(1, batch2)
    # Attach adapter masks if backend did not supply them.
    if h1.key_padding_mask is None:
        m1 = adapter.valid_token_mask(0, batch1)
        if m1 is not None:
            h1.key_padding_mask = m1.to(device)
    if h2.key_padding_mask is None:
        m2 = adapter.valid_token_mask(1, batch2)
        if m2 is not None:
            h2.key_padding_mask = m2.to(device)

    c1 = pool_and_normalize(h1, pooling=pooling)
    c2 = pool_and_normalize(h2, pooling=pooling)
    z0 = backend.fuse_encoded(h1, h2) if cache_Z0 else None
    return c1.cpu(), c2.cpu(), (z0.detach().cpu() if z0 is not None else None)


def build_stage2_assets(
    adapter: PairedDatasetAdapter,
    backend: FrozenFusionBackend,
    output_path: str | Path,
    *,
    stage1_checkpoint_path: str | Path,
    geometry: Optional[Stage2GeometryConfig] = None,
    batch_size: int = 32,
    device: str = "cpu",
    cache_Z0: bool = True,
    repo_root: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Full preprocessing pipeline → versioned asset on disk."""
    geometry = geometry or Stage2GeometryConfig()
    stage1_checkpoint_path = Path(stage1_checkpoint_path)
    ckpt_sha = sha256_file(stage1_checkpoint_path)

    encoded = encode_conditioners(
        adapter,
        backend,
        batch_size=batch_size,
        device=device,
        pooling=geometry.pooling,
        cache_Z0=cache_Z0,
    )
    C1, C2 = encoded["C1"], encoded["C2"]
    Z0 = encoded.get("Z0")

    elig1 = [adapter.eligibility_key(i) for i in range(len(adapter))]
    elig2 = list(elig1)  # same index space; modality-specific overrides possible later

    # If all None, treat as unconstrained.
    if all(k is None for k in elig1):
        elig1 = None
        elig2 = None

    tables1 = build_neighborhood_tables(
        C1, geometry, eligibility_groups=elig1, device=torch.device(device)
    )
    tables2 = build_neighborhood_tables(
        C2, geometry, eligibility_groups=elig2, device=torch.device(device)
    )

    diag = {
        "mod1": geometry_report(
            tables1, C1, modality_name=adapter.modality_names[0], seed=geometry.seed
        ),
        "mod2": geometry_report(
            tables2, C2, modality_name=adapter.modality_names[1], seed=geometry.seed + 1
        ),
    }

    sample_ids = [adapter.sample_id(i) for i in range(len(adapter))]
    sample_sigs = [adapter.sample_signature(i) for i in range(len(adapter))]

    meta = Stage2AssetMeta(
        schema_version=SCHEMA_VERSION,
        repo_commit=git_commit_or_unknown(repo_root),
        stage1_checkpoint_sha256=ckpt_sha,
        adapter_identity=dict(adapter.adapter_identity()),
        dataset_fingerprint=adapter.dataset_fingerprint(),
        sample_ids=sample_ids,
        sample_signatures=sample_sigs,
        modality_names=list(adapter.modality_names),
        pooling=geometry.pooling.value,
        geometry={
            "M": geometry.M,
            "K": geometry.K,
            "ess_target": geometry.ess_target,
            "block_size": geometry.block_size,
            "sampler": geometry.sampler.value,
            "ess_tol": geometry.ess_tol,
        },
        batch_invariance_policy=adapter.batch_invariance_policy.value,
        seeds={"geometry": geometry.seed, "preprocess": geometry.seed},
        tolerances={"ess_tol": geometry.ess_tol},
        diagnostics=diag,
        extra={
            "stage1_checkpoint_path_basename": stage1_checkpoint_path.name,
        },
    )

    save_stage2_assets(
        output_path,
        meta=meta,
        C1=C1,
        C2=C2,
        tables_mod1=tables1,
        tables_mod2=tables2,
        Z0=Z0,
    )
    return {
        "path": str(output_path),
        "meta": meta,
        "diagnostics": diag,
        "C1": C1,
        "C2": C2,
        "tables_mod1": tables1,
        "tables_mod2": tables2,
        "Z0": Z0,
    }


def assert_batch_invariance(
    adapter: PairedDatasetAdapter,
    backend: FrozenFusionBackend,
    index: int,
    *,
    other_indices_a: Sequence[int],
    other_indices_b: Sequence[int],
    device: str = "cpu",
    pooling: PoolingConfig = PoolingConfig.MASKED_MEAN,
    atol: float = 1e-5,
) -> None:
    """Acceptance test: same sample alone vs in two batches → same H, C, Z0."""
    from synfonce.stage2.geometry import pool_and_normalize as _pool

    def _run(indices: Sequence[int], target_pos: int):
        x1s, x2s = [], []
        for i in indices:
            a, b = adapter.load_unaugmented(i)
            x1s.append(a)
            x2s.append(b)
        b1 = adapter.collate_modality(0, x1s)
        b2 = adapter.collate_modality(1, x2s)
        if isinstance(b1, torch.Tensor):
            b1 = b1.to(device)
        if isinstance(b2, torch.Tensor):
            b2 = b2.to(device)
        h1 = backend.encode_modality(0, b1)
        h2 = backend.encode_modality(1, b2)
        c1 = _pool(h1, pooling=pooling)
        c2 = _pool(h2, pooling=pooling)
        z0 = backend.fuse_encoded(h1, h2)
        return (
            h1.tokens[target_pos].detach().cpu(),
            h2.tokens[target_pos].detach().cpu(),
            c1[target_pos].detach().cpu(),
            c2[target_pos].detach().cpu(),
            z0[target_pos].detach().cpu(),
        )

    if hasattr(backend, "eval"):
        backend.eval()  # type: ignore[operator]

    alone = _run([index], 0)
    batch_a = _run([index, *other_indices_a], 0)
    batch_b = _run([*other_indices_b, index], len(other_indices_b))

    names = ["H1", "H2", "C1", "C2", "Z0"]
    for name, a, b, c in zip(names, alone, batch_a, batch_b):
        if not torch.allclose(a, b, atol=atol, rtol=0.0):
            raise BatchInvarianceError(
                f"{name} differs between alone and batch_a (atol={atol})"
            )
        if not torch.allclose(a, c, atol=atol, rtol=0.0):
            raise BatchInvarianceError(
                f"{name} differs between alone and batch_b (atol={atol})"
            )
