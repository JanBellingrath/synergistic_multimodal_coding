"""Generic stage-two preprocessing entry point.

Computes frozen unimodal conditioners C_d from a stage-one checkpoint,
builds adaptive-kernel top-M neighborhoods on the training split only,
and writes a versioned self-validating asset.

Results are always stored in original dataset index order. When exact-length
homogeneous batching groups indices by compatibility key, encodings are
scattered back to their original positions before concatenation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    CheckpointProvenanceError,
    FrozenFusionBackend,
    PairedDatasetAdapter,
    PoolingConfig,
    Stage2AssetMeta,
    Stage2GeometryConfig,
)
from synfonce.stage2.diagnostics import geometry_report
from synfonce.stage2.geometry import build_neighborhood_tables, pool_and_normalize


def _install_adapter_mask(
    adapter: PairedDatasetAdapter,
    modality: int,
    batch: Any,
    enc,
    device: str,
):
    """Install adapter key_padding_mask when the backend left it None."""
    if enc.key_padding_mask is not None:
        return enc
    # Prefer unambiguous key_padding_mask; fall back to legacy name if present.
    mask = None
    if hasattr(adapter, "key_padding_mask"):
        mask = adapter.key_padding_mask(modality, batch)
    elif hasattr(adapter, "valid_token_mask"):
        # Legacy name — treated as key_padding_mask (True = pad / ignore).
        mask = adapter.valid_token_mask(modality, batch)  # type: ignore[attr-defined]
    if mask is not None:
        enc.key_padding_mask = mask.to(device if not isinstance(device, torch.device) else device)
        if enc.tokens is not None and enc.key_padding_mask.device != enc.tokens.device:
            enc.key_padding_mask = enc.key_padding_mask.to(enc.tokens.device)
    return enc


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
    """Encode C_1, C_2 and optionally Z^0 for the full adapter (train split).

    Outputs are always aligned with dataset indices ``0 … N-1``.
    """
    if hasattr(backend, "eval_frozen_modules"):
        backend.eval_frozen_modules()
    if hasattr(backend, "eval"):
        backend.eval()  # type: ignore[operator]

    n = len(adapter)
    C1 = torch.empty(n, 0)  # filled after first batch
    C2 = torch.empty(n, 0)
    Z0: Optional[torch.Tensor] = None
    filled = torch.zeros(n, dtype=torch.bool)

    policy = adapter.batch_invariance_policy
    if policy is None:
        raise BatchInvarianceError("Adapter must declare batch_invariance_policy")

    def _scatter(indices: Sequence[int], c1, c2, z0):
        nonlocal C1, C2, Z0
        idx = torch.tensor(list(indices), dtype=torch.long)
        if C1.numel() == 0:
            C1 = torch.zeros(n, c1.shape[-1], dtype=c1.dtype)
            C2 = torch.zeros(n, c2.shape[-1], dtype=c2.dtype)
            if cache_Z0 and z0 is not None:
                Z0 = torch.zeros(n, z0.shape[-1], dtype=z0.dtype)
        C1[idx] = c1
        C2[idx] = c2
        if cache_Z0 and z0 is not None and Z0 is not None:
            Z0[idx] = z0
        filled[idx] = True

    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        indices = list(range(start, stop))

        if policy == BatchInvariancePolicy.EXACT_LENGTH_HOMOGENEOUS_BATCHES:
            keys = [adapter.batch_compatibility_key(i) for i in indices]
            if any(k is None for k in keys):
                raise BatchInvarianceError(
                    "exact_length_homogeneous_batches requires batch_compatibility_key"
                )
            by_key: Dict[Any, List[int]] = {}
            for i, k in zip(indices, keys):
                by_key.setdefault(k, []).append(i)
            for sub in by_key.values():
                c1, c2, z0 = _encode_index_batch(
                    adapter, backend, sub, device=device, pooling=pooling, cache_Z0=cache_Z0
                )
                _scatter(sub, c1, c2, z0)
            continue

        c1, c2, z0 = _encode_index_batch(
            adapter, backend, indices, device=device, pooling=pooling, cache_Z0=cache_Z0
        )
        _scatter(indices, c1, c2, z0)

    if not bool(filled.all()):
        missing = (~filled).nonzero(as_tuple=False).view(-1).tolist()
        raise RuntimeError(f"Failed to encode all samples; missing indices: {missing[:20]}")

    out: Dict[str, torch.Tensor] = {"C1": C1.cpu(), "C2": C2.cpu()}
    if cache_Z0 and Z0 is not None:
        out["Z0"] = Z0.cpu()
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
    # Enforce homogeneous compatibility within this sub-batch.
    policy = adapter.batch_invariance_policy
    if policy == BatchInvariancePolicy.EXACT_LENGTH_HOMOGENEOUS_BATCHES:
        keys = {adapter.batch_compatibility_key(i) for i in indices}
        if len(keys) != 1:
            raise BatchInvarianceError(
                f"Refusing to collate incompatible batch_compatibility_keys: {keys}"
            )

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

    # Resolve adapter masks first, then pass into backend so InfFusion does not
    # invent an all-false mask that would hide them.
    m1 = None
    m2 = None
    if hasattr(adapter, "key_padding_mask"):
        m1 = adapter.key_padding_mask(0, batch1)
        m2 = adapter.key_padding_mask(1, batch2)
    elif hasattr(adapter, "valid_token_mask"):
        m1 = adapter.valid_token_mask(0, batch1)  # type: ignore[attr-defined]
        m2 = adapter.valid_token_mask(1, batch2)  # type: ignore[attr-defined]
    if m1 is not None:
        m1 = m1.to(device)
    if m2 is not None:
        m2 = m2.to(device)

    h1 = backend.encode_modality(0, batch1, key_padding_mask=m1)
    h2 = backend.encode_modality(1, batch2, key_padding_mask=m2)
    # If the encoder invented nothing (None), install the adapter mask.
    h1 = _install_adapter_mask(adapter, 0, batch1, h1, device)
    h2 = _install_adapter_mask(adapter, 1, batch2, h2, device)

    c1 = pool_and_normalize(h1, pooling=pooling)
    c2 = pool_and_normalize(h2, pooling=pooling)
    z0 = backend.fuse_encoded(h1, h2) if cache_Z0 else None
    return c1.cpu(), c2.cpu(), (z0.detach().cpu() if z0 is not None else None)


def state_dict_sha256(module: torch.nn.Module) -> str:
    """Hash of a module's state_dict (proves which weights are loaded)."""
    import hashlib
    h = hashlib.sha256()
    for k, v in sorted(module.state_dict().items(), key=lambda kv: kv[0]):
        h.update(k.encode("utf-8"))
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


# Back-compat alias used by the entrypoint.
_state_dict_sha256 = state_dict_sha256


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
    require_loaded_weights: bool = True,
    backend_state_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Full preprocessing pipeline → versioned asset on disk.

    ``require_loaded_weights``: if True, refuse to build assets unless the
    caller provides ``backend_state_sha256`` proving the backend currently
    holds the stage-one weights (not a randomly initialized model).
    """
    geometry = geometry or Stage2GeometryConfig()
    stage1_checkpoint_path = Path(stage1_checkpoint_path)
    ckpt_sha = sha256_file(stage1_checkpoint_path)

    if require_loaded_weights and not backend_state_sha256:
        raise CheckpointProvenanceError(
            "build_stage2_assets requires backend_state_sha256 proving the "
            "backend was loaded from the stage-one checkpoint before encoding. "
            "Load weights with strict=True, then pass "
            "backend_state_sha256=state_dict_sha256(backend)."
        )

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
    elig2 = list(elig1)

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
            "backend_state_sha256": backend_state_sha256,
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
        "stage1_checkpoint_sha256": ckpt_sha,
        "backend_state_sha256": backend_state_sha256,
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
        # Compatibility check for exact-length policy.
        policy = adapter.batch_invariance_policy
        if policy == BatchInvariancePolicy.EXACT_LENGTH_HOMOGENEOUS_BATCHES:
            keys = {adapter.batch_compatibility_key(i) for i in indices}
            if len(keys) != 1:
                raise BatchInvarianceError(
                    f"Test batch has mixed compatibility keys: {keys}"
                )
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
        h1 = _install_adapter_mask(adapter, 0, b1, h1, device)
        h2 = _install_adapter_mask(adapter, 1, b2, h2, device)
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
