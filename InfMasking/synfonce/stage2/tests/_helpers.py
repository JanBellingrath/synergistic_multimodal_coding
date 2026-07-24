"""Shared helpers for stage-two tests."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

from synfonce.stage2.assets import sha256_file
from synfonce.stage2.contracts import Stage2GeometryConfig
from synfonce.stage2.preprocess import build_stage2_assets, state_dict_sha256
from synfonce.stage2.synthetic import SyntheticFusionBackend, SyntheticPairedAdapter


def build_ready_assets(
    tmp: Path,
    *,
    n: int = 12,
    dim: int = 6,
    embed_dim: int = 12,
    M: int = 4,
    K: int = 2,
    ess_target: float = 2.5,
    cache_Z0: bool = True,
    seed: int = 0,
) -> Tuple[SyntheticPairedAdapter, SyntheticFusionBackend, Path, str, Stage2GeometryConfig]:
    adapter = SyntheticPairedAdapter(n=n, dim1=dim, dim2=dim, seed=seed)
    backend = SyntheticFusionBackend(dim1=dim, dim2=dim, embed_dim=embed_dim)
    ckpt = tmp / "s1.pt"
    backend.save_checkpoint(ckpt)
    assets = tmp / "a.pt"
    geom = Stage2GeometryConfig(M=M, K=K, ess_target=ess_target, seed=seed)
    build_stage2_assets(
        adapter,
        backend,
        assets,
        stage1_checkpoint_path=ckpt,
        geometry=geom,
        cache_Z0=cache_Z0,
        require_loaded_weights=True,
        backend_state_sha256=state_dict_sha256(backend),
    )
    return adapter, backend, assets, sha256_file(ckpt), geom
