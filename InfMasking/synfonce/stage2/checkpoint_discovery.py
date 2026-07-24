"""Discover best-validation InfMasking checkpoints for Affect benchmarks."""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from synfonce.stage2.affect_specs import (
    AffectBenchmarkSpec,
    HUMOR_SPEC,
    get_affect_spec,
    resolve_affect_alias,
)
from synfonce.stage2.assets import sha256_file

ACC1_RE = re.compile(r"acc1=([0-9.]+)\.ckpt$")

# Backward-compatible alias used by older tests / imports.
HUMOR_STAGE1_MODEL_CONFIG: Dict[str, Any] = HUMOR_SPEC.to_model_config()


@dataclass
class Stage1CheckpointManifest:
    seed: int
    checkpoint_path: str
    checkpoint_sha256: str
    validation_acc1: float
    repo_commit: str
    model_config: Dict[str, Any]
    run_dir: str
    dataset_alias: str = "humor"
    display_name: str = "UR-FUNNY"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def parse_ckpt_acc1(path: Path) -> Optional[float]:
    match = ACC1_RE.search(path.name)
    if match is None:
        return None
    return float(match.group(1))


def git_commit(repo_root: Optional[Path] = None) -> str:
    root = repo_root or Path(__file__).resolve().parents[3]
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(root),
            stderr=subprocess.DEVNULL,
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def best_validation_checkpoint(run_dir: Path) -> Optional[Path]:
    """Pick the checkpoint with largest validation acc1 from the filename.

    Never uses test accuracy.
    """
    ckpts = list(run_dir.glob("logs/version_*/checkpoints/*.ckpt"))
    scored = [(p, parse_ckpt_acc1(p)) for p in ckpts]
    scored = [(p, a) for p, a in scored if a is not None]
    if not scored:
        return None
    return max(scored, key=lambda pa: pa[1])[0]


def discover_affect_stage1_checkpoint(
    dataset_alias: str,
    seed: int,
    *,
    baseline_root: Union[str, Path],
    spec: Optional[AffectBenchmarkSpec] = None,
    repo_root: Optional[Path] = None,
) -> Stage1CheckpointManifest:
    """Locate seed-matched InfMasking best-val checkpoint for an Affect dataset.

    Expected layout::

        ${BASELINE_ROOT}/InfMasking/${dataset_alias}/seed_${seed}/
            logs/version_*/checkpoints/*acc1=*.ckpt
    """
    alias = resolve_affect_alias(dataset_alias)
    if spec is None:
        spec = get_affect_spec(alias)
    elif spec.dataset_alias != alias:
        raise ValueError(
            f"spec.dataset_alias={spec.dataset_alias!r} does not match "
            f"dataset_alias={alias!r}"
        )

    baseline_root = Path(baseline_root)
    run_dir = baseline_root / "InfMasking" / alias / f"seed_{int(seed)}"
    ckpt = best_validation_checkpoint(run_dir)
    if ckpt is None:
        raise FileNotFoundError(
            f"No validation-acc1 InfMasking checkpoint under {run_dir}. "
            "Expected logs/version_*/checkpoints/*acc1=*.ckpt"
        )
    acc1 = parse_ckpt_acc1(ckpt)
    assert acc1 is not None
    return Stage1CheckpointManifest(
        seed=int(seed),
        checkpoint_path=str(ckpt.resolve()),
        checkpoint_sha256=sha256_file(ckpt),
        validation_acc1=float(acc1),
        repo_commit=git_commit(repo_root),
        model_config=spec.to_model_config(),
        run_dir=str(run_dir.resolve()),
        dataset_alias=alias,
        display_name=spec.display_name,
    )


def discover_humor_stage1_checkpoint(
    seed: int,
    *,
    baseline_root: Union[str, Path],
    repo_root: Optional[Path] = None,
) -> Stage1CheckpointManifest:
    """Locate seed-matched InfMasking humor best-val checkpoint."""
    return discover_affect_stage1_checkpoint(
        "humor",
        seed,
        baseline_root=baseline_root,
        spec=HUMOR_SPEC,
        repo_root=repo_root,
    )


def write_manifest(manifest: Stage1CheckpointManifest, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + "\n")


def discover_and_write_manifests(
    seeds: Sequence[int],
    *,
    baseline_root: Path,
    output_dir: Path,
    repo_root: Optional[Path] = None,
    dataset_alias: str = "humor",
    spec: Optional[AffectBenchmarkSpec] = None,
) -> List[Stage1CheckpointManifest]:
    manifests = []
    alias = resolve_affect_alias(dataset_alias)
    for seed in seeds:
        m = discover_affect_stage1_checkpoint(
            alias,
            seed,
            baseline_root=baseline_root,
            spec=spec,
            repo_root=repo_root,
        )
        write_manifest(m, output_dir / f"stage1_{alias}_seed_{seed}.json")
        # Humor-compatible filename for existing UR-FUNNY scripts.
        if alias == "humor":
            write_manifest(m, output_dir / f"stage1_seed_{seed}.json")
        manifests.append(m)
    return manifests
