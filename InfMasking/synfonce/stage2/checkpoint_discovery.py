"""Discover best-validation InfMasking checkpoints for MultiBench humor."""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from synfonce.stage2.assets import sha256_file

ACC1_RE = re.compile(r"acc1=([0-9.]+)\.ckpt$")

HUMOR_STAGE1_MODEL_CONFIG: Dict[str, Any] = {
    "dataset_alias": "humor",
    "modalities": ["vision", "text"],
    "task": "binary_classification",
    "vision_input_dim": 371,
    "text_input_dim": 300,
    "unimodal_hidden_dim": 40,
    "max_seq_length": 50,
    "positional_encoding": False,
    "fusion": "concat",
    "fusion_pool": "cls",
    "fusion_dim": 40,
    "fusion_heads": 8,
    "fusion_layers": 1,
    "fusion_dropout": 0,
    "mask_ratio": 0.5,
    "num_mask": 4,
    "infmasking_temperature": 0.05,
    "infmasking_mask_lambda": 2,
    "infmasking_weights": [1, 1, 1, 1, 5],
    "stage1_lr": 1e-3,
}


@dataclass
class Stage1CheckpointManifest:
    seed: int
    checkpoint_path: str
    checkpoint_sha256: str
    validation_acc1: float
    repo_commit: str
    model_config: Dict[str, Any]
    run_dir: str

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


def discover_humor_stage1_checkpoint(
    seed: int,
    *,
    baseline_root: Union[str, Path],
    repo_root: Optional[Path] = None,
) -> Stage1CheckpointManifest:
    """Locate seed-matched InfMasking humor best-val checkpoint."""
    baseline_root = Path(baseline_root)
    run_dir = baseline_root / "InfMasking" / "humor" / f"seed_{int(seed)}"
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
        model_config=dict(HUMOR_STAGE1_MODEL_CONFIG),
        run_dir=str(run_dir.resolve()),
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
) -> List[Stage1CheckpointManifest]:
    manifests = []
    for seed in seeds:
        m = discover_humor_stage1_checkpoint(
            seed, baseline_root=baseline_root, repo_root=repo_root
        )
        write_manifest(m, output_dir / f"stage1_seed_{seed}.json")
        manifests.append(m)
    return manifests
