"""Bimodal Affect adapters for stage-two SynFoNCE (UR-FUNNY / MOSI / MUSTARD).

Wraps the existing Affect / MultiBench loading path. Training adapters never
expose labels to preprocessing or sampling; use
:class:`AffectSupervisedDataset` for linear-probe evaluation.

``URFunnyPairedAdapter`` / ``URFunnySupervisedDataset`` remain as
backward-compatible aliases for the humor (UR-FUNNY) specification.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset

from dataset.affect.get_data import Affect
from synfonce.stage2.affect_specs import (
    AffectBenchmarkSpec,
    HUMOR_SPEC,
    get_affect_spec,
    resolve_affect_alias,
)
from synfonce.stage2.contracts import BatchInvariancePolicy

ADAPTER_VERSION = "affect_paired_v1"
MODALITY_NAMES = ("vision", "text")


def catalog_json_path(repo_infmasking_root: Optional[Union[str, Path]] = None) -> Path:
    if repo_infmasking_root is None:
        repo_infmasking_root = Path(__file__).resolve().parents[3]
    return Path(repo_infmasking_root) / "dataset" / "catalog.json"


def resolve_affect_data_path(
    dataset_alias: str,
    *,
    data_path: Optional[Union[str, Path]] = None,
    repo_infmasking_root: Optional[Union[str, Path]] = None,
) -> Path:
    """Resolve pickle path: explicit override, then ``dataset/catalog.json``.

    Never downloads from Google Drive. Relative catalog entries are resolved
    against the InfMasking repository root.
    """
    alias = resolve_affect_alias(dataset_alias)
    if data_path is not None:
        path = Path(data_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"Affect pickle not found at explicit data_path={path}. "
                "Stage-two runs do not download datasets."
            )
        return path.resolve()

    root = Path(repo_infmasking_root) if repo_infmasking_root is not None else (
        Path(__file__).resolve().parents[3]
    )
    catalog_path = catalog_json_path(root)
    if not catalog_path.is_file():
        raise FileNotFoundError(
            f"dataset/catalog.json not found at {catalog_path}. "
            f"Pass data_path= for {alias}."
        )
    with open(catalog_path) as f:
        catalog = json.load(f)
    if alias not in catalog or "path" not in catalog[alias]:
        raise KeyError(
            f"No catalog entry for dataset_alias={alias!r} in {catalog_path}. "
            "Pass data_path= explicitly."
        )
    entry = Path(str(catalog[alias]["path"]))
    if not entry.is_absolute():
        entry = (root / entry).resolve()
    else:
        entry = entry.resolve()
    if not entry.is_file():
        raise FileNotFoundError(
            f"Affect pickle for {alias} not found at catalog path {entry}. "
            "Update dataset/catalog.json or pass data_path=. "
            "Stage-two runs do not download datasets."
        )
    return entry


def humor_pkl_path(repo_infmasking_root: Optional[Union[str, Path]] = None) -> Path:
    """Resolve humor.pkl via catalog (backward-compatible helper)."""
    return resolve_affect_data_path("humor", repo_infmasking_root=repo_infmasking_root)


def _file_identity(path: Path, *, full_hash: bool = True, chunk: int = 1 << 20) -> str:
    """Stable file identity with optional full SHA-256 (cached under TMPDIR)."""
    path = Path(path)
    stat = path.stat()
    key = f"{stat.st_size}:{int(getattr(stat, 'st_mtime_ns', int(stat.st_mtime * 1e9)))}"
    if not full_hash:
        return f"meta:{key}"

    cache_dir = Path(
        os.environ.get("TMPDIR")
        or os.environ.get("TMP")
        or "/tmp"
    ) / "synfonce_stage2_filehash"
    cache = cache_dir / f"{hashlib.sha1(str(path.resolve()).encode()).hexdigest()}.sha256"
    if cache.is_file():
        try:
            payload = cache.read_text().strip().splitlines()
            if len(payload) >= 2 and payload[0] == key:
                return payload[1].strip()
        except OSError:
            pass
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    digest = h.hexdigest()
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache.write_text(f"{key}\n{digest}\n")
    except OSError:
        pass
    return digest


def _unwrap_label(y: Any) -> Any:
    """Unwrap nested Affect label containers down to a scalar."""
    lab = y
    while isinstance(lab, (list, tuple, np.ndarray)) and len(lab) == 1:
        lab = lab[0]
    if isinstance(lab, np.ndarray):
        lab = lab.item()
    return lab


def _flatten_label(y: Any) -> int:
    """Parse nested Affect labels into exactly one integer class value."""
    return int(_unwrap_label(y))


def _flatten_continuous_label(y: Any) -> float:
    """Parse nested Affect labels into one continuous scalar (MOSI raw)."""
    return float(_unwrap_label(y))


def _drop_noise_augment(x: np.ndarray, *, seed: int, p: float = 0.5) -> np.ndarray:
    """Match MultiBench ``drop+noise`` with an isolated RNG.

    Each of drop and noise is applied independently with probability ``p``.
    Drop samples ``f ~ U(0, 0.8)`` and zeros ``round(f·T)`` positions.
    Noise adds i.i.d. Gaussian noise with std 0.1.
    Length is preserved; the input array is never mutated.
    """
    x = np.asarray(x, dtype=np.float32)
    out = np.array(x, copy=True)
    rng = np.random.RandomState(int(seed) & 0xFFFFFFFF)

    if rng.rand() < p:
        T = out.shape[0]
        frac = float(rng.uniform(0.0, 0.8))
        drop_num = int(round(frac * T))
        if drop_num > 0:
            idxs = rng.choice(T, size=drop_num, replace=False)
            out[idxs] = 0.0

    if rng.rand() < p:
        out = out + rng.randn(*out.shape).astype(np.float32) * 0.1

    return out


class AffectPairedAdapter:
    """Vision–text Affect adapter for UR-FUNNY / MOSI / MUSTARD.

    * ``batch_invariance_policy = exact_length_homogeneous_batches``
    * ``eligibility_key(i) = None`` (length is not a neighbourhood condition)
    * ``batch_compatibility_key(i) = sequence length`` (aligned across modalities)
    * Labels stay private; use :class:`AffectSupervisedDataset` for probes.
    """

    def __init__(
        self,
        dataset_alias: Optional[str] = None,
        data_path: Optional[Union[str, Path]] = None,
        *,
        spec: Optional[AffectBenchmarkSpec] = None,
        split: str = "train",
        align: bool = True,
        subset_indices: Optional[Sequence[int]] = None,
        max_samples: Optional[int] = None,
        signature_cache_path: Optional[Union[str, Path]] = None,
        allow_download: bool = False,
        full_file_hash: bool = True,
        repo_infmasking_root: Optional[Union[str, Path]] = None,
        _preloaded: Optional[Dict[str, Any]] = None,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError(f"split must be train|val|test, got {split!r}")

        if spec is None:
            if dataset_alias is None:
                raise ValueError("Provide dataset_alias or spec")
            spec = get_affect_spec(dataset_alias)
        else:
            if dataset_alias is not None and resolve_affect_alias(dataset_alias) != spec.dataset_alias:
                raise ValueError(
                    f"dataset_alias={dataset_alias!r} does not match "
                    f"spec.dataset_alias={spec.dataset_alias!r}"
                )
        self.spec = spec
        self.dataset_alias = spec.dataset_alias

        if _preloaded is not None:
            self._init_from_preloaded(
                _preloaded,
                split=split,
                align=align,
                signature_cache_path=signature_cache_path,
            )
            return

        if allow_download:
            raise ValueError(
                "allow_download is unsupported for stage-two adapters; "
                "provide the pickle explicitly via data_path or catalog.json"
            )

        path = resolve_affect_data_path(
            self.dataset_alias,
            data_path=data_path,
            repo_infmasking_root=repo_infmasking_root,
        )

        # MOSI: keep continuous [-3, 3] labels for coarse-grain probes.
        # Humor / sarcasm: keep InfMasking binary classification labels.
        label_task = "regression" if self.dataset_alias == "mosi" else "classification"

        # Construct Affect only after the file check so we never trigger gdown.
        affect = Affect(
            str(path),
            dataset=self.dataset_alias,
            split=split,
            modalities=MODALITY_NAMES,
            task=label_task,
            align=align,
            flatten_time_series=False,
            z_norm=False,
        )

        n = len(affect)
        indices = list(range(n))
        if subset_indices is not None:
            indices = [int(i) for i in subset_indices]
        if max_samples is not None:
            indices = indices[: int(max_samples)]

        vision: List[np.ndarray] = []
        text: List[np.ndarray] = []
        lengths: List[int] = []
        # Labels kept private — not part of the PairedDatasetAdapter surface.
        # MOSI stores continuous floats; other Affect tasks store class ints.
        labels: List[Union[int, float]] = []
        source_indices: List[int] = []

        for src_i in indices:
            X, y = affect[src_i]
            if len(X) != 2:
                raise RuntimeError(
                    f"Expected vision/text only, got {len(X)} modalities at "
                    f"source index {src_i}"
                )
            v = np.asarray(X[0], dtype=np.float32)
            t = np.asarray(X[1], dtype=np.float32)
            if v.ndim != 2 or t.ndim != 2:
                raise RuntimeError(
                    f"Expected (T, D) features at source index {src_i}, "
                    f"got vision={v.shape}, text={t.shape}"
                )
            if v.shape[1] != spec.vision_width or t.shape[1] != spec.text_width:
                raise RuntimeError(
                    f"Feature width mismatch for {spec.display_name} "
                    f"({self.dataset_alias}) at source index {src_i}: "
                    f"vision {v.shape[1]} (expected {spec.vision_width}), "
                    f"text {t.shape[1]} (expected {spec.text_width})"
                )
            if v.shape[0] != t.shape[0]:
                raise RuntimeError(
                    f"Vision/text length mismatch at source index {src_i}: "
                    f"{v.shape[0]} vs {t.shape[0]}"
                )
            vision.append(v)
            text.append(t)
            lengths.append(int(v.shape[0]))
            if label_task == "regression":
                labels.append(_flatten_continuous_label(y))
            else:
                labels.append(_flatten_label(y))
            source_indices.append(int(src_i))

        self._finish_init(
            data_path=path.resolve(),
            split=split,
            align=bool(align),
            vision=vision,
            text=text,
            lengths=lengths,
            labels=labels,
            source_indices=source_indices,
            file_sha=_file_identity(path, full_hash=full_file_hash),
            signature_cache_path=signature_cache_path,
        )

    @classmethod
    def from_arrays(
        cls,
        vision: Sequence[np.ndarray],
        text: Sequence[np.ndarray],
        labels: Sequence[Union[int, float]],
        *,
        dataset_alias: str = "humor",
        spec: Optional[AffectBenchmarkSpec] = None,
        split: str = "train",
        align: bool = True,
        data_path: Optional[str] = None,
        file_sha: str = "fixture",
        signature_cache_path: Optional[Union[str, Path]] = None,
    ) -> "AffectPairedAdapter":
        """Build an adapter from in-memory arrays (unit tests / smoke fixtures)."""
        if spec is None:
            spec = get_affect_spec(dataset_alias)
        if data_path is None:
            data_path = f"in_memory://{spec.dataset_alias}_fixture"
        if spec.dataset_alias == "mosi":
            packed_labels: List[Union[int, float]] = [float(y) for y in labels]
        else:
            packed_labels = [int(y) for y in labels]
        return cls(
            dataset_alias=spec.dataset_alias,
            spec=spec,
            split=split,
            align=align,
            signature_cache_path=signature_cache_path,
            _preloaded={
                "data_path": data_path,
                "vision": [np.asarray(v, dtype=np.float32) for v in vision],
                "text": [np.asarray(t, dtype=np.float32) for t in text],
                "labels": packed_labels,
                "file_sha": file_sha,
            },
        )

    def _init_from_preloaded(
        self,
        pre: Dict[str, Any],
        *,
        split: str,
        align: bool,
        signature_cache_path: Optional[Union[str, Path]],
    ) -> None:
        vision = list(pre["vision"])
        text = list(pre["text"])
        if len(vision) != len(text):
            raise ValueError("vision/text length mismatch in preloaded adapter")
        lengths = []
        for v, t in zip(vision, text):
            if v.shape[0] != t.shape[0]:
                raise ValueError("per-sample vision/text sequence length mismatch")
            if v.shape[1] != self.spec.vision_width or t.shape[1] != self.spec.text_width:
                raise ValueError(
                    f"Fixture widths vision={v.shape[1]}, text={t.shape[1]} do not "
                    f"match {self.spec.dataset_alias} "
                    f"({self.spec.vision_width}, {self.spec.text_width})"
                )
            lengths.append(int(v.shape[0]))
        self._finish_init(
            data_path=Path(str(pre.get("data_path", f"in_memory://{self.dataset_alias}_fixture"))),
            split=split,
            align=bool(align),
            vision=vision,
            text=text,
            lengths=lengths,
            labels=list(pre["labels"]),
            source_indices=list(range(len(vision))),
            file_sha=str(pre.get("file_sha", "fixture")),
            signature_cache_path=signature_cache_path,
        )

    def _finish_init(
        self,
        *,
        data_path: Path,
        split: str,
        align: bool,
        vision: List[np.ndarray],
        text: List[np.ndarray],
        lengths: List[int],
        labels: List[Union[int, float]],
        source_indices: List[int],
        file_sha: str,
        signature_cache_path: Optional[Union[str, Path]],
    ) -> None:
        self.data_path = data_path
        self.split = split
        self.align = align
        self.modality_names = MODALITY_NAMES
        self.batch_invariance_policy = BatchInvariancePolicy.EXACT_LENGTH_HOMOGENEOUS_BATCHES
        self._vision = vision
        self._text = text
        self._lengths = lengths
        self._labels = labels
        self._continuous_labels = self.dataset_alias == "mosi"
        self._source_indices = source_indices
        self._file_sha = file_sha
        default_sig_dir = Path(
            os.environ.get("TMPDIR") or os.environ.get("TMP") or "/tmp"
        ) / "synfonce_stage2_sigs"
        self._signature_cache_path = (
            Path(signature_cache_path)
            if signature_cache_path is not None
            else default_sig_dir
            / (
                f"{self.dataset_alias}_{split}_{ADAPTER_VERSION}_"
                f"{self._file_sha[:16]}.json"
            )
        )
        self._signatures = self._load_or_build_signatures()
        self._fingerprint = self._compute_fingerprint()

    def __len__(self) -> int:
        return len(self._vision)

    def sequence_length(self, index: int) -> int:
        """Effective (unpadded) sequence length; never inferred from a padded batch."""
        return int(self._lengths[int(index)])

    def sample_id(self, index: int) -> str:
        src = self._source_indices[int(index)]
        return f"{self.dataset_alias}:{self.split}:{src}"

    def sample_signature(self, index: int) -> str:
        return self._signatures[int(index)]

    def dataset_fingerprint(self) -> str:
        return self._fingerprint

    def load_unaugmented(self, index: int) -> Tuple[np.ndarray, np.ndarray]:
        i = int(index)
        return self._vision[i].copy(), self._text[i].copy()

    def augment_modality(self, modality: int, x: Any, *, seed: int) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        out = _drop_noise_augment(arr, seed=int(seed))
        if out.shape[0] != arr.shape[0]:
            raise RuntimeError("Augmentation changed sequence length")
        return out

    def collate_modality(self, modality: int, items: Sequence[Any]) -> torch.Tensor:
        # Exact-length batches: all items share the same T; no padding.
        lengths = {int(np.asarray(x).shape[0]) for x in items}
        if len(lengths) != 1:
            raise ValueError(
                f"Refusing to collate mixed sequence lengths: {sorted(lengths)}"
            )
        return torch.stack(
            [torch.as_tensor(np.asarray(x), dtype=torch.float32) for x in items],
            dim=0,
        )

    def key_padding_mask(self, modality: int, batch: Any) -> Optional[torch.Tensor]:
        # Homogeneous exact-length batches have no pad tokens.
        if not isinstance(batch, torch.Tensor) or batch.ndim < 2:
            return None
        return torch.zeros(batch.shape[0], batch.shape[1], dtype=torch.bool, device=batch.device)

    def eligibility_key(self, index: int) -> Optional[Any]:
        # Length is a batching constraint, not a neighbourhood condition.
        return None

    def batch_compatibility_key(self, index: int) -> Optional[Any]:
        return self.sequence_length(index)

    def adapter_identity(self) -> Mapping[str, Any]:
        return {
            "name": "AffectPairedAdapter",
            "adapter_version": ADAPTER_VERSION,
            "dataset_alias": self.dataset_alias,
            "benchmark": self.spec.display_name,
            "split": self.split,
            "modality_names": list(self.modality_names),
            "align": self.align,
            "empty_text_filtering": True,
            "vision_width": self.spec.vision_width,
            "text_width": self.spec.text_width,
            "data_path": str(self.data_path),
            "data_file_sha256": self._file_sha,
            "n": len(self),
            "batch_invariance_policy": self.batch_invariance_policy.value,
            "augmentation": "drop+noise",
        }

    def length_histogram(self) -> Dict[int, int]:
        hist: Dict[int, int] = {}
        for L in self._lengths:
            hist[L] = hist.get(L, 0) + 1
        return dict(sorted(hist.items()))

    def _compute_signature(self, index: int) -> str:
        v, t = self._vision[index], self._text[index]
        h = hashlib.sha1()
        h.update(self.sample_id(index).encode("utf-8"))
        h.update(self.dataset_alias.encode("utf-8"))
        h.update(v.tobytes())
        h.update(t.tobytes())
        h.update(str(self._lengths[index]).encode("utf-8"))
        return h.hexdigest()[:16]

    def _load_or_build_signatures(self) -> List[str]:
        cache = self._signature_cache_path
        meta = {
            "adapter_version": ADAPTER_VERSION,
            "dataset_alias": self.dataset_alias,
            "split": self.split,
            "data_file_sha256": self._file_sha,
            "align": self.align,
            "n": len(self),
            "source_indices": self._source_indices,
            "vision_width": self.spec.vision_width,
            "text_width": self.spec.text_width,
        }
        if cache.is_file():
            try:
                payload = json.loads(cache.read_text())
                if (
                    payload.get("meta") == meta
                    and isinstance(payload.get("signatures"), list)
                    and len(payload["signatures"]) == len(self)
                ):
                    return list(payload["signatures"])
            except Exception:
                pass
        sigs = [self._compute_signature(i) for i in range(len(self))]
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps({"meta": meta, "signatures": sigs}))
        except OSError:
            pass
        return sigs

    def _compute_fingerprint(self) -> str:
        blob = {
            "adapter_version": ADAPTER_VERSION,
            "dataset_alias": self.dataset_alias,
            "data_file_sha256": self._file_sha,
            "split": self.split,
            "modality_names": list(self.modality_names),
            "align": self.align,
            "empty_text_filtering": True,
            "vision_width": self.spec.vision_width,
            "text_width": self.spec.text_width,
            "n": len(self),
            "source_indices_head": self._source_indices[:8],
            "source_indices_tail": self._source_indices[-8:],
            "signatures_sha1": hashlib.sha1(
                "".join(self._signatures).encode("utf-8")
            ).hexdigest()[:16],
        }
        return hashlib.sha1(
            json.dumps(blob, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]


class AffectSupervisedDataset(Dataset):
    """Labeled Affect split for linear-probe evaluation only.

    For MOSI, labels are continuous floats in ``[-3, 3]`` (coarse-grained in the
    probe). For humor / sarcasm they are integer class ids.
    """

    def __init__(self, adapter: AffectPairedAdapter) -> None:
        if not isinstance(adapter, AffectPairedAdapter):
            raise TypeError("AffectSupervisedDataset requires AffectPairedAdapter")
        self.adapter = adapter
        # Copy labels out so probe code never reaches into training adapter APIs
        # used by preprocessing / sampling.
        self.labels = list(adapter._labels)
        self.continuous_labels = bool(getattr(adapter, "_continuous_labels", False))

    def __len__(self) -> int:
        return len(self.adapter)

    def __getitem__(self, index: int):
        v, t = self.adapter.load_unaugmented(index)
        if self.continuous_labels:
            y = torch.tensor(float(self.labels[int(index)]), dtype=torch.float32)
        else:
            y = torch.tensor(int(self.labels[int(index)]), dtype=torch.long)
        return [v, t], y

    @staticmethod
    def collate_exact_length(samples):
        """Collate a homogeneous-length batch into ``([vision, text], y)``."""
        xs, ys = zip(*samples)
        lengths = {int(np.asarray(x[0]).shape[0]) for x in xs}
        if len(lengths) != 1:
            raise ValueError(f"Mixed lengths in supervised collate: {sorted(lengths)}")
        vision = torch.stack(
            [torch.as_tensor(x[0], dtype=torch.float32) for x in xs], dim=0
        )
        text = torch.stack(
            [torch.as_tensor(x[1], dtype=torch.float32) for x in xs], dim=0
        )
        y = torch.stack(list(ys), dim=0)
        return [vision, text], y


class URFunnyPairedAdapter(AffectPairedAdapter):
    """Backward-compatible humor / UR-FUNNY adapter."""

    def __init__(self, data_path: Optional[Union[str, Path]] = None, **kwargs: Any) -> None:
        kwargs.pop("dataset_alias", None)
        kwargs.pop("spec", None)
        super().__init__(
            dataset_alias="humor",
            data_path=data_path,
            spec=HUMOR_SPEC,
            **kwargs,
        )

    @classmethod
    def from_arrays(
        cls,
        vision: Sequence[np.ndarray],
        text: Sequence[np.ndarray],
        labels: Sequence[int],
        *,
        split: str = "train",
        align: bool = True,
        data_path: str = "in_memory://urfunny_fixture",
        file_sha: str = "fixture",
        signature_cache_path: Optional[Union[str, Path]] = None,
        **_: Any,
    ) -> "URFunnyPairedAdapter":
        return cls(
            split=split,
            align=align,
            signature_cache_path=signature_cache_path,
            _preloaded={
                "data_path": data_path,
                "vision": [np.asarray(v, dtype=np.float32) for v in vision],
                "text": [np.asarray(t, dtype=np.float32) for t in text],
                "labels": [int(y) for y in labels],
                "file_sha": file_sha,
            },
        )


class URFunnySupervisedDataset(AffectSupervisedDataset):
    """Backward-compatible labeled UR-FUNNY wrapper."""

    def __init__(self, adapter: AffectPairedAdapter) -> None:
        if not isinstance(adapter, AffectPairedAdapter):
            raise TypeError("URFunnySupervisedDataset requires AffectPairedAdapter")
        if adapter.dataset_alias != "humor":
            raise TypeError(
                "URFunnySupervisedDataset expects a humor adapter; "
                f"got dataset_alias={adapter.dataset_alias!r}"
            )
        super().__init__(adapter)
