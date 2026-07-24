"""UR-FUNNY (internal name ``humor``) adapter for stage-two SynFoNCE.

Wraps the existing Affect / MultiBench loading path. Does not reimplement the
pickle format. Training adapter never exposes labels to preprocessing or
sampling; use :class:`URFunnySupervisedDataset` for linear-probe evaluation.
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
from synfonce.stage2.contracts import BatchInvariancePolicy

ADAPTER_VERSION = "urfunny_paired_v1"
MODALITY_NAMES = ("vision", "text")


def humor_pkl_path(repo_infmasking_root: Optional[Union[str, Path]] = None) -> Path:
    """Default MultiBench catalog location for humor.pkl."""
    if repo_infmasking_root is None:
        # InfMasking/synfonce/stage2/adapters/this_file.py → InfMasking/
        repo_infmasking_root = Path(__file__).resolve().parents[3]
    return Path(repo_infmasking_root) / "dataset" / "affective_data" / "humor" / "humor.pkl"


def _file_identity(path: Path, *, full_hash: bool = True, chunk: int = 1 << 20) -> str:
    """Stable file identity.

    Uses a writable cache under ``$TMPDIR`` (the humor data dir may be
    root-owned). When ``full_hash=False``, returns ``size:mtime`` only — for
    unit tests that must not hash a 1 GB pickle on every run.
    """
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


class URFunnyPairedAdapter:
    """Vision–text UR-FUNNY adapter (alias ``humor``).

    * ``batch_invariance_policy = exact_length_homogeneous_batches``
    * ``eligibility_key(i) = None`` (length is not a neighbourhood condition)
    * ``batch_compatibility_key(i) = sequence length`` (aligned across modalities)
    """

    def __init__(
        self,
        data_path: Optional[Union[str, Path]] = None,
        *,
        split: str = "train",
        align: bool = True,
        subset_indices: Optional[Sequence[int]] = None,
        max_samples: Optional[int] = None,
        signature_cache_path: Optional[Union[str, Path]] = None,
        allow_download: bool = False,
        full_file_hash: bool = True,
        _preloaded: Optional[Dict[str, Any]] = None,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError(f"split must be train|val|test, got {split!r}")

        if _preloaded is not None:
            self._init_from_preloaded(
                _preloaded,
                split=split,
                align=align,
                signature_cache_path=signature_cache_path,
            )
            return

        path = Path(data_path) if data_path is not None else humor_pkl_path()
        if not path.is_file():
            raise FileNotFoundError(
                f"UR-FUNNY pickle not found at {path}. "
                "Place humor.pkl there or pass data_path=. "
                "Unit tests must not download the dataset."
            )
        if allow_download:
            raise ValueError(
                "allow_download is unsupported for stage-two adapters; "
                "provide humor.pkl explicitly"
            )

        # Construct Affect only after the file check so we never trigger gdown.
        affect = Affect(
            str(path),
            dataset="humor",
            split=split,
            modalities=MODALITY_NAMES,
            task="classification",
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
        labels: List[int] = []
        source_indices: List[int] = []

        for src_i in indices:
            X, y = affect[src_i]
            v = np.asarray(X[0], dtype=np.float32)
            t = np.asarray(X[1], dtype=np.float32)
            if v.shape[0] != t.shape[0]:
                raise RuntimeError(
                    f"Vision/text length mismatch at source index {src_i}: "
                    f"{v.shape[0]} vs {t.shape[0]}"
                )
            vision.append(v)
            text.append(t)
            lengths.append(int(v.shape[0]))
            lab = y
            while isinstance(lab, (list, tuple)) and len(lab) == 1:
                lab = lab[0]
            labels.append(int(lab))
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
        labels: Sequence[int],
        *,
        split: str = "train",
        align: bool = True,
        data_path: str = "in_memory://urfunny_fixture",
        file_sha: str = "fixture",
        signature_cache_path: Optional[Union[str, Path]] = None,
    ) -> "URFunnyPairedAdapter":
        """Build an adapter from in-memory arrays (unit tests / smoke fixtures)."""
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
            lengths.append(int(v.shape[0]))
        self._finish_init(
            data_path=Path(str(pre.get("data_path", "in_memory://urfunny_fixture"))),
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
        labels: List[int],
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
        self._source_indices = source_indices
        self._file_sha = file_sha
        default_sig_dir = Path(
            os.environ.get("TMPDIR") or os.environ.get("TMP") or "/tmp"
        ) / "synfonce_stage2_sigs"
        self._signature_cache_path = (
            Path(signature_cache_path)
            if signature_cache_path is not None
            else default_sig_dir
            / f"humor_{split}_{ADAPTER_VERSION}_{self._file_sha[:16]}.json"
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
        return f"humor:{self.split}:{src}"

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
            "name": "URFunnyPairedAdapter",
            "adapter_version": ADAPTER_VERSION,
            "dataset_alias": "humor",
            "benchmark": "urfunny",
            "split": self.split,
            "modality_names": list(self.modality_names),
            "align": self.align,
            "empty_text_filtering": True,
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
        h.update(v.tobytes())
        h.update(t.tobytes())
        h.update(str(self._lengths[index]).encode("utf-8"))
        return h.hexdigest()[:16]

    def _load_or_build_signatures(self) -> List[str]:
        cache = self._signature_cache_path
        meta = {
            "adapter_version": ADAPTER_VERSION,
            "split": self.split,
            "data_file_sha256": self._file_sha,
            "align": self.align,
            "n": len(self),
            "source_indices": self._source_indices,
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
            "data_file_sha256": self._file_sha,
            "split": self.split,
            "modality_names": list(self.modality_names),
            "align": self.align,
            "empty_text_filtering": True,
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


class URFunnySupervisedDataset(Dataset):
    """Labeled UR-FUNNY split for linear-probe evaluation only."""

    def __init__(self, adapter: URFunnyPairedAdapter) -> None:
        if not isinstance(adapter, URFunnyPairedAdapter):
            raise TypeError("URFunnySupervisedDataset requires URFunnyPairedAdapter")
        self.adapter = adapter
        # Copy labels out so probe code never reaches into training adapter APIs
        # used by preprocessing / sampling.
        self.labels = list(adapter._labels)

    def __len__(self) -> int:
        return len(self.adapter)

    def __getitem__(self, index: int):
        v, t = self.adapter.load_unaugmented(index)
        y = torch.tensor(self.labels[int(index)], dtype=torch.long)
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
