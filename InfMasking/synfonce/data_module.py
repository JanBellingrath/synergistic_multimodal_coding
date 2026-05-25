"""Lightning DataModule that wraps the existing Trifeatures pipeline for SynfoNCE.

We deliberately keep the validation / test loaders identical to the upstream
``TrifeaturesDataModule`` (vanilla ``BimodalTrifeaturesMMSSL`` + default collate),
so that:

    * validation/test metrics remain comparable across SynfoNCE and baseline runs;
    * the existing ``LinearProbingCallback`` continues to work unchanged
      (it consumes the four downstream linear-probe data modules instantiated
      separately in the main script, not this train data module).

The train loader uses ``TrifeaturesSynfoNCE`` + ``SynfoNCECollator`` to apply
the explicit neighbour fetcher for the SynfoNCE term.
"""

from __future__ import annotations

import json
import os
import re
from typing import Optional, Tuple

import torch
from pytorch_lightning import LightningDataModule
from torchvision import transforms

# Local imports
from dataset.trifeatures import BimodalTrifeaturesMMSSL
from utils import GaussianBlur
from synfonce.dataset import (
    KNOWN_SAMPLERS,
    SAMPLER_KNN,
    SAMPLER_RELATIONAL_INVALID,
    SynfoNCECollator,
    TrifeaturesSynfoNCE,
    assert_idx_pairs_aligned,
    compute_pair_synergy_attrs,
    load_synfonce_assets,
)


def _build_default_augment_list() -> Tuple[transforms.Compose, transforms.Compose]:
    """Re-implement the same default augment + img_transform as the upstream
    ``TrifeaturesDataModule`` so that ``L_base`` is bit-identical when
    ``lambda_syn = 0`` (modulo extra neighbour fetches).
    """
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
    img_transform = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.5, 1.0)),
        transforms.ToTensor(),
        normalize,
    ])
    augment = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.08, 1.)),
        transforms.RandomApply([
            transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)
        ], p=0.8),
        transforms.RandomGrayscale(p=0.2),
        transforms.RandomApply([GaussianBlur([.1, 2.])], p=0.5),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])
    return img_transform, augment


class TrifeaturesSynfoNCEDataModule(LightningDataModule):
    """DataModule for SynfoNCE-augmented Trifeatures training.

    Args:
        synfonce_assets_path: Path to the .pt artifact produced by
            ``python -m synfonce.preprocess`` for matching dataset kwargs.
        k: Number of conditional neighbours per modality. Must be <= the k
            stored in the assets file.
        model: One of {'CoMM', 'InfMasking'}. Used only to keep the interface
            in line with the upstream datamodule (e.g. for Hydra).
        batch_size, num_workers: Standard.
        Remaining args are forwarded directly to ``BimodalTrifeatures``
        (``share_attr``, ``unique_attr``, ``synergy_attr``, ``biased``,
        ``max_size``, ``num_per_combination``, ``seed``).
    """

    def __init__(
        self,
        synfonce_assets_path: str,
        k: int = 32,
        model: str = "CoMM",
        batch_size: int = 32,
        num_workers: int = 4,
        share_attr: str = "shape",
        unique_attr: str = "texture",
        synergy_attr: Tuple[str, str] = ("texture", "color"),
        biased: bool = True,
        max_size: int = 10_000,
        num_per_combination: int = 3,
        seed: int = 42,
        negative_sampler: str = SAMPLER_KNN,
    ) -> None:
        super().__init__()
        assert model in {"CoMM", "InfMasking"}, (
            f"SynfoNCE wrapper currently supports CoMM/InfMasking, got {model}"
        )
        if negative_sampler not in KNOWN_SAMPLERS:
            raise ValueError(
                f"Unknown negative_sampler={negative_sampler!r}; "
                f"expected one of {KNOWN_SAMPLERS}."
            )
        self.synfonce_assets_path = synfonce_assets_path
        self.k = k
        self.model = model
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.negative_sampler = str(negative_sampler)

        # Resolve the trifeatures root from the existing catalog so we never
        # diverge from the upstream pipeline.
        here = os.path.dirname(os.path.realpath(__file__))
        catalog_path = os.path.join(here, "..", "dataset", "catalog.json")
        with open(catalog_path) as f:
            catalog = json.load(f)
        root = catalog["trifeatures"]["path"]

        # Pre-load the conditioner assets so we can validate alignment.
        assets = load_synfonce_assets(synfonce_assets_path)
        self._assets = assets
        meta = assets["metadata"]

        # Soft sanity check on metadata.
        if meta.get("biased", biased) != biased:
            raise RuntimeError(
                f"Asset 'biased'={meta.get('biased')} but datamodule 'biased'={biased}; "
                "they must match."
            )
        if list(meta.get("synergy_attr", synergy_attr)) != list(synergy_attr):
            raise RuntimeError(
                f"Asset 'synergy_attr'={meta.get('synergy_attr')} but datamodule "
                f"'synergy_attr'={list(synergy_attr)}; they must match."
            )
        if int(meta.get("max_size", max_size)) != int(max_size):
            raise RuntimeError(
                f"Asset 'max_size'={meta.get('max_size')} but datamodule 'max_size'={max_size}."
            )

        img_transform, augment = _build_default_augment_list()

        # Train dataset returns (views, i); we forward the SAME kwargs used by
        # the upstream datamodule so idx_pairs are identical.
        self.train_dataset = TrifeaturesSynfoNCE(
            root=root,
            split="train",
            task="share",
            share_attr=share_attr,
            unique_attr=unique_attr,
            synergy_attr=tuple(synergy_attr),
            biased=biased,
            max_size=max_size,
            num_per_combination=num_per_combination,
            seed=seed,
            augment=augment,
        )

        # Verify that the live dataset's idx_pairs exactly match the preprocessing
        # artifact. This is the most error-prone step in the whole pipeline.
        assert_idx_pairs_aligned(self.train_dataset, assets["idx_pairs"])

        # Validation / test dataset: unchanged from the upstream behaviour.
        self.val_dataset = BimodalTrifeaturesMMSSL(
            root=root,
            split="test",
            task="share",
            share_attr=share_attr,
            unique_attr=unique_attr,
            synergy_attr=tuple(synergy_attr),
            biased=biased,
            max_size=max_size,
            num_per_combination=num_per_combination,
            seed=seed,
            augment=augment,
        )

        if self.negative_sampler == SAMPLER_RELATIONAL_INVALID:
            # The relational-invalid sampler ignores the KNN tables. We still
            # load the asset above so that ``idx_pairs`` and metadata are
            # cross-checked against the live dataset (alignment + biased flag
            # + synergy_attr), keeping configuration mistakes loud.
            pair_syn_attrs = compute_pair_synergy_attrs(self.train_dataset)
            cfp = list(self.train_dataset.correlated_feature_pairs)
            self.collator = SynfoNCECollator(
                dataset=self.train_dataset,
                knn_mod1=None,
                knn_mod2=None,
                k=k,
                negative_sampler=SAMPLER_RELATIONAL_INVALID,
                pair_syn_attrs=pair_syn_attrs,
                correlated_feature_pairs=cfp,
                rng_seed=int(seed),
            )
        else:
            self.collator = SynfoNCECollator(
                dataset=self.train_dataset,
                knn_mod1=assets["knn_mod1"],
                knn_mod2=assets["knn_mod2"],
                k=k,
                negative_sampler=SAMPLER_KNN,
            )

    @property
    def assets_metadata(self) -> dict:
        return dict(self._assets["metadata"])

    def train_dataloader(self):
        # SynfoNCE train batches can contain very large neighbor pools
        # (kNN-fetched augmented images). Keeping `prefetch_factor` and
        # pinned-memory defaults high can explode the CPU/RAM footprint
        # across DDP ranks + DataLoader workers, triggering cgroup OOM.
        # `persistent_workers=True` keeps the worker procs (and their PIL
        # image cache from `TrifeaturesSynfoNCE`) alive across epochs, which
        # avoids re-forking + re-decoding the ~2400 train PNGs every epoch.
        # None of these settings change SynfoNCE math, only data-loading
        # concurrency / memory behavior.
        loader_kwargs = dict(
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            prefetch_factor=1,
            pin_memory=False,
            drop_last=False,
            collate_fn=self.collator,
        )
        if self.num_workers > 0:
            loader_kwargs["persistent_workers"] = True
        return torch.utils.data.DataLoader(self.train_dataset, **loader_kwargs)

    def val_dataloader(self):
        return torch.utils.data.DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=False,
        )

    def test_dataloader(self):
        return self.val_dataloader()
