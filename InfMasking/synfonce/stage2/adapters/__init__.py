"""Benchmark adapters for stage-two SynFoNCE."""

from synfonce.stage2.adapters.multibench_affect import (
    AffectPairedAdapter,
    AffectSupervisedDataset,
    URFunnyPairedAdapter,
    URFunnySupervisedDataset,
    humor_pkl_path,
    resolve_affect_data_path,
)

__all__ = [
    "AffectPairedAdapter",
    "AffectSupervisedDataset",
    "URFunnyPairedAdapter",
    "URFunnySupervisedDataset",
    "humor_pkl_path",
    "resolve_affect_data_path",
]
