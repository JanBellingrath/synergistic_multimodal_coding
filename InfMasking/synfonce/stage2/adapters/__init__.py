"""Benchmark adapters for stage-two SynFoNCE."""

from synfonce.stage2.adapters.multibench_affect import (
    URFunnyPairedAdapter,
    URFunnySupervisedDataset,
    humor_pkl_path,
)

__all__ = [
    "URFunnyPairedAdapter",
    "URFunnySupervisedDataset",
    "humor_pkl_path",
]
