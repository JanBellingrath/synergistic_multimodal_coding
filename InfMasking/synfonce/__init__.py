"""SynfoNCE: conditional synergy-biased contrastive regularizer on top of CoMM/InfMasking.

This package is a parsimonious, modular addition to the InfMasking repository.
It does **not** modify or replace any existing code. It re-uses the existing
encoders, fusion transformer, projection head, augmentations, and linear-probe
evaluation. The only added training signal is a weighted SynfoNCE term:

    L_total = L_base + lambda_syn * L_SynfoNCE

with `L_base in {L_CoMM, L_InfMasking}` and the SynfoNCE candidate negatives
drawn via an explicit (offline) k-NN fetcher built from frozen pretrained
AlexNet modality encoders.

Sub-modules:
    - conditioner: frozen pretrained AlexNet feature extractor for u_d.
    - preprocess:  offline script that computes (u_1, u_2) and KNN tables.
    - dataset:     dataset + collate that fetch conditional candidate samples.
    - data_module: LightningDataModule wrapping the existing Trifeatures one.
    - loss:        SynfoNCELoss and CombinedLoss wrapper.
    - pl_modules:  thin CoMM / InfMasking subclasses that add the SynfoNCE term.
"""

from synfonce.loss import SynfoNCELoss, CombinedLoss  # noqa: F401
from synfonce.pl_modules import CoMMSynfoNCE, InfMaskingSynfoNCE  # noqa: F401

# Stage-two engine (additive; does not alter the legacy one-stage path).
# Importing stage2 is optional — keep legacy imports working if stage2 deps fail.
try:
    from synfonce.stage2 import (  # noqa: F401
        Stage2SynFoNCEModule,
        StructuredSynFoNCELoss,
        Stage2Objective,
        Stage2GeometryConfig,
        Stage2ObjectiveConfig,
    )
except Exception:  # pragma: no cover - preserve legacy import surface
    pass
