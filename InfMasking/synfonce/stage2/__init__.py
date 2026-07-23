"""Stage-two SynFoNCE reusable engine.

This package sits *beside* the legacy one-stage SynFoNCE path and must not
change its behavior. See ``README.md`` for the normative mathematics and
operational constraints.

PID / information-theoretic language in docs is heuristic only: the
implemented objective optimizes a two-view conditional contrastive loss
``I(Z'; Z'' | C_d)`` with approximate kernel k-NN sampling, not exact PID
isolation or an exact conditional-MI lower bound.
"""

from synfonce.stage2.contracts import (
    SCHEMA_VERSION,
    BatchInvariancePolicy,
    CandidateMode,
    ContrastSpace,
    SamplerBackend,
    Stage2GeometryConfig,
    Stage2ObjectiveConfig,
)
from synfonce.stage2.loss import StructuredSynFoNCELoss
from synfonce.stage2.objective import Stage2Objective, preservation_loss
from synfonce.stage2.module import Stage2SynFoNCEModule

__all__ = [
    "SCHEMA_VERSION",
    "BatchInvariancePolicy",
    "CandidateMode",
    "ContrastSpace",
    "SamplerBackend",
    "Stage2GeometryConfig",
    "Stage2ObjectiveConfig",
    "StructuredSynFoNCELoss",
    "Stage2Objective",
    "preservation_loss",
    "Stage2SynFoNCEModule",
]
