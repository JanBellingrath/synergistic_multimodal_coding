"""Typed contracts for stage-two SynFoNCE.

The generic core never inspects task labels for neighborhood construction.
Benchmark adapters plug in via :class:`PairedDatasetAdapter` and
:class:`FrozenFusionBackend`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import (
    Any,
    Dict,
    List,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    runtime_checkable,
)

import torch


SCHEMA_VERSION = "stage2.v1"


class BatchInvariancePolicy(str, Enum):
    """How the adapter guarantees batch-invariant unaugmented encodings."""

    FIXED_GLOBAL_PAD_LENGTH = "fixed_global_pad_length"
    EXACT_LENGTH_HOMOGENEOUS_BATCHES = "exact_length_homogeneous_batches"
    # Fixed-shape vectors / synthetic fixtures with no padding dependence.
    FIXED_SHAPE_NO_PADDING = "fixed_shape_no_padding"


class CandidateMode(str, Enum):
    COPY_ANCHOR = "copy_anchor"
    REAL_PAIR = "real_pair"
    PROTOTYPE = "prototype"


class SamplerBackend(str, Enum):
    ADAPTIVE_KERNEL = "adaptive_kernel"
    UNIFORM_TOPM = "uniform_topm"
    UNIFORM_ELIGIBLE = "uniform_eligible"
    # Oracle diagnostic only: refill same-label neighborhood negatives with
    # opposite-label candidates at similar conditioner distance.
    OPPOSITE_LABEL_REFILL = "opposite_label_refill"


class NegativeLabelPolicy(str, Enum):
    """How task labels modify SynFoNCE negatives (oracle / diagnostic only)."""

    NONE = "none"  # unsupervised default
    DOWNWEIGHT = "downweight"  # multiply same-label neg weights by α
    EXCLUDE = "exclude"  # α=0 shorthand (mask same-label negs)


class ContrastSpace(str, Enum):
    """Default contrast space is pre-projection fused Z (linear-probe space)."""

    PRE_PROJECTION = "pre_projection"
    PROJECTED_ABLATION = "projected_ablation"


class PoolingConfig(str, Enum):
    MASKED_MEAN = "masked_mean"
    IDENTITY = "identity"


@dataclass(frozen=True)
class EncodedModality:
    """Post-adapter tokens or vectors for one modality."""

    tokens: torch.Tensor  # (B, L, D) or (B, D)
    # PyTorch key_padding_mask convention: True = ignored / pad.
    key_padding_mask: Optional[torch.Tensor] = None

    @property
    def is_sequence(self) -> bool:
        return self.tokens.ndim == 3


@dataclass
class NeighborhoodTables:
    """Per-modality top-M neighborhoods and adaptive-kernel quantities."""

    neighbor_idx: torch.Tensor  # (N, M) long
    neighbor_dist: torch.Tensor  # (N, M) float cosine distances
    neighbor_sim: torch.Tensor  # (N, M) float cosine similarities
    kernel_probs: torch.Tensor  # (N, M) float
    bandwidths: torch.Tensor  # (N,) float
    realized_ess: torch.Tensor  # (N,) float
    eligible_sizes: torch.Tensor  # (N,) long
    valid_anchor_mask: torch.Tensor  # (N,) bool — True iff >= K eligible neighbors
    ess_status: List[str]  # per-anchor status strings
    # ESS target bookkeeping
    requested_ess_target: torch.Tensor = field(default_factory=lambda: torch.zeros(0))
    effective_ess_target: torch.Tensor = field(default_factory=lambda: torch.zeros(0))
    ess_lower_bound: torch.Tensor = field(default_factory=lambda: torch.zeros(0))  # r_i
    ess_upper_bound: torch.Tensor = field(default_factory=lambda: torch.zeros(0))  # m_i


@dataclass
class Stage2GeometryConfig:
    M: int = 64
    K: int = 9
    ess_target: float = 32.0
    block_size: int = 1024
    ess_tol: float = 0.05
    ess_max_iters: int = 64
    tau_log_lo: float = -8.0
    tau_log_hi: float = 8.0
    sampler: SamplerBackend = SamplerBackend.ADAPTIVE_KERNEL
    pooling: PoolingConfig = PoolingConfig.MASKED_MEAN
    seed: int = 0


@dataclass
class Stage2ObjectiveConfig:
    lambda_base: float = 0.0
    lambda_syn: float = 1.0
    beta_keep: float = 0.0
    lambda_syn_warmup_epochs: int = 0
    lambda_syn_start: float = 0.0
    temperature: float = 0.1
    temperatures: Optional[Tuple[Optional[float], Optional[float]]] = None
    direction_weights: Optional[Tuple[float, float]] = None  # None => equal / single
    enabled_directions: Tuple[int, ...] = (1, 2)  # 1-indexed modalities
    candidate_mode: CandidateMode = CandidateMode.COPY_ANCHOR
    contrast_space: ContrastSpace = ContrastSpace.PRE_PROJECTION
    # Oracle interventions (labels used only when policy != none).
    negative_label_policy: NegativeLabelPolicy = NegativeLabelPolicy.NONE
    same_label_negative_weight: float = 1.0  # α for DOWNWEIGHT / EXCLUDE


@dataclass
class TrainableFrozenReport:
    trainable_names: List[str]
    frozen_names: List[str]
    trainable_param_ids: List[int]
    fusion_param_ids: List[int]


@runtime_checkable
class PairedDatasetAdapter(Protocol):
    """Dataset-side contract for stage-two SynFoNCE."""

    modality_names: Sequence[str]
    batch_invariance_policy: BatchInvariancePolicy

    def __len__(self) -> int: ...

    def sample_id(self, index: int) -> Any: ...

    def sample_signature(self, index: int) -> str: ...

    def dataset_fingerprint(self) -> str: ...

    def load_unaugmented(self, index: int) -> Tuple[Any, Any]:
        """Return (x1, x2) without augmentation."""
        ...

    def augment_modality(self, modality: int, x: Any, *, seed: int) -> Any:
        """Augment one modality with a deterministic seed."""
        ...

    def collate_modality(self, modality: int, items: Sequence[Any]) -> Any: ...

    def key_padding_mask(self, modality: int, batch: Any) -> Optional[torch.Tensor]:
        """Optional PyTorch key_padding_mask for a collated batch.

        Convention: ``True`` = ignored / pad token. Must be moved to the
        token device by the caller/backend before fusion.
        """
        ...

    def eligibility_key(self, index: int) -> Optional[Any]:
        """Optional key grouping eligible neighbors (e.g. exact length).

        Distinct from :meth:`batch_compatibility_key`: eligibility controls
        neighborhood membership; compatibility controls safe collation.
        """
        ...

    def batch_compatibility_key(self, index: int) -> Optional[Any]:
        """Optional key for homogeneous batching / safe padding.

        Distinct from :meth:`eligibility_key`.
        """
        ...

    def adapter_identity(self) -> Mapping[str, Any]:
        """Serializable adapter identity/config for asset fingerprinting."""
        ...


@runtime_checkable
class FrozenFusionBackend(Protocol):
    """Model-side contract wrapping a stage-one checkpoint."""

    modality_names: Sequence[str]

    def encode_modality(
        self,
        d: int,
        batch: Any,
        *,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> EncodedModality:
        """d is 0-indexed. Returns post-adapter tokens/vectors + optional mask.

        If the encoder does not supply a mask, leave ``key_padding_mask`` as
        ``None`` so the adapter can install its own. Do not invent an all-false
        mask that would silently discard adapter padding information.
        """
        ...

    def pool_conditioner(self, d: int, encoded: EncodedModality) -> torch.Tensor:
        """Return L2-normalized fixed-dimensional C_d of shape (B, D_c)."""
        ...

    def fuse_encoded(
        self,
        h1: EncodedModality,
        h2: EncodedModality,
    ) -> torch.Tensor:
        """Pre-projection fused Z. Must retain autograd through fusion."""
        ...

    def project(self, z: torch.Tensor) -> torch.Tensor:
        """Optional projection-head ablation. Default contrast space must not use this."""
        ...

    def compute_base_loss(self, *args: Any, **kwargs: Any) -> Dict[str, torch.Tensor]:
        """Optional CoMM / InfMasking base objective on real pairs."""
        ...

    def load_stage1_checkpoint(self, path: str, *, strict: bool = True) -> Dict[str, Any]:
        """Strict stage-one weight load. Returns load report."""
        ...

    def freeze_for_stage2(self) -> TrainableFrozenReport:
        """Freeze everything outside fusion; keep frozen modules in eval."""
        ...

    def report_trainable_frozen_params(self) -> TrainableFrozenReport: ...

    def fusion_parameters(self) -> List[torch.nn.Parameter]: ...

    def eval_frozen_modules(self) -> None:
        """Force frozen submodules into eval (BN stats frozen)."""
        ...


class UnsupportedCandidateModeError(RuntimeError):
    """Raised when a candidate mode is not meaningful for the backend/adapter."""


class BatchInvarianceError(RuntimeError):
    """Raised when encodings are batch-dependent or policy is missing for ragged data."""


class AssetValidationError(RuntimeError):
    """Raised when a stage-two asset fails validation."""


class CheckpointProvenanceError(RuntimeError):
    """Raised when stage-one checkpoint identity does not match the asset or backend."""


@dataclass
class Stage2AssetMeta:
    schema_version: str
    repo_commit: str
    stage1_checkpoint_sha256: str
    adapter_identity: Dict[str, Any]
    dataset_fingerprint: str
    sample_ids: List[Any]
    sample_signatures: List[str]
    modality_names: List[str]
    pooling: str
    geometry: Dict[str, Any]
    batch_invariance_policy: str
    seeds: Dict[str, Any]
    tolerances: Dict[str, Any]
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    extra: Dict[str, Any] = field(default_factory=dict)
