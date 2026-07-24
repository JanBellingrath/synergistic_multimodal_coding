"""Central specifications for bimodal Affect stage-two SynFoNCE benchmarks.

Values reproduce ``configs/train_multibench.yaml``, ``configs/model/infmasking.yaml``,
and ``run_scripts/multibench_run.sh``. Do not infer settings from feature widths alone.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class AffectBenchmarkSpec:
    """Specification for one MultiBench Affect vision–text benchmark."""

    dataset_alias: str
    display_name: str
    aliases: Tuple[str, ...]
    vision_width: int
    text_width: int
    hidden_width: int = 40
    max_seq_length: int = 50
    positional_encoding: bool = False
    fusion_dim: int = 40
    fusion: str = "concat"
    fusion_pool: str = "cls"
    fusion_heads: int = 8
    fusion_layers: int = 1
    fusion_dropout: float = 0.0
    projection_mlp_dim: int = 512
    projection_out_dim: int = 256
    mask_ratio: float = 0.5
    num_mask: int = 4
    stage1_temperature: float = 0.05
    stage1_mask_lambda: float = 2.0
    infmasking_weights: Optional[Tuple[float, ...]] = None
    stage1_lr: float = 1e-3
    stage1_weight_decay: float = 1e-2
    modalities: Tuple[str, ...] = ("vision", "text")
    task: str = "classification"

    def to_model_config(self) -> Dict[str, Any]:
        """Serializable stage-one provenance dict (checkpoint manifests)."""
        return {
            "dataset_alias": self.dataset_alias,
            "display_name": self.display_name,
            "modalities": list(self.modalities),
            "task": "binary_classification",
            "vision_input_dim": self.vision_width,
            "text_input_dim": self.text_width,
            "unimodal_hidden_dim": self.hidden_width,
            "max_seq_length": self.max_seq_length,
            "positional_encoding": self.positional_encoding,
            "fusion": self.fusion,
            "fusion_pool": self.fusion_pool,
            "fusion_dim": self.fusion_dim,
            "fusion_heads": self.fusion_heads,
            "fusion_layers": self.fusion_layers,
            "fusion_dropout": self.fusion_dropout,
            "projection_mlp_dim": self.projection_mlp_dim,
            "projection_out_dim": self.projection_out_dim,
            "mask_ratio": self.mask_ratio,
            "num_mask": self.num_mask,
            "infmasking_temperature": self.stage1_temperature,
            "infmasking_mask_lambda": self.stage1_mask_lambda,
            "infmasking_weights": (
                list(self.infmasking_weights)
                if self.infmasking_weights is not None
                else None
            ),
            "stage1_lr": self.stage1_lr,
            "stage1_weight_decay": self.stage1_weight_decay,
        }

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["aliases"] = list(self.aliases)
        d["modalities"] = list(self.modalities)
        if d["infmasking_weights"] is not None:
            d["infmasking_weights"] = list(d["infmasking_weights"])
        return d


HUMOR_SPEC = AffectBenchmarkSpec(
    dataset_alias="humor",
    display_name="UR-FUNNY",
    aliases=("urfunny", "ur-funny", "humor"),
    vision_width=371,
    text_width=300,
    mask_ratio=0.5,
    num_mask=4,
    stage1_temperature=0.05,
    stage1_mask_lambda=2.0,
    infmasking_weights=(1.0, 1.0, 1.0, 1.0, 5.0),
    stage1_lr=1e-3,
    stage1_weight_decay=1e-2,
)

MOSI_SPEC = AffectBenchmarkSpec(
    dataset_alias="mosi",
    display_name="MOSI",
    aliases=("mosi",),
    vision_width=20,
    text_width=300,
    mask_ratio=0.8,
    num_mask=5,
    stage1_temperature=0.1,
    stage1_mask_lambda=0.25,
    infmasking_weights=None,
    stage1_lr=1e-3,
    stage1_weight_decay=1e-2,
)

SARCASM_SPEC = AffectBenchmarkSpec(
    dataset_alias="sarcasm",
    display_name="MUSTARD",
    aliases=("mustard", "sarcasm"),
    vision_width=371,
    text_width=300,
    mask_ratio=0.5,
    num_mask=5,
    stage1_temperature=0.05,
    stage1_mask_lambda=1.0,
    infmasking_weights=None,
    stage1_lr=1e-3,
    stage1_weight_decay=5e-2,
)

_SPECS_BY_ALIAS: Dict[str, AffectBenchmarkSpec] = {
    "humor": HUMOR_SPEC,
    "mosi": MOSI_SPEC,
    "sarcasm": SARCASM_SPEC,
}

_ALIAS_TO_CANONICAL: Dict[str, str] = {}
for _spec in (HUMOR_SPEC, MOSI_SPEC, SARCASM_SPEC):
    for _alias in _spec.aliases:
        _ALIAS_TO_CANONICAL[_alias.lower()] = _spec.dataset_alias


def resolve_affect_alias(name: str) -> str:
    """Map a public or internal name to the canonical dataset alias."""
    key = str(name).strip().lower()
    if key not in _ALIAS_TO_CANONICAL:
        raise KeyError(
            f"Unknown Affect benchmark {name!r}. "
            f"Accepted: {sorted(_ALIAS_TO_CANONICAL)}"
        )
    return _ALIAS_TO_CANONICAL[key]


def get_affect_spec(name: str) -> AffectBenchmarkSpec:
    """Return the specification for a public or internal Affect benchmark name."""
    return _SPECS_BY_ALIAS[resolve_affect_alias(name)]


def all_affect_specs() -> List[AffectBenchmarkSpec]:
    return [HUMOR_SPEC, MOSI_SPEC, SARCASM_SPEC]


def default_output_root(dataset_alias: str, user: Optional[str] = None) -> str:
    """Canonical ``/tmpdir/${USER}/runs/synfonce_stage2_<public>`` root."""
    import os

    u = user or os.environ.get("USER", "user")
    public = {
        "humor": "urfunny",
        "mosi": "mosi",
        "sarcasm": "mustard",
    }[resolve_affect_alias(dataset_alias)]
    return f"/tmpdir/{u}/runs/synfonce_stage2_{public}"
