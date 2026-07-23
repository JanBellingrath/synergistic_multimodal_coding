"""Legacy import / config surface must remain intact."""

from __future__ import annotations


def test_legacy_synfonce_imports():
    from synfonce.loss import SynfoNCELoss, CombinedLoss
    from synfonce.pl_modules import CoMMSynfoNCE, InfMaskingSynfoNCE
    assert SynfoNCELoss is not None
    assert CombinedLoss is not None
    assert CoMMSynfoNCE is not None
    assert InfMaskingSynfoNCE is not None


def test_legacy_synfonce_module_import():
    from pl_modules.synfonce_module import SynFoNCEModel
    assert SynFoNCEModel is not None


def test_stage2_additive_exports():
    from synfonce.stage2 import (
        Stage2SynFoNCEModule,
        StructuredSynFoNCELoss,
        Stage2ObjectiveConfig,
    )
    assert Stage2SynFoNCEModule is not None
    assert StructuredSynFoNCELoss is not None
    assert Stage2ObjectiveConfig is not None


def test_existing_synfonce_yaml_has_no_stage2_requirement():
    from pathlib import Path
    import yaml

    path = Path(__file__).resolve().parents[3] / "configs" / "model" / "synfonce.yaml"
    with open(path) as f:
        cfg = yaml.safe_load(f)
    assert cfg["name"] == "SynFoNCE"
    assert "stage2" not in cfg
    assert "beta_keep" not in cfg.get("model", {})


if __name__ == "__main__":
    test_legacy_synfonce_imports()
    test_legacy_synfonce_module_import()
    test_stage2_additive_exports()
    test_existing_synfonce_yaml_has_no_stage2_requirement()
    print("test_backward_compat OK")
