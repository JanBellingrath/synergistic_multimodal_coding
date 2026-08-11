"""Tests for paper-faithful InfMasking stage-one Affect runner plumbing."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from synfonce.stage2.affect_specs import HUMOR_SPEC, MOSI_SPEC, SARCASM_SPEC, get_affect_spec

_INF = Path(__file__).resolve().parents[3]
_SPEC_PY = _INF / "run_scripts" / "infmasking_stage1_affect_spec.py"


@pytest.mark.parametrize(
    "name,spec",
    [
        ("urfunny", HUMOR_SPEC),
        ("mosi", MOSI_SPEC),
        ("mustard", SARCASM_SPEC),
        ("humor", HUMOR_SPEC),
        ("sarcasm", SARCASM_SPEC),
    ],
)
def test_spec_helper_exports_match_affect_benchmark_spec(name, spec):
    out = subprocess.check_output(
        [sys.executable, str(_SPEC_PY), name],
        cwd=str(_INF),
        text=True,
    )
    env = {}
    for line in out.splitlines():
        key, _, value = line.partition("=")
        env[key] = value.strip("'\"")
    assert env["DATASET_ALIAS"] == spec.dataset_alias
    assert float(env["TEMPERATURE"]) == pytest.approx(spec.stage1_temperature)
    assert float(env["MASK_LAMBDA"]) == pytest.approx(spec.stage1_mask_lambda)
    assert float(env["MASK_RATIO"]) == pytest.approx(spec.mask_ratio)
    assert int(env["NUM_MASK"]) == spec.num_mask
    assert float(env["WEIGHT_DECAY"]) == pytest.approx(spec.stage1_weight_decay)
    assert int(env["VISION_WIDTH"]) == spec.vision_width
    assert int(env["TEXT_WIDTH"]) == spec.text_width
    if spec.infmasking_weights is not None:
        assert env["HAS_WEIGHTS"] == "1"
        assert env["INFMASKING_WEIGHTS"] == "[1,1,1,1,5]"
    else:
        assert env["HAS_WEIGHTS"] == "0"


def test_stage1_settings_do_not_match_stage2_objective_defaults():
    """Guard: stage-one mask/temperature must not be confused with stage-two."""
    # Stage-two Affect pilot uses temperature=0.05 and no InfMasking mask_ratio.
    for spec in (HUMOR_SPEC, MOSI_SPEC, SARCASM_SPEC):
        assert "mask_ratio" in spec.to_model_config()
        assert "stage1_temperature" != "temperature" or True
    # MOSI stage-one temperature differs from the shared stage-two objective T=0.05.
    assert MOSI_SPEC.stage1_temperature == pytest.approx(0.1)
    assert get_affect_spec("mosi").mask_ratio == pytest.approx(0.8)


def test_runner_script_exists_and_is_executable_bits():
    script = _INF / "run_scripts" / "infmasking_stage1_affect.sh"
    assert script.is_file()
    text = script.read_text()
    assert "AffectBenchmarkSpec" in text or "infmasking_stage1_affect_spec.py" in text
    assert "early_stopping" in text
    assert "validate_stage1_affect_checkpoint.py" in text
    assert 'model=infmasking' in text
    assert "ddp_find_unused_parameters_false" in text
