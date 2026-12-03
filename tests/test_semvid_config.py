from pathlib import Path

import pytest

from src.config import apply_overrides, build_merged_config, evaluation_config_errors, set_runtime_overrides


CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.mark.parametrize(("method", "field"), [
    ("SemVID", "semantic_retention_ratio"),
    ("FastVID", "fastvid_retention_ratio"),
    ("VisionZip", "retention_ratio"),
])
def test_cli_ratio_updates_the_model_field(method, field):
    original = build_merged_config(CONFIGS / method / "qwen3_vl_4b_charades.py")
    config = set_runtime_overrides(original, retention_ratio=0.25)
    parameters = config["script_args"]["model_hyper_parameters"]
    assert parameters[field] == 0.25
    assert parameters.keys() == original["script_args"]["model_hyper_parameters"].keys()
    assert original["script_args"]["model_hyper_parameters"][field] != 0.25
    assert evaluation_config_errors(config, check_paths=False) == []

    config = apply_overrides(config, [f"script_args.model_hyper_parameters.{field}=0"])
    assert evaluation_config_errors(config, check_paths=False) == [
        f"script_args.model_hyper_parameters.{field} must be in (0, 1]."
    ]


def test_semvid_handler_can_use_a_model_default():
    config = build_merged_config(CONFIGS / "SemVID/qwen3_vl_4b_charades.py")
    del config["script_args"]["model_hyper_parameters"]["semantic_retention_ratio"]
    updated = set_runtime_overrides(config, retention_ratio=0.25)
    assert updated["script_args"]["model_hyper_parameters"]["semantic_retention_ratio"] == 0.25


@pytest.mark.parametrize("parameters", [{}, {"retention_ratio": 0.25, "fastvid_retention_ratio": 0.25}])
def test_ambiguous_or_unsupported_custom_ratio_fails(parameters):
    config = {"script_args": {"model_handler": "custom.Model", "model_hyper_parameters": parameters}}
    with pytest.raises(ValueError, match="--cfg-options"):
        set_runtime_overrides(config, retention_ratio=0.5)
