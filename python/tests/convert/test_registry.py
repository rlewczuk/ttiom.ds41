# SPDX-License-Identifier: Apache-2.0
"""ttiom.convert.registry: the Model of a checkpoint (config.json's model_type) and of a manifest (its model), and
build's refusals before the Model Directory is touched: a missing or unknown model_type, and a source directory
flag of another Model (a stub Model registered for the test)."""

import json
import sys
import types

import pytest

from ttiom.convert import build, cli, registry
from ttiom.convert.plan import PlanError
from ttiom.deepseek.convert.rules import RULES

# A Model whose only source is its checkpoint: build's --ista-dir (DeepSeek's) is no source of it.
STUB = types.SimpleNamespace(model_type="stub_v1", manifest_name="Stub-1", source_dirs={}, commands=())


@pytest.fixture
def with_stub(monkeypatch):
    monkeypatch.setattr(registry, "_MODELS", {**registry._MODELS, STUB.model_type: STUB})


@pytest.fixture
def no_env(monkeypatch):
    for name in ("TTIOM_CHECKPOINT_DIR", "TTIOM_ISTA_DIR", "TTIOM_MODEL_DIR", "TTIOM_QWEN4_EXPERT_STATS_DIR"):
        monkeypatch.delenv(name, raising=False)


def _checkpoint(tmp_path, config) -> str:
    d = tmp_path / "checkpoint"
    d.mkdir()
    if config is not None:
        (d / "config.json").write_text(config if isinstance(config, str) else json.dumps(config), encoding="utf-8")
    return d


def test_lookups_by_model_type_and_manifest_name():
    assert registry.by_model_type("deepseek_v41") is RULES
    assert registry.by_manifest_name("DeepSeek-V4.1-Flash-1017") is RULES
    assert registry.by_manifest_name("Nope") is None
    assert registry.known() == [RULES, registry.by_model_type("qwen4_moe")]
    with pytest.raises(PlanError, match="model_type 'nope' is no known Model; known: deepseek_v41, qwen4_moe"):
        registry.by_model_type("nope")


def test_the_stub_is_found_once_registered(with_stub, tmp_path):
    assert registry.for_checkpoint(_checkpoint(tmp_path, {"model_type": "stub_v1"})) is STUB
    assert registry.by_manifest_name("Stub-1") is STUB


@pytest.mark.parametrize(
    ("config", "match"),
    [
        (None, "config.json: no readable config.json to take the Model from"),
        ("{", "config.json: no readable config.json to take the Model from"),
        ({"architectures": ["X"]}, "config.json: no model_type; known: deepseek_v41"),
        ({"model_type": "llama"}, "config.json: model_type 'llama' is no known Model; known: deepseek_v41"),
        ({"model_type": ["deepseek_v41"]}, r"config.json: model_type \['deepseek_v41'\] is no known Model"),
    ],
)
def test_a_missing_or_unknown_model_type_is_refused_naming_the_file(tmp_path, config, match):
    with pytest.raises(PlanError, match=match):
        registry.for_checkpoint(_checkpoint(tmp_path, config))


@pytest.mark.parametrize(
    "config", [None, {"architectures": ["X"]}, {"model_type": "llama"}, {"model_type": ["deepseek_v41"]}]
)
def test_the_cli_build_exits_1_before_the_model_dir_is_touched(tmp_path, monkeypatch, capsys, no_env, config):
    checkpoint, model = _checkpoint(tmp_path, config), tmp_path / "model"
    monkeypatch.setattr(sys, "argv", ["ttiom-convert"])
    assert cli.main(["build", "--checkpoint-dir", str(checkpoint), "--model-dir", str(model)]) == 1
    err = capsys.readouterr().err
    assert err.startswith("ttiom-convert: error: ") and str(checkpoint / "config.json") in err
    assert not model.exists()


def test_a_source_dir_of_another_model_is_refused(with_stub, tmp_path, capsys, no_env):
    checkpoint, model = _checkpoint(tmp_path, {"model_type": "stub_v1"}), tmp_path / "model"
    argv = ["build", "--checkpoint-dir", str(checkpoint), "--ista-dir", str(tmp_path), "--model-dir", str(model)]
    assert cli.main(argv) == 1
    err = capsys.readouterr().err
    assert "--ista-dir: not a source of the checkpoint's Model: its model_type is 'stub_v1'" in err
    assert "the checkpoint alone" in err
    with pytest.raises(PlanError, match="--ista-dir"):
        build.build(checkpoint, model, 1, False, dirs={"ista": tmp_path})
    assert not model.exists()


@pytest.mark.parametrize(
    "model_type, flag, var",
    [
        ("deepseek_v41", "--ista-dir", "TTIOM_ISTA_DIR"),
        ("qwen4_moe", "--expert-stats-dir", "TTIOM_QWEN4_EXPERT_STATS_DIR"),
    ],
)
def test_a_source_dir_neither_given_nor_set_is_refused_naming_flag_and_variable(
    tmp_path, capsys, no_env, model_type, flag, var
):
    checkpoint, model = _checkpoint(tmp_path, {"model_type": model_type}), tmp_path / "model"
    with pytest.raises(PlanError, match=rf"^{flag} not given and \${var} not set$"):
        build.build(checkpoint, model, 1, False)
    assert cli.main(["build", "--checkpoint-dir", str(checkpoint), "--model-dir", str(model)]) == 1
    assert f"ttiom-convert: error: {flag} not given and ${var} not set" in capsys.readouterr().err
    assert not model.exists()


def test_deepseeks_build_refuses_the_expert_statistics(tmp_path, capsys, no_env):
    checkpoint, model = _checkpoint(tmp_path, {"model_type": "deepseek_v41"}), tmp_path / "model"
    argv = [
        "build",
        "--checkpoint-dir",
        str(checkpoint),
        "--expert-stats-dir",
        str(tmp_path),
        "--ista-dir",
        str(tmp_path),
    ]
    assert cli.main([*argv, "--model-dir", str(model)]) == 1
    err = capsys.readouterr().err
    assert "--expert-stats-dir: not a source of the checkpoint's Model: its model_type is 'deepseek_v41'" in err
    assert not model.exists()


def test_the_cli_lists_each_models_commands_and_source_flags(capsys):
    assert [m.__name__ for m in cli.commands()] == [
        "ttiom.convert.build",
        "ttiom.convert.coded_bfp8",
        "ttiom.deepseek.convert.host",
        "ttiom.convert.strata",
        "ttiom.convert.usage_profile",
        "ttiom.convert.verify",
    ]
    assert cli.main(["build", "--help"]) == 0
    out = capsys.readouterr().out
    assert "--ista-dir" in out and "--expert-stats-dir" in out
