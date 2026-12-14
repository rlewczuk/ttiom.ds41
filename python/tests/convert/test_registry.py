# SPDX-License-Identifier: Apache-2.0
"""ttiom.convert.registry: the Model of a checkpoint (config.json's model_type) and of a manifest (its model), and
build's refusals before the Model Directory is touched: a missing or unknown model_type, a missing source directory,
and a foreign source directory flag."""

import json
import sys

import pytest

from ttiom.convert import build, cli, registry
from ttiom.convert.plan import PlanError
from ttiom.deepseek.convert.rules import RULES


@pytest.fixture
def no_env(monkeypatch):
    for name in ("TTIOM_CHECKPOINT_DIR", "TTIOM_ISTA_DIR", "TTIOM_MODEL_DIR"):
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
    assert registry.known() == [RULES]
    with pytest.raises(PlanError, match="model_type 'nope' is no known Model; known: deepseek_v41"):
        registry.by_model_type("nope")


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


def test_a_source_dir_neither_given_nor_set_is_refused_naming_flag_and_variable(tmp_path, capsys, no_env):
    checkpoint, model = _checkpoint(tmp_path, {"model_type": "deepseek_v41"}), tmp_path / "model"
    with pytest.raises(PlanError, match=r"^--ista-dir not given and \$TTIOM_ISTA_DIR not set$"):
        build.build(checkpoint, model, 1, False)
    assert cli.main(["build", "--checkpoint-dir", str(checkpoint), "--model-dir", str(model)]) == 1
    assert "ttiom-convert: error: --ista-dir not given and $TTIOM_ISTA_DIR not set" in capsys.readouterr().err
    assert not model.exists()


def test_a_foreign_source_dir_is_refused(tmp_path, capsys, no_env):
    checkpoint, model = _checkpoint(tmp_path, {"model_type": "deepseek_v41"}), tmp_path / "model"
    with pytest.raises(PlanError, match="--other-dir: not a source of the checkpoint's Model"):
        build.build(checkpoint, model, 1, False, dirs={"other": tmp_path, "ista": tmp_path})
    argv = [
        "build",
        "--checkpoint-dir",
        str(checkpoint),
        "--other-dir",
        str(tmp_path),
        "--ista-dir",
        str(tmp_path),
        "--model-dir",
        str(model),
    ]
    assert cli.main(argv) == 2
    assert not model.exists()


def test_the_cli_lists_each_models_commands_and_source_flags(capsys):
    assert [m.__name__ for m in cli.commands()] == [
        "ttiom.convert.build",
        "ttiom.deepseek.convert.host",
        "ttiom.convert.strata",
        "ttiom.convert.usage_profile",
        "ttiom.convert.verify",
    ]
    assert cli.main(["build", "--help"]) == 0
    out = capsys.readouterr().out
    assert "--ista-dir" in out and "--expert-stats-dir" not in out
