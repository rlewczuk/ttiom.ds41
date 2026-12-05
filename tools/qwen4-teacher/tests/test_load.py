# SPDX-License-Identifier: Apache-2.0
"""The load checks on the tiny checkpoint and its broken variants."""

import importlib

import pytest
import torch

from ttiom_qwen4_teacher import load


def test_text_only_load_ignores_the_visual_and_mtp_keys(tiny):
    model = load.load_model(tiny)
    names = {n for n, _ in model.named_parameters()}
    assert not any(n.startswith(("mtp.", "model.visual.")) for n in names)
    assert "lm_head.weight" in names
    head = model.lm_head.weight
    assert torch.equal(head, load.checkpoint_tensor(tiny, "lm_head.weight"))


def test_a_missing_text_key_is_refused_naming_it(tiny_missing_key):
    checkpoint, key = tiny_missing_key
    with pytest.raises(load.LoadError, match=r"missing \[.*layers\.3\.self_attn\.o_proj\.weight"):
        load.load_model(checkpoint)


def test_a_tied_lm_head_is_refused(tiny_tied):
    with pytest.raises(load.LoadError, match="lm_head"):
        load.load_model(tiny_tied)


def test_an_lm_head_unlike_the_checkpoints_is_refused(tiny):
    model = load.load_model(tiny)
    with torch.no_grad():
        model.lm_head.weight[0, 0] += 1
    with pytest.raises(load.LoadError, match="differs from the checkpoint"):
        load.check_lm_head(model, tiny)


def test_gdn_resolves_to_the_torch_fallbacks_and_fla_is_not_importable(tiny):
    assert load.resolved_gdn_kernels() == dict.fromkeys(load.GDN_KERNELS, True)
    for package in load.GDN_PACKAGES:
        with pytest.raises(ImportError):
            importlib.import_module(package)
    load.check_gdn(load.load_model(tiny))


@pytest.mark.parametrize("package", load.GDN_PACKAGES)
def test_an_installed_gdn_package_is_refused_although_the_import_is_hidden(tiny, tmp_path, monkeypatch, package):
    model = load.load_model(tiny)
    (tmp_path / package).mkdir()
    (tmp_path / package / "__init__.py").write_text("")
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(load.LoadError, match=f"{package} is installed"):
        load.check_gdn(model)
