# SPDX-License-Identifier: Apache-2.0
"""The Model registry ttiom.models: lookups by served name, its import isolation from ttiom.client and ttiom.eval,
and that each Model's served name is the one build/ttiom --fake-backend reports as ready.model."""

import subprocess
import sys

import pytest

from ttiom.client import Engine
from ttiom.models import MODELS, by_id, model_data

from .conftest import T


def test_only_deepseek_is_registered():
    assert MODELS == ("deepseek",)
    with pytest.raises(KeyError, match="'other_model'"):
        by_id("other_model")


def test_unknown_served_name_is_a_key_error():
    with pytest.raises(KeyError, match="'x'"):
        model_data("x")


def test_registry_imports_no_client_or_eval():
    code = (
        "import sys\n"
        "from ttiom.models import model_data\n"
        "model_data('deepseek-v4.1-flash')\n"
        "print(sorted(m for m in sys.modules if m.startswith(('ttiom.client', 'ttiom.eval'))))\n"
    )
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=T)
    assert run.returncode == 0, run.stderr
    assert run.stdout == "[]\n"


def test_served_name_is_ready_model(engine_bin):
    with Engine(engine=engine_bin, fake=True) as engine:
        served = engine.wait_ready(timeout=T)["model"]
        assert engine.close(timeout=T) == 0
    data = model_data(served)
    assert data.served_name == served
    assert type(data.encoder()).__module__ == "ttiom.deepseek.model_data"
