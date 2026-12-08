# SPDX-License-Identifier: Apache-2.0
"""checks.py's test helpers: gguf_reader closes its file when its block ends, and raised keeps no traceback, both
with the cyclic garbage collector off, so that nothing a test read stays open until a collection at a moment that
depends on allocation counts (FLAKY-CHECKPOINT-FD-COUNT)."""

import gc
import weakref

import gguf
import numpy as np
import pytest

from . import checks
from .source_files import fds_on


@pytest.fixture
def no_gc():
    was = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if was:
            gc.enable()


@pytest.fixture
def small_gguf(tmp_path):
    path = tmp_path / "small.gguf"
    w = gguf.GGUFWriter(path, "test")
    w.add_uint32("test.n", 7)
    w.add_tensor("t", np.arange(16, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def test_gguf_reader_closes_the_file_at_the_end_of_its_block(small_gguf, no_gc):
    with checks.gguf_reader(small_gguf) as r:
        assert fds_on(small_gguf.parent) == [str(small_gguf.resolve())]
        n = int(r.get_field("test.n").contents())
        values = r.tensors[0].data.copy()
    assert fds_on(small_gguf.parent) == []
    assert n == 7 and values.tolist() == list(range(16))


def test_gguf_reader_refuses_a_view_kept_past_its_block(small_gguf, no_gc):
    kept = []
    with pytest.raises(AssertionError, match=r"small\.gguf.*views"):
        with checks.gguf_reader(small_gguf) as r:
            kept.append(r.tensors[0].data)
    assert kept[0].tolist() == list(range(16)), "the mapping was closed under a live view"
    kept.clear()
    assert fds_on(small_gguf.parent) == []


def test_gguf_reader_passes_an_error_of_its_block_on(small_gguf, no_gc):
    class Boom(Exception):
        pass

    with pytest.raises(Boom):
        with checks.gguf_reader(small_gguf) as r:
            view = r.tensors[0].data  # noqa: F841 (alive when the error leaves the block)
            raise Boom
    del view
    assert fds_on(small_gguf.parent) == []


class _Held:
    pass


def test_raised_keeps_no_traceback(no_gc):
    held = _Held()
    alive = weakref.ref(held)

    def fail(obj):  # obj: held by the raising frame
        try:
            {}["x"]
        except KeyError as err:
            raise ValueError("bad pack") from err

    with checks.raised(ValueError, match="bad") as e:
        fail(held)
    del held
    assert alive() is None, "the raising frame outlives the block"
    assert isinstance(e.value, ValueError) and str(e.value) == "bad pack"
    assert e.value.__traceback__ is None and e.value.__cause__.__traceback__ is None


def test_raised_fails_like_pytest_raises():
    with pytest.raises(AssertionError, match="Regex pattern did not match"):
        with checks.raised(ValueError, match="other"):
            raise ValueError("bad pack")
    with pytest.raises(pytest.fail.Exception, match="DID NOT RAISE"):
        with checks.raised(ValueError):
            pass
    with pytest.raises(KeyError):
        with checks.raised(ValueError):
            raise KeyError("other type")


def test_raised_ends_on_a_cycle_through_cause():
    a, b = ValueError("a"), KeyError("b")
    b.__cause__ = a

    with checks.raised(ValueError) as e:
        raise a from b
    assert e.value is a and a.__traceback__ is None and b.__traceback__ is None
