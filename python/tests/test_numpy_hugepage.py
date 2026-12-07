# SPDX-License-Identifier: Apache-2.0
"""numpy's MADV_HUGEPAGE is off in tests: THP defrag=madvise compacts synchronously (CONVERT-PACK-TESTS-SLOW)."""

import os

import numpy


def test_madvise_hugepage_off():
    assert numpy._core.multiarray._get_madvise_hugepage() is False
    assert os.environ["NUMPY_MADVISE_HUGEPAGE"] == "0"  # the tests' subprocesses inherit it
