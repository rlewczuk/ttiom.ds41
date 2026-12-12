# SPDX-License-Identifier: Apache-2.0
"""Engine.cache_stats against build/ttiom --fake-backend: the cache.stats command's result."""

from ttiom.client import Engine

from .conftest import T


def test_cache_stats_reads_the_host_pool(engine_bin):
    with Engine(engine=engine_bin, fake=True) as engine:
        engine.wait_ready(T)
        assert "prompt_cache" in engine.ready_event
        stats = engine.cache_stats(timeout=T)
        assert stats["enabled"] is True
        host = stats["tiers"]["host"]
        assert type(host["used_bytes"]) is int and 0 <= host["used_bytes"] <= host["capacity_bytes"]
        # the same id again once its final is in: a command's id is never live
        assert engine.cache_stats(id="pool", timeout=T)["tiers"]["host"] == host
        assert engine.cache_stats(id="pool", timeout=T)["tiers"]["host"] == host


def test_cache_stats_with_the_prompt_cache_off(engine_bin):
    with Engine(engine=engine_bin, fake=True, sets=("prompt_cache.host.mib=0",)) as engine:
        engine.wait_ready(T)
        assert "prompt_cache" not in engine.ready_event
        stats = engine.cache_stats(timeout=T)
        assert stats["enabled"] is False and stats["tiers"]["host"]["used_bytes"] == 0
