# SPDX-License-Identifier: Apache-2.0
# The path options, ttiom_add_test() and its guard, through scratch CMake projects that include the real
# cmake/ files and run under real cmake and ctest. They need no tt-metal, and most need no compiler.
import fcntl
import json
import os
import re
import shutil
import signal
import subprocess
import time
from pathlib import Path

import pytest

from ttiom import paths

TESTS = Path(__file__).parent
ROOT = TESTS.parent.parent
# ctest's line for a finished test, e.g. "1/3 Test #1: needs_model ......***Skipped   0.00 sec".
RESULT = re.compile(r"^\d+/\d+ Test +#\d+: (\S+) \.+ *(?:\*\*\*)?(\w+)", re.MULTILINE)


def clean_env(**variables):
    # No inherited TTIOM_* variable (machine.env, an outer device-run) reaches cmake, ctest or the tests.
    env = {name: value for name, value in os.environ.items() if not name.startswith("TTIOM_")}
    env.update(variables)
    return env


class Scratch:
    """A CMake project in a temporary directory, its build directory, and ctest's view of it."""

    def __init__(self, path):
        self.source = path / "src"
        self.build = path / "build"

    def configure(self, body, *args, languages="NONE", check=True):
        self.source.mkdir(parents=True, exist_ok=True)
        (self.source / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.22)\n"
            f"project(scratch LANGUAGES {languages})\n"
            f'include("{ROOT}/cmake/TtiomTest.cmake")\n'
            "enable_testing()\n" + body
        )
        result = subprocess.run(
            ["cmake", "-S", self.source, "-B", self.build, "-G", "Ninja", *args],
            env=clean_env(),
            capture_output=True,
            text=True,
        )
        if check and result.returncode != 0:
            pytest.fail(f"configure failed:\n{result.stdout}\n{result.stderr}")
        return result

    def run(self, *args, **variables):
        """Runs ctest -V with these arguments, and these variables added to the clean environment:
        ({test: status}, output)."""
        result = subprocess.run(
            ["ctest", "--test-dir", self.build, "-V", *args],
            env=clean_env(**variables),
            capture_output=True,
            text=True,
        )
        return dict(RESULT.findall(result.stdout)), result.stdout

    def registered(self):
        """{test: {property: value}}, as ctest --show-only=json-v1 lists them."""
        result = subprocess.run(
            ["ctest", "--test-dir", self.build, "--show-only=json-v1"],
            env=clean_env(),
            capture_output=True,
            text=True,
            check=True,
        )
        tests = json.loads(result.stdout)["tests"]
        return {test["name"]: {p["name"]: p["value"] for p in test.get("properties", [])} for test in tests}


@pytest.fixture
def scratch(tmp_path):
    return Scratch(tmp_path)


@pytest.mark.parametrize("factor", ["0", "abc"])
def test_a_timeout_factor_that_is_not_a_positive_integer_fails_the_configure(scratch, factor):
    result = scratch.configure("", f"-DTTIOM_TEST_TIMEOUT_FACTOR={factor}", check=False)
    assert result.returncode != 0
    assert "TTIOM_TEST_TIMEOUT_FACTOR must be a positive integer" in result.stderr


@pytest.mark.parametrize(
    ("args", "timeouts"),
    [
        (
            [],
            {"on_host": 180, "on_device": 180, "on_model": 10800, "on_long": 5400, "own": 450, "own_ram": 450},
        ),
        (
            ["-DTTIOM_TEST_TIMEOUT_FACTOR=20"],
            {"on_host": 3600, "on_device": 3600, "on_model": 216000, "on_long": 108000, "own": 9000, "own_ram": 9000},
        ),
        (
            ["-DTTIOM_TEST_TAKE_LOCKS=ON"],
            {"on_host": 180, "on_device": 1140, "on_model": 10800, "on_long": 5400, "own": 450, "own_ram": 1410},
        ),
        (
            ["-DTTIOM_TEST_TAKE_LOCKS=ON", "-DTTIOM_TEST_TIMEOUT_FACTOR=20"],
            {"on_host": 3600, "on_device": 4560, "on_model": 216000, "on_long": 108000, "own": 9000, "own_ram": 9960},
        ),
    ],
    ids=["default", "factor 20", "take locks", "take locks, factor 20"],
)
def test_the_timeout_is_the_label_default_or_its_own_times_the_factor_plus_a_lock_margin_when_taking_locks(
    scratch, args, timeouts
):
    # Taking locks, a test with locks gets 960 s more, so that its device-run, not ctest, stops it and resets.
    scratch.configure(
        "ttiom_add_test(NAME on_host COMMAND true LABEL host)\n"
        "ttiom_add_test(NAME on_device COMMAND true LABEL device)\n"
        "ttiom_add_test(NAME on_model COMMAND true LABEL model)\n"
        "ttiom_add_test(NAME on_long COMMAND true LABEL long)\n"
        "ttiom_add_test(NAME own COMMAND true LABEL host TIMEOUT 450)\n"
        "ttiom_add_test(NAME own_ram COMMAND true LABEL host TIMEOUT 450 LOCKS ram)\n",
        *args,
    )
    assert {name: properties["TIMEOUT"] for name, properties in scratch.registered().items()} == timeouts


def test_a_long_test_is_left_out_of_the_default_labels(scratch):
    scratch.configure(
        "ttiom_add_test(NAME on_host COMMAND true LABEL host)\n"
        "ttiom_add_test(NAME on_long COMMAND true LABEL long LOCKS device)\n"
    )
    assert {name: properties["LABELS"] for name, properties in scratch.registered().items()} == {
        "on_host": ["host"],
        "on_long": ["long"],
    }
    statuses, _ = scratch.run("-L", "host|device")
    assert statuses == {"on_host": "Passed"}


def test_the_exit_status_of_the_command_decides_pass_or_fail(scratch):
    scratch.configure(
        'ttiom_add_test(NAME exits_3 COMMAND sh -c "exit 3" LABEL host)\n'
        'ttiom_add_test(NAME exits_0 COMMAND sh -c "exit 0" LABEL host)\n'
    )
    statuses, _ = scratch.run()
    assert statuses == {"exits_3": "Failed", "exits_0": "Passed"}


GUARD = ROOT / "cmake" / "ttiom-test-guard.sh"
MiB = 1 << 20


def guard(*command, **variables):
    """Runs the guard on this command, with these variables added to the clean environment."""
    return subprocess.run(
        [GUARD, "--name", "t", "--timeout", "10", "--", *command],
        env=clean_env(**variables),
        capture_output=True,
        text=True,
        timeout=45,
    )


def rows(tsv):
    return [line.split("\t") for line in tsv.read_text().splitlines()]


def test_with_ttiom_test_writes_the_guard_appends_the_bytes_its_command_wrote_as_the_entry_line(disk_tmp_path):
    # Deleted files count too: write_bytes counts at dirty time, and the file is gone before writeback.
    writes, data = disk_tmp_path / "writes.tsv", disk_tmp_path / "data"
    result = guard("sh", "-c", f"head -c {2 * MiB} /dev/zero > {data}; rm {data}", TTIOM_TEST_WRITES=str(writes))
    assert result.returncode == 0, result.stderr
    [(written, name, case)] = rows(writes)
    assert (name, case) == ("t", "-")
    assert 2 * MiB <= int(written) < 3 * MiB


@pytest.mark.parametrize("where", ["TT_METAL_CACHE", "HOME"])
@pytest.mark.parametrize("lock", ["device", None], ids=["device entry", "host entry"])
def test_a_device_entry_also_gets_tt_metal_cache_and_logs_lines_with_the_files_its_run_rewrote_there(
    disk_tmp_path, lock, where
):
    # tt-metal's writes into its kernel cache (its compiles and relinks) and its generated/ logs (truncated and
    # rewritten by every device process) are counted apart, outside the temp directory (docs/TESTING_MANUAL.md § Test
    # disk writes). Its cache is $TT_METAL_CACHE/tt-metal-cache, else ~/.cache/tt-metal-cache (tt-metal's rtoptions.cpp
    # and jit_build/build.cpp); the rest of $TT_METAL_CACHE is not it. Its logs are $TT_METAL_LOGS_PATH/generated, else
    # generated/ in the working directory (rtoptions).
    writes, root = disk_tmp_path / "writes.tsv", disk_tmp_path / "root"
    env = clean_env(TTIOM_TEST_WRITES=str(writes), TTIOM_LOCKS_HELD="device")
    env.pop("TT_METAL_CACHE", None)
    env.pop("TT_METAL_LOGS_PATH", None)
    if where == "TT_METAL_CACHE":
        env["TT_METAL_CACHE"], cache = str(root), root / "tt-metal-cache"
        env["TT_METAL_LOGS_PATH"], logs = str(root / "logs"), root / "logs" / "generated"
    else:
        env["HOME"], cache = str(root), root / ".cache" / "tt-metal-cache"
        logs = disk_tmp_path / "generated"
    (cache / "kernels").mkdir(parents=True)
    (logs / "inspector").mkdir(parents=True)
    old = cache / "kernels" / "old.elf"
    old.write_bytes(b"x" * MiB)
    old_log = logs / "inspector" / "kernels.yaml"
    old_log.write_bytes(b"x" * (64 << 10))
    for path in (old, old_log):
        os.utime(path, (time.time() - 60, time.time() - 60))
    named = disk_tmp_path / "named"
    command = (
        f"head -c {2 * MiB} /dev/zero > {cache}/kernels/new.elf; head -c {MiB} /dev/zero > {root}/beside.bin; "
        f"head -c {256 << 10} /dev/zero > {logs}/inspector/programs_log.yaml; "
        f'printf "%s\\n" "${{TTIOM_TEST_TT_METAL_CACHE-none}}" "${{TTIOM_TEST_TT_METAL_LOGS-none}}" > {named}'
    )
    locks = ["--lock", lock] if lock else []
    result = subprocess.run(
        [GUARD, "--name", "t", "--timeout", "10", *locks, "--", "sh", "-c", command],
        env=env,
        cwd=disk_tmp_path,
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert result.returncode == 0, result.stderr
    lines = {case: (int(written), name) for written, name, case in rows(writes)}
    if lock:
        assert list(lines) == ["-", "(tt-metal cache)", "(tt-metal logs)"]
        assert lines["(tt-metal cache)"] == (2 * MiB, "t")
        assert lines["(tt-metal logs)"] == (256 << 10, "t")
        assert lines["-"][0] >= 3 * MiB + (256 << 10)
        # For the per-case lines (test/support/test_times.hpp).
        assert named.read_text().splitlines() == [str(cache), str(logs.resolve())]
    else:
        assert list(lines) == ["-"]
        assert named.read_text().splitlines() == ["none", "none"]


@pytest.mark.parametrize("change", ["relink in an old key", "new hash in an old key", "warm open", "new key"])
def test_a_device_entrys_tt_metal_cache_line_counts_the_files_put_into_any_directory_and_nothing_for_a_warm_open(
    disk_tmp_path, change
):
    # tt-metal writes its kernel cache only by compiling and relinking, each output renamed into place (a new <hash>, or
    # .o, .elf and .xip.elf renamed into <hash>/<risc>/), so each file it writes is in a directory whose mtime moved; a
    # warm open writes nothing. The guard counts the changed files of those directories only, in any key, with no
    # device-open signal (kernels/cq_*/ is not special). A file rewritten in place in a directory that got no new entry
    # is not counted. Each change writes over TTIOM_TEST_CACHE_WALK_MIN (64 KiB here, 1 MiB by default) outside the
    # logs, so the guard looks (see the next test).
    unit = 64 << 10  # KiB-sized files keep the case well under the 8 MiB per-test write limit
    writes, cache = disk_tmp_path / "writes.tsv", disk_tmp_path / "root" / "tt-metal-cache"
    key = cache / "K"
    relinked = key / "kernels" / "eltwise" / "h" / "trisc0" / "e.elf"
    dispatch = key / "kernels" / "cq_prefetch" / "h" / "brisc" / "x.elf"
    firmware = key / "firmware" / "brisc" / "brisc.elf"
    untouched = cache / "U" / "kernels" / "u" / "h" / "brisc" / "u.elf"
    files = (relinked, dispatch, firmware, untouched)
    for path in files:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * unit)
    hour_ago = time.time() - 3600
    for path in {p for f in files for p in (f, *f.parents) if cache in p.parents}:
        os.utime(path, (hour_ago, hour_ago))
    # A stray in-place write in a directory with no new entry, as the unfixed tt-metal rewrote <elf>.xip.elf.
    stray = f"head -c {unit} /dev/zero > {dispatch}; "
    if change == "relink in an old key":
        command = (
            f"head -c {2 * unit} /dev/zero > {relinked}.tmp; mv {relinked}.tmp {relinked}; "
            f"head -c {unit} /dev/zero > {relinked}.xip.elf.tmp; mv {relinked}.xip.elf.tmp {relinked}.xip.elf"
        )
        expected = 3 * unit
    elif change == "new hash in an old key":
        fresh = relinked.parent.parent.parent / "h2" / "trisc0"
        command = f"mkdir -p {fresh}; head -c {2 * unit} /dev/zero > {fresh}/e.elf; : > {fresh.parent}/chlkc.h"
        expected = 2 * unit
    elif change == "warm open":
        command = f"head -c {2 * unit} /dev/zero > {disk_tmp_path}/beside.bin"  # over the minimum, outside the cache
        expected = 0
    else:
        command = f"mkdir -p {cache}/N/kernels; head -c {2 * unit} /dev/zero > {cache}/N/kernels/n.elf"
        expected = 2 * unit
    env = clean_env(
        TTIOM_TEST_WRITES=str(writes),
        TTIOM_LOCKS_HELD="device",
        TT_METAL_CACHE=str(cache.parent),
        TTIOM_TEST_CACHE_WALK_MIN=str(unit),
    )
    env.pop("TT_METAL_LOGS_PATH", None)
    result = subprocess.run(
        [GUARD, "--name", "t", "--timeout", "10", "--lock", "device", "--", "sh", "-c", stray + command],
        env=env,
        cwd=disk_tmp_path,
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert result.returncode == 0, result.stderr
    [rewritten] = [int(written) for written, _, case in rows(writes) if case == "(tt-metal cache)"]
    assert rewritten == expected


def test_a_device_entry_that_wrote_at_most_1_mib_outside_tt_metals_logs_gets_a_0_cache_line_without_the_walk(
    disk_tmp_path,
):
    # The walk of the kernel cache's directories takes ~0.23 s (54,000 of them, 2026-12-10), ~10 s over the Quickcheck's
    # device entries, which write ~100-230 KiB each outside the logs when warm, while a kernel compile writes ~1 MiB
    # (test_times.hpp's per-case rule). So an entry under that does not walk: its cache line is 0 and any rewrite
    # there stays in its own bytes, the entry line (007-QWEN4-35B/QUICKCHECK-OPTIMIZE).
    writes, cache = disk_tmp_path / "writes.tsv", disk_tmp_path / "root" / "tt-metal-cache"
    logs = disk_tmp_path / "logs" / "generated"
    (cache / "K").mkdir(parents=True)
    logs.mkdir(parents=True)
    command = (
        f"head -c {64 << 10} /dev/zero > {cache}/K/new.elf; "
        f"head -c {MiB + (64 << 10)} /dev/zero > {logs}/programs_log.yaml"  # the logs do not count toward the 1 MiB
    )
    env = clean_env(TTIOM_TEST_WRITES=str(writes), TTIOM_LOCKS_HELD="device", TT_METAL_CACHE=str(cache.parent))
    env["TT_METAL_LOGS_PATH"] = str(logs.parent)
    result = subprocess.run(
        [GUARD, "--name", "t", "--timeout", "10", "--lock", "device", "--", "sh", "-c", command],
        env=env,
        cwd=disk_tmp_path,
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert result.returncode == 0, result.stderr
    lines = {case: int(written) for written, _, case in rows(writes)}
    assert lines["(tt-metal cache)"] == 0
    assert lines["(tt-metal logs)"] == MiB + (64 << 10)
    assert lines["-"] >= MiB + (128 << 10)


@pytest.mark.parametrize("measured", [False, True], ids=["exec", "writes"])
@pytest.mark.parametrize("code", [0, 3, 77])
def test_the_guard_exits_with_its_commands_status_measuring_or_not(tmp_path, measured, code):
    variables = {"TTIOM_TEST_WRITES": str(tmp_path / "writes.tsv")} if measured else {}
    assert guard("sh", "-c", f"exit {code}", **variables).returncode == code


@pytest.mark.parametrize("measured", [False, True], ids=["exec", "writes"])
@pytest.mark.parametrize("signal_name", ["KILL", "TERM", "SEGV"])
def test_a_command_killed_by_a_signal_kills_the_guard_by_it_measuring_or_not(tmp_path, measured, signal_name):
    variables = {"TTIOM_TEST_WRITES": str(tmp_path / "writes.tsv")} if measured else {}
    result = guard("sh", "-c", f"ulimit -c 0; kill -{signal_name} $$", **variables)
    assert result.returncode == -getattr(signal, f"SIG{signal_name}")
    assert not measured or len(rows(tmp_path / "writes.tsv")) == 1


@pytest.mark.parametrize("signal_name", ["TERM", "INT"])
def test_while_measuring_the_guard_passes_term_and_int_on_to_its_command(tmp_path, signal_name):
    pid = tmp_path / "pid"
    command = [GUARD, "--name", "t", "--timeout", "10", "--", "sh", "-c", f"echo $$ > {pid}; exec sleep 30"]
    with subprocess.Popen(command, env=clean_env(TTIOM_TEST_WRITES=str(tmp_path / "writes.tsv"))) as process:
        deadline = time.monotonic() + 15
        while not (pid.exists() and pid.read_text().strip()) and time.monotonic() < deadline:
            time.sleep(0.01)
        process.send_signal(getattr(signal, f"SIG{signal_name}"))
        assert process.wait(timeout=15) == -getattr(signal, f"SIG{signal_name}")
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid.read_text()), 0)
    assert len(rows(tmp_path / "writes.tsv")) == 1


@pytest.mark.parametrize(
    ("call", "message"),
    [
        pytest.param(
            "NAME t COMMAND true",
            "ttiom_add_test(t): LABEL is missing; use one of host, device, model, long",
            id="no LABEL",
        ),
        pytest.param(
            "NAME t COMMAND true LABEL gpu",
            "ttiom_add_test(t): LABEL gpu is not one of host, device, model, long",
            id="LABEL gpu",
        ),
        pytest.param(
            "NAME t COMMAND true LABEL host LOCKS disk",
            "ttiom_add_test(t): LOCKS disk is not one of device, ram",
            id="LOCKS disk",
        ),
        pytest.param(
            "NAME t COMMAND true LABEL host NEEDS TTIOM_FOO",
            "ttiom_add_test(t): NEEDS TTIOM_FOO is not one of TTIOM_MODEL_DIR, TTIOM_DATA_DIR,",
            id="NEEDS TTIOM_FOO",
        ),
        pytest.param(
            "NAME t COMMAND true LABEL host TIMEOUT 1.5",
            "ttiom_add_test(t): TIMEOUT 1.5 is not a positive integer",
            id="TIMEOUT 1.5",
        ),
        pytest.param(
            "NAME t COMMAND true LABEL host TIMEOUT",
            "ttiom_add_test(t): TIMEOUT has no value",
            id="TIMEOUT without a value",
        ),
        pytest.param(
            "NAME t COMMAND true LABEL host OUTPUT out", "ttiom_add_test(t): OUTPUT needs INPUTS", id="OUTPUT alone"
        ),
        pytest.param(
            "NAME t COMMAND true LABEL host INPUTS in", "ttiom_add_test(t): INPUTS needs OUTPUT", id="INPUTS alone"
        ),
        pytest.param("COMMAND true LABEL host", "ttiom_add_test(): NAME is missing", id="no NAME"),
        pytest.param("NAME t LABEL host", "ttiom_add_test(t): COMMAND is missing", id="no COMMAND"),
        pytest.param(
            "t COMMAND true LABEL host",
            "ttiom_add_test(): unexpected arguments: t",
            id="unexpected argument",
        ),
    ],
)
def test_a_bad_argument_fails_the_configure_naming_it(scratch, call, message):
    result = scratch.configure(f"ttiom_add_test({call})\n", check=False)
    assert result.returncode != 0
    # cmake wraps long messages.
    assert message in " ".join(result.stderr.split())


class Generator:
    """A ttiom_add_test() with OUTPUT: it copies in/input.txt into the directory its argument names (out/, which the
    guard replaces by a new cache entry) and counts its runs in runs.log. The cache is $TTIOM_TMP_DIR/ttiom-cache."""

    def __init__(self, scratch, tmp_path, fails=False, out="out"):
        self.scratch, self.input, self.out, self.runs = (
            scratch,
            tmp_path / "in",
            scratch.build / out,
            tmp_path / "runs.log",
        )
        self.cache = tmp_path / "base" / "ttiom-cache"
        self.input.mkdir(exist_ok=True)
        if not (self.input / "input.txt").exists():
            (self.input / "input.txt").write_text("one")
        script = tmp_path / "generate.sh"
        script.write_text(
            f'#!/bin/sh\necho run >> {self.runs}\nmkdir -p "$1"\ncp {self.input}/input.txt "$1"/\n'
            + ("exit 3\n" if fails else "")
        )
        script.chmod(0o755)
        scratch.configure(
            f"ttiom_add_test(NAME gen COMMAND {script} {self.out} LABEL host OUTPUT {self.out}"
            f" INPUTS {self.input} {script})\n"
        )

    def run(self, **variables):
        statuses, output = self.scratch.run(TTIOM_TMP_DIR=str(self.cache.parent), **variables)
        return statuses["gen"], output

    def count(self):
        return len(self.runs.read_text().split()) if self.runs.exists() else 0

    def entries(self):
        return sorted(p for p in self.cache.glob("gen-*") if p.suffix != ".used") if self.cache.exists() else []


def test_an_output_test_runs_once_while_its_inputs_stay_the_same_into_a_read_only_cache_entry(scratch, tmp_path):
    generator = Generator(scratch, tmp_path)
    assert generator.run()[0] == "Passed"
    status, output = generator.run()
    assert (status, generator.count()) == ("Passed", 1), output
    assert "is up to date" in output
    [entry] = generator.entries()
    assert generator.out.is_symlink() and generator.out.resolve() == entry
    assert (generator.out / "input.txt").read_text() == "one"
    assert not os.access(entry / "input.txt", os.W_OK)


def test_another_build_tree_with_the_same_inputs_shares_the_entry(scratch, tmp_path):
    first = Generator(scratch, tmp_path)
    first.run()
    second = Generator(Scratch(tmp_path / "two"), tmp_path, out="out-two")
    status, output = second.run()
    assert (status, second.count()) == ("Passed", 1), output
    assert second.out.resolve() == first.out.resolve()


@pytest.mark.parametrize("change", ["input", "pycache", "link removed", "entry evicted"])
def test_an_output_test_runs_again_when_an_input_changes_or_its_entry_is_gone(scratch, tmp_path, change):
    generator = Generator(scratch, tmp_path)
    generator.run()
    if change == "input":
        (generator.input / "input.txt").write_text("two")
    elif change == "pycache":  # left out of the key: a run of the generator's Python writes it
        (generator.input / "__pycache__").mkdir()
        (generator.input / "__pycache__" / "x.pyc").write_bytes(b"x")
    elif change == "link removed":  # the entry is still there: linked again, not written again
        generator.out.unlink()
    else:
        shutil.rmtree(generator.entries()[0])
    assert generator.run()[0] == "Passed"
    assert generator.count() == (2 if change in ("input", "entry evicted") else 1)
    assert (generator.out / "input.txt").read_text() == ("two" if change == "input" else "one")


def test_a_new_entry_evicts_the_names_entries_unused_for_a_day(scratch, tmp_path):
    generator = Generator(scratch, tmp_path)
    generator.run()
    [old] = generator.entries()
    day = time.time() - 24 * 3600 - 60
    os.utime(f"{old}.used", (day, day))
    (generator.input / "input.txt").write_text("two")
    generator.run()
    [new] = generator.entries()
    assert new != old and not Path(f"{old}.used").exists()


def test_an_output_test_whose_entry_cannot_be_put_in_place_fails_instead_of_linking_to_nothing(scratch, tmp_path):
    # Only another checkout's entry, renamed into place first, lets the guard drop its own; anything else in the way
    # (here a file) fails the test.
    generator = Generator(scratch, tmp_path)
    generator.run()
    [entry] = generator.entries()
    shutil.rmtree(entry)
    entry.write_text("not a directory")
    status, output = generator.run()
    assert status == "Failed", output
    assert "could not be put in place" in output


def test_where_flock_refuses_the_cache_lock_an_output_test_still_writes_and_then_reuses_its_entry(scratch, tmp_path):
    # As cached_dir does (python/tests/conftest.py): e.g. NFS, where an exclusive flock through a read-only fd fails.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "flock").write_text("#!/bin/sh\necho 'flock: Bad file descriptor' >&2\nexit 1\n")
    (bin_dir / "flock").chmod(0o755)
    generator = Generator(scratch, tmp_path)
    path = f"{bin_dir}:{os.environ['PATH']}"
    assert generator.run(PATH=path)[0] == "Passed"
    status, output = generator.run(PATH=path)
    assert (status, generator.count()) == ("Passed", 1), output
    assert "Bad file descriptor" not in output


def test_a_failing_output_test_leaves_no_entry_and_runs_again(scratch, tmp_path):
    generator = Generator(scratch, tmp_path, fails=True)
    assert generator.run()[0] == "Failed"
    assert generator.entries() == [] and not generator.out.exists()
    assert generator.run()[0] == "Failed"
    assert generator.count() == 2
    assert [p.name for p in generator.cache.iterdir()] == []


def test_an_output_test_that_runs_writes_its_entry_line_and_a_generated_line_and_a_zero_line_when_up_to_date(
    scratch, tmp_path
):
    generator = Generator(scratch, tmp_path)
    writes = tmp_path / "writes.tsv"
    generator.run(TTIOM_TEST_WRITES=str(writes))
    [(entry, name, case), (generated, name2, case2)] = rows(writes)
    assert (name, case, name2, case2) == ("gen", "-", "gen", "(generated)") and entry == generated
    writes.unlink()
    generator.run(TTIOM_TEST_WRITES=str(writes))
    assert rows(writes) == [["0", "gen", "-"]]


SHOW_MODEL_DIR = "ttiom_add_test(NAME show COMMAND printenv TTIOM_MODEL_DIR LABEL host)\n"


def test_a_test_sees_a_path_option_from_ctest_environment_while_the_cache_is_empty(scratch):
    scratch.configure(SHOW_MODEL_DIR)
    statuses, output = scratch.run(TTIOM_MODEL_DIR="/tmp/from-env")
    assert statuses == {"show": "Passed"}
    assert "1: /tmp/from-env\n" in output


def test_the_cache_value_of_a_path_option_wins_over_ctest_environment(scratch):
    scratch.configure(SHOW_MODEL_DIR, "-DTTIOM_MODEL_DIR=/tmp/from-cache")
    statuses, output = scratch.run(TTIOM_MODEL_DIR="/tmp/from-env")
    assert statuses == {"show": "Passed"}
    assert "1: /tmp/from-cache\n" in output
    assert "1: /tmp/from-env\n" not in output


NEEDS_MODEL_DIR = "ttiom_add_test(NAME needs_model COMMAND true LABEL host NEEDS TTIOM_MODEL_DIR)\n"


@pytest.mark.parametrize("environment", [{}, {"TTIOM_MODEL_DIR": ""}], ids=["unset", "empty"])
def test_a_test_whose_needs_option_is_empty_is_skipped_naming_it(scratch, environment):
    scratch.configure(NEEDS_MODEL_DIR)
    statuses, output = scratch.run(**environment)
    assert statuses == {"needs_model": "Skipped"}
    assert "SKIP: needs_model needs TTIOM_MODEL_DIR\n" in output


def test_a_test_whose_needs_option_is_set_runs(scratch):
    scratch.configure(NEEDS_MODEL_DIR)
    statuses, _ = scratch.run(TTIOM_MODEL_DIR="/tmp/model")
    assert statuses == {"needs_model": "Passed"}


@pytest.mark.parametrize(
    ("call", "lock"),
    [
        ("ttiom_add_test(NAME t COMMAND true LABEL host LOCKS ram)", "ram"),
        ("ttiom_add_test(NAME t COMMAND true LABEL device)", "device"),
    ],
    ids=["LOCKS ram", "LABEL device"],
)
def test_a_test_whose_lock_is_not_held_is_skipped_naming_device_run(scratch, call, lock):
    scratch.configure(call + "\n")
    statuses, output = scratch.run()
    assert statuses == {"t": "Skipped"}
    assert f"SKIP: t needs the {lock} lock; run it through scripts/device-run --{lock}\n" in output


@pytest.mark.parametrize(
    ("call", "held"),
    [
        ("ttiom_add_test(NAME t COMMAND true LABEL host LOCKS ram)", "ram"),
        ("ttiom_add_test(NAME t COMMAND true LABEL host LOCKS ram)", " ram , device "),
        ("ttiom_add_test(NAME t COMMAND true LABEL device)", "device"),
        ("ttiom_add_test(NAME t COMMAND true LABEL device LOCKS ram device)", "device,,ram,"),
    ],
)
def test_a_test_whose_locks_are_held_runs(scratch, call, held):
    scratch.configure(call + "\n")
    statuses, _ = scratch.run(TTIOM_LOCKS_HELD=held)
    assert statuses == {"t": "Passed"}


# Configured with TTIOM_TEST_TAKE_LOCKS=ON, the guard takes a test's own locks through scripts/device-run.


class Locks:
    """A scratch machine.env for device-run: a lock directory, and a fake reset that logs to tmp/resets."""

    def __init__(self, tmp):
        tmp.mkdir()
        self.dir = tmp / "locks"
        self.resets = tmp / "resets"
        reset = tmp / "reset"
        reset.write_text(f"#!/bin/sh\necho reset >> {self.resets}\n")
        reset.chmod(0o755)
        self.env_file = tmp / "machine.env"
        self.env_file.write_text(f"TTIOM_LOCK_DIR={self.dir}\nTTIOM_DEVICE_RESET={reset}\n")

    TAKE = "-DTTIOM_TEST_TAKE_LOCKS=ON"

    def env(self, **variables):
        """ctest's variables for device-run on this machine."""
        return {"TTIOM_ENV": str(self.env_file), **variables}

    def reset_count(self):
        return len(self.resets.read_text().split()) if self.resets.exists() else 0


@pytest.fixture
def locks(tmp_path):
    return Locks(tmp_path / "machine")


SHOW_HELD = r'COMMAND sh -c "echo held=\${TTIOM_LOCKS_HELD-unset}"'


@pytest.mark.parametrize(
    ("call", "held"),
    [
        (f"NAME t {SHOW_HELD} LABEL host LOCKS ram", "ram"),
        (f"NAME t {SHOW_HELD} LABEL device", "device"),
        (f"NAME t {SHOW_HELD} LABEL model LOCKS ram device", "device,ram"),
        (f"NAME t {SHOW_HELD} LABEL host", "unset"),
    ],
    ids=["LOCKS ram", "LABEL device", "both", "no locks"],
)
def test_take_locks_runs_a_test_under_exactly_its_own_locks(scratch, locks, call, held):
    scratch.configure(f"ttiom_add_test({call})\n", Locks.TAKE)
    statuses, output = scratch.run(**locks.env())
    assert statuses == {"t": "Passed"}, output
    assert f"1: held={held}\n" in output
    assert ("device-run:" in output) == (held != "unset")


def test_take_locks_while_measuring_writes_gives_one_entry_line_per_test(scratch, locks, tmp_path):
    # The guard that device-run runs measures; the outer one, which execs device-run, does not.
    scratch.configure(f"ttiom_add_test(NAME t {SHOW_HELD} LABEL host LOCKS ram)\n", Locks.TAKE)
    writes = tmp_path / "writes.tsv"
    statuses, output = scratch.run(**locks.env(TTIOM_TEST_WRITES=str(writes)))
    assert statuses == {"t": "Passed"}, output
    assert "1: held=ram\n" in output
    assert [(name, case) for _, name, case in rows(writes)] == [("t", "-")]


def test_take_locks_resets_the_device_after_a_failing_device_test_only(scratch, locks):
    scratch.configure(
        'ttiom_add_test(NAME device_fails COMMAND sh -c "exit 3" LABEL device)\n'
        "ttiom_add_test(NAME device_passes COMMAND true LABEL device)\n"
        'ttiom_add_test(NAME ram_fails COMMAND sh -c "exit 3" LABEL host LOCKS ram)\n',
        Locks.TAKE,
    )
    statuses, output = scratch.run(**locks.env())
    assert statuses == {"device_fails": "Failed", "device_passes": "Passed", "ram_fails": "Failed"}, output
    assert locks.reset_count() == 1


def test_take_locks_stops_a_test_at_its_own_timeout_through_device_run(scratch, locks):
    scratch.configure("ttiom_add_test(NAME t COMMAND sleep 60 LABEL host TIMEOUT 1 LOCKS ram)\n", Locks.TAKE)
    statuses, output = scratch.run(**locks.env())
    assert statuses == {"t": "Failed"}, output
    assert "device-run: timeout after 1 s; stopping the job" in output


def test_take_locks_fails_a_test_whose_lock_stays_busy_instead_of_skipping_it(scratch, locks):
    scratch.configure("ttiom_add_test(NAME t COMMAND true LABEL host LOCKS ram)\n", Locks.TAKE)
    locks.dir.mkdir()
    with open(locks.dir / "ram.lock", "a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        statuses, output = scratch.run(**locks.env(TTIOM_TEST_LOCK_WAIT="1"))
    assert statuses == {"t": "Failed"}, output
    assert "device-run: ram.lock busy for 1 s; job not run" in output


@pytest.mark.parametrize("args", [[], ["-DTTIOM_TEST_TAKE_LOCKS=OFF"]], ids=["unset", "OFF"])
def test_without_take_locks_a_test_whose_lock_is_not_held_is_still_skipped(scratch, locks, args):
    # Set in the environment it takes no lock either: a build without the option has no TIMEOUT margin.
    scratch.configure("ttiom_add_test(NAME t COMMAND true LABEL device)\n", *args)
    statuses, output = scratch.run(**locks.env(TTIOM_TEST_TAKE_LOCKS="1"))
    assert statuses == {"t": "Skipped"}, output
    assert "device-run:" not in output


# A device entry that fails leaves $TTIOM_LOCK_DIR/device.suspect; the next device entry of the job probes the
# device (--probe, ttiom_device_probe) and resets it when the probe fails, so one hang costs only its own entry.


class Suspect:
    """A lock directory, a fake probe (exit $PROBE_EXIT, default 0) and a fake reset (exit $RESET_EXIT), both logging
    to tmp/calls."""

    def __init__(self, tmp):
        tmp.mkdir()
        self.dir = tmp / "locks"
        self.dir.mkdir()
        self.marker = self.dir / "device.suspect"
        self.calls = tmp / "calls"
        self.tt_metal = tmp / "tt-metal"
        self.probe = tmp / "probe"
        self.probe.write_text(
            f'#!/bin/sh\necho probe >> {self.calls}\necho "UMD noise" >&2\n'
            'if [ "${PROBE_EXIT:-0}" = 0 ]; then echo healthy; else echo "hung: NOC0"; fi\nexit ${PROBE_EXIT:-0}\n'
        )
        self.reset = tmp / "reset"
        self.reset.write_text(f"#!/bin/sh\necho reset >> {self.calls}\nexit ${{RESET_EXIT:-0}}\n")
        for script in (self.probe, self.reset):
            script.chmod(0o755)

    def env(self, **variables):
        return {
            "TTIOM_LOCKS_HELD": "device",
            "TTIOM_LOCK_DIR": str(self.dir),
            "TTIOM_DEVICE_RESET": str(self.reset),
            # A device entry writing over 1 MiB walks tt-metal's cache: a private empty one, not the machine's.
            "TT_METAL_CACHE": str(self.tt_metal),
            "TT_METAL_LOGS_PATH": str(self.tt_metal),
            **variables,
        }

    def run(self, *command, name="t", lock="device", probe=True, timeout=60, **variables):
        # timeout=60: the guard's rerun gate counts whole seconds, so a short one could cut a quick rerun off.
        args = [GUARD, "--name", name, "--timeout", str(timeout)]
        args += ["--lock", lock] if lock else []
        args += ["--probe", str(self.probe)] if probe else []
        return subprocess.run(
            [*args, "--", *command],
            env=clean_env(**self.env(**variables)),
            capture_output=True,
            text=True,
            timeout=45,
        )

    def log(self):
        return self.calls.read_text().split() if self.calls.exists() else []


@pytest.fixture
def suspect(tmp_path):
    return Suspect(tmp_path / "suspect")


@pytest.mark.parametrize("measured", [False, True], ids=["exec", "writes"])
@pytest.mark.parametrize(("code", "left"), [(0, False), (77, False), (3, True), (-9, True)])
def test_a_device_entry_that_fails_leaves_the_suspect_marker_naming_it_and_one_that_passes_or_skips_does_not(
    suspect, tmp_path, measured, code, left
):
    variables = {"TTIOM_TEST_WRITES": str(tmp_path / "writes.tsv")} if measured else {}
    command = "ulimit -c 0; kill -KILL $$" if code < 0 else f"exit {code}"
    result = suspect.run("sh", "-c", command, name="entry", **variables)
    assert result.returncode == code
    assert suspect.marker.exists() == left
    if left:
        assert suspect.marker.read_text().split("\t")[0] == "entry"
    # A failed entry probes the device at once (healthy here: no reset, no rerun).
    assert suspect.log() == (["probe"] if left else [])


@pytest.mark.parametrize("measured", [False, True], ids=["exec", "writes"])
def test_a_device_entry_after_a_marker_probes_and_runs_without_a_reset_when_the_probe_passes(
    suspect, tmp_path, measured
):
    variables = {"TTIOM_TEST_WRITES": str(tmp_path / "writes.tsv")} if measured else {}
    events = tmp_path / "events"
    suspect.marker.write_text("before\t/checkout\n")
    result = suspect.run("sh", "-c", f"echo ran >> {suspect.calls}", TTIOM_DEVICE_EVENTS=str(events), **variables)
    assert result.returncode == 0, result.stderr
    assert suspect.log() == ["probe", "ran"]
    assert not suspect.marker.exists()
    assert not events.exists()


@pytest.mark.parametrize(
    ("probe_exit", "found"), [(1, "hung: NOC0"), (2, "hung: NOC0"), (124, "probe timed out after 30 s")]
)
def test_a_device_entry_after_a_marker_resets_when_the_probe_fails_then_runs_and_records_the_event(
    suspect, tmp_path, probe_exit, found
):
    # The marker names the entry and its working directory, given only when it is not this entry's.
    events = tmp_path / "events"
    suspect.marker.write_text(f"before\t{os.getcwd()}\n")
    result = suspect.run(
        "sh",
        "-c",
        f"test -e {suspect.marker} && echo ran >> {suspect.calls}",
        name="after",
        PROBE_EXIT=str(probe_exit),
        TTIOM_DEVICE_EVENTS=str(events),
    )
    assert result.returncode == 0, result.stderr
    # The entry runs under its own marker, which it removes when it passes.
    assert suspect.log() == ["probe", "reset", "ran"]
    assert not suspect.marker.exists()
    line = re.compile(rf"^ttiom-test-guard: after: device hung after before \({re.escape(found)}\); reset in \d+ s$")
    assert line.match(events.read_text()), events.read_text()
    assert any(line.match(x) for x in result.stderr.splitlines()), result.stderr


def test_a_reset_that_fails_fails_the_entry_with_70_without_running_it_and_keeps_the_marker(suspect, tmp_path):
    events = tmp_path / "events"
    suspect.marker.write_text("before\t/checkout\n")
    result = suspect.run(
        "sh", "-c", f"echo ran >> {suspect.calls}", PROBE_EXIT="1", RESET_EXIT="3", TTIOM_DEVICE_EVENTS=str(events)
    )
    assert result.returncode == 70
    assert suspect.log() == ["probe", "reset"]
    assert suspect.marker.exists()
    assert "device hung after before in /checkout (hung: NOC0); reset failed" in events.read_text()


@pytest.mark.parametrize(
    "case", ["host entry", "no --probe", "no TTIOM_LOCK_DIR", "lock not held"], ids=lambda case: case
)
def test_without_a_device_lock_a_probe_or_a_lock_directory_the_guard_ignores_and_writes_no_marker(suspect, case):
    suspect.marker.write_text("before\t/checkout\n")
    variables = {}
    if case == "no TTIOM_LOCK_DIR":
        variables["TTIOM_LOCK_DIR"] = ""
    if case == "lock not held":
        variables["TTIOM_LOCKS_HELD"] = ""
    result = suspect.run(
        "sh",
        "-c",
        "exit 3",
        lock=None if case == "host entry" else "device",
        probe=case != "no --probe",
        PROBE_EXIT="1",
        **variables,
    )
    assert result.returncode == (77 if case == "lock not held" else 3)
    assert suspect.log() == []
    assert suspect.marker.read_text() == "before\t/checkout\n"


def test_no_marker_means_no_probe(suspect):
    result = suspect.run("true", PROBE_EXIT="1")
    assert result.returncode == 0
    assert suspect.log() == []
    assert not suspect.marker.exists()


def test_a_device_entrys_write_line_leaves_out_the_probe_and_the_reset(suspect, tmp_path, disk_tmp_path):
    writes, junk = disk_tmp_path / "writes.tsv", disk_tmp_path / "junk"
    suspect.reset.write_text(f"#!/bin/sh\nhead -c {4 * MiB} /dev/zero > {junk}; rm {junk}\n")
    suspect.marker.write_text("before\t/checkout\n")
    result = suspect.run("true", PROBE_EXIT="1", TTIOM_TEST_WRITES=str(writes))
    assert result.returncode == 0, result.stderr
    [written] = [int(bytes_) for bytes_, name, case in rows(writes) if case == "-"]
    assert written < MiB


# A device entry that fails probes the device at once; when it is hung, the guard resets it and runs the entry once
# more, and the rerun's status is the entry's (the board/UMD can hang at a tt-metal open).


def flaky(suspect, fails=1, code=3, sleep=0):
    """A command that logs "ran" and fails with `code` on its first `fails` runs (after `sleep` s), then passes."""
    count = suspect.calls.parent / "count"
    return [
        "sh",
        "-c",
        f"n=$(($(cat {count} 2>/dev/null || echo 0) + 1)); echo $n > {count}; echo ran >> {suspect.calls}; "
        f"sleep {sleep}; [ $n -gt {fails} ] || "
        f"{{ if [ {code} -lt 0 ]; then ulimit -c 0; kill -KILL $$; fi; exit {code}; }}",
    ]


def rerun_event(name, outcome):
    return re.compile(rf"^ttiom-test-guard: {name}: device hung in {name} \(hung: NOC0\); reset in \d+ s, {outcome}$")


@pytest.mark.parametrize("measured", [False, True], ids=["exec", "writes"])
@pytest.mark.parametrize("code", [3, -9], ids=["exit 3", "killed"])
def test_a_device_entry_that_fails_on_a_hung_device_resets_it_and_reruns_once_taking_the_reruns_status(
    suspect, tmp_path, measured, code
):
    variables = {"TTIOM_TEST_WRITES": str(tmp_path / "writes.tsv")} if measured else {}
    events = tmp_path / "events"
    result = suspect.run(*flaky(suspect, code=code), PROBE_EXIT="1", TTIOM_DEVICE_EVENTS=str(events), **variables)
    assert result.returncode == 0, result.stderr
    assert suspect.log() == ["ran", "probe", "reset", "ran"]
    assert not suspect.marker.exists()
    assert rerun_event("t", "reran: passed").match(events.read_text()), events.read_text()
    assert any(rerun_event("t", "reran: passed").match(x) for x in result.stderr.splitlines()), result.stderr


def test_a_rerun_that_fails_too_fails_the_entry_with_its_status_and_keeps_the_marker(suspect, tmp_path):
    events = tmp_path / "events"
    result = suspect.run(*flaky(suspect, fails=2), PROBE_EXIT="1", TTIOM_DEVICE_EVENTS=str(events))
    assert result.returncode == 3
    assert suspect.log() == ["ran", "probe", "reset", "ran"]
    assert suspect.marker.exists()
    assert rerun_event("t", re.escape("reran: failed (exit 3)")).match(events.read_text()), events.read_text()


def test_a_device_entry_that_fails_on_a_healthy_device_fails_without_a_reset_or_a_rerun(suspect, tmp_path):
    events = tmp_path / "events"
    result = suspect.run(*flaky(suspect), TTIOM_DEVICE_EVENTS=str(events))
    assert result.returncode == 3
    assert suspect.log() == ["ran", "probe"]
    assert suspect.marker.exists()
    assert not events.exists()


def test_a_reset_that_fails_after_a_failed_entry_keeps_its_status_and_the_marker_without_a_rerun(suspect, tmp_path):
    events = tmp_path / "events"
    result = suspect.run(*flaky(suspect), PROBE_EXIT="1", RESET_EXIT="1", TTIOM_DEVICE_EVENTS=str(events))
    assert result.returncode == 3
    assert suspect.log() == ["ran", "probe", "reset"]
    assert suspect.marker.exists()
    assert re.match(r"^ttiom-test-guard: t: device hung in t \(hung: NOC0\); reset failed \(.*\)$", events.read_text())


def test_an_entry_that_began_with_a_reset_and_fails_is_not_probed_or_rerun(suspect, tmp_path):
    suspect.marker.write_text("before\t/checkout\n")
    result = suspect.run(*flaky(suspect), PROBE_EXIT="1")
    assert result.returncode == 3
    assert suspect.log() == ["probe", "reset", "ran"]
    assert suspect.marker.read_text().split("\t")[0] == "t"


def test_an_entry_without_time_left_for_a_rerun_within_its_timeout_is_not_rerun(suspect, tmp_path):
    # --timeout 10: a first run of 2 s ends at ~2 s, and ~2 + 2 + 10 > 10.
    events = tmp_path / "events"
    result = suspect.run(*flaky(suspect, sleep=2), timeout=10, PROBE_EXIT="1", TTIOM_DEVICE_EVENTS=str(events))
    assert result.returncode == 3
    assert suspect.log() == ["ran", "probe", "reset"]
    assert suspect.marker.exists()
    assert rerun_event("t", "no time left to rerun").match(events.read_text()), events.read_text()


def test_a_term_sent_to_the_guard_stops_the_entry_without_a_probe_or_a_rerun(suspect, tmp_path):
    pid = tmp_path / "pid"
    command = [GUARD, "--name", "t", "--timeout", "10", "--lock", "device", "--probe", str(suspect.probe), "--"]
    command += ["sh", "-c", f"echo $$ > {pid}; exec sleep 30"]
    with subprocess.Popen(command, env=clean_env(**suspect.env(PROBE_EXIT="1"))) as process:
        deadline = time.monotonic() + 15
        while not (pid.exists() and pid.read_text().strip()) and time.monotonic() < deadline:
            time.sleep(0.01)
        process.send_signal(signal.SIGTERM)
        assert process.wait(timeout=15) == -signal.SIGTERM
    assert suspect.log() == []
    assert suspect.marker.exists()


def test_a_term_sent_to_the_guard_during_the_reset_keeps_the_first_runs_status_without_a_rerun(suspect, tmp_path):
    # The guard's trap runs only once the reset ends, so the stop must be checked again before the rerun.
    events = tmp_path / "events"
    suspect.reset.write_text(f"#!/bin/sh\necho reset >> {suspect.calls}\nsleep 2\n")
    command = [GUARD, "--name", "t", "--timeout", "60", "--lock", "device", "--probe", str(suspect.probe), "--"]
    command += flaky(suspect)
    env = clean_env(**suspect.env(PROBE_EXIT="1", TTIOM_DEVICE_EVENTS=str(events)))
    with subprocess.Popen(command, env=env) as process:
        deadline = time.monotonic() + 15
        while "reset" not in suspect.log() and time.monotonic() < deadline:
            time.sleep(0.01)
        process.send_signal(signal.SIGTERM)
        assert process.wait(timeout=15) == 3
    assert suspect.log() == ["ran", "probe", "reset"]
    assert suspect.marker.exists()
    assert rerun_event("t", "stopped, not rerun").match(events.read_text()), events.read_text()


def test_a_rerun_entrys_write_line_counts_both_runs_and_leaves_out_the_probe_and_the_reset(
    suspect, tmp_path, disk_tmp_path
):
    writes, junk, count = disk_tmp_path / "writes.tsv", disk_tmp_path / "junk", disk_tmp_path / "count"
    suspect.reset.write_text(f"#!/bin/sh\nhead -c {4 * MiB} /dev/zero > {junk}; rm {junk}\n")
    command = (
        f"n=$(($(cat {count} 2>/dev/null || echo 0) + 1)); echo $n > {count}; "
        f"head -c {MiB} /dev/zero > {junk}.$n; rm {junk}.$n; [ $n -gt 1 ]"
    )
    result = suspect.run("sh", "-c", command, PROBE_EXIT="1", TTIOM_TEST_WRITES=str(writes))
    assert result.returncode == 0, result.stderr
    [written] = [int(bytes_) for bytes_, name, case in rows(writes) if case == "-"]
    assert 2 * MiB <= written < 3 * MiB
    # The walk ran (over 1 MiB), on Suspect's private empty cache.
    assert [bytes_ for bytes_, name, case in rows(writes) if case == "(tt-metal cache)"] == ["0"]


# A device entry of a job gets a deadline on its device opens (TTIOM_DEVICE_OPEN_TIMEOUT, src/device_open.hpp): an open
# that does not return in time (the board/UMD hang at a tt-metal open, which can wait longer than the entry's timeout)
# creates TTIOM_DEVICE_OPEN_HUNG and exits 124, and the guard counts the device as hung whatever the probe says.


def hung_open(suspect, fails=1, sleep=0):
    """A command that logs "ran" and, on its first `fails` runs, waits `sleep` s (a number or a shell word)
    and does what a hung open does."""
    count = suspect.calls.parent / "count"
    return [
        "sh",
        "-c",
        f"n=$(($(cat {count} 2>/dev/null || echo 0) + 1)); echo $n > {count}; echo ran >> {suspect.calls}; "
        f'[ $n -gt {fails} ] || {{ sleep {sleep}; touch "$TTIOM_DEVICE_OPEN_HUNG"; exit 124; }}',
    ]


def open_event(name, seconds, probe, outcome):
    return re.compile(
        rf"^ttiom-test-guard: {name}: device hung in {name} \(open did not return in {seconds} s; probe: {probe}\); "
        rf"{outcome}$"
    )


@pytest.mark.parametrize(
    ("timeout", "variable", "expected"),
    [(180, None, "60"), (60, None, "20"), (2, None, "1"), (180, "7", "7"), (180, "", "60")],
)
def test_a_device_entry_of_a_job_gets_an_open_deadline_and_the_hung_file_and_the_environments_deadline_wins(
    suspect, tmp_path, timeout, variable, expected
):
    seen = tmp_path / "seen"
    variables = {} if variable is None else {"TTIOM_DEVICE_OPEN_TIMEOUT": variable}
    command = f'echo "$TTIOM_DEVICE_OPEN_TIMEOUT $TTIOM_DEVICE_OPEN_HUNG" > {seen}'
    result = suspect.run("sh", "-c", command, timeout=timeout, **variables)
    assert result.returncode == 0, result.stderr
    assert seen.read_text().split() == [expected, str(suspect.dir / "device.open-hung")]


@pytest.mark.parametrize("case", ["host entry", "no --probe", "no TTIOM_LOCK_DIR"], ids=lambda case: case)
def test_an_entry_outside_the_suspect_path_gets_no_open_deadline(suspect, tmp_path, case):
    # The --take-locks path drops --probe, so it is the "no --probe" case.
    seen = tmp_path / "seen"
    result = suspect.run(
        "sh",
        "-c",
        f'echo "${{TTIOM_DEVICE_OPEN_TIMEOUT-unset}} ${{TTIOM_DEVICE_OPEN_HUNG-unset}}" > {seen}',
        lock=None if case == "host entry" else "device",
        probe=case != "no --probe",
        **({"TTIOM_LOCK_DIR": ""} if case == "no TTIOM_LOCK_DIR" else {}),
    )
    assert result.returncode == 0, result.stderr
    assert seen.read_text().split() == ["unset", "unset"]


@pytest.mark.parametrize("measured", [False, True], ids=["exec", "writes"])
def test_an_entry_whose_open_hung_resets_and_reruns_even_when_the_probe_finds_the_device_healthy(
    suspect, tmp_path, measured
):
    variables = {"TTIOM_TEST_WRITES": str(tmp_path / "writes.tsv")} if measured else {}
    events = tmp_path / "events"
    result = suspect.run(
        *hung_open(suspect), TTIOM_DEVICE_OPEN_TIMEOUT="5", TTIOM_DEVICE_EVENTS=str(events), **variables
    )
    assert result.returncode == 0, result.stderr
    assert suspect.log() == ["ran", "probe", "reset", "ran"]
    assert not suspect.marker.exists()
    assert not (suspect.dir / "device.open-hung").exists()
    event = open_event("t", 5, "healthy", r"reset in \d+ s, reran: passed")
    assert event.match(events.read_text()), events.read_text()
    assert any(event.match(x) for x in result.stderr.splitlines()), result.stderr


def test_an_entry_whose_open_hangs_on_the_rerun_too_fails_with_124_and_keeps_the_marker(suspect, tmp_path):
    events = tmp_path / "events"
    result = suspect.run(*hung_open(suspect, fails=2), TTIOM_DEVICE_EVENTS=str(events))
    assert result.returncode == 124
    assert suspect.log() == ["ran", "probe", "reset", "ran"]
    assert suspect.marker.exists()
    assert not (suspect.dir / "device.open-hung").exists()
    event = open_event("t", 20, "healthy", re.escape("reset in ") + r"\d+ s, " + re.escape("reran: failed (exit 124)"))
    assert event.match(events.read_text()), events.read_text()


def test_an_entry_whose_open_hung_after_a_failed_reset_keeps_its_status_without_a_rerun(suspect, tmp_path):
    events = tmp_path / "events"
    result = suspect.run(*hung_open(suspect), RESET_EXIT="1", TTIOM_DEVICE_EVENTS=str(events))
    assert result.returncode == 124
    assert suspect.log() == ["ran", "probe", "reset"]
    assert suspect.marker.exists()
    assert open_event("t", 20, "healthy", r"reset failed \(.*\)").match(events.read_text()), events.read_text()


def test_an_entry_that_began_with_a_reset_and_whose_open_hung_is_not_rerun(suspect):
    suspect.marker.write_text("before\t/checkout\n")
    result = suspect.run(*hung_open(suspect), PROBE_EXIT="1")
    assert result.returncode == 124
    assert suspect.log() == ["probe", "reset", "ran"]
    assert not (suspect.dir / "device.open-hung").exists()


def test_the_rerun_gate_leaves_out_the_time_a_hung_open_waited(suspect, tmp_path):
    # --timeout 15, an open that hangs for its 3 s deadline: 3 + 3 + 10 > 15 would allow no rerun, 3 + 0 + 10 does.
    events = tmp_path / "events"
    result = suspect.run(
        *hung_open(suspect, sleep=3), timeout=15, TTIOM_DEVICE_OPEN_TIMEOUT="3", TTIOM_DEVICE_EVENTS=str(events)
    )
    assert result.returncode == 0, result.stderr
    assert suspect.log() == ["ran", "probe", "reset", "ran"]
    assert open_event("t", 3, "healthy", r"reset in \d+ s, reran: passed").match(events.read_text())


def test_a_device_test_gets_the_probe_target_as_its_probe_and_the_next_entry_resets_after_a_failure(scratch, suspect):
    # In a real build the target is test/support's ttiom_device_probe; here an imported one names the fake probe.
    scratch.configure(
        "add_executable(ttiom_device_probe IMPORTED)\n"
        f'set_target_properties(ttiom_device_probe PROPERTIES IMPORTED_LOCATION "{suspect.probe}")\n'
        'ttiom_add_test(NAME device_fails COMMAND sh -c "exit 3" LABEL device)\n'
        "ttiom_add_test(NAME host_passes COMMAND true LABEL host)\n"
        "ttiom_add_test(NAME device_passes COMMAND true LABEL device)\n"
    )
    statuses, output = scratch.run(**suspect.env(PROBE_EXIT="1"))
    assert statuses == {"device_fails": "Failed", "host_passes": "Passed", "device_passes": "Passed"}, output
    # device_fails probes, resets and reruns (failing again); device_passes finds its marker.
    assert suspect.log() == ["probe", "reset", "probe", "reset"]
    assert "device_fails: device hung in device_fails (hung: NOC0); reset in" in output
    assert "device_passes: device hung after device_fails (hung: NOC0); reset in" in output
    assert not suspect.marker.exists()


def test_a_device_test_that_fails_once_on_a_hung_device_passes_on_its_rerun_through_ctest(scratch, suspect):
    command = suspect.calls.parent / "flaky"
    command.write_text("#!/bin/sh\n" + flaky(suspect)[2] + "\n")
    command.chmod(0o755)
    scratch.configure(
        "add_executable(ttiom_device_probe IMPORTED)\n"
        f'set_target_properties(ttiom_device_probe PROPERTIES IMPORTED_LOCATION "{suspect.probe}")\n'
        f"ttiom_add_test(NAME device_flaky COMMAND {command} LABEL device)\n"
    )
    statuses, output = scratch.run(**suspect.env(PROBE_EXIT="1"))
    assert statuses == {"device_flaky": "Passed"}, output
    assert suspect.log() == ["ran", "probe", "reset", "ran"]
    assert re.search(
        r"ttiom-test-guard: device_flaky: device hung in device_flaky \(hung: NOC0\); reset in \d+ s, reran: passed",
        output,
    ), output
    assert not suspect.marker.exists()


def test_a_device_test_whose_open_hangs_once_is_reset_and_passes_on_its_rerun_through_ctest(scratch, suspect):
    # device_add's hang of 2026-12-09: the open did not return, ctest's TIMEOUT killed the test and the guard together.
    # Now the open's deadline (1 s here) ends the first run, and the guard resets and reruns within the TIMEOUT.
    command = suspect.calls.parent / "hangs_once"
    command.write_text("#!/bin/sh\n" + hung_open(suspect, sleep='"$TTIOM_DEVICE_OPEN_TIMEOUT"')[2] + "\n")
    command.chmod(0o755)
    scratch.configure(
        "add_executable(ttiom_device_probe IMPORTED)\n"
        f'set_target_properties(ttiom_device_probe PROPERTIES IMPORTED_LOCATION "{suspect.probe}")\n'
        f"ttiom_add_test(NAME device_hangs_once COMMAND {command} LABEL device TIMEOUT 20)\n"
    )
    statuses, output = scratch.run(**suspect.env(TTIOM_DEVICE_OPEN_TIMEOUT="1"))
    assert statuses == {"device_hangs_once": "Passed"}, output
    assert suspect.log() == ["ran", "probe", "reset", "ran"]
    assert re.search(
        r"ttiom-test-guard: device_hangs_once: device hung in device_hangs_once \(open did not return in 1 s; "
        r"probe: healthy\); reset in \d+ s, reran: passed",
        output,
    ), output
    assert not suspect.marker.exists()


def test_take_locks_passes_no_probe_on_since_device_run_resets_after_each_failing_test(scratch, locks, suspect):
    scratch.configure(
        "add_executable(ttiom_device_probe IMPORTED)\n"
        f'set_target_properties(ttiom_device_probe PROPERTIES IMPORTED_LOCATION "{suspect.probe}")\n'
        'ttiom_add_test(NAME device_fails COMMAND sh -c "exit 3" LABEL device)\n'
        "ttiom_add_test(NAME device_passes COMMAND true LABEL device)\n",
        Locks.TAKE,
    )
    statuses, output = scratch.run(**locks.env(PROBE_EXIT="1"))
    assert statuses == {"device_fails": "Failed", "device_passes": "Passed"}, output
    assert locks.reset_count() == 1
    assert suspect.log() == []
    assert not (locks.dir / "device.suspect").exists()


PATHS_TEST = r"""
#include <doctest/doctest.h>

#include <stdexcept>

#include "test_paths.hpp"

TEST_CASE("require_path gives the value of a set option") {
    CHECK(ttiom::test::require_path("TTIOM_DATA_DIR") == "/tmp/ttiom-data");
}

TEST_CASE("require_path throws naming an empty option") {
    CHECK_THROWS_WITH_AS(ttiom::test::require_path("TTIOM_MODEL_DIR"),
                         "TTIOM_MODEL_DIR is not set; see README \"Path options\"", std::runtime_error);
}
"""


WRITES_TEST = r"""
#include <doctest/doctest.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

static void write(const std::filesystem::path& path, std::size_t size) {
    const std::vector<char> bytes(size, 'x');
    std::FILE* file = std::fopen(path.c_str(), "wb");
    REQUIRE(file != nullptr);
    CHECK(std::fwrite(bytes.data(), 1, bytes.size(), file) == bytes.size());
    std::fclose(file);
}

TEST_CASE("writes 2 MiB to a file it removes") {
    const std::filesystem::path path = std::filesystem::temp_directory_path() / "written.bin";
    write(path, 2 << 20);
    std::filesystem::remove(path);
}

TEST_CASE("writes nothing") {}

// Like tt-metal's relink of a kernel: its .elf written to a temp file renamed into <hash>/<risc>/.
static void relink(const std::filesystem::path& elf, std::size_t size) {
    std::filesystem::create_directories(elf.parent_path());
    write(elf.string() + ".tmp", size);
    std::filesystem::rename(elf.string() + ".tmp", elf);
}

TEST_CASE("writes 2 MiB into a kernel cache under TMPDIR and 1 MiB elsewhere") {
    const std::filesystem::path tmp = std::filesystem::temp_directory_path();
    relink(tmp / "tt-metal-cache" / "1234" / "kernels" / "cq_prefetch" / "1" / "brisc" / "k.elf", 2 << 20);
    write(tmp / "elsewhere.bin", 1 << 20);
    std::filesystem::remove(tmp / "elsewhere.bin");
    // A later case starts in a later tick of the coarse clock file times come from (its share counts a file of its
    // start's tick).
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
}

// The cases whose names start with "[" run only where a test names them: the writes entry leaves them out.

// Like a kernel relinked in an existing <hash>/<risc>/ of an old key (an included header changed), with no dispatch
// kernel recompiled.
TEST_CASE("[relink] relinks a kernel in an old key") {
    relink(std::filesystem::temp_directory_path() / "tt-metal-cache" / "K" / "kernels" / "eltwise" / "h" / "trisc0" /
               "e.elf",
           2 << 20);
}

TEST_CASE("[child] runs the cache writer in two child processes, one after the other") {
    const std::string self = std::filesystem::read_symlink("/proc/self/exe");
    for (int i = 0; i < 2; ++i) {
        CHECK(std::system((self + " '--test-case=writes 2 MiB into a kernel cache*' > /dev/null").c_str()) == 0);
    }
}

// Like a cold kernel compile: a compiler process, reaped by std::system, writes a temporary under TMPDIR that it
// removes, and its output (k.o by default) into a new top directory of the kernel cache under TMPDIR.
static void compile(const char* key, int temporary_kib, int output_kib, const char* output = "kernels/k/1/k.o") {
    const std::filesystem::path tmp = std::filesystem::temp_directory_path();
    const std::filesystem::path out = tmp / "tt-metal-cache" / key / output;
    const std::string command = "sh -c 'dd if=/dev/zero of=\"$0/cc.s\" bs=1K count=$2 status=none && rm \"$0/cc.s\" &&"
                                " mkdir -p \"${1%/*}\" && dd if=/dev/zero of=\"$1\" bs=1K count=$3 status=none' '" +
                                tmp.string() + "' '" + out.string() + "' " + std::to_string(temporary_kib) + " " +
                                std::to_string(output_kib);
    CHECK(std::system(command.c_str()) == 0);
}

TEST_CASE("[compile] runs a compiler child") { compile("c1", 4 << 10, 1 << 10); }

TEST_CASE("[small] writes 2 MiB in process and runs a child that writes 16 KiB") {
    const std::filesystem::path path = std::filesystem::temp_directory_path() / "small.bin";
    write(path, 2 << 20);
    std::filesystem::remove(path);
    compile("c3", 16, 0);
}

// Like the first compile after a tt-metal update: g++ writes the shared precompiled header pch/<hash>/pch.h.gch.
TEST_CASE("[pch] writes 2 MiB in process and runs a compiler child that builds a precompiled header") {
    const std::filesystem::path path = std::filesystem::temp_directory_path() / "pch.bin";
    write(path, 2 << 20);
    std::filesystem::remove(path);
    compile("pch", 1 << 10, 2 << 10, "h/pch.h.gch");
}

// Like tt-metal's inspector logs under TTIOM_TEST_TT_METAL_LOGS: truncated at a process's first open, then appended to.
// Each case also writes 1.5 MiB of its own, over the 1 MiB below which a case's line is not netted.
static std::filesystem::path programs_log() {
    const char* logs = std::getenv("TTIOM_TEST_TT_METAL_LOGS");
    REQUIRE(logs != nullptr);
    const std::filesystem::path inspector = std::filesystem::path(logs) / "inspector";
    std::filesystem::create_directories(inspector);
    const std::filesystem::path own = std::filesystem::temp_directory_path() / "own-logs.bin";
    write(own, 3 << 19);
    std::filesystem::remove(own);
    return inspector / "programs_log.yaml";
}

TEST_CASE("[logs] opens: truncates the programs log and writes 512 KiB into it") {
    write(programs_log(), 512 << 10);
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
}

TEST_CASE("[logs] appends 1 MiB to the programs log") {
    const std::filesystem::path path = programs_log();
    const std::vector<char> bytes(1 << 20, 'x');
    std::FILE* file = std::fopen(path.c_str(), "ab");
    REQUIRE(file != nullptr);
    CHECK(std::fwrite(bytes.data(), 1, bytes.size(), file) == bytes.size());
    std::fclose(file);
}

TEST_CASE("[logs-child] runs the log opener in two child processes, one after the other") {
    const std::string self = std::filesystem::read_symlink("/proc/self/exe");
    for (int i = 0; i < 2; ++i) {
        CHECK(std::system((self + " '--test-case=[logs] opens*' > /dev/null").c_str()) == 0);
    }
}

// Like build/ttiom run by an engine test: a device process that is not a test executable, so it appends no lines. It
// truncates the programs log and writes 2 MiB into it, and writes 256 KiB of its own under TMPDIR, removed; with
// compile, it also does what compile() does (a 1 MiB temporary and a 256 KiB k.o in the cache).
static void device_child(bool compile) {
    const char* logs = std::getenv("TTIOM_TEST_TT_METAL_LOGS");
    REQUIRE(logs != nullptr);
    std::filesystem::create_directories(std::filesystem::path(logs) / "inspector");
    const std::filesystem::path tmp = std::filesystem::temp_directory_path();
    std::string script = "dd if=/dev/zero of=\"$0/inspector/programs_log.yaml\" bs=1K count=2048 status=none &&"
                         " dd if=/dev/zero of=\"$1/own.bin\" bs=1K count=256 status=none && rm \"$1/own.bin\"";
    if (compile) {
        script += " && dd if=/dev/zero of=\"$1/cc.s\" bs=1K count=1024 status=none && rm \"$1/cc.s\" &&"
                  " mkdir -p \"$1/tt-metal-cache/dc/kernels/k/1\" &&"
                  " dd if=/dev/zero of=\"$1/tt-metal-cache/dc/kernels/k/1/k.o\" bs=1K count=256 status=none";
    }
    CHECK(std::system(("sh -c '" + script + "' '" + logs + "' '" + tmp.string() + "'").c_str()) == 0);
}

TEST_CASE("[device-child] runs a device process that writes tt-metal's logs") { device_child(false); }

TEST_CASE("[device-child-compile] runs a device process that writes tt-metal's logs and compiles a kernel") {
    device_child(true);
}

TEST_CASE("[own] writes over 8 MiB in process and runs a compiler child") {
    const std::filesystem::path path = std::filesystem::temp_directory_path() / "own.bin";
    write(path, (8 << 20) + (256 << 10));
    std::filesystem::remove(path);
    compile("c2", 1 << 10, 256);
}
"""


@pytest.fixture(scope="module")
def cxx(tmp_path_factory):
    """A project configured and built once, with TTIOM_DATA_DIR set in its cache. Its tests: paths and writes,
    test/support's device_probe (not built here),
    doctest executables on ttiom_test_main; then tests of its own executable target, an imported one, a script
    and a program."""
    scratch = Scratch(tmp_path_factory.mktemp("cxx"))
    scratch.source.mkdir()
    (scratch.source / "test_paths.cpp").write_text(PATHS_TEST)
    (scratch.source / "test_writes.cpp").write_text(WRITES_TEST)
    (scratch.source / "main.cpp").write_text("int main() { return 0; }\n")
    script = scratch.source / "script.sh"
    script.write_text("#!/bin/sh\nexit 0\n")
    script.chmod(0o755)
    scratch.configure(
        "set(CMAKE_CXX_STANDARD 20)\n"
        "find_package(doctest CONFIG REQUIRED)\n"
        f'add_subdirectory("{ROOT}/test/support" support)\n'
        "add_executable(test_paths test_paths.cpp)\n"
        "target_link_libraries(test_paths PRIVATE ttiom_test_main)\n"
        "ttiom_add_test(NAME paths COMMAND test_paths LABEL host)\n"
        "add_executable(test_writes test_writes.cpp)\n"
        "target_link_libraries(test_writes PRIVATE ttiom_test_main)\n"
        "ttiom_add_test(NAME writes COMMAND test_writes --test-case-exclude=[* LABEL host)\n"
        "add_executable(prog main.cpp)\n"
        "ttiom_add_test(NAME target COMMAND prog LABEL host)\n"
        "add_executable(imported_true IMPORTED)\n"
        "set_target_properties(imported_true PROPERTIES IMPORTED_LOCATION /bin/true)\n"
        "ttiom_add_test(NAME imported COMMAND imported_true LABEL host)\n"
        "ttiom_add_test(NAME script COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/script.sh LABEL host)\n"
        "ttiom_add_test(NAME program COMMAND /bin/true LABEL host)\n",
        "-DTTIOM_DATA_DIR=/tmp/ttiom-data",
        "-DCMAKE_CXX_FLAGS=-pipe",
        languages="CXX",
    )
    # Only the targets the tests run (test/support also defines the dense testkit), and -pipe for no temporary assembler
    # files: every target, with those files, would write ~46 MiB (docs/TESTING_MANUAL.md § Test disk writes).
    targets = ["--target", "test_paths", "test_writes", "prog"]
    build = subprocess.run(
        ["cmake", "--build", scratch.build, *targets], env=clean_env(), capture_output=True, text=True
    )
    if build.returncode != 0:
        pytest.fail(f"build failed:\n{build.stdout}\n{build.stderr}")
    return scratch


@pytest.fixture
def recorder(tmp_path):
    """A TTIOM_TEST_WRAPPER of two words, and its log: the script records its arguments, then runs the command
    after the first one."""
    log = tmp_path / "wrapped.log"
    script = tmp_path / "record.sh"
    script.write_text(f'#!/bin/sh\necho "$*" >> {log}\nshift\nexec "$@"\n')
    script.chmod(0o755)
    return f"{script} extra-word", log


@pytest.mark.parametrize("measured", [False, True], ids=["exec", "writes"])
def test_only_a_test_whose_command_is_an_own_executable_target_runs_through_the_wrapper(
    cxx, recorder, tmp_path, measured
):
    wrapper, log = recorder
    variables = {"TTIOM_TEST_WRITES": str(tmp_path / "writes.tsv")} if measured else {}
    statuses, _ = cxx.run("-E", "^(paths|writes|device_probe)$", TTIOM_TEST_WRAPPER=wrapper, **variables)
    assert statuses == {"target": "Passed", "imported": "Passed", "script": "Passed", "program": "Passed"}
    assert log.read_text().splitlines() == [f"extra-word {cxx.build / 'prog'}"]


def test_without_a_wrapper_an_executable_target_runs_directly(cxx):
    statuses, _ = cxx.run("-E", "^(paths|writes|device_probe)$")
    assert statuses == {"target": "Passed", "imported": "Passed", "script": "Passed", "program": "Passed"}


@pytest.mark.parametrize("environment", [{}, {"TTIOM_MODEL_DIR": ""}], ids=["unset", "empty"])
def test_require_path_gives_a_set_option_and_throws_naming_an_empty_one(cxx, environment):
    statuses, output = cxx.run("-R", "^paths$", **environment)
    assert statuses == {"paths": "Passed"}, output
    assert "test cases: 2 | 2 passed" in output


def test_a_doctest_executable_appends_each_case_and_its_seconds_to_ttiom_test_times(cxx, tmp_path):
    times = tmp_path / "times.tsv"
    statuses, output = cxx.run("-R", "^paths$", TTIOM_TEST_TIMES=str(times))
    assert statuses == {"paths": "Passed"}, output
    rows = [line.split("\t") for line in times.read_text().splitlines()]
    assert [(name, case) for _, name, case in rows] == [
        ("paths", "require_path gives the value of a set option"),
        ("paths", "require_path throws naming an empty option"),
    ]
    assert all(float(seconds) >= 0 for seconds, _, _ in rows)


def test_a_doctest_executable_appends_each_cases_writes_and_the_guard_its_entry_line_to_ttiom_test_writes(
    cxx, disk_tmp_path
):
    writes = disk_tmp_path / "writes.tsv"
    # The case writes under temp_directory_path(): TMPDIR, which pytest_host has on tmpfs.
    statuses, output = cxx.run("-R", "^writes$", TTIOM_TEST_WRITES=str(writes), TMPDIR=str(disk_tmp_path))
    assert statuses == {"writes": "Passed"}, output
    lines = rows(writes)
    assert [(name, case) for _, name, case in lines] == [
        ("writes", "writes 2 MiB to a file it removes"),
        ("writes", "writes nothing"),
        ("writes", "writes 2 MiB into a kernel cache under TMPDIR and 1 MiB elsewhere"),
        ("writes", "-"),
    ]
    (two_mib, _, _), (nothing, _, _), (three_mib, _, _), (entry, _, _) = lines
    assert 2 * MiB <= int(two_mib) < 2 * MiB + 64 * 1024
    assert int(nothing) < 64 * 1024
    assert 3 * MiB <= int(three_mib) < 3 * MiB + 64 * 1024  # a host entry: the kernel cache is not left out
    assert int(entry) >= int(two_mib) + int(three_mib)


def test_in_a_device_entry_a_case_line_leaves_out_what_it_rewrote_in_tt_metals_cache_and_names_it_on_its_own_line(
    cxx, disk_tmp_path
):
    # The guard names tt-metal's cache to a device entry's command (TTIOM_TEST_TT_METAL_CACHE); a case's line is then
    # net of the files changed there during it, so that the case thresholds do not see tt-metal's rewrites
    # (docs/TESTING_MANUAL.md § Test disk writes).
    writes, cache = disk_tmp_path / "writes.tsv", disk_tmp_path / "tt-metal-cache"
    old = cache / "5678" / "old.elf"
    old.parent.mkdir(parents=True)
    old.write_bytes(b"x" * MiB)
    os.utime(old, (time.time() - 60, time.time() - 60))
    result = subprocess.run(
        [cxx.build / "test_writes", "--test-case=*kernel cache*"],
        env=clean_env(
            TTIOM_TEST_WRITES=str(writes),
            TTIOM_TEST_NAME="dev",
            TTIOM_TEST_TT_METAL_CACHE=str(cache),
            TMPDIR=str(disk_tmp_path),
        ),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    case = "writes 2 MiB into a kernel cache under TMPDIR and 1 MiB elsewhere"
    [(own, name, own_case), (rewritten, _, cache_case)] = rows(writes)
    assert (name, own_case, cache_case) == ("dev", case, f"{case} (tt-metal cache)")
    assert int(rewritten) == 2 * MiB
    assert MiB <= int(own) < MiB + 64 * 1024


def test_a_case_finds_a_kernel_relinked_in_an_old_key_and_nothing_in_an_untouched_one(cxx, disk_tmp_path):
    # tt-metal opens the device with no write to its cache when warm, so no directory says which keys a case used:
    # every directory that got a new entry is looked into, and an untouched key adds nothing (its file rewritten in
    # place, as no tt-metal writer now does, is not seen).
    cache = disk_tmp_path / "tt-metal-cache"
    old = [
        cache / "K" / "kernels" / "eltwise" / "h" / "trisc0" / "e.elf",
        cache / "U" / "kernels" / "u" / "h" / "u.elf",
    ]
    for path in old:
        path.parent.mkdir(parents=True)
        path.write_bytes(b"x" * MiB)
    hour_ago = time.time() - 3600
    for path in {p for f in old for p in (f, *f.parents) if cache in p.parents}:
        os.utime(path, (hour_ago, hour_ago))
    case = "[relink] relinks a kernel in an old key"
    [(own, own_case), (rewritten, cache_case)] = run_writes(cxx, disk_tmp_path, "[relink]*")
    assert (own_case, cache_case) == (case, f"{case} (tt-metal cache)")
    assert rewritten == 2 * MiB
    assert own < 64 * 1024


def test_a_case_whose_children_rewrite_the_same_files_in_tt_metals_cache_leaves_out_all_their_rewrites(
    cxx, disk_tmp_path
):
    # Each child rewrites the same 2 MiB file: write_bytes counts both, the files' sizes once, so the case takes the
    # larger of its walk and its children's own "(tt-metal cache)" lines (two processes relinking one kernel).
    writes, cache = disk_tmp_path / "writes.tsv", disk_tmp_path / "tt-metal-cache"
    cache.mkdir()
    result = subprocess.run(
        [cxx.build / "test_writes", "--test-case=*[child]*"],
        env=clean_env(
            TTIOM_TEST_WRITES=str(writes),
            TTIOM_TEST_NAME="dev",
            TTIOM_TEST_TT_METAL_CACHE=str(cache),
            TMPDIR=str(disk_tmp_path),
        ),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    *children, (own, _, own_case), (rewritten, _, cache_case) = rows(writes)
    case = "[child] runs the cache writer in two child processes, one after the other"
    assert (own_case, cache_case) == (case, f"{case} (tt-metal cache)")
    assert len(children) == 4  # each child's case line and its tt-metal cache line
    assert int(rewritten) == 4 * MiB
    assert 2 * MiB <= int(own) < 2 * MiB + 128 * 1024


def run_writes(cxx, disk_tmp_path, test_case, device=True):
    """Runs test_writes on these cases as a device entry's command (or a host entry's) runs it: [(bytes, case)]."""
    writes = disk_tmp_path / "writes.tsv"
    cache = {}
    if device:
        cache["TTIOM_TEST_TT_METAL_CACHE"] = str(disk_tmp_path / "tt-metal-cache")
        cache["TTIOM_TEST_TT_METAL_LOGS"] = str(disk_tmp_path / "generated")
    (disk_tmp_path / "tt-metal-cache").mkdir(exist_ok=True)
    result = subprocess.run(
        [cxx.build / "test_writes", f"--test-case={test_case}"],
        env=clean_env(TTIOM_TEST_WRITES=str(writes), TTIOM_TEST_NAME="dev", TMPDIR=str(disk_tmp_path), **cache),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return [(int(written), case) for written, _, case in rows(writes)]


def test_in_a_device_entry_a_case_line_leaves_out_what_its_compiler_children_wrote_outside_the_cache(
    cxx, disk_tmp_path
):
    # A cold kernel compile's temporaries (written and removed under TMPDIR by the compiler processes tt-metal reaps)
    # are on a "(kernel compile)" line of their own; the compiler's output in the cache stays on the cache line
    # (docs/TESTING_MANUAL.md § Test disk writes).
    case = "[compile] runs a compiler child"
    [(own, own_case), (compiled, compile_case), (rewritten, cache_case)] = run_writes(cxx, disk_tmp_path, "[compile]*")
    assert (own_case, compile_case, cache_case) == (case, f"{case} (kernel compile)", f"{case} (tt-metal cache)")
    assert 4 * MiB <= compiled < 4 * MiB + 64 * 1024
    assert rewritten == MiB
    assert own < 64 * 1024


def test_in_a_host_entry_a_case_line_keeps_what_its_children_wrote(cxx, disk_tmp_path):
    [(own, case)] = run_writes(cxx, disk_tmp_path, "[compile]*", device=False)
    assert case == "[compile] runs a compiler child"
    assert 5 * MiB <= own < 5 * MiB + 64 * 1024


def test_a_case_that_writes_over_8_mib_itself_beside_a_kernel_compile_keeps_its_own_bytes(cxx, disk_tmp_path):
    # ~9.5 MiB: the case must write over 8 MiB itself to show that a compile beside it does not hide them.
    case = "[own] writes over 8 MiB in process and runs a compiler child"
    [(own, own_case), (compiled, compile_case), (rewritten, _)] = run_writes(cxx, disk_tmp_path, "[own]*")
    assert (own_case, compile_case) == (case, f"{case} (kernel compile)")
    assert 8 * MiB + 256 * 1024 <= own < 8 * MiB + 320 * 1024
    assert MiB <= compiled < MiB + 64 * 1024
    assert rewritten == 256 * 1024


def test_a_precompiled_header_a_compiler_child_wrote_into_the_cache_stays_on_the_cache_line_only(cxx, disk_tmp_path):
    # tt-metal has g++ write pch/<hash>/pch.h.gch (~28 MiB) into its cache in the first run after an update: a compiler
    # output, so it is on the cache line, not also on the compile line, and does not hide the case's own bytes.
    case = "[pch] writes 2 MiB in process and runs a compiler child that builds a precompiled header"
    [(own, own_case), (compiled, compile_case), (rewritten, cache_case)] = run_writes(cxx, disk_tmp_path, "[pch]*")
    assert (own_case, compile_case, cache_case) == (case, f"{case} (kernel compile)", f"{case} (tt-metal cache)")
    assert 2 * MiB <= own < 2 * MiB + 64 * 1024
    assert MiB <= compiled < MiB + 64 * 1024
    assert rewritten == 2 * MiB


def test_a_device_case_keeps_a_few_kib_its_children_wrote_as_its_own(cxx, disk_tmp_path):
    # A warm device open's children write a page or so (4 KiB per case in the Quickcheck): no compile line for that.
    [(own, case)] = run_writes(cxx, disk_tmp_path, "[small]*")
    assert case == "[small] writes 2 MiB in process and runs a child that writes 16 KiB"
    assert 2 * MiB + 16 * 1024 <= own < 2 * MiB + 64 * 1024


def test_a_device_case_line_leaves_out_what_it_wrote_into_tt_metals_logs_truncated_whole_and_appended_by_growth(
    cxx, disk_tmp_path
):
    # tt-metal truncates each generated/ log at a process's first open, then appends to it (docs/TESTING_MANUAL.md
    # § Test disk writes): a case counts a file last changed before its process started, or one that shrank, whole,
    # and else its growth. A log no case touched adds nothing.
    inspector = disk_tmp_path / "generated" / "inspector"
    inspector.mkdir(parents=True)
    for name in ("programs_log.yaml", "kernels.yaml"):
        (inspector / name).write_bytes(b"x" * (64 << 10))
        os.utime(inspector / name, (time.time() - 60, time.time() - 60))
    opens = "[logs] opens: truncates the programs log and writes 512 KiB into it"
    appends = "[logs] appends 1 MiB to the programs log"
    lines = run_writes(cxx, disk_tmp_path, "[logs]*")
    assert [case for _, case in lines] == [opens, f"{opens} (tt-metal logs)", appends, f"{appends} (tt-metal logs)"]
    (own_opens, _), (logged_opens, _), (own_appends, _), (logged_appends, _) = lines
    assert (logged_opens, logged_appends) == (512 << 10, MiB)
    assert 3 * MiB // 2 <= own_opens < 3 * MiB // 2 + 64 * 1024
    assert 3 * MiB // 2 <= own_appends < 3 * MiB // 2 + 64 * 1024


def test_a_case_whose_children_rewrite_tt_metals_logs_leaves_out_their_shares_and_has_no_kernel_compile_line(
    cxx, disk_tmp_path
):
    # Each child truncates the same log and writes 512 KiB: the case takes the larger of its walk (512 KiB) and its
    # children's own "(tt-metal logs)" lines (1 MiB), and their lines are not a compile's temporaries.
    case = "[logs-child] runs the log opener in two child processes, one after the other"
    *children, (own, own_case), (logged, logs_case) = run_writes(cxx, disk_tmp_path, "[logs-child]*")
    assert (own_case, logs_case) == (case, f"{case} (tt-metal logs)")
    assert [logged for logged, line in children if line.endswith(" (tt-metal logs)")] == [512 << 10, 512 << 10]
    assert len(children) == 4
    assert logged == MiB
    assert 3 * MiB <= own < 3 * MiB + 128 * 1024


def test_a_case_whose_device_child_writes_tt_metals_logs_counts_them_once_and_has_no_kernel_compile_line(
    cxx, disk_tmp_path
):
    # An engine test runs build/ttiom, the device process: its logs are in what the case's children wrote, so they
    # are taken out once (the logs line), and with no compiler output found no compile ran, so the rest is the case's.
    case = "[device-child] runs a device process that writes tt-metal's logs"
    [(own, own_case), (logged, logs_case)] = run_writes(cxx, disk_tmp_path, "[device-child] runs*")
    assert (own_case, logs_case) == (case, f"{case} (tt-metal logs)")
    assert logged == 2 * MiB
    assert 256 * 1024 <= own < 256 * 1024 + 64 * 1024


def test_a_cold_compile_in_a_device_child_has_a_compile_line_without_the_childs_logs(cxx, disk_tmp_path):
    # The child's logs and cache files are its children's share (what the case's own process could not have written),
    # left out of the compile line; the child's own 256 KiB go with the compile's temporaries.
    case = "[device-child-compile] runs a device process that writes tt-metal's logs and compiles a kernel"
    lines = run_writes(cxx, disk_tmp_path, "[device-child-compile]*")
    assert [line for _, line in lines] == [
        case,
        f"{case} (kernel compile)",
        f"{case} (tt-metal cache)",
        f"{case} (tt-metal logs)",
    ]
    (own, _), (compiled, _), (rewritten, _), (logged, _) = lines
    assert (logged, rewritten) == (2 * MiB, 256 * 1024)
    assert MiB <= compiled < MiB + 256 * 1024 + 64 * 1024
    assert own < 64 * 1024


@pytest.mark.parametrize(
    ("rel_parts", "expected"),
    [
        ((".cswtmp", "ttiom", "REMOTE-RUN-SCRIPTS", "ttiom.qw4"), "REMOTE-RUN-SCRIPTS--ttiom.qw4"),
        ((".cswtmp", "ttiom", "007-QWEN4-35B", "SUB", "ttiom.qw4"), "007-QWEN4-35B--SUB--ttiom.qw4"),
        ((".cswd", "work", "REMOTE-RUN-SCRIPTS", "ttiom.qw4"), "REMOTE-RUN-SCRIPTS--ttiom.qw4"),
        ((".cswd", "work", "007-QWEN4-35B", "SUB", "ttiom.qw4"), "007-QWEN4-35B--SUB--ttiom.qw4"),
        (("src", "ttiom.qw4"), "ttiom.qw4"),
        ((".cswtmp", "ttiom"), "ttiom"),
        ((".cswd", "work"), "work"),
    ],
)
def test_ttiom_checkout_name_matches_paths_checkout_name(scratch, tmp_path, rel_parts, expected):
    target = tmp_path.joinpath(*rel_parts)
    target.mkdir(parents=True)
    out = scratch.build / "checkout_names.txt"
    scratch.configure(
        f'ttiom_checkout_name("{target}" sim_name)\n'
        f'ttiom_checkout_name("{ROOT}" root_name)\n'
        f'file(WRITE "{out}" "${{sim_name}}\\n${{root_name}}\\n")\n'
    )
    sim_name, root_name = out.read_text().splitlines()
    assert sim_name == expected == paths.checkout_name(target)
    assert root_name == paths.checkout_name(ROOT)
