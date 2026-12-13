# SPDX-License-Identifier: Apache-2.0
import contextlib
import fcntl
import hashlib
import inspect
import os
import re
import shutil
import stat
import tempfile
import threading
import time
from pathlib import Path

# numpy madvises arrays >= 4 MiB MADV_HUGEPAGE; with THP defrag=madvise each huge-page fault then compacts memory
# synchronously, 30-80 s per test under memory pressure (CONVERT-PACK-TESTS-SLOW). Before numpy's import; inherited.
os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

import pytest

from ttiom import paths

LOCKS = ("device", "ram")

# Per-case times (docs/TESTING_MANUAL.md § Measuring), like test/support/test_times.hpp: while TTIOM_TEST_TIMES
# names a file, each item appends "<seconds>\t<ctest name>\t<node id>", its setup, call and teardown summed.
# Read once, so that a test's monkeypatch cannot redirect them.
TIMES = os.environ.get("TTIOM_TEST_TIMES", "")
TEST_NAME = os.environ.get("TTIOM_TEST_NAME", "")
_seconds = {}
# Per-case writes (docs/TESTING_MANUAL.md § Test disk writes), the same way: while TTIOM_TEST_WRITES names a file, each
# item appends "<bytes>\t<ctest name>\t<node id>", the write_bytes of this process (and of the children it reaped)
# over its setup, call and teardown, plus what its live children wrote meanwhile (a module fixture's server, such as
# test_build.py's forkserver, is reaped only at the module's end). A session, package, module or class fixture is a
# case of its own: "<bytes>\t<ctest name>\t<where it is defined>::<name> (fixture)" for what its setup wrote, or
# what a process it started wrote (fixture_writes), and the item (or enclosing fixture) the line was made in leaves
# those bytes out. Not counted: a killed child's orphaned workers, which nobody here reaps. A cached_dir write gets
# "<name> (generated)" the same way. write_bytes leaves out tmpfs (pytest_host's TMPDIR): there, each item and shared
# fixture also gets "<its case> (tmpfs)", the blocks it holds under the base temp directory and TMPDIR at the end of
# its call (an item: before the teardown, which removes a passing test's tmp_path) or setup (a shared fixture): the
# directories made meanwhile and the growth of those a shared fixture made. Each byte counts once: a shared
# fixture's directory as it grows, by the case that measures it first (a measured process's, by its reap), and a hard
# link to a file another directory holds adds nothing. Files removed before then freed their RAM and are not counted.
# A cache entry written there (cache_root() under a tmpfs TMPDIR, with TTIOM_TMP_DIR unset) is a generated input all
# the same: its blocks go to its "(generated)" line, and the tmpfs lines leave it out.
WRITES = os.environ.get("TTIOM_TEST_WRITES", "")
_lock = threading.Lock()  # a snapshot, against fixture_writes.reap in another thread
_measured = set()  # live children whose bytes their fixture reports (fixture_writes), left out of the snapshots
_fixture_bytes = 0  # the bytes of every fixture line so far
_tmpfs_roots = None  # [the base temp directory, TMPDIR] where on tmpfs, found at the first snapshot
_shared_dirs = {}  # a directory under them that a shared fixture made: its bytes on tmpfs lines so far
_background = {}  # a directory a measured process writes into: its size then (FixtureWrites.measured)


def written(pid="self"):
    """write_bytes of the process: its threads' and the children it reaped. None once it is gone; PermissionError for
    a zombie (its mm is gone)."""
    try:
        with open(f"/proc/{pid}/io") as io:
            for line in io:
                key, _, value = line.partition(":")
                if key == "write_bytes":
                    return int(value)
    except (FileNotFoundError, ProcessLookupError):
        return None
    raise RuntimeError(f"no write_bytes in /proc/{pid}/io")


def _children() -> list[int]:
    pids = []
    for task in Path("/proc/self/task").iterdir():
        with contextlib.suppress(FileNotFoundError):  # a thread that just ended
            pids += [int(pid) for pid in (task / "children").read_text().split()]
    return sorted(pids)


_last = {}  # live child: its write_bytes when last readable


def _child_written(pid: int) -> int | None:
    try:
        n = written(pid)
    except PermissionError:  # a zombie wrote nothing since it was last read, or since it ended
        return _last.get(pid, 0)
    if n is not None:
        _last[pid] = n
    return n


def _written_tree() -> tuple[int, dict[int, int], int]:
    """(this process's write_bytes, {live child: its write_bytes}, the fixture lines' bytes so far), consistent: a
    child reaped while it is read, by another thread (a reaper), would count twice or not at all, so it is read
    again."""
    for _ in range(100):
        with _lock:
            pids = [pid for pid in _children() if pid not in _measured]
            children = {pid: _child_written(pid) for pid in pids}
            own, fixtures = written(), _fixture_bytes
            if None not in children.values() and [pid for pid in _children() if pid not in _measured] == pids:
                for pid in set(_last) - set(pids):
                    del _last[pid]
                return own, children, fixtures
    raise RuntimeError("the children of this process kept changing")


def _written_since(before: tuple[int, dict[int, int], int]) -> int:
    """The bytes since `before`, less the fixture lines made since."""
    (own0, children0, fixtures0), (own1, children1, fixtures1) = before, _written_tree()
    # A child reaped since `before` brought all its bytes into own: only those after `before` count.
    return (
        own1
        - own0
        + sum(n - children0.get(pid, 0) for pid, n in children1.items())
        - sum(n for pid, n in children0.items() if pid not in children1)
        - (fixtures1 - fixtures0)
    )


def _nested_line(case: str, n: int, tmpfs: int = 0) -> None:
    """A line of its own, which the item or fixture it is made in leaves out: n bytes of write_bytes, and tmpfs bytes
    that write_bytes did not count (a cache entry on tmpfs). Under _lock, or in the main thread."""
    global _fixture_bytes
    _fixture_bytes += n
    with open(WRITES, "a") as writes:
        writes.write(f"{n + tmpfs}\t{TEST_NAME}\t{case}\n")


def _tmpfs_line(case: str, n: int) -> None:
    """Under _lock, or in the main thread."""
    with open(WRITES, "a") as writes:
        writes.write(f"{n}\t{TEST_NAME}\t{case} (tmpfs)\n")


def _under(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


_shared_files = {}  # (st_dev, st_ino) of a file in a shared fixture's directory: that directory (_size's path)
_generated = set()  # (st_dev, st_ino) of the cache entries written on tmpfs: on their "(generated)" lines, not in _size


def _is_generated(name) -> bool:
    try:
        st = os.lstat(name)
    except FileNotFoundError:
        return False
    return (st.st_dev, st.st_ino) in _generated


def _size(path: Path, shared: bool = False) -> int:
    """The bytes path's blocks take, a directory's with everything under it; symlinks are not followed. shared: path
    is a shared fixture's, whose files are remembered as its own unless another one's already; a hard link to a file
    another directory owns adds nothing (a link to a shared copy, made by a test or another shared fixture). A cache
    entry written on tmpfs (_generated) adds nothing: its bytes are on its own line."""
    if _generated and _is_generated(path):
        return 0
    paths = [path]
    if path.is_dir() and not path.is_symlink():
        for top, dirs, files in os.walk(path):
            if _generated:
                dirs[:] = [name for name in dirs if not _is_generated(os.path.join(top, name))]
            paths += [os.path.join(top, name) for name in dirs + files]
    total = 0
    for name in paths:
        try:
            st = os.lstat(name)
        except FileNotFoundError:
            continue
        if stat.S_ISREG(st.st_mode):
            owner = _shared_files.get((st.st_dev, st.st_ino))
            if st.st_nlink > 1 and owner is not None and owner != path:
                continue
            if shared and owner is None:
                _shared_files[(st.st_dev, st.st_ino)] = path
        total += st.st_blocks * 512
    return total


def _tops(roots: list[Path]) -> set[Path]:
    tops = set()
    for root in roots:
        with contextlib.suppress(FileNotFoundError):
            tops |= {p for p in root.iterdir() if not p.name.startswith("pytest-of-")}
    return tops


def _tmpfs_snapshot(config):
    """What _tmpfs_since compares with: None unless the base temp directory or TMPDIR is on tmpfs."""
    global _tmpfs_roots
    if _tmpfs_roots is None:
        roots = [config._tmp_path_factory.getbasetemp(), Path(tempfile.gettempdir())]
        _tmpfs_roots = [root for root in roots if _on_tmpfs(root)]
    if not _tmpfs_roots:
        return None
    return _tops(_tmpfs_roots)


def _tmpfs_since(config, before, shared: bool = False) -> int:
    """The bytes left on tmpfs since `before` that no tmpfs line has counted yet: the top directories made since that
    are not a shared fixture's, and the growth of every shared fixture's directory (_shared_dirs). shared: for a
    shared fixture, whose new directories enter _shared_dirs."""
    if before is None:
        return 0
    made = _tops(_tmpfs_roots) - before
    with _lock:
        if shared:
            for p in made:
                _shared_dirs.setdefault(p, 0)
        left = sum(_size(p) for p in made if p not in _shared_dirs and p not in _background)
        for d, counted in _shared_dirs.items():
            if d not in _background:
                n = _size(d, True)
                left += max(0, n - counted)
                _shared_dirs[d] = n
        return left


class _FixtureLines:
    """Registered as a plugin, not a conftest hook: pytest calls a conftest's hooks only for nodes below its directory,
    and a session fixture's request is the session's, at the rootdir."""

    @pytest.hookimpl(hookwrapper=True)
    def pytest_fixture_setup(self, fixturedef, request):
        # pytest has set up the fixtures this one requests before this hook: their bytes are on their own lines.
        if fixturedef.scope == "function":
            yield
            return
        before, tmpfs = _written_tree(), _tmpfs_snapshot(request.config)
        yield
        n = _written_since(before)
        left = _tmpfs_since(request.config, tmpfs, shared=True)
        case = f"{fixturedef.baseid or '.'}::{fixturedef.argname} (fixture)"
        with _lock:
            if n:
                _nested_line(case, n)
            if left:
                _tmpfs_line(case, left)


class FixtureWrites:
    """For a shared fixture whose process writes while the tests run (test_build.py's reference build): measured(pid)
    right after starting it, then reap(request, pid) in place of os.waitpid(pid, 0), in any thread. The process's
    bytes, its reaped children's included, go to the fixture's line, not to the items it ran in."""

    def measured(self, pid: int, dir: Path | None = None) -> None:
        """dir: where the process writes, if it may be on tmpfs; what it adds there until reap goes to the line too."""
        with _lock:
            _measured.add(pid)
            if dir is not None and _tmpfs_roots and any(_under(Path(dir), root) for root in _tmpfs_roots):
                _background[Path(dir)] = _size(Path(dir))

    def reap(self, request, pid: int) -> int:
        """Waits for the process to end, reaps it and returns its wait status."""
        os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT)  # ended, not reaped yet
        with _lock:
            own = written()
            status = os.waitpid(pid, 0)[1]
            _measured.discard(pid)
            case = f"{request.node.nodeid}::{request.fixturename} (fixture)"
            if WRITES:  # what the reap brought into this process's write_bytes
                _nested_line(case, written() - own)
            for dir, start in list(_background.items()):
                del _background[dir]
                # Counted here, once: the shared fixture's directory, if it is one, adds only its growth from now. A
                # dir below a shared fixture's top would count twice, here and in the top's growth: pass the top.
                n = _shared_dirs[dir] = _size(dir, True)
                if WRITES and (left := max(0, n - start)):
                    _tmpfs_line(case, left)
        return status


@pytest.fixture(scope="session")
def fixture_writes() -> FixtureWrites:
    return FixtureWrites()


def pytest_configure(config):
    # Before any tmp_path: pytest picks its base temp directory lazily, from tempfile.gettempdir().
    paths.apply_tmp_dir()
    if WRITES:
        config.pluginmanager.register(_FixtureLines(), "ttiom-fixture-lines")
    config.addinivalue_line("markers", "device: opens the device; skipped unless the device lock is held")
    config.addinivalue_line("markers", "ram: uses most of the RAM; skipped unless the ram lock is held")
    config.addinivalue_line(
        "markers", "model: uses the full model; left out unless -m selects it or its node ID is named"
    )
    config.addinivalue_line(
        "markers",
        "long: too long for the default run (docs/TESTING_MANUAL.md); left out unless -m selects it or its node ID"
        " is named",
    )
    config.addinivalue_line("markers", "needs(*names): skip unless these path options are set (ttiom.paths.NAMES)")


OPT_IN = ("model", "long")
_LEFT_OUT = pytest.StashKey[int]()


def pytest_collection_modifyitems(config, items):
    # docs/TESTING_MANUAL.md § Opt-in tests: without -m, the model and long items are left out, except one named by
    # its node ID. Any -m expression decides on its own.
    if config.getoption("markexpr"):
        return
    named = _named_node_ids(config)
    kept, left_out = [], []
    for item in items:
        if any(item.get_closest_marker(name) for name in OPT_IN) and not _is_named(item.nodeid, named):
            left_out.append(item)
        else:
            kept.append(item)
    if left_out:
        config.hook.pytest_deselected(items=left_out)
        items[:] = kept
    config.stash[_LEFT_OUT] = len(left_out)


def _named_node_ids(config) -> list[str]:
    # The command-line arguments with "::", as node IDs: their path relative to the rootdir, as items have it.
    ids = []
    for arg in config.args:
        path, sep, rest = arg.partition("::")
        if not sep:
            continue
        full = Path(os.path.abspath(config.invocation_params.dir / path))
        try:
            path = full.relative_to(config.rootpath).as_posix()
        except ValueError:
            pass
        ids.append(f"{path}::{rest}")
    return ids


def _is_named(nodeid: str, named: list[str]) -> bool:
    return any(nodeid == id_ or nodeid.startswith((f"{id_}::", f"{id_}[")) for id_ in named)


def pytest_terminal_summary(terminalreporter, config):
    left_out = config.stash.get(_LEFT_OUT, 0)
    if left_out:
        terminalreporter.write_line(
            f"{left_out} model/long items left out: select them with -m model / -m long"
            " (docs/TESTING_MANUAL.md § Opt-in tests)"
        )


def pytest_runtest_setup(item):
    names = [name for marker in item.iter_markers("needs") for name in marker.args]
    unset = [name for name in names if paths.get(name) is None]
    if unset:
        pytest.skip(f"needs {', '.join(unset)}")

    # scripts/device-run exports the locks it holds, e.g. "device,ram".
    held = {lock.strip() for lock in os.environ.get("TTIOM_LOCKS_HELD", "").split(",")} - {""}
    for lock in LOCKS:
        if item.get_closest_marker(lock) and lock not in held:
            pytest.skip(f"needs the {lock} lock: run under scripts/device-run --{lock}")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item, nextitem):
    if not WRITES:
        yield
        return
    before = _written_tree()
    item.stash[_TMPFS_BEFORE] = _tmpfs_snapshot(item.config)
    yield
    bytes_ = _written_since(before)
    left = item.stash.get(_TMPFS_LEFT, 0)
    with open(WRITES, "a") as writes:
        writes.write(f"{bytes_}\t{TEST_NAME}\t{item.nodeid}\n")
        if left:
            writes.write(f"{left}\t{TEST_NAME}\t{item.nodeid} (tmpfs)\n")


_TMPFS_BEFORE, _TMPFS_LEFT = pytest.StashKey[object](), pytest.StashKey[int]()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    # On tmpfs, before the teardown: a passing test's tmp_path goes in its teardown (retention policy "failed").
    yield
    if WRITES:
        item.stash[_TMPFS_LEFT] = _tmpfs_since(item.config, item.stash.get(_TMPFS_BEFORE, None))


ROOT = Path(__file__).resolve().parents[2]
# What every cached_dir key covers: the ttiom package and its locked dependencies.
PYTHON_INPUTS = (ROOT / "python" / "src", ROOT / "python" / "pyproject.toml", ROOT / "python" / "uv.lock")


def _label(path: Path) -> str:
    """path as the key names it: relative to the checkout when inside it, so that every checkout shares the entry."""
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def _key(name, inputs, extra="") -> str:
    digest = hashlib.sha256(name.encode() + b"\0" + extra.encode() + b"\0")
    for top in inputs:
        top = Path(top)
        files = [top] if top.is_file() else sorted(p for p in top.rglob("*") if p.is_file())
        for path in files:
            if "__pycache__" not in path.parts:
                digest.update(_label(path).encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()[:16]


def _writer_file(write) -> list[Path]:
    """The file that defines write, e.g. the test file of a lambda or a local function: [] for one without a file."""
    try:
        source = inspect.getsourcefile(write)
    except TypeError:
        return []
    return [Path(source)] if source else []


CACHE_UNUSED = 24 * 3600  # an entry not used for this long goes when its name's next entry is written


def cache_root() -> Path:
    """The cache every checkout of the machine shares: $TTIOM_TMP_DIR/ttiom-cache, on disk (not pytest_host's tmpfs
    TMPDIR, whose RAM it would hold), else under the temp directory. scripts/clean-tmp leaves it alone."""
    base = os.environ.get("TTIOM_TMP_DIR")
    return (Path(base).expanduser() if base else Path(tempfile.gettempdir())) / "ttiom-cache"


@contextlib.contextmanager
def _cache_lock(root: Path, kind: int):
    """flock on the cache directory: shared while a use checks for its entry and touches its stamp, exclusive while a
    write puts its entry in place and evicts (cmake/ttiom-test-guard.sh takes the same), so no entry goes between the
    check and the touch. Where the file system refuses it (e.g. NFS, for an exclusive lock through a read-only fd), it
    goes on without the lock, as the guard does: that window is then open again."""
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with contextlib.suppress(OSError):
            fcntl.flock(fd, kind)
        yield
    finally:
        os.close(fd)


def _cached_dir(name, write, inputs=(), root=None, extra="") -> Path:
    """<root>/<name>-<key>, written by write(dir) only when it is missing: the key is the SHA-256 of name, of extra
    (what else the output depends on and is not a file, e.g. a shape), of PYTHON_INPUTS, of the
    file that defines write and of these inputs' contents and paths in the checkout (__pycache__ left out), so the
    directory is written once per machine while they stay the same. root defaults to cache_root(). Each use touches
    <name>-<key>.used; writing a new entry removes the name's entries unused for CACHE_UNUSED. write gets an empty
    directory, renamed into place only once it returns, its files then read only; on an error nothing is left.
    While TTIOM_TEST_WRITES is set, the write's bytes get a line of their own, "<name> (generated)": on tmpfs, which
    write_bytes leaves out, the entry's blocks, which the tmpfs lines then leave out."""
    root = Path(root) if root is not None else cache_root()
    final = root / f"{name}-{_key(name, [*PYTHON_INPUTS, *_writer_file(write), *inputs], extra)}"
    stamp = Path(f"{final}.used")
    root.mkdir(parents=True, exist_ok=True)
    with _cache_lock(root, fcntl.LOCK_SH):
        if final.is_dir():
            stamp.touch()
            return final
    work = Path(tempfile.mkdtemp(prefix=f".{name}-", dir=root))
    before = _written_tree() if WRITES else None
    on_tmpfs, generated = 0, None
    try:
        write(work)
        for path in work.rglob("*"):  # a test that writes into the cache fails, not every later run
            if path.is_file() and not path.is_symlink():
                path.chmod(path.stat().st_mode & ~0o222)
        if before is not None and _on_tmpfs(work):
            with _lock:
                on_tmpfs = _size(work, True)  # a test's hard link to its files adds nothing
                st = work.stat()
                generated = (st.st_dev, st.st_ino)  # the same directory once renamed
                _generated.add(generated)
        with _cache_lock(root, fcntl.LOCK_EX):
            try:
                work.rename(final)
            except OSError:  # another session's rename came first
                if not final.is_dir():
                    raise
                shutil.rmtree(work)
            stamp.touch()
            _evict(root, name, final)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        _generated.discard(generated)
        on_tmpfs = 0  # removed: its RAM is free again
        raise
    finally:
        if before is not None and (n := _written_since(before)) + on_tmpfs:
            with _lock:
                _nested_line(f"{name} (generated)", n, on_tmpfs)
    return final


def _evict(root: Path, name: str, keep: Path) -> None:
    """Removes name's entries, and the temp directories a killed write left, unused for CACHE_UNUSED."""
    old = time.time() - CACHE_UNUSED
    entry_re, work_re = re.compile(rf"{re.escape(name)}-[0-9a-f]{{16}}"), re.compile(rf"\.{re.escape(name)}-\w{{8}}")
    for entry in root.iterdir():
        if entry == keep or not (entry_re.fullmatch(entry.name) or work_re.fullmatch(entry.name)):
            continue
        stamp = Path(f"{entry}.used")
        try:
            if (stamp if stamp.exists() else entry).stat().st_mtime > old:
                continue
        except FileNotFoundError:
            continue
        shutil.rmtree(entry, ignore_errors=True)
        stamp.unlink(missing_ok=True)


@pytest.fixture(scope="session")
def cached_dir():
    """cached_dir(name, write, inputs=(), root=None, extra="") -> Path: a deterministic session fixture's directory,
    written once per machine while its code and inputs stay the same, not once per run (docs/TESTING_MANUAL.md § Test
    disk writes). Name every file write reads beyond python/ in inputs. Its files are read only: link to them (a
    symlink when the test's directory may be on another file system) and copy only what the test changes."""
    return _cached_dir


def _on_tmpfs(path: Path) -> bool:
    with open("/proc/self/mountinfo") as mounts:
        # "36 35 98:0 / /mnt rw - ext4 /dev/sda1 rw": the mount point is the 5th field, the type the 1st after "-".
        points = [(line.split()[4], line.split(" - ")[1].split()[0]) for line in mounts]
    path = str(path.resolve())
    _, kind = max(
        (p for p in points if path == p[0] or path.startswith(p[0].rstrip("/") + "/")), key=lambda p: len(p[0])
    )
    return kind == "tmpfs"


@pytest.fixture
def disk_tmp_path(tmp_path):
    """tmp_path, for a test that measures its writes, which write_bytes does not count on tmpfs: when tmp_path is on
    tmpfs (pytest_host's TTIOM_TEST_TMP_DIR), a new directory under $TTIOM_TMP_DIR/<checkout> instead, removed after
    the test; skipped when there is none on a disk."""
    if not _on_tmpfs(tmp_path):
        yield tmp_path
        return
    base = os.environ.get("TTIOM_TMP_DIR")
    disk = Path(base).expanduser() / paths.checkout_name() if base else None
    if disk is None or (disk.mkdir(parents=True, exist_ok=True) or _on_tmpfs(disk)):
        pytest.skip(f"{tmp_path} is on tmpfs, whose writes are not counted, and TTIOM_TMP_DIR is not on a disk")
    path = Path(tempfile.mkdtemp(prefix="disk-tmp-", dir=disk))
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def pytest_runtest_logreport(report):
    if not TIMES:
        return
    _seconds[report.nodeid] = _seconds.get(report.nodeid, 0.0) + report.duration
    if report.when == "teardown":
        with open(TIMES, "a") as times:
            times.write(f"{_seconds.pop(report.nodeid):.3f}\t{TEST_NAME}\t{report.nodeid}\n")


def pytest_sessionfinish(session, exitstatus):
    # A selection that matches nothing, such as -m model on a tree without model tests, passes.
    if exitstatus == pytest.ExitCode.NO_TESTS_COLLECTED:
        session.exitstatus = pytest.ExitCode.OK


# The converter's mini sources (python/tests/convert and python/tests/deepseek), written once per machine while ttiom's
# Python stays the same (cached_dir: otherwise ~45 MB and the shards per run). Tests that change files copy them first.
# Each fixture imports inside its body: this conftest must not import torch for every test.


@pytest.fixture(scope="session")
def mini_checkpoint(cached_dir):
    from ttiom.deepseek.convert import testing

    return cached_dir("mini_checkpoint", testing.write_mini_checkpoint)


@pytest.fixture(scope="session")
def mini_ista(mini_checkpoint, cached_dir):
    from ttiom.deepseek.convert import testing

    return cached_dir("mini_ista", lambda out: testing.write_mini_ista(out, mini_checkpoint))


@pytest.fixture(scope="session")
def mini_plan(mini_checkpoint, mini_ista):
    """The plan of the default mini sources, with the committed Usage Profile."""
    from ttiom.convert.plan import make_plan
    from ttiom.deepseek.convert import sources
    from ttiom.deepseek.convert.rules import RULES

    return make_plan(RULES, sources.load(mini_checkpoint, mini_ista))


@pytest.fixture(scope="session")
def coded_base(cached_dir):
    """build_mini_dir at test_build.py's shape, without its Host Pack: base/checkpoint, base/ista, base/profile and
    base/model, the base of test_coded_pack.py and of test_host.py's host-result. Built under the fixed converter string
    ttiom.convert.testing.CONVERTER: the converter enters the headers, the manifest and the plan hash, and the live one
    names the commit, so the entry would be rewritten after every commit. ~67 MiB, over the 64 MiB line for generated
    inputs: the Device Pack (32 MiB) and Coded Pack (16.8 MiB) carry full 16 MiB headers, which verify's quick and full
    checks and the host step read, plus the 11 MiB checkpoint; written once per machine while python/src and this file
    stay the same."""
    from ttiom.convert.testing import fixed_converter
    from ttiom.deepseek.convert import testing

    def write(out):
        with fixed_converter():
            testing.build_mini_dir(out, shape, host_pack=False)

    shape = testing.MiniShape(experts=2, hidden=256, hc_mult=1)
    return cached_dir("coded-base", write, extra=f"{shape!r}")


@pytest.fixture
def one_thread():
    """torch at one thread for the test. Many small elementwise ops: torch's threads mostly spin in their barriers (3x
    the CPU time of one thread), so on a loaded machine (load ~100) 16 concurrent copies of an rtn case took 24-27 s
    each at 4 threads and 0.5-1.1 s at one; m2's bits are also claimed at one thread. The thread count is
    process-wide, so it is restored. torch is imported here, not by this conftest, which every pytest run loads."""
    import torch

    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)
