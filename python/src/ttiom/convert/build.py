# SPDX-License-Identifier: Apache-2.0
"""ttiom-convert build: the whole Model Directory in one resumable command (BUILD's spec § Run order). The parent
plans, keeps the journal and decides everything; spawned worker processes write items and return their digests, so
neither --jobs, the work order nor a kill can change a byte. step.py holds the items, the worker pool, the progress
lines, the file helpers and the phases build shares with host-pack (step.Journaled)."""

import argparse
import datetime
import os
import time
from pathlib import Path

import torch

from ttiom import paths
from ttiom.convert import coded, engram, journal, pack, plan, registry, step, verify
from ttiom.convert import gguf as ttgguf
from ttiom.convert.coded import CODED_D, CODED_FILE, CodedPlan
from ttiom.convert.gguf import Hasher, cs_file
from ttiom.convert.journal import Copy, Header, Tensor
from ttiom.convert.plan import ENGRAM_D, ENGRAM_FILE, PACK_D, PACK_FILE, PROFILE_FILE, Entry, Plan, PlanError
from ttiom.convert.rules import ModelRules
from ttiom.convert.sources import Checkpoint
from ttiom.convert.step import (
    MANIFEST_TMP,
    BuildError,
    Item,
    Progress,
    Summary,
    fallocate,
)

MANIFEST = verify.MANIFEST

# build runs the Model's finish step last (DeepSeek's host-pack: docs/formats.md § Manifest, Adding the Host Pack);
# tests of build's own logic turn it off, as they set step.START_METHOD.
HOST_PACK = True
_COPY_READ = 1 << 24


_FORM_OF = {file: form for form, (file, _) in coded.FORMS.items()}

# Workers: module globals set once per process by _init; tasks are top-level functions of picklable arguments.

_W: dict = {}


def _open(rules: ModelRules, checkpoint_dir: Path, dirs: dict):
    return rules.open(Checkpoint(checkpoint_dir, rules.metadata), dirs)


def _init(model_type: str, checkpoint_dir: Path, dirs: dict, model_dir: Path) -> None:
    # One torch thread a worker: M2's pages are bit-equal only at a fixed thread count; parallelism is --jobs.
    torch.set_num_threads(1)
    rules = registry.by_model_type(model_type)
    _W["rules"], _W["src"], _W["model"] = rules, _open(rules, checkpoint_dir, dirs), Path(model_dir)


def _tensor(file: str, entry: Entry) -> bytes:
    path, rules, src = _W["model"] / file, _W["rules"], _W["src"]
    if file == PACK_FILE:
        return pack.write_tensor(path, entry, src.checkpoint, stored=rules.stored(src, entry))
    if (form := _FORM_OF.get(file)) is not None:
        return coded.write_tensor(path, entry, rules, src, form)
    return engram.write_tensor(path, entry, rules, src)


def _task(item: Item) -> tuple:
    """The item's worker function and arguments."""
    return (_tensor, (item.file, item.entry)) if item.entry is not None else (_copy, (item.copy,))


def _copy(copy: plan.Copy) -> bytes:
    """The source's bytes into model_dir/<name>, fdatasync'd; returns the source's cs."""
    hasher, done = Hasher(), 0
    with open(copy.path, "rb") as src:
        fd = os.open(_W["model"] / copy.name, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        try:
            while chunk := src.read(_COPY_READ):
                hasher.update(chunk)
                view = memoryview(chunk)
                while len(view):
                    view = view[os.write(fd, view) :]
                done += len(chunk)
            os.fdatasync(fd)
        finally:
            os.close(fd)
    if done != copy.size:
        raise ValueError(f"{copy.name}: copied {done} B of {copy.path}, the plan has {copy.size} B")
    return hasher.digest()


# Items: what the journal records, one per tensor and copy.


def _items(p: Plan, cp: CodedPlan | None) -> list[Item]:
    """Every item in work order: the Engram row tables and the ISTA copies, longest first, then the Pack and the
    Coded Pack in plan order, the hash tables and the profile copy."""

    def copy(c: plan.Copy) -> Item:
        return Item(("copy", c.name), "copies", c.name, 0, c.size, copy=c)

    tensor = step.tensor_item
    rows = [tensor(ENGRAM_FILE, e, "engram") for e in p.engram if e.rows is not None]
    tables = [tensor(ENGRAM_FILE, e, "engram") for e in p.engram if e.rows is None]
    shards = [copy(c) for c in p.copies if c.name != PROFILE_FILE]
    profile = [copy(c) for c in p.copies if c.name == PROFILE_FILE]
    packed = [tensor(PACK_FILE, e, "dense") for e in p.pack]
    coded_items = [tensor(CODED_FILE, e, "experts") for e in cp.entries] if cp is not None else []
    longest = sorted(rows + shards, key=lambda i: -i.size)
    return longest + packed + coded_items + tables + profile


def _kv(kvs: list[tuple], key: str):
    return next(v for k, _, v, *_ in kvs if k == key)


def _manifest(
    rules: ModelRules,
    p: Plan,
    cp: CodedPlan | None,
    model_dir: Path,
    checkpoint: Checkpoint,
    digests: dict[tuple, bytes],
) -> dict:
    """docs/formats.md § Manifest, its key order as the example; the files in the rules' order, but the optional ones
    build does not write (the finish step's)."""
    sizes = {name: size for name, size, _ in checkpoint.stat()}

    def checkpoint_source(name: str) -> dict:
        return {"name": name, "size": sizes[name], "checksum": None}

    copies = {c.name: c for c in p.copies}

    def gguf_entry(name: str, role: str, arch: str, kvs: list[tuple], d: int, sources: list) -> dict:
        version = [_kv(kvs, f"{arch}.version_major"), _kv(kvs, f"{arch}.version_minor")]
        path = model_dir / name
        return {
            "name": name,
            "role": role,
            "format": arch,
            "version": version,
            "size": path.stat().st_size,
            "checksum": cs_file(path, 0, d).hex(),
            "covers": "header",
            "header_bytes": d,
            "sources": sources,
        }

    def pack_entry(f) -> dict:
        pack_files = _kv(p.pack_kvs, f"{plan.PACK_ARCH}.source.files")
        used = {e.source_file for e in p.pack}
        sources = [checkpoint_source(f) for i, f in enumerate(pack_files) if i in used]
        return gguf_entry(PACK_FILE, f.role, plan.PACK_ARCH, p.pack_kvs, PACK_D, sources)

    def engram_entry(f) -> dict:
        sources = []
        for name in _kv(p.engram_kvs, f"{plan.ENGRAM_ARCH}.source.files"):
            if name in copies:
                sources.append({"name": name, "size": copies[name].size, "checksum": digests[("copy", name)].hex()})
            else:
                sources.append(checkpoint_source(name))
        return gguf_entry(ENGRAM_FILE, f.role, plan.ENGRAM_ARCH, p.engram_kvs, ENGRAM_D, sources)

    def coded_entry(f) -> dict:
        sources = [checkpoint_source(name) for name in cp.sources]
        return gguf_entry(CODED_FILE, f.role, coded.CODED_ARCH, cp.kvs, CODED_D, sources)

    def copy_entry(f) -> dict:
        c = copies[f.name]
        digest = digests[("copy", c.name)].hex()
        return {
            "name": c.name,
            "role": f.role,
            "format": f.format,
            "version": [f.major, f.minor],
            "size": c.size,
            "checksum": digest,
            "covers": "file",
            "sources": [{"name": Path(c.path).name, "size": c.size, "checksum": digest}],
        }

    built = {PACK_FILE: pack_entry, ENGRAM_FILE: engram_entry, CODED_FILE: coded_entry}
    files = []
    for f in rules.files:
        if f.name in built:
            files.append(built[f.name](f))
        elif f.name in copies:
            files.append(copy_entry(f))
        elif not f.optional:
            raise PlanError(f"{f.name}: a {f.role} file of {rules.manifest_name} that build neither writes nor copies")
    return {
        "format": "ttiom-manifest",
        "version": [1, 1],
        "model": rules.manifest_name,
        "created": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "converter": p.converter,
        "checksum": {"algorithm": "xxh3-128", "piece_bytes": 1 << 28},
        "files": files,
    }


# The build.


class _Build(step.Journaled):
    """One build of the Model Directory `dir`: run() goes through the phases, and every method below it is one of
    them or a part of one; step.Journaled has the phases it shares with host-pack."""

    NOUN = "build"
    RESTART = "rerun with --restart to build it afresh"

    def __init__(
        self, rules: ModelRules, checkpoint_dir, dirs: dict, model_dir, jobs: int, profile, dense_bf16, summary, usage
    ):
        super().__init__(model_dir, journal.NAME, jobs, summary, usage)
        self.rules, self.checkpoint_dir = rules, Path(checkpoint_dir).absolute()
        self.dirs = {k: Path(v).absolute() for k, v in dirs.items()}
        self.profile, self.dense_bf16 = profile, dense_bf16
        # The GGUFs build writes, in this order; each only when the Model's files list it.
        self.ggufs = [f for f in (PACK_FILE, ENGRAM_FILE, CODED_FILE) if plan.lists(rules, f)]

    def run(self, restart: bool) -> None:
        with self.phase("plan"):
            self.prepare()
            self.by_key = {i.key: i for i in self.items}
            self.progress = Progress(self.items, self.progress.usage)
            self.progress.set_phase("plan")
        with self.phase("state"):
            state = self.state(restart)
            if state == "up to date":
                self.summary.up_to_date, self.summary.skipped = True, len(self.items)
                return
            plan.check_room(self.summary.files, self.dir)
            if state == "fresh":
                self.dir.mkdir(parents=True, exist_ok=True)
                journal.rewrite(self.journal_path, self.hash, [])
        with self.phase("headers"), self.appending():
            self.headers()
        self.work(state, (self.rules.model_type, self.checkpoint_dir, self.dirs, self.dir), _init, _task)
        with self.phase("patch"):
            self.patch()
        with self.phase("check"):
            self.install(_manifest(self.rules, self.plan, self.coded, self.dir, self.checkpoint, self.digests))

    def prepare(self) -> None:
        """Plans: hash, shape, items (in work order), summary.files and summary.tensors."""
        rules = self.rules
        self.src = _open(rules, self.checkpoint_dir, self.dirs)
        self.checkpoint = self.src.checkpoint
        self.plan = plan.make_plan(rules, self.src, self.profile, self.dense_bf16)
        hashes = plan.plan_hash(self.plan, self.src)
        self.coded = None
        if CODED_FILE in self.ggufs:
            self.coded = coded.make_plan(rules, self.src, self.plan.converter)
            # plan.py cannot import coded (coded imports plan): the two plans' hashes, hashed together.
            hashes += coded.plan_hash(self.coded, self.checkpoint)
            self.hash = ttgguf.cs_hex(hashes.encode())
        else:
            self.hash = hashes
        self.shape = verify.ModelShape(**self.plan.shape)
        self.items = _items(self.plan, self.coded)
        p = self.plan
        self.sizes = {PACK_FILE: p.pack_bytes, ENGRAM_FILE: p.engram_bytes}
        if self.coded is not None:
            self.sizes[CODED_FILE] = self.coded.bytes
        self.sizes = {f: self.sizes[f] for f in self.ggufs}
        self.summary.files = (
            {f: self.sizes[f] for f in self.ggufs if f != CODED_FILE}
            | {c.name: c.size for c in p.copies}
            | {f: self.sizes[f] for f in self.ggufs if f == CODED_FILE}
        )
        tensors: dict[str, int] = {}
        for name in [f"{PACK_FILE} {e.format.name}" for e in p.pack] + [
            f"{ENGRAM_FILE} {e.ggml_type.name}" for e in p.engram
        ]:
            tensors[name] = tensors.get(name, 0) + 1
        if self.coded is not None:
            tensors[f"{CODED_FILE} coded"] = len(self.coded.entries)
        self.summary.tensors = tensors

    def state(self, restart: bool) -> str:
        """fresh, resume or up to date (spec § Run order, step 1); refuses touching nothing. A resume has dropped
        the temporaries and the torn last line."""
        outputs = [*self.ggufs, *(c.name for c in self.plan.copies)]
        if restart:
            for name in (MANIFEST, MANIFEST_TMP, journal.NAME, journal.TMP, *outputs, *self.rules.restart_files):
                (self.dir / name).unlink(missing_ok=True)
            return "fresh"
        if not self.journal_path.exists():
            present = [n for n in (*outputs, MANIFEST, MANIFEST_TMP) if (self.dir / n).exists()]
            if present:
                self.refuse(f"{present[0]} is there but no journal {journal.NAME}")
            return "fresh"
        j = self.read_journal()
        self.check_lines(j.lines)
        if self.finished():
            return "up to date"
        return self.resume(j)

    def finished(self) -> bool:
        if not (self.dir / MANIFEST).exists():
            return False
        try:
            verify.quick_check(self.dir, shape=self.shape)
        except verify.VerifyError as e:
            raise BuildError(
                f"{e}; the directory has its manifest but fails the quick check: rerun with --restart"
            ) from e
        return True

    def check_lines(self, lines: list[journal.Line]) -> None:
        """Every line names an item of the plan (a tensor of a journaled header, at its index), and every journaled
        output is there at its planned size."""
        headers = {line.file for line in lines if isinstance(line, Header)}
        ggufs = self.ggufs
        sizes = dict(self.sizes)
        for line in lines:
            if isinstance(line, Header):
                if line.file not in sizes:
                    self.refuse(f"{journal.NAME}: {line.text()}: no such file in the plan")
                continue
            item = self.by_key.get(line.key)
            if item is None:
                self.refuse(f"{journal.NAME}: {line.text()}: no such item in the plan")
            if isinstance(line, Tensor) and (line.file not in headers or line.index != item.entry.index):
                self.refuse(f"{journal.NAME}: {line.text()}: no header line for {line.file}, or not its index")
            if isinstance(line, Copy):
                sizes[line.name] = item.size
        for name in sorted(sizes):
            if name in headers or name not in ggufs:
                path = self.dir / name
                size = path.stat().st_size if path.is_file() else None
                if size != sizes[name]:
                    found = "missing" if size is None else f"{size} B"
                    self.refuse(f"{name}: journaled, but {found}, the plan has {sizes[name]} B")

    def headers(self) -> None:
        """Writes and journals the headers the journal does not have yet."""
        done = {line.file for line in self.lines if isinstance(line, Header)}
        writers = (
            (PACK_FILE, self.plan.pack_bytes, lambda path: pack.write_header(path, self.plan)),
            (
                ENGRAM_FILE,
                self.plan.engram_bytes,
                lambda path: engram.write_header(path, self.plan, self.rules, self.src),
            ),
            (CODED_FILE, self.sizes.get(CODED_FILE), lambda path: coded.write_header(path, self.coded)),
        )
        for file, size, write in writers:
            if file in self.ggufs and file not in done:
                write(self.dir / file)
                fallocate(self.dir / file, size)
                self.append(Header(file))

    def patch(self) -> None:
        digests = self.digests
        for file, module, p in (
            (PACK_FILE, pack, self.plan),
            (ENGRAM_FILE, engram, self.plan),
            (CODED_FILE, coded, self.coded),
        ):
            if file in self.ggufs:
                tensors = {k[2]: d for k, d in digests.items() if k[0] == "tensor" and k[1] == file}
                module.patch_checksums(self.dir / file, p, tensors)


def source_dirs(rules: ModelRules, dirs) -> dict[str, Path]:
    """The Model's extra source directories: those given, the others from their environment variables. A directory
    of no source of this Model (another Model's flag), or a source neither given nor set, is refused."""
    dirs = dict(dirs or {})
    for key in dirs:
        if key not in rules.source_dirs:
            raise PlanError(
                f"--{key}-dir: not a source of the checkpoint's Model: its model_type is {rules.model_type!r}, whose "
                f"sources are {', '.join(f'--{k}-dir' for k in rules.source_dirs) or 'the checkpoint alone'}"
            )
    out = {}
    for key, var in rules.source_dirs.items():
        if key in dirs:
            out[key] = Path(dirs[key])
        elif (path := paths.get(var)) is not None:
            out[key] = path
        else:
            raise PlanError(f"--{key}-dir not given and ${var} not set")
    return out


def build(checkpoint_dir, model_dir, jobs: int, restart: bool, *, dirs=None, profile=None, dense_bf16=False) -> Summary:
    """Builds or resumes the Model Directory model_dir from the checkpoint, whose config.json's model_type names the
    Model, and the Model's other sources `dirs` (DeepSeek: {"ista": ISTA's shards}; a missing one from its
    environment variable), then runs the Model's finish step (DeepSeek's host-pack, also when the build itself is up
    to date; HOST_PACK); returns once manifest.json is in place and the checks passed. `profile` replaces the
    committed Usage Profile (tests only). `dense_bf16` stores the tensors the rules give bfp8_b as bf16 (the plan
    hash covers it, so a resume with the other setting is refused). An unknown Model or a foreign source directory is
    refused before model_dir is touched. Raises BuildError (or the PlanError, SourceError or OSError of its cause).
    Samples the resources of this process and its workers."""
    start = time.monotonic()
    rules = registry.for_checkpoint(checkpoint_dir)
    dirs = source_dirs(rules, dirs)

    def make(summary, usage):
        return _Build(rules, checkpoint_dir, dirs, model_dir, jobs, profile, dense_bf16, summary, usage)

    summary = step.run_step(make, jobs, restart)
    if HOST_PACK and (h := rules.finish(model_dir, jobs)) is not None:
        summary.files |= h.files
        summary.tensors |= h.tensors
        summary.phases["host-pack"] = h.elapsed
        summary.converted, summary.written = summary.converted + h.converted, summary.written + h.written
        summary.up_to_date = summary.up_to_date and h.up_to_date
        summary.peak_rss = max(summary.peak_rss, h.peak_rss)
        summary.elapsed = time.monotonic() - start
    return summary


# ttiom-convert build.


def _source_flags() -> dict[str, str]:
    """Every registered Model's source directories: name -> environment variable."""
    out = {}
    for rules in registry.known():
        out |= rules.source_dirs
    return out


def add_parser(subparsers) -> argparse.ArgumentParser:
    text = "build or resume the Model Directory (the default subcommand)"
    parser = subparsers.add_parser("build", help=text, description=text)
    flags = [("checkpoint", "TTIOM_CHECKPOINT_DIR"), *_source_flags().items(), ("model", "TTIOM_MODEL_DIR")]
    for flag, var in flags:
        parser.add_argument(f"--{flag}-dir", type=Path, help=f"default: ${var}")
    step.add_jobs(parser)
    parser.add_argument("--restart", action="store_true", help="delete the outputs and the journal, then build afresh")
    parser.add_argument(
        "--dense-bf16", action="store_true", help="store every tensor the Model's rules give bfp8_b as bf16"
    )
    return parser


def run(args: argparse.Namespace) -> int:
    checkpoint_dir = args.checkpoint_dir if args.checkpoint_dir is not None else paths.checkpoint_dir()
    dirs = {key: d for key in _source_flags() if (d := getattr(args, f"{key.replace('-', '_')}_dir")) is not None}
    model_dir = args.model_dir if args.model_dir is not None else paths.model_dir()
    summary = build(checkpoint_dir, model_dir, args.jobs, args.restart, dirs=dirs, dense_bf16=args.dense_bf16)
    for line in summary.lines():
        print(line)
    return 0
