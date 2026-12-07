# SPDX-License-Identifier: Apache-2.0
"""ttiom-convert coded-pack-bfp8: the optional BFP8_b Coded Pack (docs/formats.md § Coded Pack § Version 2, § BFP8_b
page layout), added to a finished Model Directory as § Manifest, Adding the BFP8_b Coded Pack says. A shared step: the
Model comes from the manifest's model, and it runs for a Model whose rules list the optional coded-pack-bfp8 role. On
build's plumbing (step.py) and its workers (build._init, build._tensor): the parent plans, keeps the journal
.ttiom-coded-pack-bfp8.journal and decides everything; spawned workers write each matrix's pages and return their
digests."""

import argparse
import os
from pathlib import Path

from ttiom import paths
from ttiom.convert import build, coded, journal, plan, registry, step, verify
from ttiom.convert.gguf import cs_file
from ttiom.convert.journal import Header, Tensor
from ttiom.convert.rules import ModelRules
from ttiom.convert.sources import Checkpoint
from ttiom.convert.step import MANIFEST_TMP, BuildError, Progress, Summary

FORM = "bfp8_b"
FILE, ROLE = coded.FORMS[FORM]
JOURNAL = ".ttiom-coded-pack-bfp8.journal"
MANIFEST = verify.MANIFEST
MANIFEST_VERSION = [1, 3]


def _without(manifest: dict) -> dict:
    """The manifest with no entry of FILE, `version` and all else as they are."""
    return {**manifest, "files": [f for f in manifest.get("files", []) if f.get("name") != FILE]}


def _lists(manifest: dict) -> bool:
    return any(isinstance(f, dict) and f.get("name") == FILE for f in manifest.get("files", []))


def _kv(kvs: list[tuple], key: str):
    return next(v for k, _, v, *_ in kvs if k == key)


class _Step(step.Journaled):
    """One coded-pack-bfp8 run on the Model Directory `dir` from the checkpoint `checkpoint_dir`: run() goes through
    the phases; step.Journaled has the phases it shares with build."""

    CHANGES = "a checkpoint file, the converter or its commit changed"

    def __init__(self, model_dir, checkpoint_dir, jobs: int, summary: Summary, usage):
        super().__init__(model_dir, JOURNAL, jobs, summary, usage)
        self.checkpoint_dir = Path(checkpoint_dir).absolute()

    def read_manifest(self) -> dict:
        path = self.dir / MANIFEST
        if not path.is_file():
            self.refuse(f"no {MANIFEST}: coded-pack-bfp8 adds {FILE} to a finished Model Directory", restart=False)
        try:
            return verify._read_manifest(path)
        except verify.VerifyError as e:
            self.refuse(str(e), restart=False)

    def run(self, restart: bool) -> None:
        with self.phase("plan"):
            manifest = self.read_manifest()
            self.model(manifest)
            if restart:
                self.restart(manifest)
                manifest = self.read_manifest()
            if _lists(manifest) and self.listed_passes():
                self.summary.up_to_date = True
                self.summary.files = {FILE: (self.dir / FILE).stat().st_size}
                return
            self.input_check(manifest)
            self.items = [step.tensor_item(FILE, e, "experts") for e in self.plan.entries]
            self.by_key = {i.key: i for i in self.items}
            self.progress = Progress(self.items, self.progress.usage)
            self.progress.set_phase("plan")
        with self.phase("state"):
            state = self.state()
            if state == "fresh":
                plan.check_room({FILE: self.plan.bytes}, self.dir)
                journal.rewrite(self.journal_path, self.hash, [])
        with self.phase("header"), self.appending():
            if not any(isinstance(x, Header) for x in self.lines):
                coded.write_header(self.dir / FILE, self.plan)
                step.fallocate(self.dir / FILE, self.plan.bytes)
                self.append(Header(FILE))
        initargs = (self.rules.model_type, self.checkpoint_dir, {}, self.dir)
        self.work(state, initargs, build._init, lambda i: (build._tensor, (i.file, i.entry)))
        with self.phase("patch"):
            coded.patch_checksums(self.dir / FILE, self.plan, {k[2]: d for k, d in self.digests.items()})
        with self.phase("check"):
            self.install(self.manifest(), files={FILE})

    def model(self, manifest: dict) -> None:
        """The Model of the manifest, which must list the optional role; the checkpoint of that Model; the plan, its
        hash and shape; the checkpoint belongs to the directory (belongs). Reads only; refuses naming the cause."""
        name = manifest.get("model")
        rules = registry.by_manifest_name(name)
        if rules is None:
            self.refuse(f"{MANIFEST}: model {name!r} is no known Model", restart=False)
        if not any(f.role == ROLE and f.name == FILE and f.optional for f in rules.files):
            self.refuse(f"{rules.manifest_name} has no optional {ROLE} file ({FILE})", restart=False)
        found = registry.for_checkpoint(self.checkpoint_dir)
        if found is not rules:
            self.refuse(
                f"{self.checkpoint_dir}: model_type {found.model_type!r} is {found.manifest_name}'s, the directory "
                f"holds {rules.manifest_name} (model_type {rules.model_type!r})",
                restart=False,
            )
        self.rules = rules
        self.src = rules.open(Checkpoint(self.checkpoint_dir, rules.metadata), {})
        self.checkpoint = self.src.checkpoint
        self.shape = verify.ModelShape(**self.src.shape)
        self.plan = coded.make_plan(rules, self.src, form=FORM)
        self.hash = coded.plan_hash(self.plan, self.checkpoint)
        self.summary.files = {FILE: self.plan.bytes}
        self.summary.tensors = {f"{FILE} coded": len(self.plan.entries)}
        self.belongs(manifest, rules)

    def belongs(self, manifest: dict, rules: ModelRules) -> None:
        """The checkpoint is the directory's: general.name, the config keys and expert.layers and .count of the plan
        equal the Device Pack's header, and each checkpoint shard the plan reads is listed, at its size, by the Device
        Pack's or the Coded Pack's entry, and neither lists it at another size (an expert-only shard: only the Coded
        Pack's lists it). Checked before the quick check, which runs at the checkpoint's shape: a checkpoint of
        another shape is refused by the key that differs."""
        pack = next(f for f in rules.files if f.role == "device-pack")
        entry = next((f for f in manifest.get("files", []) if isinstance(f, dict) and f.get("name") == pack.name), None)
        if entry is None:
            self.refuse(f"{MANIFEST} lists no {pack.name}", restart=False)
        try:
            g = verify._Gguf(self.dir, pack.name)
            P, C, VT = plan.PACK_ARCH, coded.CODED_ARCH, verify._VT
            pairs = [("general.name", "general.name", VT.STRING)]
            pairs += [(f"{C}.{k}", f"{P}.{k}", VT.STRING) for k in rules.config_keys]
            pairs += [(f"{C}.{k}", f"{P}.{k}", VT.UINT32) for k in ("expert.layers", "expert.count")]
            for ours, theirs, vt in pairs:
                if _kv(self.plan.kvs, ours) != g.get(theirs, vt):
                    self.refuse(
                        f"{self.checkpoint_dir} is not the checkpoint of this directory: its {ours} differs from "
                        f"{pack.name}'s {theirs}",
                        restart=False,
                    )
        except verify.VerifyError as e:
            self.refuse(f"{pack.name}: cannot read the Device Pack's keys: {e}", restart=False)
        coded_name = next(f.name for f in rules.files if f.role == "coded-pack")
        coded_entry = next(
            (f for f in manifest.get("files", []) if isinstance(f, dict) and f.get("name") == coded_name), {}
        )
        # (entry's file name, {source name: its sizes}); a missing Coded Pack entry lists nothing (the input check
        # refuses it)
        listed = []
        for name, e in ((pack.name, entry), (coded_name, coded_entry)):
            by_name: dict = {}
            for s in e.get("sources", []):
                if isinstance(s, dict):
                    by_name.setdefault(s.get("name"), []).append(s.get("size"))
            listed.append((name, by_name))
        sizes = {n: size for n, size, _ in self.checkpoint.stat()}
        for name in self.plan.sources:
            size = sizes[name]
            if not any(name in by_name for _, by_name in listed):
                self.refuse(
                    f"{self.checkpoint_dir}: {name} of {size} B is listed by neither {pack.name}'s nor "
                    f"{coded_name}'s sources in {MANIFEST}",
                    restart=False,
                )
            for file, by_name in listed:
                if name in by_name and size not in by_name[name]:
                    self.refuse(
                        f"{self.checkpoint_dir}: {name} of {size} B, {file}'s sources in {MANIFEST} list it at "
                        f"{by_name[name][0]} B",
                        restart=False,
                    )

    def listed_passes(self) -> bool:
        """A listed BFP8_b Coded Pack that passes the quick check: up to date. One that fails refuses, with --restart
        advised only when the failure is its own."""
        try:
            verify.quick_check(self.dir, shape=self.shape)
        except verify.VerifyError as e:
            if e.file == FILE:
                raise BuildError(
                    f"{e}; {MANIFEST} lists {FILE}, which fails the quick check: rerun with --restart"
                ) from e
            raise BuildError(f"{e}; the directory fails the quick check") from e
        return True

    def restart(self, manifest: dict) -> None:
        """--restart: first the manifest without a listed entry (atomically), so a killed restart never leaves a
        manifest naming a missing file; then the file, its journal and the temporaries."""
        if _lists(manifest):
            tmp = self.dir / MANIFEST_TMP
            step.write_synced(tmp, step.dumps(_without(manifest)))
            os.rename(tmp, self.dir / MANIFEST)
            journal.sync_dir(self.dir)
        for name in (FILE, JOURNAL, JOURNAL + ".tmp", MANIFEST_TMP):
            (self.dir / name).unlink(missing_ok=True)
        journal.sync_dir(self.dir)

    def input_check(self, manifest: dict) -> None:
        """The quick check of the manifest without the entry, at the checkpoint's shape."""
        try:
            verify.quick_check(self.dir, manifest=_without(manifest), shape=self.shape)
        except verify.VerifyError as e:
            self.refuse(f"the input check failed: {e}", restart=False)

    def state(self) -> str:
        """fresh or resume; refuses touching nothing. A resume has dropped the temporaries and the torn last line."""
        if not self.journal_path.exists():
            if (self.dir / FILE).exists():
                self.refuse(f"{FILE} is there but no journal {JOURNAL}")
            (self.dir / MANIFEST_TMP).unlink(missing_ok=True)
            return "fresh"
        j = self.read_journal()
        headers = any(isinstance(x, Header) for x in j.lines)
        for line in j.lines:
            if isinstance(line, Header):
                ok = line.file == FILE
            else:
                item = self.by_key.get(line.key)
                ok = item is not None and isinstance(line, Tensor) and line.index == item.entry.index and headers
            if not ok:
                self.refuse(f"{JOURNAL}: {line.text()}: no such tensor of the plan")
        if headers:
            path = self.dir / FILE
            size = path.stat().st_size if path.is_file() else None
            if size != self.plan.bytes:
                found = "missing" if size is None else f"{size} B"
                self.refuse(f"{FILE}: journaled, but {found}, the plan has {self.plan.bytes} B")
        return self.resume(j)

    def manifest(self) -> dict:
        """The manifest read again, without an entry of FILE, plus its entry last, version [1, 3]. The install fully
        checks FILE only and quick-checks the directory against it."""
        sizes = {n: size for n, size, _ in self.checkpoint.stat()}
        kvs, path = self.plan.kvs, self.dir / FILE
        entry = {
            "name": FILE,
            "role": ROLE,
            "format": coded.CODED_ARCH,
            "version": [_kv(kvs, f"{coded.CODED_ARCH}.version_major"), _kv(kvs, f"{coded.CODED_ARCH}.version_minor")],
            "size": path.stat().st_size,
            "checksum": cs_file(path, 0, coded.CODED_D).hex(),
            "covers": "header",
            "header_bytes": coded.CODED_D,
            "sources": [{"name": n, "size": sizes[n], "checksum": None} for n in self.plan.sources],
        }
        manifest = {**_without(self.read_manifest()), "version": MANIFEST_VERSION}
        manifest["files"] = [*manifest["files"], entry]
        return manifest


def coded_pack_bfp8(model_dir, checkpoint_dir, jobs: int = step.DEFAULT_JOBS, restart: bool = False) -> Summary:
    """Adds the BFP8_b Coded Pack of the checkpoint checkpoint_dir to the finished Model Directory model_dir, or
    resumes it; returns once manifest.json lists it and its checks passed. Raises BuildError (or the PlanError,
    SourceError or OSError of its cause); any failure leaves the old manifest.json in place. Samples the resources of
    this process and its workers."""
    return step.run_step(lambda summary, usage: _Step(model_dir, checkpoint_dir, jobs, summary, usage), jobs, restart)


# ttiom-convert coded-pack-bfp8.


def add_parser(subparsers) -> argparse.ArgumentParser:
    text = f"add the optional BFP8_b Coded Pack ({FILE}) to a finished Model Directory, or resume it"
    parser = subparsers.add_parser("coded-pack-bfp8", help=text, description=text)
    parser.add_argument("--model-dir", type=Path, help="default: $TTIOM_MODEL_DIR")
    parser.add_argument("--checkpoint-dir", type=Path, help="default: $TTIOM_CHECKPOINT_DIR")
    step.add_jobs(parser)
    parser.add_argument(
        "--restart", action="store_true", help=f"delete {FILE} and its journal (and its manifest entry) first"
    )
    return parser


def run(args: argparse.Namespace) -> int:
    model_dir = args.model_dir if args.model_dir is not None else paths.model_dir()
    checkpoint_dir = args.checkpoint_dir if args.checkpoint_dir is not None else paths.checkpoint_dir()
    for line in coded_pack_bfp8(model_dir, checkpoint_dir, args.jobs, args.restart).lines():
        print(line)
    return 0
