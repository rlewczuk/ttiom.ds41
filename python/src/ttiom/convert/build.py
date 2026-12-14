# SPDX-License-Identifier: Apache-2.0
"""Parallel, deterministic, resumable safetensors -> portable MXFP4 GGUF v3 builder."""

import argparse
import concurrent.futures
import multiprocessing
import os
import re
from pathlib import Path

from ttiom import paths
from ttiom.convert import gguf as tg
from ttiom.convert import journal, pack, plan
from ttiom.convert.sources import Checkpoint
from ttiom.deepseek.convert import engram, rules


class BuildError(ValueError):
    """The build cannot start or resume cleanly."""


def journal_path(output: Path | str) -> Path:
    """Per-output journal path: <output.parent>/.<stem>.ttiom-convert.journal."""
    out = Path(output)
    stem = out.name[:-5] if out.name.endswith(".gguf") else out.name
    return out.parent / f".{stem}.ttiom-convert.journal"


def _cleanup_outputs(output: Path) -> None:
    """Remove prior single-file output, matching shard files, and journal files."""
    jpath = journal_path(output)
    jpath.unlink(missing_ok=True)
    jpath.with_name(jpath.name + ".tmp").unlink(missing_ok=True)
    output.unlink(missing_ok=True)
    stem = output.name[:-5] if output.name.endswith(".gguf") else output.name
    shard_re = re.compile(rf"^{re.escape(stem)}-\d{{5}}-of-\d{{5}}\.gguf$")
    if output.parent.is_dir():
        for entry in output.parent.iterdir():
            if shard_re.match(entry.name):
                entry.unlink(missing_ok=True)


_WORKER_CHECKPOINT: Checkpoint | None = None


def _init_worker(checkpoint: Checkpoint) -> None:
    global _WORKER_CHECKPOINT
    _WORKER_CHECKPOINT = checkpoint


def _worker_task(
    shard_path: Path,
    spec: rules.TensorSpec,
    index: int,
    offset: int,
) -> tuple[str, int, str, bytes]:
    assert _WORKER_CHECKPOINT is not None
    digest = pack.write_tensor_to_file(_WORKER_CHECKPOINT, shard_path, spec, offset)
    return shard_path.name, index, spec.name, digest


def build(
    checkpoint_dir: Path | str,
    output: Path | str,
    split_max_size: int = plan.DEFAULT_SPLIT_MAX_SIZE,
    jobs: int = 1,
    restart: bool = False,
) -> list[Path]:
    """Convert `checkpoint_dir` into portable MXFP4 GGUF v3 file(s) at `output`.

    Resumes cleanly from an existing journal when `restart=False`; wipes prior outputs and journal when `restart=True`.
    Returns the list of produced shard paths.
    """
    if jobs < 1:
        raise BuildError(f"jobs must be >= 1, got {jobs}")
    ckpt_dir = Path(checkpoint_dir)
    out = Path(output)
    jpath = journal_path(out)

    if restart:
        _cleanup_outputs(out)

    metadata_files = list(rules.CHECKPOINT_METADATA)
    if (ckpt_dir / "tokenizer_config.json").is_file():
        metadata_files.append("tokenizer_config.json")
    checkpoint = Checkpoint(ckpt_dir, metadata=tuple(metadata_files))

    p = plan.make_plan(ckpt_dir, out, split_max_size=split_max_size, checkpoint=checkpoint)
    out.parent.mkdir(parents=True, exist_ok=True)

    done_headers: set[str] = set()
    done_tensors: set[tuple[str, str]] = set()
    if jpath.is_file():
        j = journal.read(jpath)
        if j.plan_hash != p.plan_hash:
            raise BuildError(
                f"{jpath.name}: plan hash mismatch (inputs or --split-max-size changed); pass --restart to rebuild"
            )
        if j.torn:
            journal.cut_torn(jpath, j)
        shard_by_name = {s.path.name: s for s in p.shards}
        for line in j.lines:
            if isinstance(line, journal.Header):
                if line.file not in shard_by_name:
                    raise BuildError(f"{jpath.name}: unexpected shard {line.file}; pass --restart")
                sp = shard_by_name[line.file]
                if not sp.path.is_file() or sp.path.stat().st_size != sp.file_size:
                    raise BuildError(f"{sp.path}: missing or wrong size on resume; pass --restart")
                done_headers.add(line.file)
            elif isinstance(line, journal.Tensor):
                done_tensors.add((line.file, line.name))
    else:
        journal.rewrite(jpath, p.plan_hash, [])

    with journal.Writer(jpath) as jw:
        # Phase 1: write missing shard headers and pre-allocate shard sizes.
        for shard in p.shards:
            if shard.path.name not in done_headers:
                header_tensors = [(t.spec.name, t.spec.ggml_type, t.spec.ne, t.spec.nbytes) for t in shard.tensors]
                tg.write_portable_header(shard.path, shard.kvs, header_tensors)
                jw.append(journal.Header(shard.path.name))
                done_headers.add(shard.path.name)
        jw.sync(force=True)

        # Phase 2: write Engram hash tables directly in parent (small, computed once).
        hash_pending = [
            (shard, t)
            for shard in p.shards
            for t in shard.tensors
            if t.spec.kind == "engram_hash" and (shard.path.name, t.spec.name) not in done_tensors
        ]
        if hash_pending:
            tables = engram.hash_tables(ckpt_dir, p.args)
            for shard, t in hash_pending:
                ttype, ne, payload = tables[t.spec.name]
                if ttype != t.spec.ggml_type or ne != t.spec.ne or len(payload) != t.spec.nbytes:
                    raise BuildError(f"{t.spec.name}: hash table shape/type mismatch with plan")
                fd = os.open(shard.path, os.O_RDWR)
                try:
                    pack._pwrite_all(fd, payload, t.offset)
                finally:
                    os.close(fd)
                jw.append(journal.Tensor(shard.path.name, t.index, t.spec.name, tg.cs(payload)))
                done_tensors.add((shard.path.name, t.spec.name))

        # Phase 3: write remaining dense, stacked MXFP4, and Engram row tensors.
        pending = [
            (shard.path, t.spec, t.index, t.offset)
            for shard in p.shards
            for t in shard.tensors
            if t.spec.kind != "engram_hash" and (shard.path.name, t.spec.name) not in done_tensors
        ]
        if pending:
            if jobs == 1 or len(pending) == 1:
                for shard_path, spec, index, offset in pending:
                    digest = pack.write_tensor_to_file(checkpoint, shard_path, spec, offset)
                    jw.append(journal.Tensor(shard_path.name, index, spec.name, digest))
            else:
                ctx = multiprocessing.get_context("spawn")
                pool = concurrent.futures.ProcessPoolExecutor(
                    max_workers=jobs,
                    mp_context=ctx,
                    initializer=_init_worker,
                    initargs=(checkpoint,),
                )
                try:
                    futures = [
                        pool.submit(_worker_task, shard_path, spec, index, offset)
                        for shard_path, spec, index, offset in pending
                    ]
                    for fut in concurrent.futures.as_completed(futures):
                        fname, idx, name, digest = fut.result()
                        jw.append(journal.Tensor(fname, idx, name, digest))
                except BaseException:
                    pool.shutdown(wait=True, cancel_futures=True)
                    raise
                else:
                    pool.shutdown(wait=True)

    # Phase 4: fsync every shard and directory, then remove journal.
    for shard in p.shards:
        fd = os.open(shard.path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    journal.sync_dir(out.parent)
    jpath.unlink(missing_ok=True)
    jpath.with_name(jpath.name + ".tmp").unlink(missing_ok=True)
    return [s.path for s in p.shards]


def add_parser(subparsers) -> argparse.ArgumentParser:
    text = "convert a DeepSeek-V4.1 safetensors checkpoint into portable MXFP4 GGUF v3 file(s)"
    parser = subparsers.add_parser("build", help=text, description=text)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="safetensors checkpoint directory (default: $TTIOM_CHECKPOINT_DIR)",
    )
    parser.add_argument("--output", type=Path, required=True, help="output .gguf path (stem for sharded output)")
    parser.add_argument(
        "--split-max-size",
        type=int,
        default=plan.DEFAULT_SPLIT_MAX_SIZE,
        help=f"maximum bytes per shard (0 = single monolithic file; default: {plan.DEFAULT_SPLIT_MAX_SIZE})",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=min(os.cpu_count() or 1, 8),
        help="number of parallel worker processes",
    )
    parser.add_argument("--restart", action="store_true", help="wipe prior outputs and journal before building")
    return parser


def run(args: argparse.Namespace) -> int:
    ckpt_dir = args.checkpoint_dir if args.checkpoint_dir is not None else paths.checkpoint_dir()
    shards = build(
        ckpt_dir,
        args.output,
        split_max_size=args.split_max_size,
        jobs=args.jobs,
        restart=args.restart,
    )
    for path in shards:
        print(f"wrote {path} ({path.stat().st_size} B)")
    return 0
