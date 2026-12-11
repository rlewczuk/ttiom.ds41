# SPDX-License-Identifier: Apache-2.0
"""ttiom-qwen4-teacher: the Qwen Teacher's rows (docs/REFDATA.md § Qwen Teacher).

  env                       provenance JSON; no model, no locks
  rows --ids FILE --out DIR one rows run (model: take the ram, then the gpu lock)
  batch PLAN.json           several rows runs in one model load; a run whose manifest.json exists is skipped
  golden model --ceiling SPEC  the golden sets in refdata-qwen4/ (model: memory slice, then the ram and gpu locks)
  golden verify             check refdata-qwen4/ against its SHA256SUMS, and every set's ceiling report
  expert-stats              per-expert Hessians of every MoE layer over the Calibration Set (model: memory slice,
                            then the ram and gpu locks)
  trace --batch FILE --out OUT.trace  the routing trace of a profile batch (model: the ram, then the gpu lock;
                            ttiom-ref profile trace runs it)

Exit codes: 0 success, 1 failure, 2 usage error (also a missing checkpoint).
"""

import argparse
import json
import os
import sys
from pathlib import Path

import torch

from ttiom_qwen4_teacher import load
from ttiom_qwen4_teacher.precision import PARTS, Precision
from ttiom_qwen4_teacher.qsa import MODES
from ttiom_qwen4_teacher.quant import QuantError
from ttiom_qwen4_teacher.quant import parse as parse_quant

from ttiom.quality.ids import read_ids  # isort: skip  (python/src: the package puts it on sys.path)

RUN_KEYS = ("out", "last", "chunk", "compute", "fp32", "qsa", "quant")
DEVICE_ENV = "TTIOM_QWEN4_TEACHER_DEVICE"  # the compute device, default cuda:0 (the tests set cpu)


class Usage(Exception):
    pass


def _count(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, not {value}")
    return value


def _parts(text: str) -> list[str]:
    names = [p for p in text.split(",") if p]
    bad = [p for p in names if p not in (*PARTS, "all")]
    if bad:
        raise argparse.ArgumentTypeError(f"unknown parts {bad}: {','.join(PARTS)} or all")
    return names


def _quant(text: str) -> str:
    try:
        parse_quant(text)
    except QuantError as e:
        raise argparse.ArgumentTypeError(str(e)) from e
    return text


def _run_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--last", type=_count, metavar="N", help="rows only for each segment's last N positions")
    parser.add_argument("--chunk", type=_count, default=2048, metavar="N", help="positions per forward (default 2048)")
    parser.add_argument("--compute", choices=("fp32", "bf16"), default="fp32", help="fp32 (the Teacher, default)")
    parser.add_argument(
        "--fp32",
        type=_parts,
        default=[],
        metavar="PART[,PART...]",
        help=f"parts kept fp32 in bf16 compute: {', '.join(PARTS)}, all",
    )
    parser.add_argument("--qsa", choices=MODES, default="sparse", help="sparse (default) or hf (validation only)")
    parser.add_argument(
        "--quant",
        type=_quant,
        metavar="CLASS=FORMAT[,...]",
        help="fake quantization, applied left to right (docs/REFDATA.md § Qwen Teacher)",
    )


def _ceiling(text: str) -> str:
    try:
        precision = Precision.parse(text)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from e
    if precision == Precision("fp32"):
        raise argparse.ArgumentTypeError(f"{text}: the ceiling is a bf16 precision, not fp32")
    return str(precision)


def _sets(text: str) -> list[str]:
    from ttiom_qwen4_teacher.golden.plans import PLANS

    names = text.split(",")
    unknown = [n for n in names if n not in PLANS]
    if unknown or not names:
        raise argparse.ArgumentTypeError(f"unknown sets {unknown}: {','.join(PLANS)}")
    return names


def _checkpoint_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--checkpoint", type=Path, metavar="DIR", help=f"default: ${load.ENV}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ttiom-qwen4-teacher", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    sub.add_parser("env", help="provenance JSON; no model")
    rows = sub.add_parser("rows", help="rows of every segment of an ids file", description="rows of an ids file")
    rows.add_argument("--ids", type=Path, required=True, metavar="FILE", help="ids file (ttiom.quality.ids format)")
    rows.add_argument("--out", type=Path, required=True, metavar="DIR", help="teacher.tsv, .seg.json, manifest.json")
    _run_options(rows)
    _checkpoint_option(rows)
    batch = sub.add_parser(
        "batch",
        help="several rows runs in one load",
        description='PLAN.json: {"ids": FILE, "runs": [{"out": DIR, "last", "chunk", "compute", "fp32", "qsa", '
        '"quant"}, ...]};'
        " relative paths resolve against the plan's directory; runs with a manifest.json are skipped",
    )
    batch.add_argument("plan", type=Path, metavar="PLAN.json")
    _checkpoint_option(batch)
    golden = sub.add_parser("golden", help="golden sets (docs/REFDATA.md § Qwen golden data)")
    gsub = golden.add_subparsers(dest="golden", required=True, metavar="COMMAND")
    model = gsub.add_parser(
        "model", help="capture the sets", description="capture the fp32 Teacher's golden sets and their ceiling reports"
    )
    model.add_argument(
        "--ceiling", type=_ceiling, required=True, metavar="SPEC", help="CEILING's precision, e.g. bf16+fp32:hc,qsa"
    )
    model.add_argument("--sets", type=_sets, default=["s1", "l1"], metavar="SET[,SET...]", help="default s1,l1")
    model.add_argument(
        "--force", action="store_true", help="replace existing sets (each kept until its new one is done)"
    )
    _root_option(model)
    _checkpoint_option(model)
    verify = gsub.add_parser("verify", help="check the sets against SHA256SUMS")
    _root_option(verify)
    stats = sub.add_parser(
        "expert-stats",
        help="per-expert Hessians over the Calibration Set",
        description="every MoE layer's per-expert Hessians from the fp32 Teacher over the Qwen Calibration Set "
        "(docs/REFDATA.md § Qwen Teacher); resumes",
    )
    stats.add_argument("--out", type=Path, metavar="DIR", help="default: $TTIOM_DATA_DIR/expert-stats-qwen4")
    stats.add_argument("--calibration", type=Path, metavar="DIR", help="default: $TTIOM_DATA_DIR/calibration-qwen4")
    stats.add_argument("--tokens", type=_count, default=240_000, metavar="N", help="tokens selected (default 240000)")
    _checkpoint_option(stats)
    trace = sub.add_parser(
        "trace",
        help="the routing trace of a profile batch",
        description="the fp32 Teacher's router picks of a ttiom-ref profile batch file as a routing trace OUT and its "
        "sidecar (docs/REFDATA.md § Routing traces)",
    )
    trace.add_argument("--batch", type=Path, required=True, metavar="FILE", help="a ttiom-ref profile batch file")
    trace.add_argument("--out", type=Path, required=True, metavar="OUT.trace", help="never overwritten")
    trace.add_argument("--layers", type=_count, metavar="L", help="record layers 0..L-1 (default all)")
    trace.add_argument("--chunk", type=_count, default=2048, metavar="N", help="positions per call (default 2048)")
    _checkpoint_option(trace)
    return parser


def _root_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--root", type=Path, metavar="DIR", help="default: $TTIOM_DATA_DIR/refdata-qwen4")


def _precision(compute: str, fp32) -> Precision:
    return Precision(compute, _parts(fp32) if isinstance(fp32, str) else fp32)


def read_plan(path: Path) -> tuple[Path, list[dict]]:
    """(ids file, runs) of a batch plan, every run complete with the rows defaults; a Usage error for a bad plan."""
    try:
        plan = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        raise Usage(f"{path}: {e}") from e
    if not isinstance(plan, dict) or set(plan) != {"ids", "runs"} or not isinstance(plan["runs"], list):
        raise Usage(f'{path}: need {{"ids": FILE, "runs": [...]}}')
    base = path.parent
    defaults = _run_options_defaults()
    runs = []
    for i, run in enumerate(plan["runs"]):
        if not isinstance(run, dict) or "out" not in run:
            raise Usage(f"{path}: run {i} needs an out")
        unknown = sorted(set(run) - set(RUN_KEYS))
        if unknown:
            raise Usage(f"{path}: run {i}: unknown keys {unknown} (known: {', '.join(RUN_KEYS)})")
        r = defaults | run
        try:
            for key in ("last", "chunk"):
                if r[key] is not None and (not isinstance(r[key], int) or r[key] < 1):
                    raise ValueError(f"{key} {r[key]!r}: need an integer >= 1")
            if r["qsa"] not in MODES:
                raise ValueError(f"qsa {r['qsa']!r}")
            if r["quant"] is not None:
                if not isinstance(r["quant"], str):
                    raise ValueError(f"quant {r['quant']!r}: need a CLASS=FORMAT[,...] string")
                parse_quant(r["quant"])
            r["precision"] = _precision(r["compute"], r["fp32"])
        except (ValueError, argparse.ArgumentTypeError) as e:
            raise Usage(f"{path}: run {i}: {e}") from e
        r["out"] = base / r["out"]
        runs.append(r)
    return base / plan["ids"], runs


def _read_ids(path: Path) -> dict[str, list[int]]:
    """read_ids, with a malformed file a ValueError naming it (an unreadable one stays an OSError)."""
    try:
        segments = read_ids(path)
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(
            f'{path}: not an ids file ({e!r}); need {{"segments": [{{"name": ..., "ids": [...]}}]}}'
        ) from e
    if not segments:
        raise ValueError(f"{path}: no segments")
    return segments


def _run_options_defaults() -> dict:
    parser = argparse.ArgumentParser()
    _run_options(parser)
    return vars(parser.parse_args([]))


def _rows(teacher, ids_file: Path, segments: dict, run: dict) -> None:
    teacher.configure(precision=run["precision"], qsa=run["qsa"], quant=run["quant"])
    rows = teacher.rows(segments, chunk=run["chunk"], last=run["last"])
    teacher.write(run["out"], ids_file, rows)
    n = sum(len(r) for r in rows.values())
    print(
        f"wrote {run['out']}: {n} rows, {teacher.run.wall_seconds} s, peak GPU {teacher.run.peak_gpu_bytes / 2**30:.1f}"
        f" GiB, peak host {teacher.run.peak_host_bytes / 2**30:.1f} GiB",
        flush=True,
    )


def _load(checkpoint: Path | None):
    from ttiom_qwen4_teacher.teacher import Teacher

    try:
        directory = load.checkpoint_dir(checkpoint)
    except LookupError as e:
        raise Usage(str(e)) from e
    teacher = Teacher.load(directory, device=os.environ.get(DEVICE_ENV) or "cuda:0")
    print(f"loaded {directory} in {teacher.load_info['seconds']} s", flush=True)
    return teacher


def _golden(args: argparse.Namespace) -> int:
    from ttiom_qwen4_teacher import golden
    from ttiom_qwen4_teacher.golden import capture, ceiling, plans
    from ttiom_qwen4_teacher.teacher import TOOL, usage, versions

    from ttiom import paths, refdata  # isort: skip

    root = args.root or paths.data_dir() / "refdata-qwen4"
    if args.golden == "verify":
        count = refdata.verify(root)
        ceiling.verify_reports(root)
        print(f"{root}: {count} files verified")
        return 0
    if args.root is None:
        dirty = golden.tree_dirty()
        if dirty:
            raise RuntimeError("uncommitted changes in the capture's sources:\n  " + "\n  ".join(dirty))
    try:
        checkpoint = load.checkpoint_dir(args.checkpoint)
    except LookupError as e:
        raise Usage(str(e)) from e
    config = plans.text_config(checkpoint / "config.json")
    resolved = {name: plans.resolve(plans.PLANS[name], config) for name in args.sets}
    existing = ceiling.ceiling_of(root)
    if existing is not None and existing != args.ceiling:
        raise ValueError(
            f"{root}: its ceiling reports are at {existing}, not {args.ceiling}; a new ceiling needs a new root"
        )
    for name in list(resolved):
        present = (root / "model" / name).exists() and (root / ceiling.REPORTS / f"{name}.json").exists()
        if present and not args.force:
            print(f"model/{name}: exists, skipped (--force replaces it)", flush=True)
            del resolved[name]
    if not resolved:
        return 0
    over = [
        f"model/{name}: estimated {r.estimate_bytes():,} bytes, over its budget of {r.plan.budget:,}"
        for name, r in resolved.items()
        if r.estimate_bytes() > r.plan.budget
    ]
    over += [
        f"model/{name}: {r.held_bytes():,} held bytes for the ceiling reruns, over {ceiling.HELD_LIMIT:,}"
        for name, r in resolved.items()
        if r.held_bytes() > ceiling.HELD_LIMIT
    ]
    if over:
        raise ValueError("nothing captured:\n  " + "\n  ".join(over))
    teacher = _load(checkpoint)
    precision = Precision.parse(args.ceiling)
    for name, r in resolved.items():
        force = args.force or (root / "model" / name).exists()
        writer = refdata.SetWriter(f"model/{name}", root=root, source="teacher", force=force)
        held = ceiling.Held(r)
        try:
            with usage() as used:
                manifest = capture.capture_set(teacher, r, writer, ceiling=args.ceiling, held=held)
                modes = ceiling.run_modes(teacher, r, writer.dir, held, precision)
            cuda = teacher.device.type == "cuda"
            run = {
                "peak_gpu_bytes": torch.cuda.max_memory_reserved(teacher.device) if cuda else 0,
                "peak_host_bytes": used.peak_host_bytes,
                "argv": sys.argv,
                "tool": TOOL,
                "checkpoint": teacher.checkpoint_info(),
                "versions": versions(),
                "load": teacher.load_info,
            }
            report = ceiling.report(r, manifest, args.ceiling, modes)
            wall = sum(m["wall_seconds"] for m in modes.values())
            ceiling.write_report(root, report, wall_seconds=wall, held_bytes=held.bytes(), run=run)
            writer.finish(manifest)
        except BaseException:
            writer.abort()
            raise
        del held  # the next set's are held anew
        print(
            f"wrote model/{name}: {manifest['bytes']:,} bytes, {manifest['wall_seconds']} s, and its ceiling report:"
            f" {wall:.1f} s, peak GPU {run['peak_gpu_bytes'] / 2**30:.1f} GiB, peak host"
            f" {run['peak_host_bytes'] / 2**30:.1f} GiB",
            flush=True,
        )
    return 0


def _expert_stats(args: argparse.Namespace) -> int:
    from ttiom_qwen4_teacher import expert_stats

    from ttiom import paths  # isort: skip
    from ttiom.ref.calibration import reader  # isort: skip

    try:
        checkpoint = load.checkpoint_dir(args.checkpoint)
    except LookupError as e:
        raise Usage(str(e)) from e
    expert_stats.run(
        args.out or paths.data_dir() / "expert-stats-qwen4",
        args.calibration or reader.default_dir("qwen4"),
        args.tokens,
        checkpoint,
        os.environ.get(DEVICE_ENV) or "cuda:0",
        lambda: _load(checkpoint),
        min_rows=expert_stats.MIN_ROWS,
        chunk=expert_stats.CHUNK,
        argv=sys.argv,
    )
    return 0


def _trace(args: argparse.Namespace) -> int:
    from ttiom_qwen4_teacher import trace

    from ttiom.ref.traces import BatchError, read_batch  # isort: skip

    try:
        trace.sidecar_path(args.out)
        checkpoint = load.checkpoint_dir(args.checkpoint)
    except (ValueError, LookupError) as e:
        raise Usage(str(e)) from e
    if args.out.exists():
        raise Usage(f"{args.out} exists; a trace is never overwritten")
    text = json.loads((checkpoint / "config.json").read_text())["text_config"]
    layers = text["num_hidden_layers"] if args.layers is None else args.layers
    try:
        batch = read_batch(args.batch, vocab_size=text["vocab_size"])
        if batch.layers is not None and batch.layers != layers:
            raise BatchError(f"{args.batch}: layers {batch.layers}, but --layers {layers}")
    except BatchError as e:
        raise Usage(str(e)) from e
    teacher = _load(checkpoint)
    side = trace.run(
        teacher, args.out, batch.documents, layers=layers, batch=batch.batch, chunk=args.chunk, argv=sys.argv
    )
    print(
        f"wrote {args.out}: {side['tokens']} tokens, {side['wall_s']} s ({side['forward_tokens_per_s']} tok/s forward),"
        f" tie rows {side['ties_order_rows']} in order, {side['ties_set_rows']} as sets",
        flush=True,
    )
    return 0


def run(args: argparse.Namespace) -> int:
    if args.command == "trace":
        return _trace(args)
    if args.command == "golden":
        return _golden(args)
    if args.command == "expert-stats":
        return _expert_stats(args)
    if args.command == "env":
        from ttiom_qwen4_teacher.teacher import versions

        print(json.dumps(versions(), indent=1))
        return 0
    if args.command == "rows":
        try:
            r = vars(args) | {"precision": _precision(args.compute, args.fp32)}
        except ValueError as e:
            raise Usage(str(e)) from e
        segments = _read_ids(args.ids)
        _rows(_load(args.checkpoint), args.ids, segments, r)
        return 0
    ids_file, runs = read_plan(args.plan)
    todo = [r for r in runs if not (r["out"] / "manifest.json").exists()]
    for r in runs:
        if r not in todo:
            print(f"skipped {r['out']}: manifest.json exists", flush=True)
    if not todo:
        return 0
    segments = _read_ids(ids_file)
    teacher = _load(args.checkpoint)
    for r in todo:
        _rows(teacher, ids_file, segments, r)
    return 0


def main(argv: list[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 2
    try:
        return run(args)
    except Usage as e:
        print(f"ttiom-qwen4-teacher: usage error: {e}", file=sys.stderr)
        return 2
    except (ValueError, OSError, RuntimeError) as e:
        print(f"ttiom-qwen4-teacher: error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
