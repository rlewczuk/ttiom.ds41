# SPDX-License-Identifier: Apache-2.0
"""ttiom-eval quality: TEACHER's segments scored in two configurations and compared with the Teacher rows."""

import argparse
import math
from collections.abc import Callable
from pathlib import Path

from ttiom import paths
from ttiom.eval.report import write_report
from ttiom.eval.runs import RunError, Session, fake_ids
from ttiom.eval.scoring import score_segments
from ttiom.models import ModelData
from ttiom.quality import ids
from ttiom.quality.cli import compare_head, compare_lines
from ttiom.quality.metrics import compare
from ttiom.quality.paired import pair
from ttiom.quality.rows import read_rows, write_rows

CONFIGS = {
    "default": (),
    "cpu-repro": (("reproducible", True), ("cache.budget_mib", 0)),  # Epic plan decision 12
}
KEYS = ("positions", "kl", "top1", "ppl", "ppl_teacher", "nll", "nll_teacher", "top1_confident", "confident")
PAIRED = (("Δconf. top-1", "top1_confident"), ("Δtop-1", "top1"), ("ΔKL", "kl"))


def configs_arg(text: str) -> tuple[str, ...]:
    """--configs NAME,...: names of CONFIGS, none unknown, empty or repeated; returned in CONFIGS order."""
    names = text.split(",")
    for name in names:
        if name not in CONFIGS:
            raise argparse.ArgumentTypeError(f"{name!r} is not one of {', '.join(CONFIGS)}")
    if len(set(names)) != len(names):
        raise argparse.ArgumentTypeError(f"a repeated name in {text!r}")
    return tuple(name for name in CONFIGS if name in names)


def add_teacher_arguments(parser: argparse.ArgumentParser) -> None:
    """--teacher-set, --ids and --teacher: quality's and batch-quality's."""
    parser.add_argument(
        "--teacher-set",
        metavar="NAME",
        default="set",
        help="the Model's Teacher set: its ids and rows are --ids' and --teacher's defaults (default set)",
    )
    parser.add_argument(
        "--ids",
        metavar="FILE",
        type=Path,
        help="the ids file (default: the Model's for set, else <its rows dir>/NAME.ids.json)",
    )
    parser.add_argument(
        "--teacher", metavar="FILE", type=Path, help="the Teacher rows (default: <its rows dir>/teacher.tsv)"
    )


def teacher_defaults(
    args: argparse.Namespace,
    model: ModelData,
    segments: dict | None,
    teacher: list | None,
    keep: Callable[[dict], dict] | None = None,
) -> tuple[dict, Path, list]:
    """(segments, Teacher rows path, Teacher rows): the given ones (read before any engine), else those of the Model's
    --teacher-set (rows dir $TTIOM_DATA_DIR/<teacher_rows[NAME]>). A set the Model lacks is a RunError naming its
    sets. keep(segments) gives read_rows' filter for a Teacher read here."""
    if args.teacher_set not in model.teacher_rows:
        raise RunError(
            f"--teacher-set {args.teacher_set}: {model.served_name} has the Teacher sets "
            + ", ".join(model.teacher_rows)
        )

    def rows_dir() -> Path:
        return paths.data_dir() / model.teacher_rows[args.teacher_set]

    if segments is None:
        ids_path = model.ids if args.teacher_set == "set" else rows_dir() / f"{args.teacher_set}.ids.json"
        segments = ids.read_ids(ids_path)
    teacher_path = args.teacher or rows_dir() / "teacher.tsv"
    if teacher is None:
        teacher = read_rows(teacher_path, None if keep is None else keep(segments))
    return segments, teacher_path, teacher


def _positive(text: str) -> int:
    try:
        n = int(text)
    except ValueError:
        n = 0
    if n < 1:
        raise argparse.ArgumentTypeError(f"{text!r} is not a positive integer")
    return n


def cut(segments: dict, first: int | None) -> dict:
    """--first M: each segment's first M ids."""
    return segments if first is None else {s: x[:first] for s, x in segments.items()}


def keep_from(segments: dict, last: int | None) -> dict | None:
    """--last N: each segment's first kept position, len - 1 - N (0 when shorter); None without --last."""
    return None if last is None else {s: max(0, len(x) - 1 - last) for s, x in segments.items()}


def keep_ranges(segments: dict, last: int | None) -> dict | None:
    """read_rows' filter of --last (and --first): positions P … len - 2 of each (cut) segment."""
    starts = keep_from(segments, last)
    return None if starts is None else {s: range(starts[s], len(x) - 1) for s, x in segments.items()}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_teacher_arguments(parser)
    parser.add_argument(
        "--configs",
        metavar="NAME,...",
        type=configs_arg,
        default=tuple(CONFIGS),
        help=f"the configurations to run, in this order: {', '.join(CONFIGS)} (default all)",
    )
    parser.add_argument(
        "--baseline",
        metavar="DIR",
        type=Path,
        help="rows (DIR/teacher.tsv) to pair each config with: run - baseline with 95 %% block-bootstrap intervals",
    )
    parser.add_argument(
        "--last",
        metavar="N",
        type=_positive,
        help="keep only the last N positions of each segment (the rest still fed; Teacher and baseline rows filtered)",
    )
    parser.add_argument(
        "--first",
        metavar="M",
        type=_positive,
        help="cut each segment to its first M ids before scoring (Teacher positions keep their numbering)",
    )
    parser.add_argument(
        "--prefix-prefill",
        action="store_true",
        help="with --last: each segment's history through a generate's prefill, then a score from its Restore Point "
        "(protocol 6, the Prompt Cache on)",
    )


def _results(c: dict, finals: list[dict] | None = None) -> dict:
    """metrics.compare's result in summary.json's names, with the teacher-forced NLL (mean nats per position: ln of
    the PPL, which compare takes as exp of that mean; Strata's compare has no NLL field), and with finals the shares
    of the routed picks the skip rule skipped and substituted over them (0.0 when nothing was routed, or for a build
    without the skip rule)."""

    def keys(v: dict) -> dict:
        v = {**v, "ppl_teacher": v["ppl_ref"], "nll": math.log(v["ppl"]), "nll_teacher": math.log(v["ppl_ref"])}
        return {k: v[k] for k in KEYS}

    out = {**keys(c["all"]), "kl_p99": c["all"]["kl_p99"]}
    if finals is not None:
        routed = sum(f["stats"]["routed_picks"] for f in finals)
        for field in ("skipped", "substituted"):
            n = sum(f["stats"].get(f"{field}_picks", 0) for f in finals)  # none before the skip rule (protocol 1)
            out[f"{field}_share"] = n / routed if routed else 0.0
    out["segments"] = {name: keys(v) for name, v in c.items() if name != "all"}
    return out


def _compare_text(teacher_path: Path, teacher: dict, path: Path, rows: dict) -> str:
    """What `ttiom-quality compare --segments TEACHER RUN` prints, from rows already read (under --last, the filtered
    ones: the CLI would read the whole Teacher file)."""
    return "\n".join([*compare_head(teacher_path), *compare_lines(path, compare(teacher, rows), True)]) + "\n"


def check_prefix_prefill(engine) -> None:
    """--prefix-prefill's needs, before the first request: protocol 6 (score start) and the Prompt Cache on."""
    protocol = engine.config.get("protocol")
    if not isinstance(protocol, int) or protocol < 6:
        raise RunError(f"--prefix-prefill: the engine speaks protocol {protocol}, score start needs 6")
    if not (engine.ready_event or {}).get("prompt_cache"):
        raise RunError("--prefix-prefill: the engine's Prompt Cache is off (ready has no prompt_cache)")


def _interval(v: dict, scale: float, digits: int, unit: str = "") -> str:
    return f"{scale * v['delta']:+.{digits}f} [{scale * v['lo']:+.{digits}f}, {scale * v['hi']:+.{digits}f}]{unit}"


def _table(configs: list[dict]) -> list[str]:
    head = ["config", "KL", "KL p99", "top-1", "conf. top-1", "PPL", "PPL Teacher", "NLL", "NLL Teacher", "skipped"]
    paired = any("paired" in c["results"] for c in configs)
    if paired:
        head += [h for h, _ in PAIRED]
    lines = ["| " + " | ".join(head) + " |", "|---" * len(head) + "|"]
    for c in configs:
        r = c["results"]
        kl = f"{r['kl']:.5f}"
        line = (
            f"| {c['name']} | {kl} | {r['kl_p99']:.4f} | {100 * r['top1']:.2f}% | {100 * r['top1_confident']:.2f}% | "
            f"{r['ppl']:.3f} | {r['ppl_teacher']:.3f} | {r['nll']:.4f} | {r['nll_teacher']:.4f} | "
            f"{100 * r['skipped_share']:.2f}% |"
        )
        if paired:
            p = r.get("paired")
            for _, key in PAIRED:
                cell = "" if p is None else _interval(p[key], 1, 4) if key == "kl" else _interval(p[key], 100, 2, " pp")
                line += f" {cell} |"
        lines.append(line)
    return lines


def run(args: argparse.Namespace) -> int:
    if args.prefix_prefill and args.last is None:
        raise RunError("--prefix-prefill needs --last")
    session = Session("quality", args)

    def keep(segments: dict) -> dict | None:
        return keep_ranges(cut(segments, args.first), args.last)

    # Given files are read before any engine starts, so a missing one fails at once; the Model's defaults right after
    # its first engine is ready, before the first request. Under --last a given Teacher without --ids waits for the
    # Model's ids, which its filter needs.
    segments = None if args.ids is None else ids.read_ids(args.ids)
    teacher_path = args.teacher
    teacher = None
    if teacher_path is not None:
        if args.last is None or segments is not None:
            teacher = read_rows(teacher_path, None if segments is None else keep(segments))
        elif not teacher_path.is_file():
            raise RunError(f"--teacher {teacher_path}: no such file")
    if args.baseline is not None and not (args.baseline / "teacher.tsv").is_file():
        raise RunError(f"--baseline {args.baseline}: no teacher.tsv")
    baseline = None
    configs = []
    for name in args.configs:
        finals: list[dict] = []
        with session.engine(name, CONFIGS[name]) as r:
            if not configs:
                segments, teacher_path, teacher = teacher_defaults(args, session.model, segments, teacher, keep)
                segments = cut(segments, args.first)
                if args.fake:
                    segments = {s: fake_ids(x) for s, x in segments.items()}
                if args.baseline is not None:
                    baseline = read_rows(args.baseline / "teacher.tsv", keep_ranges(segments, args.last))
                starts = keep_from(segments, args.last)
                expected = sum(
                    len(s) - 1 if args.last is None else min(args.last, len(s) - 1) for s in segments.values()
                )  # 4,995 for TEACHER's set
            if args.prefix_prefill:
                check_prefix_prefill(r.engine)
            rows = score_segments(
                r.engine,
                segments,
                timeout=r.left(),
                finals=finals,
                keep_from=starts,
                prefix_prefill=args.prefix_prefill,
            )
            config = r.engine.config["config"]
        if (n := sum(len(x) for x in rows.values())) != expected:
            raise RunError(f"{name}: {n} rows, expected {expected}")
        path = session.out / name / "run.tsv"
        write_rows(path, rows, eos=session.model.eos)
        run_rows = read_rows(path)
        results = _results(compare(teacher, run_rows), finals)
        if baseline is not None:
            results["paired"] = {"baseline": str(args.baseline), **pair(teacher, run_rows, baseline)}
        (session.out / name / "compare.txt").write_text(_compare_text(teacher_path, teacher, path, run_rows))
        configs.append({"name": name, "config": config, "results": results})
    headline = {c["name"]: {"kl": c["results"]["kl"], "top1": c["results"]["top1"]} for c in configs}
    options = {"last": args.last, "first": args.first, "prefix_prefill": args.prefix_prefill}
    summary = write_report(session, configs, headline, _table(configs), {"options": options})
    for c in summary["configs"]:
        r = c["results"]
        print(
            f"{c['name']:10s} KL {r['kl']:.5f}  top-1 {100 * r['top1']:.2f}%  conf. top-1 "
            f"{100 * r['top1_confident']:.2f}%  PPL {r['ppl']:.3f}  NLL {r['nll']:.4f}  skipped "
            f"{100 * r['skipped_share']:.2f}%"
        )
    print(f"wrote {session.out}")
    return 0
