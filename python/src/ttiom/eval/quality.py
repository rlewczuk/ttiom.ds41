# SPDX-License-Identifier: Apache-2.0
"""ttiom-eval quality: TEACHER's segments scored in two configurations and compared with the Teacher rows."""

import argparse
import contextlib
import io
import math
from pathlib import Path

from ttiom import paths
from ttiom.eval.report import write_report
from ttiom.eval.runs import RunError, Session, fake_ids
from ttiom.eval.scoring import score_segments
from ttiom.models import ModelData
from ttiom.quality import cli as quality_cli
from ttiom.quality import ids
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
    args: argparse.Namespace, model: ModelData, segments: dict | None, teacher: list | None
) -> tuple[dict, Path, list]:
    """(segments, Teacher rows path, Teacher rows): the given ones (read before any engine), else those of the Model's
    --teacher-set (rows dir $TTIOM_DATA_DIR/<teacher_rows[NAME]>). A set the Model lacks is a RunError naming its
    sets."""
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
        teacher = read_rows(teacher_path)
    return segments, teacher_path, teacher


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


def _compare_text(teacher: Path, rows: Path) -> str:
    """The stdout of `ttiom-quality compare --segments TEACHER RUN`."""
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        code = quality_cli.main(["compare", "--segments", str(teacher), str(rows)])
    if code != 0:
        raise RunError(f"ttiom-quality compare {teacher} {rows} exited with {code}")
    return text.getvalue()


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
    session = Session("quality", args)
    # Given files are read before any engine starts, so a missing one fails at once; the Model's defaults right after
    # its first engine is ready, before the first request.
    segments = None if args.ids is None else ids.read_ids(args.ids)
    teacher_path = args.teacher
    teacher = None if teacher_path is None else read_rows(teacher_path)
    baseline = None if args.baseline is None else read_rows(args.baseline / "teacher.tsv")
    configs = []
    for name in args.configs:
        finals: list[dict] = []
        with session.engine(name, CONFIGS[name]) as r:
            if not configs:
                segments, teacher_path, teacher = teacher_defaults(args, session.model, segments, teacher)
                if args.fake:
                    segments = {s: fake_ids(x) for s, x in segments.items()}
                expected = sum(len(s) - 1 for s in segments.values())  # 4,995 for TEACHER's set
            rows = score_segments(r.engine, segments, timeout=r.left(), finals=finals)
            config = r.engine.config["config"]
        if (n := sum(len(x) for x in rows.values())) != expected:
            raise RunError(f"{name}: {n} rows, expected {expected}")
        path = session.out / name / "run.tsv"
        write_rows(path, rows, eos=session.model.eos)
        run_rows = read_rows(path)
        results = _results(compare(teacher, run_rows), finals)
        if baseline is not None:
            results["paired"] = {"baseline": str(args.baseline), **pair(teacher, run_rows, baseline)}
        (session.out / name / "compare.txt").write_text(_compare_text(teacher_path, path))
        configs.append({"name": name, "config": config, "results": results})
    headline = {c["name"]: {"kl": c["results"]["kl"], "top1": c["results"]["top1"]} for c in configs}
    summary = write_report(session, configs, headline, _table(configs))
    for c in summary["configs"]:
        r = c["results"]
        print(
            f"{c['name']:10s} KL {r['kl']:.5f}  top-1 {100 * r['top1']:.2f}%  conf. top-1 "
            f"{100 * r['top1_confident']:.2f}%  PPL {r['ppl']:.3f}  NLL {r['nll']:.4f}  skipped "
            f"{100 * r['skipped_share']:.2f}%"
        )
    print(f"wrote {session.out}")
    return 0
