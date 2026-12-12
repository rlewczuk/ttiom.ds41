# SPDX-License-Identifier: Apache-2.0
"""Quality against the Teacher: the ids of its texts, its rows and Strata's compare."""

import argparse
import dataclasses
import json
import sys
from collections.abc import Callable
from pathlib import Path

from ttiom import paths, qwen4
from ttiom.models import MODELS, by_id
from ttiom.quality import ids, sessions, speed_ids, teacher
from ttiom.quality.metrics import compare
from ttiom.quality.rows import read_rows
from ttiom.qwen4.tokenizer import PINS
from ttiom.ref.calibration import sources


@dataclasses.dataclass(frozen=True)
class Command:
    help: str
    add_arguments: Callable[[argparse.ArgumentParser], None]
    run: Callable[[argparse.Namespace], int]  # the exit code


def _count(minimum: int) -> Callable[[str], int]:
    def parse(text: str) -> int:
        value = int(text)
        if value < minimum:
            raise argparse.ArgumentTypeError(f"must be >= {minimum}, not {value}")
        return value

    return parse


# ids


_IDS_OUT = {"deepseek": "set.ids.json", "qwen4": "qwen4.ids.json"}


def _ids_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        choices=tuple(_IDS_OUT),
        default="deepseek",
        help="whose tokenizer: deepseek (tokenizer.json) or qwen4 ($TTIOM_QWEN4_CHECKPOINT_DIR, specials matched)",
    )
    parser.add_argument(
        "--tokenizer",
        metavar="FILE",
        type=Path,
        help="deepseek only: tokenizer.json (default: $TTIOM_CHECKPOINT_DIR/tokenizer.json)",
    )
    parser.add_argument(
        "--set", metavar="DIR", type=Path, default=ids.TEXTS_DIR, help="the texts (default data/teacher)"
    )
    parser.add_argument("--seg-tokens", metavar="N", type=_count(2), default=ids.SEG_TOKENS, help="ids per segment")
    parser.add_argument("--out", metavar="FILE", type=Path, help="default: <set>/set.ids.json, <set>/qwen4.ids.json")


def _encoder(model: str, tokenizer: Path | None = None) -> tuple[Callable[[str], list[int]], str]:
    """The Model's tokenizer as an encode function (special texts matched) and the sha256 naming its file."""
    if model == "qwen4":
        tok = qwen4.tokenizer()
        return (lambda text: tok.tokenize_segment(text, allow_special=True)), PINS["tiktoken.model"]
    return ids.deepseek_encode(tokenizer or paths.checkpoint_dir() / "tokenizer.json")


def _ids(args: argparse.Namespace) -> int:
    encode, sha = _encoder(args.model, args.tokenizer)
    data = ids.make_ids(encode, sha, args.set, args.seg_tokens)
    out = args.out or args.set / _IDS_OUT[args.model]
    ids.write_ids(out, data)
    print(f"wrote {out}: {len(data['segments'])} segments of {args.seg_tokens} ids")
    return 0


# speed-ids


def _speed_ids_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        choices=MODELS,
        required=True,
        help="whose tokenizer, lead id, Teacher sets and Calibration Set (the values of ids --model)",
    )
    parser.add_argument(
        "--prompt-tokens",
        type=int,
        choices=sorted(speed_ids.NAMES),
        default=speed_ids.TOKENS,
        help=f"the pair to write (default {speed_ids.TOKENS})",
    )
    parser.add_argument("--out", metavar="FILE", type=Path, help="default: the pair's ids file in the Model's dir")


def _speed_ids(args: argparse.Namespace) -> int:
    model = by_id(args.model)
    text, out = speed_ids.pairs(model.speed_prompts)[args.prompt_tokens]
    encode, sha = _encoder(args.model)
    data = speed_ids.model_ids(model, encode, sha, paths.data_dir(), text, args.prompt_tokens)
    out = args.out or out
    out.write_text(json.dumps(data) + "\n")
    print(f"wrote {out}: {len(data['ids'])} ids")
    return 0


# teacher


def _teacher_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--source", choices=("golden", "ref"), default="golden", help="where the logits come from")
    parser.add_argument("--ids", metavar="FILE", type=Path, default=ids.TEXTS_DIR / "set.ids.json", help="the ids file")
    parser.add_argument("--out", metavar="DIR", type=Path, help="default: $TTIOM_DATA_DIR/teacher")
    parser.add_argument("--checkpoint", metavar="DIR", type=Path, help="for ref (default: $TTIOM_CHECKPOINT_DIR)")


def _teacher(args: argparse.Namespace) -> int:
    segments = ids.read_ids(args.ids)
    out = args.out or paths.data_dir() / "teacher"
    if args.source == "golden":
        rows, extra = teacher.from_golden(segments)
    else:
        rows, extra = teacher.from_ref(segments, args.checkpoint or paths.checkpoint_dir())
    teacher.write(out, args.source, args.ids, rows, extra)
    for s in json.loads((out / "teacher.tsv.seg.json").read_text())["segments"]:
        print(f"{s['name']:13s} {s['n']:5d}  ppl {s['ppl']:.3f}  top-1 {s['top1']:.3f}")
    print(f"wrote {out}")
    return 0


# compare


def _compare_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("teacher", metavar="TEACHER", type=Path, help="the Teacher's rows (teacher.tsv)")
    parser.add_argument("runs", metavar="RUN", type=Path, nargs="+", help="rows to compare with it")
    parser.add_argument("--segments", action="store_true", help="a line per segment, not only `all`")
    parser.add_argument("--json", metavar="OUT", type=Path, help="write {RUN: result} here")


def compare_lines(path: Path, result: dict, segments: bool) -> list[str]:
    """compare's table lines of one RUN's compare() result: `all`, and with segments a line per segment."""
    return [
        f"{path.name[:40]:40s} {seg:13s} {v['positions']:5d} {100 * v['top1']:6.2f}% "
        f"{100 * v['top1_confident']:8.2f}% {v['kl']:8.5f} {v.get('kl_p99', float('nan')):8.4f} "
        f"{v['ppl']:7.3f} {v['ppl_ref']:7.3f}"
        for seg, v in result.items()
        if seg == "all" or segments
    ]


def compare_head(teacher_path: Path) -> list[str]:
    return [
        f"reference: {teacher_path}",
        f"{'run':40s} {'segment':13s} {'pos':>5s} {'top1':>7s} {'conf top1':>9s} {'KL':>8s} {'KL p99':>8s} "
        f"{'PPL':>7s} {'PPL ref':>7s}",
    ]


def _compare(args: argparse.Namespace) -> int:
    """Strata's cmd_compare (tools/quant_quality.py L323-335): its table and its JSON, plus the confident top-1."""
    teacher = read_rows(args.teacher)
    print("\n".join(compare_head(args.teacher)))
    results = {}
    for path in args.runs:
        r = results[str(path)] = compare(teacher, read_rows(path))
        for line in compare_lines(path, r, args.segments):
            print(line)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, indent=1) + "\n")
    return 0


# long-sample


def _long_sample_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--out", metavar="DIR", type=Path, help="default: $TTIOM_DATA_DIR/teacher-qwen4/long")
    parser.add_argument("--record", action="store_true", help="write the result into the manifest (first build only)")


def _first_difference(got, want, where: str = "") -> str | None:
    if isinstance(got, dict) and isinstance(want, dict):
        for key in [*want, *(k for k in got if k not in want)]:
            d = _first_difference(got.get(key), want.get(key), f"{where}.{key}" if where else key)
            if d is not None:
                return d
        return None
    return None if got == want else (where or "result")


def _long_sample(args: argparse.Namespace) -> int:
    manifest = json.loads(sessions.MANIFEST.read_text())
    recipe = manifest["recipe"]
    entry = sources.FileEntry(recipe["dataset"], recipe["path"], recipe["size"], recipe["sha256"], recipe["url"])
    root = paths.data_dir() / "teacher-qwen4"
    parquet, _ = sources.fetch_file(entry, root / "sources")
    sample = sessions.long_sample(parquet, recipe["seed"], recipe["target"], recipe["effort"], recipe["filters"])
    out = args.out or root / "long"
    out.mkdir(parents=True, exist_ok=True)
    data = {"version": "v1", "seg_tokens": len(sample.ids), "tokenizer": PINS["tiktoken.model"]}
    ids.write_ids(out / "long.ids.json", {**data, "segments": [{"name": "long", "ids": sample.ids}]})
    (out / "long.txt").write_bytes(sample.text.encode("utf-8"))
    result = sessions.manifest_result(sample)
    print(f"wrote {out}: {result['repository']}, {len(result['trajectory_ids'])} trajectories, {len(sample.ids)} ids")
    if args.record:
        manifest["result"] = result
        sessions.MANIFEST.write_text(json.dumps(manifest, indent=1) + "\n")
        print(f"recorded the result in {sessions.MANIFEST}")
        return 0
    difference = _first_difference(result, manifest["result"])
    if difference is not None:
        print(f"ttiom-quality: error: {difference} differs from {sessions.MANIFEST}", file=sys.stderr)
        return 1
    return 0


COMMANDS: dict[str, Command] = {
    "ids": Command("tokenize the Teacher's texts into set.ids.json", _ids_arguments, _ids),
    "speed-ids": Command(
        "tokenize a Model's speed prompt text into its ids file (ttiom-eval's speed prompts)",
        _speed_ids_arguments,
        _speed_ids,
    ),
    "teacher": Command("write the Teacher rows from the golden logits or from REF", _teacher_arguments, _teacher),
    "long-sample": Command(
        "build the Qwen Teacher's long coding-session sample from its recipe (data/teacher/qwen4-long.json)",
        _long_sample_arguments,
        _long_sample,
    ),
    "compare": Command(
        "top-1, KL over the Teacher's top 64 and perplexity of each RUN against TEACHER", _compare_arguments, _compare
    ),
}


def main(argv: list[str] | None = None) -> int:
    """Exit codes: 0 success, 1 failure, 2 usage error."""
    parser = argparse.ArgumentParser(prog="ttiom-quality", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    for name, command in COMMANDS.items():
        command.add_arguments(sub.add_parser(name, help=command.help, description=command.help))
    try:
        args = parser.parse_args(argv)
        if args.command == "ids" and args.model == "qwen4" and args.tokenizer is not None:
            parser.error("ids: --tokenizer is DeepSeek's; qwen4's is $TTIOM_QWEN4_CHECKPOINT_DIR")
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 2
    try:
        return COMMANDS[args.command].run(args)
    except (ValueError, OSError, paths.PathNotSet) as e:  # TargetMismatch is a ValueError
        print(f"ttiom-quality: error: {e}", file=sys.stderr)
        return 1
