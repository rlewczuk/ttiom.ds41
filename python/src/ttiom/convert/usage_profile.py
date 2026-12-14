# SPDX-License-Identifier: Apache-2.0
"""ttiom-convert usage-profile: validate and atomically write a standalone Usage Profile file."""

import argparse
import os
import shutil
from pathlib import Path

from ttiom.convert import journal
from ttiom.ref import usage_profile


def install(
    src: Path | str,
    dst: Path | str,
    layers: int | None = None,
    experts: int | None = None,
) -> usage_profile.UsageProfile:
    """Validate `src` via ttiom.ref.usage_profile and atomically write it to `dst`."""
    src_path, dst_path = Path(src), Path(dst)
    prof = usage_profile.read(src_path)
    want_layers = prof.counts.shape[0] if layers is None else layers
    want_experts = prof.counts.shape[1] if experts is None else experts
    checked = usage_profile.check(src_path, want_layers, want_experts)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_path.with_name(dst_path.name + ".tmp")
    shutil.copyfile(src_path, tmp)
    fd = os.open(tmp, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, dst_path)
    journal.sync_dir(dst_path.parent)
    return checked


def add_parser(subparsers) -> argparse.ArgumentParser:
    text = "validate and atomically write a standalone Usage Profile file"
    parser = subparsers.add_parser("usage-profile", help=text, description=text)
    parser.add_argument("--profile", type=Path, required=True, help="source Usage Profile file")
    parser.add_argument("--output", type=Path, required=True, help="destination Usage Profile path")
    parser.add_argument("--layers", type=int, default=None, help="expected layer count (optional)")
    parser.add_argument("--experts", type=int, default=None, help="expected experts per layer (optional)")
    return parser


def run(args: argparse.Namespace) -> int:
    prof = install(args.profile, args.output, layers=args.layers, experts=args.experts)
    layers, experts = prof.counts.shape
    print(f"wrote {args.output} ({layers}x{experts}, k={prof.k}, tokens={prof.tokens})")
    return 0
