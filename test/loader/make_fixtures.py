# SPDX-License-Identifier: Apache-2.0
"""Writes the loader's synthetic test files into OUT, and OUT/record.json describing them.

    uv run --project python --frozen python -B test/loader/make_fixtures.py OUT

Writes generic GGUFs and data.bin for test_gguf and test_io.
"""

import json
import sys

from fixtures import common, generic


def main(argv: list[str] | None = None) -> None:
    args = common.parse_args(argv)
    common.check_cs()
    common.prepare_out(args.out)
    record: dict = {}
    generic.write(args, record)
    (args.out / "record.json").write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
