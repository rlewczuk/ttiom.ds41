# SPDX-License-Identifier: Apache-2.0
"""Backs the legacy convert_mini_dir fixture with loader_fixtures (0 MiB extra disk writes) until LEGACY-CLEANUP.

    uv run --project python --frozen python -B test/convert/make_mini_dir.py OUT LOADER_FIXTURES

Symlinks LOADER_FIXTURES/model -> OUT/model and writes OUT/model_shape.json from LOADER_FIXTURES/record.json.
"""

import json
import shutil
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    out = Path(argv[0])
    fixtures = Path(argv[1]).resolve()
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "model").symlink_to(fixtures / "model")
    record = json.loads((fixtures / "record.json").read_text(encoding="utf-8"))
    (out / "model_shape.json").write_text(json.dumps(record["modeldir"]["shape"], indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
