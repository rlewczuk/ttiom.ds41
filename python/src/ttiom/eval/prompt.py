# SPDX-License-Identifier: Apache-2.0
"""The speed prompts of a Model, in its ModelData's speed_prompts dir (ttiom-quality speed-ids writes the ids files):
the 8,192-id pair speed-prompt.{txt,ids.json}, the 32,768-id pair speed-prompt-32k.{txt,ids.json} and the batch prompt
set batch-prompts.json."""

import json
from pathlib import Path

from ttiom.quality.speed_ids import NAMES, TOKENS, pairs

__all__ = ["BATCH", "NAMES", "TOKENS", "pairs", "read_prompt"]

BATCH = "batch-prompts.json"


def read_prompt(path: Path) -> list[int]:
    return json.loads(Path(path).read_text())["ids"]
