# SPDX-License-Identifier: Apache-2.0
"""No tracked file outside the docs and third_party/ names the local checkouts of upstream repos (docs/TESTING_MANUAL.md
§ Running tests): a test or tool that read them would change with every pull there. Upstream files that tests need are
copied to third_party/<Repo>/ instead."""

import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
# the checkout directory's name followed or preceded by a path separator; split so this file does not match itself
PATTERN = r"ttiom\.ref" + "/|/" + r"ttiom\.ref\b"


def test_no_tracked_file_names_the_upstream_checkouts():
    grep = ["git", "-C", str(REPO), "grep", "-nE", PATTERN, "--", ":!*.md", ":!third_party/"]
    p = subprocess.run(grep, capture_output=True, text=True)

    assert p.returncode != 0, "files name the upstream checkouts; copy what they read to third_party/:\n" + p.stdout
    assert p.returncode == 1, p.stderr
