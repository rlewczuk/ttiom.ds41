# SPDX-License-Identifier: Apache-2.0
"""The shared golden venv's editable paths point only into the main checkout (scripts/golden never syncs it from a
Worktree); a synthetic site-packages shows what counts as outside, and a missing shared venv skips."""

import json
import os
import subprocess
from pathlib import Path
from urllib.parse import unquote, urlparse

import pytest

from ttiom_golden import REPO


def _main() -> Path:
    """The main checkout of REPO's repository."""
    common = subprocess.run(
        ["git", "-C", REPO, "rev-parse", "--path-format=absolute", "--git-common-dir"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return Path(common).parent


def _outside_main(site: Path, main: Path) -> list[str]:
    """The editable paths of site-packages (`*.pth` path lines, `file://` URLs of `direct_url.json`) that are not under
    main, or are under main/.cswd (Worktrees live in main/.cswd/work). Lexical: a dead path still counts."""
    root = os.path.normpath(main)

    def outside(path: str) -> bool:
        p = os.path.normpath(path)
        inside = p == root or p.startswith(root + os.sep)
        return not inside or p == os.path.join(root, ".cswd") or p.startswith(os.path.join(root, ".cswd") + os.sep)

    found = []
    for pth in sorted(site.glob("*.pth")):
        for line in pth.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith(("#", "import")) and outside(line):
                found.append(f"{pth.name}: {line}")
    for direct in sorted(site.glob("*.dist-info/direct_url.json")):
        url = json.loads(direct.read_text()).get("url", "")
        if url.startswith("file://") and outside(unquote(urlparse(url).path)):
            found.append(f"{direct.parent.name}/{direct.name}: {url}")
    return found


def test_editable_paths_outside_the_main_checkout_are_found(tmp_path):
    main = tmp_path / "main"
    site = tmp_path / "site-packages"
    (site / "ttiom_golden-0.0.1.dist-info").mkdir(parents=True)
    (site / "torch-2.11.0.dist-info").mkdir()
    (site / "ok-0.0.1.dist-info").mkdir()
    (site / "ttiom_golden.pth").write_text(f"{main}/.cswd/work/X/tools/golden/src\n")
    (site / "ttiom_golden-0.0.1.dist-info" / "direct_url.json").write_text(
        json.dumps({"url": f"file://{main}/.cswd/work/X/tools/golden", "dir_info": {"editable": True}})
    )
    (site / "other.pth").write_text(f"# a comment\n\nimport os; os\n{tmp_path}/elsewhere\n{main}/../main-not\n")
    (site / "ok.pth").write_text(f"{main}/tools/golden/src\n{main}/python\n")
    (site / "ok-0.0.1.dist-info" / "direct_url.json").write_text(json.dumps({"url": f"file://{main}/tools/golden"}))
    (site / "torch-2.11.0.dist-info" / "direct_url.json").write_text(json.dumps({"url": "https://download.x/y"}))
    assert _outside_main(site, main) == [
        f"other.pth: {tmp_path}/elsewhere",
        f"other.pth: {main}/../main-not",
        f"ttiom_golden.pth: {main}/.cswd/work/X/tools/golden/src",
        f"ttiom_golden-0.0.1.dist-info/direct_url.json: file://{main}/.cswd/work/X/tools/golden",
    ]


def test_the_shared_venv_points_only_at_the_main_checkout():
    main = _main()
    venv = main / ".cswd" / "venv" / "golden"
    if not venv.is_dir():
        pytest.skip(f"no shared venv {venv}")
    found = [f"{site}/{f}" for site in venv.glob("lib/python3*/site-packages") for f in _outside_main(site, main)]
    assert not found, "editable paths outside the main checkout:\n" + "\n".join(found)


def test_no_shared_venv_skips(tmp_path, monkeypatch):
    monkeypatch.setitem(globals(), "_main", lambda: tmp_path)
    with pytest.raises(pytest.skip.Exception, match="no shared venv"):
        test_the_shared_venv_points_only_at_the_main_checkout()
