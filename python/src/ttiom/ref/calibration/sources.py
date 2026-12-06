# SPDX-License-Identifier: Apache-2.0
"""The pinned sources file (calibration_sources.json), and the download of its files over plain HTTPS."""

import dataclasses
import hashlib
import json
import os
import re
import time
import urllib.request
from pathlib import Path

# The parent spec's categories, in the order the documents are written.
CATEGORIES = ("code", "chat", "agent", "multilingual", "math", "long")
# Qwen's set adds simulated coding sessions after the six (007-QWEN4-35B/CALIB spec).
CODING_SESSION = "coding-session"
QWEN4 = "qwen4"
ALLOWED_LICENSES = frozenset({"CC0", "CC-BY", "CC-BY-SA", "ODC-BY", "MIT", "Apache-2.0"})
HUB = "https://huggingface.co/datasets"
COMMITTED = Path(__file__).resolve().parents[1] / "calibration_sources.json"
COMMITTED_QWEN4 = Path(__file__).resolve().parents[1] / "calibration_sources_qwen4.json"
_LIMITS = ("max_tokens", "long_tokens", "total_tokens", "share_tolerance", "language_share", "min_languages")
_HEX40, _HEX64 = re.compile(r"[0-9a-f]{40}"), re.compile(r"[0-9a-f]{64}")
_RETRIES = 3


@dataclasses.dataclass(frozen=True)
class FileEntry:
    repo: str
    path: str
    size: int
    sha256: str
    url: str
    target: int | None = None  # a bucket of its own (a Wikipedia language), else None
    stop_gap: int | None = None
    language: str | None = None


@dataclasses.dataclass(frozen=True)
class Dataset:
    key: str
    category: str
    repo: str
    revision: str
    license: tuple[str, ...]
    url: str
    filters: dict
    thinking_mode: str | None
    target: int
    stop_gap: int
    files: tuple[FileEntry, ...]
    provenance: str
    max_tokens: int | None = None  # the dataset's own document bound, else limits.max_tokens


@dataclasses.dataclass(frozen=True)
class Stoplist:
    """The template stoplist's parameters: the opencode file of the long sample (its reference sessions), the rows
    taken from it and from the coding-session file, the documents a gram must occur in, the render cut, and the bound
    on the share of tokens its grams exempt."""

    file: FileEntry
    revision: str
    rows: int
    min_docs: int
    max_tokens: int
    max_exempt_share: float

    def block(self) -> dict:
        """calibration.json's stoplist block as the sources file gives it: the opencode pin and the parameters."""
        f = self.file
        pin = {"repo": f.repo, "revision": self.revision, "path": f.path, "size": f.size, "sha256": f.sha256}
        params = {"rows": self.rows, "min_docs": self.min_docs, "max_tokens": self.max_tokens}
        return pin | params | {"max_exempt_share": self.max_exempt_share}


@dataclasses.dataclass(frozen=True)
class Sources:
    name: str
    seed: str
    limits: dict
    categories: dict[str, int]  # category -> target tokens, in category order
    datasets: tuple[Dataset, ...]
    sha256: str  # of the file's bytes
    model: str | None = None  # None: DeepSeek's; QWEN4
    stoplist: Stoplist | None = None  # Qwen's only


def hub_url(repo: str, revision: str, path: str) -> str:
    return f"{HUB}/{repo}/resolve/{revision}/{path}"


def _require(cond: bool, where: str, message: str) -> None:
    if not cond:
        raise ValueError(f"{where}: {message}")


def _file(raw: dict, ds: dict, where: str) -> FileEntry:
    where = f"{where} file {raw.get('path')!r}"
    _require(isinstance(raw.get("path"), str) and raw["path"], where, "no path")
    _require(isinstance(raw.get("size"), int) and raw["size"] > 0, where, "size must be a positive int")
    _require(isinstance(raw.get("sha256"), str) and bool(_HEX64.fullmatch(raw["sha256"])), where, "bad sha256")
    url = raw.get("url")
    # file: URLs serve the tests' synthetic files; the committed file names the Hub (its test checks)
    ok = url == hub_url(ds["repo"], ds["revision"], raw["path"]) or (isinstance(url, str) and url.startswith("file:"))
    _require(ok, where, f"url {url!r} is not {hub_url(ds['repo'], ds['revision'], raw['path'])}")
    for key in ("target", "stop_gap"):
        _require(raw.get(key) is None or isinstance(raw[key], int), where, f"{key} must be an int")
    _require((raw.get("target") is None) == (raw.get("stop_gap") is None), where, "target and stop_gap go together")
    return FileEntry(
        ds["repo"], raw["path"], raw["size"], raw["sha256"], url, raw.get("target"), raw.get("stop_gap"),
        raw.get("language"),
    )  # fmt: skip


def _dataset(raw: dict, categories: dict) -> Dataset:
    where = f"dataset {raw.get('key')!r}"
    _require(isinstance(raw.get("key"), str) and raw["key"], where, "no key")
    _require(raw.get("category") in categories, where, f"unknown category {raw.get('category')!r}")
    _require(isinstance(raw.get("repo"), str) and raw["repo"].count("/") == 1, where, "repo must be <org>/<name>")
    rev = raw.get("revision")
    _require(isinstance(rev, str) and bool(_HEX40.fullmatch(rev)), where, f"revision {rev!r} is not 40 hex digits")
    lic = raw.get("license")
    _require(isinstance(lic, list) and bool(lic), where, "license must be a non-empty list")
    bad = sorted(set(lic) - ALLOWED_LICENSES)
    _require(not bad, where, f"license {', '.join(bad)} is not in {', '.join(sorted(ALLOWED_LICENSES))}")
    _require(raw.get("url") == f"{HUB}/{raw['repo']}", where, f"url must be {HUB}/{raw['repo']}")
    _require(raw.get("thinking_mode") in (None, "chat", "thinking"), where, "thinking_mode must be chat or thinking")
    _require(isinstance(raw.get("filters"), dict), where, "filters must be an object")
    _require(isinstance(raw.get("provenance"), str) and raw["provenance"], where, "no provenance")
    for key in ("target", "stop_gap"):
        _require(isinstance(raw.get(key), int) and raw[key] > 0, where, f"{key} must be a positive int")
    files = tuple(_file(f, raw, where) for f in raw.get("files") or [])
    _require(bool(files), where, "no files")
    own = [f.target for f in files if f.target is not None]
    _require(not own or len(own) == len(files), where, "either every file has a target or none")
    _require(not own or sum(own) == raw["target"], where, f"the file targets sum to {sum(own)}, not {raw['target']}")
    _require(raw.get("max_tokens") is None or _positive(raw["max_tokens"]), where, "max_tokens must be a positive int")
    long = raw.get("max_tokens") is not None and raw["category"] == "long"
    _require(not long, where, "max_tokens does not apply to a long dataset (it keeps limits.long_tokens)")
    return Dataset(
        raw["key"], raw["category"], raw["repo"], rev, tuple(lic), raw["url"], raw["filters"], raw.get("thinking_mode"),
        raw["target"], raw["stop_gap"], files, raw["provenance"], raw.get("max_tokens"),
    )  # fmt: skip


def _positive(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _stoplist(raw, where: str) -> Stoplist:
    where = f"{where} stoplist"
    _require(isinstance(raw, dict), where, "must be an object")
    _require(isinstance(raw.get("repo"), str) and raw["repo"].count("/") == 1, where, "repo must be <org>/<name>")
    rev = raw.get("revision")
    _require(isinstance(rev, str) and bool(_HEX40.fullmatch(rev)), where, f"revision {rev!r} is not 40 hex digits")
    for key in ("rows", "min_docs", "max_tokens"):
        _require(_positive(raw.get(key)), where, f"{key} must be a positive int")
    share = raw.get("max_exempt_share")
    ok = isinstance(share, (int, float)) and not isinstance(share, bool) and 0 <= share <= 1
    _require(ok, where, "max_exempt_share must be a number in [0, 1]")
    file = _file({k: raw.get(k) for k in ("path", "size", "sha256", "url")}, raw, where)
    return Stoplist(file, rev, raw["rows"], raw["min_docs"], raw["max_tokens"], share)


def load(path: Path | str = COMMITTED) -> Sources:
    """The sources file at path, validated; ValueError names the first bad field."""
    data = Path(path).read_bytes()
    raw = json.loads(data)
    where = str(path)
    _require(isinstance(raw.get("name"), str) and 0 < len(raw["name"].encode()) <= 56, where, "name: 1-56 bytes")
    _require(isinstance(raw.get("seed"), str) and raw["seed"], where, "seed must be a non-empty string")
    limits = raw.get("limits") or {}
    _require(all(k in limits for k in _LIMITS), where, f"limits must have {', '.join(_LIMITS)}")
    model = raw.get("model")
    _require(model in (None, QWEN4), where, f"model {model!r} is not {QWEN4} (or absent, for DeepSeek)")
    order = CATEGORIES + ((CODING_SESSION,) if model == QWEN4 else ())
    categories = raw.get("categories") or {}
    _require(tuple(categories) == order, where, f"categories must be {', '.join(order)}, in this order")
    stoplist = None
    if model == QWEN4:
        stoplist = _stoplist(raw.get("stoplist"), where)
    else:
        _require("stoplist" not in raw, where, "a stoplist is Qwen's only")
    datasets = tuple(_dataset(d, categories) for d in raw.get("datasets") or [])
    keys = [d.key for d in datasets]
    _require(len(set(keys)) == len(keys), where, "dataset keys must be unique")
    for cat, target in categories.items():
        total = sum(d.target for d in datasets if d.category == cat)
        _require(total == target, where, f"category {cat}: the dataset targets sum to {total}, not {target}")
    digest = hashlib.sha256(data).hexdigest()
    return Sources(raw["name"], raw["seed"], limits, dict(categories), datasets, digest, model, stoplist)


def _matches(path: Path, entry: FileEntry) -> bool:
    if path.stat().st_size != entry.size:
        return False
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest() == entry.sha256


def cached(repo: str, file: dict, cache: Path) -> Path:
    """cache/<repo>/<path> of a pinned file (path, size, sha256), checked against its pin; ValueError when it is
    missing or does not match. Never downloads: check's view of the cache."""
    dest = Path(cache) / repo / file["path"]
    if not dest.is_file():
        raise ValueError(f"{dest}: not in the cache (run profile fetch)")
    if not _matches(dest, FileEntry(repo, file["path"], file["size"], file["sha256"], "")):
        raise ValueError(f"{dest}: does not match its pinned size and sha256 (run profile fetch)")
    return dest


def _download(entry: FileEntry, tmp: Path) -> None:
    for attempt in range(_RETRIES):
        try:
            with urllib.request.urlopen(entry.url, timeout=60) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            return
        except OSError:
            tmp.unlink(missing_ok=True)
            if attempt == _RETRIES - 1:
                raise
            time.sleep(2**attempt)


def fetch_file(entry: FileEntry, cache: Path) -> tuple[Path, int]:
    """cache/<repo>/<path>, checked against the entry's size and sha256, and the bytes downloaded for it. A cached
    file that does not match is downloaded again; a download that does not match raises ValueError."""
    dest = Path(cache) / entry.repo / entry.path
    if dest.exists() and _matches(dest, entry):
        return dest, 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    _download(entry, tmp)
    if not _matches(tmp, entry):
        size = tmp.stat().st_size
        tmp.unlink()
        raise ValueError(f"{entry.repo}/{entry.path}: the download ({size} bytes) does not match its size and sha256")
    os.replace(tmp, dest)
    return dest, entry.size
