# SPDX-License-Identifier: Apache-2.0
"""The overlap with the Teacher texts: token 13-grams, the texts tokenized raw with the same tokenizer."""

import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np

from ttiom import paths
from ttiom.ref.calibration.render import Renderer

GRAM = 13
OVERLAP_METHOD = "token 13-grams vs the 5 Teacher texts, tokenized raw"


def _distinct(values: np.ndarray) -> np.ndarray:
    """The sorted distinct values: np.unique is several times slower on these hashes."""
    v = np.sort(values)
    return v[np.concatenate(([True], v[1:] != v[:-1]))] if len(v) else v


def _member(values: np.ndarray, sorted_set: np.ndarray) -> np.ndarray:
    """np.isin(values, sorted_set) for a sorted, unique set: a binary search, not a sort of both per call."""
    if not len(sorted_set):
        return np.zeros(len(values), dtype=bool)
    i = np.minimum(np.searchsorted(sorted_set, values), len(sorted_set) - 1)
    return sorted_set[i] == values


class Grams:
    """The token grams (13 ids by default) of a set of texts: a u64 rolling hash to find candidates, the exact grams
    to confirm them."""

    _P = np.uint64(0x9E3779B97F4A7C15)

    def __init__(self, texts: list[np.ndarray], gram: int = GRAM):
        self.gram = gram
        self._exact = {g for ids in texts for g in self._windows(ids)}
        self._hashes = np.unique(np.concatenate([self._hash(ids) for ids in texts] or [np.zeros(0, np.uint64)]))

    def _hash(self, ids: np.ndarray) -> np.ndarray:
        n = len(ids) - self.gram + 1
        if n <= 0:
            return np.zeros(0, np.uint64)
        x = ids.astype(np.uint64)
        h = np.zeros(n, np.uint64)
        for j in range(self.gram):
            h = h * self._P + x[j : j + n]
        return h

    def _windows(self, ids: np.ndarray) -> list[bytes]:
        ids = ids.astype(np.uint32)
        return [ids[i : i + self.gram].tobytes() for i in range(len(ids) - self.gram + 1)]

    def positions(self, ids: np.ndarray) -> list[int]:
        """The sorted start indices of the windows of ids that are also grams of the texts."""
        ids = np.asarray(ids).astype(np.uint32)
        hits = np.flatnonzero(_member(self._hash(ids), self._hashes))
        return [int(i) for i in hits if ids[i : i + self.gram].tobytes() in self._exact]

    def shared(self, ids: np.ndarray) -> set[bytes]:
        """The grams of ids that are also grams of the texts."""
        ids = np.asarray(ids).astype(np.uint32)
        return {ids[i : i + self.gram].tobytes() for i in self.positions(ids)}


def teacher_texts(teacher_dir: Path) -> list[Path]:
    files = sorted(Path(teacher_dir).glob("*.txt"))
    if not files:
        raise ValueError(f"{teacher_dir}: no Teacher texts (*.txt)")
    return files


def teacher_grams(teacher_dir: Path, renderer: Renderer) -> Grams:
    """The Teacher texts tokenized raw, without BOS (parent spec § Calibration Set)."""
    return Grams([renderer.teacher_ids(f.read_text(encoding="utf-8")) for f in teacher_texts(teacher_dir)])


# Qwen's rule: the Teacher texts and the long sample's ids, minus a template stoplist (007-QWEN4-35B/CALIB spec
# § Overlap): any shared 13-gram outside the stoplist drops a document.

QWEN_OVERLAP_METHOD = (
    "token 13-grams vs the 5 Teacher texts (tokenized as qwen4.ids.json) and the long sample's ids, "
    "minus the template stoplist (13-grams in >= min_docs of the reference sessions)"
)
MANIFEST = "qwen4-long.json"  # the long sample's recipe and result, in the Teacher directory


def default_long_ids() -> Path:
    return paths.data_dir() / "teacher-qwen4" / "long" / "long.ids.json"


def long_ids(path: Path, manifest: dict) -> np.ndarray:
    """The long sample's ids from long.ids.json; ValueError naming it unless their u32-LE sha256 is the
    manifest's."""
    from ttiom.quality.ids import read_ids

    ids = np.asarray(read_ids(path)["long"], dtype="<u4")
    digest = hashlib.sha256(ids.tobytes()).hexdigest()
    expected = manifest["result"]["sha256"]["ids_u32le"]
    if digest != expected:
        raise ValueError(f"{path}: its ids have sha256 {digest}, the long sample's manifest says {expected}")
    return ids.astype(np.uint32)


def read_manifest(teacher_dir: Path) -> dict:
    return json.loads((Path(teacher_dir) / MANIFEST).read_text())


def check_pin(pin: dict, manifest: dict) -> None:
    """ValueError unless the stoplist's opencode pin (repo, revision, path, size, sha256) is the long sample's."""
    recipe = manifest["recipe"]
    expected = {"repo": recipe["dataset"]} | {k: recipe[k] for k in ("revision", "path", "size", "sha256")}
    got = {k: pin[k] for k in expected}
    if got != expected:
        raise ValueError(f"the stoplist's opencode file {got} is not the long sample's {expected}")


def qwen_reference(teacher_dir: Path, long_ids_path: Path, renderer) -> Grams:
    """G: the grams of the five Teacher texts, whole, and of the long sample's ids (checked against the manifest)."""
    texts = [renderer.teacher_ids(f.read_text(encoding="utf-8")) for f in teacher_texts(teacher_dir)]
    return Grams([*texts, long_ids(long_ids_path, read_manifest(teacher_dir))])


@dataclasses.dataclass(frozen=True)
class Shared:
    exempt: set[bytes]  # shared grams in the stoplist
    violating: set[bytes]  # shared grams outside it: these drop a document
    covered: int  # the positions the exempt grams' windows cover


class Overlap:
    """A reference Grams and the stoplist its shared grams are exempt by (empty for DeepSeek)."""

    def __init__(self, grams: Grams, stop: frozenset[bytes] = frozenset()):
        self.grams, self.stop = grams, stop

    def shared(self, ids: np.ndarray) -> Shared:
        ids = np.asarray(ids).astype(np.uint32)
        stopped, violating, covered = set(), set(), np.zeros(len(ids), dtype=bool)
        for i in self.grams.positions(ids):
            g = ids[i : i + self.grams.gram].tobytes()
            if g in self.stop:
                stopped.add(g)
                covered[i : i + self.grams.gram] = True
            else:
                violating.add(g)
        return Shared(stopped, violating, int(covered.sum()))


def exempt(found: list[Shared], total: int) -> dict:
    """calibration.json's `exempt` from the Shared of every document: the distinct shared grams in the stoplist, the
    tokens their windows cover, and their share of the set."""
    grams, covered = set(), 0
    for s in found:
        grams |= s.exempt
        covered += s.covered
    return {"grams": len(grams), "tokens": covered, "share": covered / total if total else 0}


@dataclasses.dataclass(frozen=True)
class StoplistInputs:
    """Where the reference sessions come from: the opencode file of the long sample (its repository skipped) and the
    coding-session files, each as (path in the sources file, local file)."""

    seed: str
    opencode: tuple[str, Path]
    opencode_filters: dict
    skip_repository: str
    claudecode: tuple[tuple[str, Path], ...]
    claudecode_filters: dict
    rows: int
    min_docs: int
    max_tokens: int


def stoplist_inputs(seed: str, block: dict, session: dict, manifest: dict, cache: Path) -> StoplistInputs:
    """The inputs of S from a stoplist block (its opencode pin, rows, min_docs, max_tokens), the coding-session
    dataset's calibration.json entry (repo, files, filters) and the long sample's manifest; every file is the
    pin-checked one in cache (sources.cached: ValueError when missing or changed, never a download)."""
    from ttiom.ref.calibration.sources import cached

    check_pin(block, manifest)
    return StoplistInputs(
        seed=seed,
        opencode=(block["path"], cached(block["repo"], block, cache)),
        opencode_filters=manifest["recipe"]["filters"],
        skip_repository=manifest["result"]["repository"],
        claudecode=tuple((f["path"], cached(session["repo"], f, cache)) for f in session["files"]),
        claudecode_filters=session["filters"],
        rows=block["rows"],
        min_docs=block["min_docs"],
        max_tokens=block["max_tokens"],
    )


@dataclasses.dataclass(frozen=True)
class TemplateStoplist:
    grams: frozenset[bytes]  # 13 x u32 LE each
    reference: list[str]  # the rows of the reference sessions, "path:n", opencode's then claudecode's
    reserved: frozenset[str]  # the claudecode rows among them: never Calibration documents
    sha256: str  # of the grams sorted bytewise, concatenated


def _reference_docs(key, files, filters, skip, rows, max_tokens, seed, renderer) -> tuple[list[str], list[np.ndarray]]:
    """The first `rows` sessions of files in visit_order(seed, key, ...) that trajectory keeps and that render (xhigh)
    to a document, cut to max_tokens; rows of repository `skip` are passed over."""
    from ttiom.quality.sessions import trajectory
    from ttiom.ref.calibration.adapters import COLUMNS
    from ttiom.ref.calibration.sample import _Rows, visit_order

    tables = {p: _Rows(local, COLUMNS["open-swe-traces"]) for p, local in files}
    repos = {p: t.column("repo") for p, t in tables.items()}
    names = [(p, n) for p, _ in files for n in range(len(tables[p]))]
    taken, docs = [], []
    for i in visit_order(seed, key, [f"{p}:{n}" for p, n in names]):
        if len(taken) == rows:
            break
        p, n = names[i]
        if repos[p][n] == skip:
            continue
        sample = trajectory(tables[p][n], filters)
        out = sample if isinstance(sample, str) else renderer.render(sample, "thinking", max_tokens)
        if isinstance(out, str):
            continue
        taken.append(f"{p}:{n}")
        docs.append(out.ids)
    if len(taken) < rows:
        raise ValueError(f"{key}: only {len(taken)} reference sessions of {rows}")
    return taken, docs


def build_stoplist(inputs: StoplistInputs, renderer) -> TemplateStoplist:
    """S: the 13-grams that occur in >= min_docs of the reference sessions, `rows` from each of the two files."""
    a_rows, a_docs = _reference_docs(
        "stoplist-opencode", [inputs.opencode], inputs.opencode_filters, inputs.skip_repository, inputs.rows,
        inputs.max_tokens, inputs.seed, renderer,
    )  # fmt: skip
    b_rows, b_docs = _reference_docs(
        "stoplist-claudecode", list(inputs.claudecode), inputs.claudecode_filters, None, inputs.rows,
        inputs.max_tokens, inputs.seed, renderer,
    )  # fmt: skip
    docs = a_docs + b_docs
    probe = Grams([])
    # candidates by hash (distinct per document), then each candidate's exact grams counted per document
    hashes = [_distinct(probe._hash(d)) for d in docs]
    values, counts = np.unique(np.concatenate(hashes or [np.zeros(0, np.uint64)]), return_counts=True)
    frequent = values[counts >= inputs.min_docs]
    exact: dict[bytes, int] = {}
    for d in docs:
        d = d.astype(np.uint32)
        hits = np.flatnonzero(_member(probe._hash(d), frequent))
        for g in {d[i : i + GRAM].tobytes() for i in hits}:
            exact[g] = exact.get(g, 0) + 1
    grams = frozenset(g for g, c in exact.items() if c >= inputs.min_docs)
    digest = hashlib.sha256(b"".join(sorted(grams))).hexdigest()
    return TemplateStoplist(grams, a_rows + b_rows, frozenset(b_rows), digest)
