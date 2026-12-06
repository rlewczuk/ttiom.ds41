# SPDX-License-Identifier: Apache-2.0
"""The golden sets' plans (docs/REFDATA.md § Qwen golden data) and their resolution against a checkpoint's
config.json, before any model loads: the ids, the calls, each file's points and first rows, the size estimate.

`Resolved.files()` and `Resolved.state_files()` are the one list of the set's tensor files: the estimate sums them
and the capture writes them, so the estimate is the bytes written.
"""

import dataclasses
import json
import math
from collections.abc import Callable
from pathlib import Path

import torch

from ttiom_qwen4_teacher import REPO
from ttiom_qwen4_teacher.golden.sites import ALL_QSA, POINTS, STATE, TIERS

from ttiom import paths  # isort: skip  (python/src: the package puts it on sys.path)
from ttiom.quality import manifest as _manifest  # isort: skip
from ttiom.quality.ids import read_ids  # isort: skip

PHASES = ("prefill", "decode")
LAYERS = ("every", "gdn", "qsa")
KINDS = {"linear_attention": "gdn", "full_attention": "qsa", "indexed_attention": "qsa"}  # HF saves QSA as indexed
TEACHER_IDS = REPO / "data" / "teacher" / "qwen4.ids.json"


def long_ids_file() -> Path:
    return paths.data_dir() / "teacher-qwen4" / "long" / "long.ids.json"


@dataclasses.dataclass(frozen=True)
class Rule:
    """The points `names` (tiers or point names) at `layers` (`every`, `gdn`, `qsa` or a tuple of layer numbers;
    top points ignore it) from position `from_pos` on (None: every row), in `phases`. A point is held only where its
    `where` fits the layer."""

    names: tuple[str, ...]
    layers: str | tuple[int, ...] = "every"
    from_pos: int | None = None
    phases: tuple[str, ...] = PHASES

    def __post_init__(self):
        unknown = [n for n in self.names if n not in TIERS and n not in POINTS]
        if unknown:
            raise ValueError(f"rule: unknown tiers or points {unknown}")
        if not (self.layers in LAYERS or isinstance(self.layers, tuple)):
            raise ValueError(f"rule: layers {self.layers!r}: {', '.join(LAYERS)} or a tuple")
        if not set(self.phases) <= set(PHASES):
            raise ValueError(f"rule: phases {self.phases}: of {PHASES}")

    @property
    def points(self) -> list[str]:
        return [p for p, point in POINTS.items() if p in self.names or point.tier in self.names]

    def plain(self) -> dict:
        return {
            "names": list(self.names),
            "layers": self.layers if isinstance(self.layers, str) else list(self.layers),
            "from_pos": self.from_pos,
            "phases": list(self.phases),
        }


# prompt() -> (ids, sources: the files the ids come from, with their sha256)
Prompt = Callable[[], tuple[list[int], list[dict]]]


@dataclasses.dataclass(frozen=True)
class Plan:
    """A set: its prompt, the prefill calls' ends, the decode steps, the rules, the budget in bytes and the
    position of the config's eos in the prompt (None: nowhere)."""

    name: str
    prompt: Prompt
    ends: tuple[int, ...]
    n_decode: int
    rules: tuple[Rule, ...]
    budget: int
    eos_at: int | None


def _source(path: Path, shown: str, take: dict) -> dict:
    """An ids file the prompt reads: its path, sha256 and the slice taken of each segment."""
    return {"file": shown, "sha256": _manifest.sha256(path), "take": take}


def _s1() -> tuple[list[int], list[dict]]:
    segments = read_ids(TEACHER_IDS)
    ids = segments["agent"][:63] + [248044] + segments["code"][:32]
    rel = str(TEACHER_IDS.relative_to(REPO))
    return ids, [_source(TEACHER_IDS, rel, {"agent": "[:63]", "248044": "at 63", "code": "[:32]"})]


def _l1() -> tuple[list[int], list[dict]]:
    path = long_ids_file()
    return read_ids(path)["long"][:2560], [
        _source(path, "$TTIOM_DATA_DIR/teacher-qwen4/long/long.ids.json", {"long": "[:2560]"})
    ]


TINY_EOS_AT = 14
TINY_ALL_FROM = 40


def _tiny() -> tuple[list[int], list[dict]]:
    ids = torch.randint(0, 290, (48,), generator=torch.Generator().manual_seed(0)).tolist()
    ids[TINY_EOS_AT] = 300
    return ids, [{"generator": "torch.randint(0, 290, (48,), generator=torch.Generator().manual_seed(0)); [14] = 300"}]


_CORE_KV_TOP = (Rule(("core",)), Rule(("kv",), "qsa"), Rule(("top",)))

PLANS: dict[str, Plan] = {
    "s1": Plan("s1", _s1, (64, 96), 8, (*_CORE_KV_TOP, Rule(("all",), (0, 1, 2, 3, 7, 38, 39))), 15 * 10**8, 63),
    "l1": Plan(
        "l1",
        _l1,
        (2048, 2496, 2560),
        8,
        (
            Rule(("kv",), "qsa"),
            Rule(("core",), "qsa", 2048),
            Rule(("core",), "gdn", 2496),
            Rule(("ids",)),
            Rule(("embed", "final.x", "logits", "argmax"), from_pos=2496),
            Rule(ALL_QSA, "qsa", 2048),  # the QSA and indexer points of `all`, no GR: within the budget
        ),
        25 * 10**8,
        None,
    ),
    # `all` from 40: 11 rows, all sparse, so the set and its ceiling report stay within the committed 2 MiB
    "tiny": Plan(
        "tiny", _tiny, (16, 48), 3, (*_CORE_KV_TOP, Rule(("all",), (1, 2, 3), TINY_ALL_FROM)), 2 * 2**20, TINY_EOS_AT
    ),
}


@dataclasses.dataclass(frozen=True)
class File:
    """One tensor file of a set: relpath, phase, step (None in the prefill), layer (int or "top"), the call start
    of its first row, and {point: first_pos} (each point holds the rows first_pos .. end)."""

    relpath: str
    phase: str
    step: int | None
    layer: int | str
    start_pos: int
    end: int
    select: dict[str, int]


@dataclasses.dataclass(frozen=True)
class StateFile:
    """One state file: relpath, the position R (the cache after the call ending at R) and the layer's points."""

    relpath: str
    R: int
    layer: int
    points: tuple[str, ...]


@dataclasses.dataclass
class Resolved:
    plan: Plan
    config: dict  # the text config
    ids: list[int]
    sources: list[dict]
    kinds: list[str]  # per layer: gdn or qsa
    engram: int  # the Engram layer

    @property
    def n(self) -> int:
        return len(self.ids)

    @property
    def calls(self) -> list[tuple[int, int]]:
        starts = [0, *self.plan.ends[:-1]]
        return list(zip(starts, self.plan.ends, strict=True))

    def _fits(self, where: str, layer: int | str, rule_layers) -> bool:
        if layer == "top" or where == "top":
            return layer == "top" and where == "top"
        if rule_layers in ("gdn", "qsa"):
            if self.kinds[layer] != rule_layers:
                return False
        elif isinstance(rule_layers, tuple) and layer not in rule_layers:
            return False
        return where == "every" or (where == "engram" and layer == self.engram) or where == self.kinds[layer]

    def select(self, phase: str, layer: int | str) -> dict[str, int]:
        """{point: first_pos} held in `phase` at `layer` (an int or "top"); "decode" gives step 0's (step k holds
        the same points from n + k). Where rules overlap, the earliest first_pos wins."""
        out: dict[str, int] = {}
        for rule in self.plan.rules:
            if phase not in rule.phases:
                continue
            first = max(0, rule.from_pos or 0) if phase == "prefill" else self.n
            if first >= self.n + (phase == "decode"):
                continue
            for p in rule.points:
                if self._fits(POINTS[p].where, layer, rule.layers):
                    out[p] = min(out.get(p, first), first)
        return {p: out[p] for p in POINTS if p in out}

    @property
    def logits_rows(self) -> tuple[int, int]:
        """The half-open range of absolute positions holding logits."""
        return self.select("prefill", "top")["logits"], self.n + self.plan.n_decode

    def keys(self) -> list[int | str]:
        return [*range(len(self.kinds)), "top"]

    def files(self) -> list[File]:
        out = []
        for key in self.keys():
            stem = "top" if key == "top" else f"L{key:02d}"
            sel = self.select("prefill", key)
            if sel:
                out.append(File(f"prefill/{stem}.safetensors", "prefill", None, key, 0, self.n, sel))
        for k in range(self.plan.n_decode):
            for key in self.keys():
                stem = "top" if key == "top" else f"L{key:02d}"
                sel = {p: f + k for p, f in self.select("decode", key).items()}
                if sel:
                    s = self.n + k
                    out.append(File(f"decode/{k:02d}/{stem}.safetensors", "decode", k, key, s, s + 1, sel))
        return out

    @property
    def state_at(self) -> list[int]:
        """The positions R with a state dump: every call end, and the end of decode."""
        return [*self.plan.ends, self.n + self.plan.n_decode]

    def state_points(self, layer: int) -> tuple[str, ...]:
        where = {self.kinds[layer]} | ({"engram"} if layer == self.engram else set())
        return tuple(p for p, sp in STATE.items() if sp.where in where)

    def state_files(self) -> list[StateFile]:
        return [
            StateFile(f"state/{R:05d}/L{layer:02d}.safetensors", R, layer, self.state_points(layer))
            for R in self.state_at
            for layer in range(len(self.kinds))
        ]

    def estimate_bytes(self) -> int:
        total = 0
        for f in self.files():
            for p, first in f.select.items():
                point = POINTS[p]
                total += (f.end - first) * math.prod(point.dims(self.config, f.end)) * point.dtype.itemsize
        for f in self.state_files():
            for p in f.points:
                total += math.prod(STATE[p].shape(self.config, f.R)) * STATE[p].dtype.itemsize
        return total

    def held_points(self, layer: int) -> tuple[str, ...]:
        """The points the ceiling's `per-layer` run forces at `layer`, held at every position during the capture."""
        return ("in", "router.picks") + (("indexer.topk",) if self.kinds[layer] == "qsa" else ())

    def held_bytes(self) -> int:
        """The host bytes of the held values: every position (prompt and decode) of each layer's held points."""
        rows = self.n + self.plan.n_decode
        return sum(
            rows * math.prod(POINTS[p].dims(self.config)) * POINTS[p].dtype.itemsize
            for layer in range(len(self.kinds))
            for p in self.held_points(layer)
        )


def text_config(path: Path) -> dict:
    """config.json's text config."""
    cfg = json.loads(Path(path).read_text())
    return cfg.get("text_config", cfg)


def resolve(plan: Plan, config: dict, ids: list[int] | None = None) -> Resolved:
    """`plan` checked against the text `config` (a mismatch is a ValueError naming the field) with its ids built
    (`ids` overrides them)."""
    sources: list[dict] = []
    if ids is None:
        ids, sources = plan.prompt()
    ids = list(ids)
    n = len(ids)
    vocab = config.get("vocab_size")
    if not isinstance(vocab, int) or any(not 0 <= i < vocab for i in ids):
        raise ValueError(f"{plan.name}: vocab_size {vocab}: the ids need 0 <= id < it")
    eos = config.get("eos_token_id")
    eos = eos[0] if isinstance(eos, list) else eos
    at = [i for i, x in enumerate(ids) if x == eos]
    if at != ([] if plan.eos_at is None else [plan.eos_at]):
        raise ValueError(f"{plan.name}: eos_token_id {eos} is at {at[:8]}, the plan needs it at {plan.eos_at} only")
    types = config.get("layer_types") or []
    if not types or any(t not in KINDS for t in types) or len(types) != config.get("num_hidden_layers"):
        raise ValueError(f"{plan.name}: layer_types {types}: need {list(KINDS)} per layer")
    kinds = [KINDS[t] for t in types]
    for rule in plan.rules:
        if isinstance(rule.layers, tuple) and not all(0 <= x < len(kinds) for x in rule.layers):
            raise ValueError(f"{plan.name}: layer_types has {len(kinds)} layers, a rule names {rule.layers}")
    ple = config.get("ple_layer_ids") or []
    if len(ple) != 1 or not 1 <= ple[0] <= len(kinds):
        raise ValueError(f"{plan.name}: ple_layer_ids {ple}: need one Engram layer")
    ends = list(plan.ends)
    if not ends or ends[0] < 1 or ends[-1] != n or any(b <= a for a, b in zip(ends, ends[1:], strict=False)):
        raise ValueError(f"{plan.name}: ends {ends}: need strictly increasing ends, the last = {n} ids")
    r = Resolved(plan, config, ids, sources, kinds, ple[0] - 1)
    for phase in PHASES:
        if not {"logits", "argmax"} <= r.select(phase, "top").keys():
            raise ValueError(f"{plan.name}: logits_rows: the {phase} needs logits and argmax")
    if r.logits_rows[0] > n - 1:
        raise ValueError(f"{plan.name}: logits_rows {r.logits_rows} must hold the last prompt position {n - 1}")
    return r
