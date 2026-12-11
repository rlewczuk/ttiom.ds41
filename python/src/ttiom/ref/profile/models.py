# SPDX-License-Identifier: Apache-2.0
"""The per-Model facts of the profile pipeline, keyed by calibration.json's `model` (absent: DeepSeek's set).

Every Model-specific constant of trace, build and compare is here: the routing shape and its weight sum, the Model's
name in the files' headers, the trace sources, where a full run's traces go, the committed profile's directory and
the batch rule's inputs. Each source's batch command is golden.command's (keyed by source, not by Model)."""

import dataclasses
import json
from pathlib import Path


@dataclasses.dataclass(frozen=True)
class Model:
    key: str | None  # calibration.json's model; None for DeepSeek's set, which has none
    layers: int
    experts: int
    k: int
    weight_sum: float  # every row's gate weights sum to this, +- WEIGHT_TOL
    name: str  # the header's model in traces and the profile
    sources: tuple[str, ...]  # trace sources offered, the default first; only the first makes a full run
    traces: str  # the full run's traces, under $TTIOM_DATA_DIR
    profile_out: str  # the committed profile's directory (build's default --out), under the checkout
    staged: bool  # the full run stages and is adopted into refdata by the source's --finish
    max_document_tokens: int
    batch_s: int  # the batch rule aims at this many seconds of lock time per batch
    fixed_s: int
    tokens_per_s: int
    batch_rule_inputs: str
    timeout_s: int  # one batch's timeout
    compare: bool  # whether a reference profile exists for `compare`

    @property
    def batch_rule(self) -> dict:
        return {
            "batch_rule": f"({self.batch_s} s - fixed_s) * tokens_per_s",
            "fixed_s": self.fixed_s,
            "tokens_per_s": self.tokens_per_s,
            "batch_rule_inputs": self.batch_rule_inputs,
        }

    @property
    def default_batch_tokens(self) -> int:
        return (self.batch_s - self.fixed_s) * self.tokens_per_s

    @property
    def label(self) -> str:
        return self.key or "deepseek"


WEIGHT_TOL = 1e-3

DEEPSEEK = Model(
    key=None,
    layers=40,
    experts=384,
    k=6,
    weight_sum=1.5,
    name="DeepSeek-V4.1-Flash-1017",
    sources=("golden", "ref"),
    traces="refdata/traces/calibration",
    profile_out="data/usage-profile",
    staged=True,
    max_document_tokens=24_576,  # about the longest prompt the RTX 5090 runs with managed memory (PROFILE spec)
    # The default --batch-tokens keeps a batch's lock time near 300 s, model build included (GOLDEN-TRACE v-002's
    # sidecars: a fixed cost of 82-97 s and about 120 tok/s, rounded to 100 s and 100 tok/s for long documents).
    batch_s=300,
    fixed_s=100,
    tokens_per_s=100,
    batch_rule_inputs="002-ENGINE/PROFILE/GOLDEN-TRACE v-002.md: c1 and a 4-document batch's sidecars",
    timeout_s=900,
    compare=True,
)

QWEN4 = Model(
    key="qwen4",
    layers=40,
    experts=256,
    k=8,
    weight_sum=1.0,
    name="Qwen4-35B-A3B",
    sources=("teacher",),
    traces="traces/calibration-qwen4",
    profile_out="data/usage-profile-qwen4",
    staged=False,
    max_document_tokens=32_768,  # TEACHER's memory bound
    # Batches of 900 s of lock time on average, the Teacher's load included, the timeout 3 x that. The smoke run's
    # sidecars: wall - forward 131-135 s; the forward ~3.0 s a call whatever its length (each call streams every
    # layer's experts), so the set's 2,145,274 tokens in 2,787 calls run at ~250 tok/s. The cost is per call, not per
    # token: the full run's batches took 323-1,327 s (0.4-1.5 x 900 s; USAGE-PROFILE runs-log.md § step 6).
    batch_s=900,
    fixed_s=135,
    tokens_per_s=250,
    batch_rule_inputs="QWEN-RUNS/USAGE-PROFILE runs-log.md: 3 smoke sidecars (fixed 131-135 s, ~3.0 s a call)",
    timeout_s=2700,
    compare=False,
)

MODELS = {m.key: m for m in (DEEPSEEK, QWEN4)}


def of(calibration_json: dict) -> Model:
    """The Model of a set's calibration.json; ValueError for a Model the pipeline does not know."""
    key = calibration_json.get("model")
    if key not in MODELS:
        known = ", ".join(m.label for m in MODELS.values())
        raise ValueError(f"calibration.json names model {key!r}: the profile pipeline knows {known}")
    return MODELS[key]


def of_dir(cal_dir: Path) -> Model:
    """The Model of the set in cal_dir; DeepSeek's when it has no calibration.json yet (before fetch)."""
    path = Path(cal_dir) / "calibration.json"
    return of(json.loads(path.read_text())) if path.is_file() else DEEPSEEK
