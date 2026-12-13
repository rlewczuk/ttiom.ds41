# SPDX-License-Identifier: Apache-2.0
"""The DeepSeek facts of the profile pipeline (calibration.json has no `model` key).

Every model constant of trace, build and compare is here: the routing shape and its weight sum, the model name in
file headers, where a full run's traces go, the committed profile's directory and the batch rule's inputs."""

import dataclasses
import json
from pathlib import Path


@dataclasses.dataclass(frozen=True)
class Model:
    layers: int
    experts: int
    k: int
    weight_sum: float  # every row's gate weights sum to this, +- WEIGHT_TOL
    name: str  # the header's model in traces and the profile
    traces: str  # the full run's traces, under $TTIOM_DATA_DIR
    profile_out: str  # the committed profile's directory (build's default --out), under the checkout
    max_document_tokens: int
    batch_s: int  # the batch rule aims at this many seconds of lock time per batch
    fixed_s: int
    tokens_per_s: int
    batch_rule_inputs: str
    timeout_s: int  # one batch's timeout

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


WEIGHT_TOL = 1e-3

DEEPSEEK = Model(
    layers=40,
    experts=384,
    k=6,
    weight_sum=1.5,
    name="DeepSeek-V4.1-Flash-1017",
    traces="refdata/traces/calibration",
    profile_out="data/usage-profile",
    max_document_tokens=24_576,  # about the longest prompt the RTX 5090 runs with managed memory (PROFILE spec)
    # The default --batch-tokens keeps a batch's lock time near 300 s, model build included (GOLDEN-TRACE v-002's
    # sidecars: a fixed cost of 82-97 s and about 120 tok/s, rounded to 100 s and 100 tok/s for long documents).
    batch_s=300,
    fixed_s=100,
    tokens_per_s=100,
    batch_rule_inputs="002-ENGINE/PROFILE/GOLDEN-TRACE v-002.md: c1 and a 4-document batch's sidecars",
    timeout_s=900,
)


def of(calibration_json: dict) -> Model:
    """The Model of a set's calibration.json; ValueError when it names any model other than deepseek (absent)."""
    key = calibration_json.get("model")
    if key is not None:
        raise ValueError(f"calibration.json names model {key!r}: the profile pipeline knows deepseek")
    return DEEPSEEK


def of_dir(cal_dir: Path) -> Model:
    """The Model of the set in cal_dir; DeepSeek's when it has no calibration.json yet (before fetch)."""
    path = Path(cal_dir) / "calibration.json"
    return of(json.loads(path.read_text())) if path.is_file() else DEEPSEEK
