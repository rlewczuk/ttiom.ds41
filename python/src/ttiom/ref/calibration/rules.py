# SPDX-License-Identifier: Apache-2.0
"""The per-Model rule of a Calibration Set, chosen once from the `model` of the sources file or calibration.json: the
adapters, the default renderers, the reference grams with their stoplist, the extra drop keys and calibration.json's
overlap block. DeepSeek's is the plain rule; Qwen's adds the long sample and the template stoplist
(007-QWEN4-35B/CALIB spec § Overlap)."""

import dataclasses
from collections.abc import Iterable
from pathlib import Path

from ttiom.ref.calibration import adapters, overlap, render, sources
from ttiom.ref.calibration.overlap import Overlap, Shared
from ttiom.ref.calibration.reader import sha256_file

REFERENCE = "reference"  # the drop key of a reserved reference session (Qwen)


@dataclasses.dataclass(frozen=True)
class Reference:
    """What a document is checked against: the overlap, the rows never taken, and the stoplist block's computed part
    (reference, grams, grams_sha256; empty without a stoplist)."""

    overlap: Overlap
    reserved: frozenset[str] = frozenset()
    stoplist: dict = dataclasses.field(default_factory=dict)


class Rule:
    """DeepSeek's: any 13-gram shared with the Teacher texts drops a document."""

    method = overlap.OVERLAP_METHOD
    what = "token 13-grams shared with the Teacher texts"  # what check's `shared` counts
    adapters = adapters.ADAPTERS
    extra_drops: tuple[str, ...] = ()

    def __init__(self, teacher_dir: Path, long_ids: Path | None = None):
        self.teacher_dir = Path(teacher_dir)

    def production(self):
        """fetch's default renderer."""
        return render.production()

    def checker(self, tokenizer=None):
        """check's default renderer: spans and teacher ids only, on tokenizer (default the checkpoint's)."""
        if tokenizer is None:
            from ttiom.ref import prompts

            tokenizer = prompts._tokenizer()
        return render.Renderer(tokenizer, None)

    def teacher(self) -> list[dict]:
        """calibration.json's overlap.teacher: the reference files and their sha256."""
        return [{"file": f.name, "sha256": sha256_file(f)} for f in overlap.teacher_texts(self.teacher_dir)]

    def reference(self, renderer, seed: str, stoplist: dict | None, datasets: dict, cache: Path) -> Reference:
        """The reference from the stoplist block (None without one), calibration.json-shaped datasets and the cache of
        pinned files."""
        return Reference(Overlap(overlap.teacher_grams(self.teacher_dir, renderer)))

    def block(self, ref: Reference, stoplist: dict | None) -> dict:
        """calibration.json's overlap block before the counts over the documents."""
        return {"method": self.method, "teacher": self.teacher()}

    def summary(self, found: Iterable[Shared], total: int) -> dict:
        """The overlap block's counts over the documents' Shared (consumed only when there are any)."""
        return {}


class QwenRule(Rule):
    """Qwen's: the Teacher texts and the long sample, minus the template stoplist; its claudecode reference sessions
    are never documents."""

    method = overlap.QWEN_OVERLAP_METHOD
    what = "token 13-grams outside the stoplist shared with the Teacher texts and the long sample"
    adapters = adapters.ADAPTERS | adapters.SESSION_ADAPTERS
    extra_drops = (REFERENCE,)

    def __init__(self, teacher_dir: Path, long_ids: Path | None = None):
        super().__init__(teacher_dir)
        self.long_ids = Path(long_ids) if long_ids is not None else overlap.default_long_ids()

    def production(self):
        from ttiom.ref.calibration import render_qwen  # loads tiktoken and the encoder: Qwen's only

        return render_qwen.production()

    def checker(self, tokenizer=None):
        return self.production()

    def teacher(self) -> list[dict]:
        return [*super().teacher(), {"file": self.long_ids.name, "sha256": sha256_file(self.long_ids)}]

    def reference(self, renderer, seed: str, stoplist: dict | None, datasets: dict, cache: Path) -> Reference:
        manifest = overlap.read_manifest(self.teacher_dir)
        session = next(ds for ds in datasets.values() if ds["category"] == sources.CODING_SESSION)
        inputs = overlap.stoplist_inputs(seed, stoplist, session, manifest, cache)
        grams = overlap.qwen_reference(self.teacher_dir, self.long_ids, renderer)
        stop = overlap.build_stoplist(inputs, renderer)
        computed = {"reference": stop.reference, "grams": len(stop.grams), "grams_sha256": stop.sha256}
        return Reference(Overlap(grams, stop.grams), stop.reserved, computed)

    def block(self, ref: Reference, stoplist: dict | None) -> dict:
        return super().block(ref, stoplist) | {"stoplist": stoplist | ref.stoplist}

    def summary(self, found: Iterable[Shared], total: int) -> dict:
        return {"exempt": overlap.exempt(list(found), total)}


def for_model(model: str | None, teacher_dir: Path, long_ids: Path | None = None) -> Rule:
    """The rule of `model` (None: DeepSeek's); long_ids is the long sample's long.ids.json (Qwen; default its own)."""
    return QwenRule(teacher_dir, long_ids) if model == sources.QWEN4 else Rule(teacher_dir)
