# SPDX-License-Identifier: Apache-2.0
"""check: a Calibration Set against its calibration.json, the span rules and the Teacher texts."""

import dataclasses
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from ttiom.quality.ids import TEXTS_DIR
from ttiom.ref.calibration import reader, rules, sources
from ttiom.ref.tokenizer import Tokenizer

_HEX40 = re.compile(r"[0-9a-f]{40}")


def set_problems(cal: dict) -> list[str]:
    """What breaks the limits of calibration.json: the licences, pins and URLs of the datasets, the total, the
    category shares and the Wikipedia languages."""
    out, lim = [], cal["limits"]
    for key, ds in cal["datasets"].items():
        bad = sorted(set(ds["license"]) - sources.ALLOWED_LICENSES)
        if not ds["license"] or bad:
            out.append(f"dataset {key}: license {ds['license']} is not in the allowed set")
        if not _HEX40.fullmatch(ds["revision"]):
            out.append(f"dataset {key}: revision {ds['revision']!r} is not 40 hex digits")
        if ds["url"] != f"{sources.HUB}/{ds['repo']}":
            out.append(f"dataset {key}: url {ds['url']!r} is not {sources.HUB}/{ds['repo']}")
    lo, hi = lim["total_tokens"]
    if not lo <= cal["tokens"] <= hi:
        out.append(f"{cal['tokens']} tokens in all, outside {lo}-{hi}")
    tol = lim["share_tolerance"]
    for c, v in cal["categories"].items():
        if abs(v["share"] - v["target_share"]) > tol:
            out.append(f"category {c}: share {v['share']:.4f}, outside {v['target_share']:.4f} ± {tol}")
    langs = cal["languages"]
    multilingual = sum(langs.values())
    if len(langs) < lim["min_languages"]:
        out.append(f"{len(langs)} Wikipedia languages, fewer than {lim['min_languages']}")
    out += [f"no {lang} documents" for lang in lim.get("required_languages", []) if lang not in langs]
    lo, hi = lim["language_share"]
    for lang, tokens in langs.items():
        if not lo <= tokens / multilingual <= hi:
            out.append(f"language {lang}: {tokens / multilingual:.4f} of the multilingual tokens, outside {lo}-{hi}")
    over = cal["overlap"]
    if "exempt" in over:
        share, bound = over["exempt"]["share"], over["stoplist"]["max_exempt_share"]
        if share > bound:
            out.append(f"the stoplist exempts {share:.4f} of the tokens, over {bound}")
    return out


@dataclasses.dataclass(frozen=True)
class Findings:
    problems: list[str]  # every violation; empty when the set passes
    shared: int  # distinct token 13-grams shared with the Teacher texts (Qwen: and the long sample, outside S)
    dropped: int  # calibration.json's overlap.dropped
    what: str = "token 13-grams shared with the Teacher texts"  # what `shared` counts, per Model


def _documents(cal: dict, docs: list[reader.Document], renderer) -> list[str]:
    out, lim = [], cal["limits"]
    long_lo, long_hi = lim["long_tokens"]
    for d in docs:
        where = f"document {d.index} ({d.dataset} {d.row})"
        if renderer.bos is not None and d.ids[0] != renderer.bos:
            out.append(f"{where}: starts with id {d.ids[0]}, not BOS")
        max_tokens = cal["datasets"].get(d.dataset, {}).get("max_tokens", lim["max_tokens"])
        lo, hi = (long_lo, long_hi) if d.category == "long" else (1, max_tokens)
        if not lo <= d.tokens <= hi:
            out.append(f"{where}: {d.tokens} tokens, outside {lo}-{hi}")
        if cal["datasets"].get(d.dataset, {}).get("category") != d.category:
            out.append(f"{where}: category {d.category} is not its dataset's")
        out += [f"{where}: {v}" for v in renderer.violations(d.category, d.ids, list(d.decode))]
    return out


def _recount(cal: dict, docs: list[reader.Document]) -> tuple[dict, list[str]]:
    """cal with its counts recomputed from the documents, and where calibration.json disagrees with them."""
    out, tokens, counts, languages = [], Counter(), Counter(), Counter()
    language = {(k, f["path"]): f.get("language") for k, ds in cal["datasets"].items() for f in ds["files"]}
    for d in docs:
        tokens[d.dataset] += d.tokens
        counts[d.dataset] += 1
        if lang := language.get((d.dataset, d.row.rsplit(":", 1)[0])):
            languages[lang] += d.tokens
    for key, ds in cal["datasets"].items():
        if (ds["documents"], ds["tokens"]) != (counts[key], tokens[key]):
            out.append(f"dataset {key}: calibration.json says {ds['documents']} documents of {ds['tokens']} tokens")
    total = sum(d.tokens for d in docs)
    if cal["tokens"] != total:
        out.append(f"calibration.json says {cal['tokens']} tokens, the documents have {total}")
    by_cat = Counter()
    for d in docs:
        by_cat[d.category] += d.tokens
    recount = dict(cal, tokens=total, languages=dict(languages))
    recount["categories"] = {
        c: dict(v, tokens=by_cat[c], share=by_cat[c] / total if total else 0) for c, v in cal["categories"].items()
    }
    return recount, out


def check(
    dir: Path | str | None = None,
    teacher_dir: Path = TEXTS_DIR,
    tokenizer: Tokenizer | None = None,
    *,
    renderer=None,
    long_ids: Path | None = None,
) -> Findings:
    """The findings of the set in dir (default $TTIOM_DATA_DIR/calibration) against calibration.json, the length
    bounds, the span rules, the totals and shares, and the overlap with the Teacher texts; for a Qwen set (its
    calibration.json's `model`) also with the long sample (long_ids, default its long.ids.json) outside the stoplist
    rebuilt from dir/sources. renderer defaults to the Model's: DeepSeek's on tokenizer (default the checkpoint's),
    or Qwen's production renderer."""
    dir = Path(dir) if dir is not None else reader.default_dir()
    cal = json.loads((dir / "calibration.json").read_text())
    rule = rules.for_model(cal.get("model"), teacher_dir, long_ids)
    renderer = renderer if renderer is not None else rule.checker(tokenizer)
    over = cal["overlap"]
    out, dropped = [], over["dropped"]
    ids_sha = hashlib.sha256((dir / "ids.u32").read_bytes()).hexdigest()
    if ids_sha != cal["ids_sha256"]:
        out.append(f"ids.u32 has sha256 {ids_sha}, calibration.json says {cal['ids_sha256']}")
    made = renderer.provenance()
    for key in ("tokenizer_sha256", "encoder_sha256"):
        if made.get(key) != cal.get(key):
            out.append(f"{key}: the renderer's is {made.get(key)}, the set was made with {cal.get(key)}")
    if {t["file"]: t["sha256"] for t in rule.teacher()} != {t["file"]: t["sha256"] for t in over["teacher"]}:
        out.append(f"the Teacher texts in {teacher_dir} differ from those of calibration.json")
    try:
        docs = reader.load(dir)
    except ValueError as e:
        return Findings([*out, str(e)], 0, dropped)
    out += _documents(cal, docs, renderer)
    recount, disagree = _recount(cal, docs)
    try:
        ref = rule.reference(renderer, cal["seed"], over.get("stoplist"), cal["datasets"], dir / "sources")
    except ValueError as e:
        return Findings([*out, *disagree, str(e)], 0, dropped)
    block = over.get("stoplist", {})
    if any(block.get(k) != v for k, v in ref.stoplist.items()):
        rebuilt = ref.stoplist["grams_sha256"]
        out.append(f"the stoplist rebuilt has sha256 {rebuilt}, calibration.json says {block.get('grams_sha256')}")
    out += [f"document {d.index} is the reference session {d.row}" for d in docs if d.row in ref.reserved]
    found = [ref.overlap.shared(d.ids) for d in docs]
    summary = rule.summary(found, recount["tokens"])
    out += [f"calibration.json's overlap {k} is {over.get(k)}, the documents give {v}" for k, v in summary.items()
            if over.get(k) != v]  # fmt: skip
    recount["overlap"] = over | summary
    out += disagree + set_problems(recount)
    shared = set().union(*(f.violating for f in found))
    if shared:
        out.append(f"{len(shared)} {rule.what}")
    return Findings(out, len(shared), dropped, rule.what)
