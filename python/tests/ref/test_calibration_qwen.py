# SPDX-License-Identifier: Apache-2.0
"""Qwen's Calibration Set (007-QWEN4-35B/CALIB): the sources file's Qwen schema, the Qwen renderer, the overlap with
the template stoplist, fetch and check on synthetic `file:` sources rendered with the synthetic chat tokenizer and
the vendored encoder, and the CLI's refusals."""

import copy
import hashlib
import importlib
import json

import numpy as np
import pytest
import tokenizers
from tokenizers import decoders, models, pre_tokenizers

import ttiom.qwen4
from ttiom.quality import sessions
from ttiom.qwen4 import testing
from ttiom.ref import calibration, cli, tokenizer
from ttiom.ref.calibration import adapters, overlap, render, render_qwen, sample, sources, verify

from .test_calibration import (
    BOS,
    CONTROLS,
    EOS,
    REV,
    TEACHER,
    TOUCAN,
    _dataset,
    _file_entry,
    _jsonl_gz,
    _parquet,
    _sources_doc,
    _synthetic_rows,
    _write,
    stand_in_encode,
)

QWEN_CATEGORIES = (*sources.CATEGORIES, sources.CODING_SESSION)
FILTERS = sessions.FILTERS
LONG_REPO = "long/repo"
LONG_ONLY = "a phrase of the long sample only, planted"  # in the long sample, no reference session
STOP3 = "template-boilerplate in three reference sessions"  # in 3 reference sessions and the long sample
STOP2 = "a line found in just two reference sessions!"  # in 2 reference sessions and the long sample


@pytest.fixture
def renderer(tmp_path, monkeypatch):
    testing.chat_tokenizer(tmp_path / "ckpt", monkeypatch)
    return render_qwen.QwenRenderer(ttiom.qwen4.encoder(tmp_path / "ckpt"), tmp_path / "ckpt")


def _session(tid, repo, *, resolved=1, license="MIT", results=("out",), tools=None, system=None):
    """An Open-SWE-Traces row: system, user, an assistant call and its result per entry of `results`, a final
    assistant."""
    none = {"reasoning_content": None, "tool_calls": None}
    messages = [
        {"role": "system", "content": system or f"system of {tid}", **none},
        {"role": "user", "content": f"task {tid}", **none},
    ]
    for n, result in enumerate(results):
        call = {"id": f"{tid}-{n}", "type": "function", "function": {"name": "bash", "arguments": '{"c": "ls"}'}}
        messages.append({"role": "assistant", "content": "", "reasoning_content": f"look {tid}", "tool_calls": [call]})
        messages.append({"role": "tool", "content": result, **none})
    messages.append({"role": "assistant", "content": f"done {tid}", "reasoning_content": "ok", "tool_calls": None})
    tool = {"type": "function", "function": {"name": "bash", "description": "run", "parameters": {"type": "object"}}}
    return {
        "repo": repo,
        "license": license,
        "resolved": resolved,
        "trajectory_id": tid,
        "messages": messages,
        "tools": [json.dumps(t) for t in tools or [tool]],
    }


def _output(tid, lines=30):
    return "".join(f"{tid} output line {k}\n" for k in range(lines))


ANTHROPIC = {"name": "bash", "description": "run", "input_schema": {"type": "object"}}


def _opencode_rows():
    """Two rows of the long sample's repository (skipped), one unresolved (filtered), then three reference sessions:
    STOP3 in all three, STOP2 in two."""
    return [
        _session("l1", LONG_REPO, results=[STOP3, STOP2]),
        _session("u1", "o/u", resolved=0),
        _session("a1", "o/a", results=[STOP3, STOP2]),
        _session("l2", LONG_REPO),
        _session("b1", "o/b", results=[f"x {STOP3} y", f"{STOP2}\n"]),
        _session("c1", "o/c", results=[f"{STOP3}\n"]),
    ]


def _claudecode_rows():
    rows = [
        _session(f"cc{n}", f"c/{n}", results=[_output(f"cc{n}"), _output(f"cc{n}b", 10)], tools=[ANTHROPIC])
        for n in range(12)
    ]
    rows[3]["resolved"] = 0
    rows[7]["license"] = "GPL-3.0"
    return rows


def _long_sample(rend) -> np.ndarray:
    row = _session("long", LONG_REPO, results=[STOP3, STOP2, LONG_ONLY, _output("long", 5)])
    ids, _ = sessions.render(sessions.trajectory(row, FILTERS).messages, "xhigh", encoder=rend.encoder)
    return np.asarray(ids, dtype="<u4")


@pytest.fixture
def qwen(tmp_path, renderer):
    """write(seed=..., stoplist=..., **limits) -> a Qwen sources file over synthetic files; the Teacher directory (with
    its long-sample manifest) and the long sample's long.ids.json."""
    code, chat, agent, math, wiki, arxiv = _synthetic_rows()
    code[8] = {"code": f"s = '{LONG_ONLY}'\n", "license": "mit"}
    code[9] = {"code": f"t = '{STOP3}'\n", "license": "mit"}
    code[10] = {"code": f"u = '{STOP2}'\n", "license": "mit"}
    files = {
        "code": [_file_entry(tmp_path, "org/code", "data/code.parquet", _parquet(code))],
        "chat": [_file_entry(tmp_path, "org/chat", "trees.jsonl.gz", _jsonl_gz(chat))],
        "agent": [_file_entry(tmp_path, "org/agent", "OSS/t.parquet", _parquet(agent))],
        "math": [_file_entry(tmp_path, "org/math", "data/m.parquet", _parquet(math))],
        "wiki": [
            _file_entry(
                tmp_path, "org/wiki", f"{lang}/w.parquet", _parquet(rows), target=150, stop_gap=5, language=lang
            )
            for lang, rows in wiki.items()
        ],
        "arxiv": [_file_entry(tmp_path, "org/arxiv", "arxiv.json.gz", _jsonl_gz(arxiv))],
        "sessions": [_file_entry(tmp_path, "org/swe", "data/claudecode/b.parquet", _parquet(_claudecode_rows()))],
    }
    opencode = _file_entry(tmp_path, "org/swe", "data/opencode/a.parquet", _parquet(_opencode_rows()))
    teacher = tmp_path / "teacher"
    teacher.mkdir()
    (teacher / "english.txt").write_text(TEACHER)
    long_ids = tmp_path / "long.ids.json"
    ids = _long_sample(renderer)
    long_ids.write_text(json.dumps({"version": "v1", "segments": [{"name": "long", "ids": ids.tolist()}]}))
    recipe = {"dataset": "org/swe", "revision": REV, "filters": FILTERS}
    recipe |= {k: opencode[k] for k in ("path", "size", "sha256", "url")}
    result = {"repository": LONG_REPO, "sha256": {"ids_u32le": hashlib.sha256(ids.tobytes()).hexdigest()}}
    (teacher / "qwen4-long.json").write_text(json.dumps({"recipe": recipe, "result": result}))

    def write(seed="s1", stoplist=None, **limits):
        datasets = [
            _dataset("github-code-clean", "code", files["code"], 10_000, filters={"licenses": ["mit", "apache-2.0"]}),
            _dataset("oasst2", "chat", files["chat"], 10_000, thinking_mode="chat"),
            _dataset("toucan", "agent", files["agent"], 10_000, thinking_mode="thinking", filters=TOUCAN),
            _dataset("wikipedia", "multilingual", files["wiki"], 300),
            _dataset("openr1-math", "math", files["math"], 10_000, thinking_mode="thinking"),
            _dataset("arxiv", "long", files["arxiv"], 10_000, filters={"licenses": ["CC BY"]}),
            _dataset(
                "open-swe-traces", sources.CODING_SESSION, files["sessions"], 2_400, thinking_mode="thinking",
                filters=FILTERS, max_tokens=900, repo="org/swe", url="https://huggingface.co/datasets/org/swe",
            ),
        ]  # fmt: skip
        categories = {c: sum(d["target"] for d in datasets if d["category"] == c) for c in QWEN_CATEGORIES}
        doc = _sources_doc(datasets, seed=seed, categories=categories) | {"model": "qwen4"}
        doc["limits"] |= {"max_tokens": 4000, "long_tokens": [60, 200]} | limits
        block = {"repo": "org/swe", "revision": REV, "rows": 3, "min_docs": 3, "max_tokens": 3000}
        doc["stoplist"] = block | {"max_exempt_share": 1.0} | opencode | (stoplist or {})
        return _write(tmp_path, doc, f"sources-qwen-{seed}.json")

    return write, teacher, long_ids


def _fetch(tmp_path, qwen, renderer, name="a", **kw):
    write, teacher, long_ids = qwen
    return sample.fetch(write(**kw), tmp_path / name, renderer, teacher, long_ids).calibration


def _documents(root):
    return [json.loads(line) for line in (root / "documents.jsonl").read_text().splitlines()]


# sources


def _qwen_doc(tmp_path):
    entry = _file_entry(tmp_path, "org/code", "data/a.jsonl", b'{"code": "x"}\n')
    session = _file_entry(tmp_path, "org/swe", "b.parquet", b"x")
    datasets = [
        _dataset("code", "code", [entry], 10),
        _dataset("open-swe-traces", sources.CODING_SESSION, [session], 5, repo="org/swe", max_tokens=7)
        | {"url": "https://huggingface.co/datasets/org/swe"},
    ]
    categories = {c: sum(d["target"] for d in datasets if d["category"] == c) for c in QWEN_CATEGORIES}
    stop = _file_entry(tmp_path, "org/swe", "a.parquet", b"y")
    block = {"repo": "org/swe", "revision": REV, "rows": 2, "min_docs": 3, "max_tokens": 9, "max_exempt_share": 0.05}
    return _sources_doc(datasets, categories=categories) | {"model": "qwen4", "stoplist": block | stop}


def test_sources_load_a_qwen_file(tmp_path):
    src = sources.load(_write(tmp_path, _qwen_doc(tmp_path)))
    assert src.model == "qwen4" and tuple(src.categories) == QWEN_CATEGORIES
    assert [d.max_tokens for d in src.datasets] == [None, 7]
    sl = src.stoplist
    assert (sl.rows, sl.min_docs, sl.max_tokens, sl.max_exempt_share, sl.revision) == (2, 3, 9, 0.05, REV)
    assert (sl.file.repo, sl.file.path, sl.file.size) == ("org/swe", "a.parquet", 1)


def _deepseek_with_coding_session(d):
    d.pop("model")
    d.pop("stoplist")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_deepseek_with_coding_session, "categories must be code, chat, agent, multilingual, math, long,"),
        (lambda d: d.update(model="deepseek"), "model"),
        (lambda d: d["categories"].pop(sources.CODING_SESSION), "coding-session"),
        (
            lambda d: d.update(categories={sources.CODING_SESSION: 5} | d["categories"]),
            "categories must be .* coding-session, in this order",
        ),
        (lambda d: d["datasets"][1].update(max_tokens=0), "max_tokens"),
        (lambda d: d["datasets"][1].update(max_tokens="7"), "max_tokens"),
        (lambda d: d["datasets"][0].update(category="long", max_tokens=7), "max_tokens does not apply to a long"),
        (lambda d: d.pop("stoplist"), "stoplist"),
        (lambda d: d["stoplist"].update(min_docs=0), "min_docs"),
        (lambda d: d["stoplist"].update(max_exempt_share=2), "max_exempt_share"),
        (lambda d: d["stoplist"].update(sha256="abc"), "sha256"),
    ],
)
def test_sources_load_refuses_a_bad_qwen_field(tmp_path, change, message):
    doc = copy.deepcopy(_qwen_doc(tmp_path))
    change(doc)
    with pytest.raises(ValueError, match=message):
        sources.load(_write(tmp_path, doc))


def test_sources_load_refuses_a_coding_session_or_a_stoplist_in_a_deepseek_file(tmp_path):
    doc = _qwen_doc(tmp_path)
    doc.pop("model")
    stoplist = doc.pop("stoplist")
    doc["categories"].pop(sources.CODING_SESSION)
    with pytest.raises(ValueError, match="unknown category 'coding-session'"):
        sources.load(_write(tmp_path, doc))
    doc["datasets"].pop()
    assert sources.load(_write(tmp_path, doc)).model is None
    with pytest.raises(ValueError, match="a stoplist is Qwen's only"):
        sources.load(_write(tmp_path, doc | {"stoplist": stoplist}))


def test_deepseek_sources_file_is_byte_unchanged():
    digest = hashlib.sha256(sources.COMMITTED.read_bytes()).hexdigest()
    assert digest == "f77ef38977471ac1482552192ef78618e80d648409c8c32808c0950b5599b765"


# the Qwen renderer


def _chat(*pairs):
    return adapters.Sample(
        messages=[{"role": r, "content": c} for q, a in pairs for r, c in (("user", q), ("assistant", a))]
    )


def test_render_one_span_per_assistant_message_after_the_header(renderer):
    tok = renderer.tokenizer
    out = renderer.render(_chat(("Hi", "Yo"), ("Again", "No")), "chat")
    assert out.ids.dtype == np.uint32 and out.ids[0] == tok.special_tokens["<|im_start|>"]
    header = tok.encode("<|im_start|>assistant\n<think>")
    for s, _ in out.spans:
        assert out.ids[s - len(header) : s].tolist() == header
    # effort off: an empty think block, then the reply, up to <|im_end|>
    assert [tok.decode(out.ids[s:e].tolist()) for s, e in out.spans] == ["</think>Yo", "</think>No"]
    assert all(out.ids[e] == tok.special_tokens["<|im_end|>"] for _, e in out.spans)
    assert tok.decode(out.ids.tolist()).startswith("<|im_start|>system\nReasoning effort is set to off.")


def test_render_thinking_is_xhigh_and_spans_cover_the_reasoning(renderer):
    tok = renderer.tokenizer
    sample_ = adapters.Sample(
        messages=[{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A", "reasoning_content": "r"}]
    )
    out = renderer.render(sample_, "thinking")
    assert [tok.decode(out.ids[s:e].tolist()) for s, e in out.spans] == ["r</think>A"]
    assert "Reasoning effort is set to xhigh." in tok.decode(out.ids.tolist())


def test_render_raw_text_has_no_bos_and_no_control_ids(renderer):
    tok = renderer.tokenizer
    out = renderer.render(adapters.Sample(text="x <|im_end|> <think>\n"), None)
    assert out.spans == [] and out.ids.tolist() == tok.tokenize_segment("x <|im_end|> <think>\n", allow_special=False)
    assert out.ids.max() < renderer.first_special and renderer.violations("code", out.ids, []) == []
    assert renderer.bos is None


def test_render_cuts_after_the_last_newline_within_max_tokens(renderer):
    tok = renderer.tokenizer
    out = renderer.render(adapters.Sample(text="ab\ncd\nef"), None, max_tokens=4)
    assert out.ids.tolist() == tok.encode("ab\n")  # "ab" is one id: "ab\ncd\n" would be 5
    assert renderer.render(adapters.Sample(text="xyzuvw"), None, max_tokens=5) == render.NO_LINE


def test_render_a_span_crossing_the_cut_ends_at_the_cut(renderer):
    whole = renderer.render(_chat(("Hi", "one\ntwo\nthree"), ("Q", "A")), "chat")
    s = whole.spans[0][0]
    out = renderer.render(_chat(("Hi", "one\ntwo\nthree"), ("Q", "A")), "chat", max_tokens=s + 10)
    # "</think>one\ntwo\n" is 9 ids after the span's start: the cut keeps them
    assert len(out.ids) == s + 9 and out.spans == [(s, s + 9)]
    assert out.ids.tolist() == whole.ids[: s + 9].tolist()


def test_render_unparseable_tool_arguments_are_filtered(renderer):
    bad = {"id": "c", "type": "function", "function": {"name": "f", "arguments": "{not json"}}
    messages = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "", "tool_calls": [bad]}]
    assert renderer.render(adapters.Sample(messages=messages), "thinking") == adapters.FILTER


def test_render_violations_of_the_span_rules(renderer):
    tok = renderer.tokenizer
    agent = renderer.render(sessions.trajectory(_session("t", "o/r"), FILTERS), "thinking")
    assert len(agent.spans) == 2
    for category in ("agent", sources.CODING_SESSION):
        assert renderer.violations(category, agent.ids, agent.spans) == []
    chat = renderer.render(_chat(("Hi", "Yo")), "chat")
    assert renderer.violations("chat", chat.ids, chat.spans) == []
    assert renderer.violations("agent", chat.ids, chat.spans) == [
        "no <tool_call> inside a span",
        "no tool turn outside the spans",
    ]
    assert renderer.violations("code", chat.ids, chat.spans)  # raw text has no spans and no control ids
    assert renderer.violations("chat", chat.ids, [(chat.spans[0][0] - 1, chat.spans[0][1])])  # no header before
    assert renderer.violations("chat", chat.ids, [(chat.spans[0][0], chat.spans[0][1] - 1)])  # not at <|im_end|>
    text = renderer.render(adapters.Sample(text="x"), None)
    assert renderer.violations("math", text.ids, text.spans) == ["no decode span"]
    control = np.array([*tok.encode("x"), tok.special_tokens["<|im_end|>"]], dtype=np.uint32)
    assert renderer.violations("code", control, []) == [f"control id {control[-1]} at 1 in a code document"]


# overlap


def _inputs(tmp_path, rows=3, min_docs=3):
    opencode = tmp_path / "a.parquet"
    opencode.write_bytes(_parquet(_opencode_rows()))
    claudecode = tmp_path / "b.parquet"
    claudecode.write_bytes(_parquet(_claudecode_rows()))
    return overlap.StoplistInputs(
        seed="s1", opencode=("a.parquet", opencode), opencode_filters=FILTERS, skip_repository=LONG_REPO,
        claudecode=(("b.parquet", claudecode),), claudecode_filters=FILTERS, rows=rows, min_docs=min_docs,
        max_tokens=3000,
    )  # fmt: skip


def _gram(renderer, text):
    return renderer.tokenizer.tokenize_segment(text, allow_special=False)[:13]


def test_stoplist_holds_grams_of_min_docs_reference_sessions(tmp_path, renderer):
    stop = overlap.build_stoplist(_inputs(tmp_path), renderer)
    # the long repository's rows and the unresolved one are passed over: a1, b1, c1 are the opencode reference
    assert sorted(stop.reference[:3]) == ["a.parquet:2", "a.parquet:4", "a.parquet:5"]
    assert stop.reserved == frozenset(stop.reference[3:]) and len(stop.reserved) == 3
    assert all(r.startswith("b.parquet:") for r in stop.reserved)
    assert np.asarray(_gram(renderer, STOP3), dtype="<u4").tobytes() in stop.grams
    assert np.asarray(_gram(renderer, STOP2), dtype="<u4").tobytes() not in stop.grams
    assert stop.sha256 == hashlib.sha256(b"".join(sorted(stop.grams))).hexdigest()
    assert all(len(g) == 52 for g in stop.grams)
    two = overlap.build_stoplist(_inputs(tmp_path, min_docs=2), renderer)
    assert np.asarray(_gram(renderer, STOP2), dtype="<u4").tobytes() in two.grams
    with pytest.raises(ValueError, match="only 3 reference sessions of 4"):
        overlap.build_stoplist(_inputs(tmp_path, rows=4), renderer)


def test_long_ids_with_another_sha256_are_refused(tmp_path, qwen, renderer):
    _, teacher, long_ids = qwen
    manifest = overlap.read_manifest(teacher)
    assert len(overlap.long_ids(long_ids, manifest)) > 13
    data = json.loads(long_ids.read_text())
    data["segments"][0]["ids"][0] += 1
    long_ids.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="long.ids.json"):
        overlap.qwen_reference(teacher, long_ids, renderer)


def test_overlap_splits_shared_grams_by_the_stoplist():
    grams = overlap.Grams([np.arange(20, dtype=np.uint32)], gram=13)
    stop = frozenset({np.arange(0, 13, dtype="<u4").tobytes()})
    s = overlap.Overlap(grams, stop).shared(np.array([99, *range(14), 99], dtype=np.uint32))
    assert s.exempt == stop and s.violating == {np.arange(1, 14, dtype="<u4").tobytes()} and s.covered == 13


# fetch


def test_fetch_twice_gives_byte_identical_files(tmp_path, qwen, renderer):
    _fetch(tmp_path, qwen, renderer, "a")
    _fetch(tmp_path, qwen, renderer, "b")
    for name in ("ids.u32", "documents.jsonl", "calibration.json"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes(), name


def test_fetch_writes_seven_categories_in_order_with_their_spans(tmp_path, qwen, renderer):
    cal = _fetch(tmp_path, qwen, renderer)
    docs = _documents(tmp_path / "a")
    order = [d["category"] for d in docs]
    assert order == sorted(order, key=QWEN_CATEGORIES.index) and set(order) == set(QWEN_CATEGORIES)
    ids = np.fromfile(tmp_path / "a/ids.u32", dtype="<u4")
    tok = renderer.tokenizer
    for d in docs:
        doc = ids[d["offset"] : d["offset"] + d["tokens"]]
        category = d["category"]
        assert renderer.violations(category, doc, [tuple(s) for s in d["decode"]]) == [], d
        if category in render_qwen.CONVERSATIONS:
            assert doc[0] == tok.special_tokens["<|im_start|>"]
    assert cal["model"] == "qwen4" and "tokenizers_version" not in cal and cal["tiktoken_version"]
    assert (
        cal["tokenizer_sha256"] == hashlib.sha256((renderer.checkpoint_dir / "tiktoken.model").read_bytes()).hexdigest()
    )
    assert cal["encoder_sha256"] == importlib.import_module("ttiom.qwen4.encoder").PIN


def test_fetch_coding_sessions_keep_their_own_max_tokens_and_skip_reserved_rows(tmp_path, qwen, renderer):
    cal = _fetch(tmp_path, qwen, renderer)
    swe = cal["datasets"]["open-swe-traces"]
    assert swe["max_tokens"] == 900 and "max_tokens" not in cal["datasets"]["toucan"]
    docs = [d for d in _documents(tmp_path / "a") if d["dataset"] == "open-swe-traces"]
    assert docs and all(d["tokens"] <= 900 for d in docs) and any(d["tokens"] > 800 for d in docs)
    reserved = {r for r in cal["overlap"]["stoplist"]["reference"] if r.startswith("data/claudecode/")}
    assert len(reserved) == 3 and not reserved & {d["row"] for d in docs}
    assert swe["drops"]["reference"] == 3 and swe["drops"]["filter"] == 2  # unresolved, GPL-3.0
    assert all(set(ds["drops"]) == {*sample.DROPS, "reference"} for ds in cal["datasets"].values())
    assert all(ds["drops"]["special token"] == 0 for ds in cal["datasets"].values())


def test_fetch_drops_planted_teacher_and_long_grams_and_exempts_stoplist_grams(tmp_path, qwen, renderer):
    cal = _fetch(tmp_path, qwen, renderer)
    rows = {d["row"] for d in _documents(tmp_path / "a") if d["dataset"] == "github-code-clean"}
    assert "data/code.parquet:5" not in rows  # a Teacher 13-gram
    assert "data/code.parquet:8" not in rows  # a long-sample 13-gram
    assert "data/code.parquet:10" not in rows  # a long-sample 13-gram in only 2 reference sessions
    assert "data/code.parquet:9" in rows  # a long-sample 13-gram in 3 reference sessions: exempt
    assert cal["datasets"]["github-code-clean"]["drops"]["overlap"] == 3
    over = cal["overlap"]
    assert over["method"] == overlap.QWEN_OVERLAP_METHOD
    assert [t["file"] for t in over["teacher"]] == ["english.txt", "long.ids.json"]
    assert over["exempt"]["grams"] > 0 and 0 < over["exempt"]["share"] < 1
    assert over["exempt"]["tokens"] == round(over["exempt"]["share"] * cal["tokens"])
    sl = over["stoplist"]
    assert (sl["rows"], sl["min_docs"], sl["max_tokens"], len(sl["reference"])) == (3, 3, 3000, 6)
    assert sl["path"] == "data/opencode/a.parquet" and sl["grams"] > 0 and len(sl["grams_sha256"]) == 64


def test_fetch_refuses_an_exempt_share_over_the_bound(tmp_path, qwen, renderer):
    with pytest.raises(ValueError, match="the stoplist exempts"):
        _fetch(tmp_path, qwen, renderer, stoplist={"max_exempt_share": 0.001})
    assert not (tmp_path / "a/calibration.json").exists()


def test_fetch_refuses_a_stoplist_pin_other_than_the_long_samples(tmp_path, qwen, renderer):
    write, teacher, long_ids = qwen
    manifest = json.loads((teacher / "qwen4-long.json").read_text())
    manifest["recipe"]["revision"] = "f" * 40
    (teacher / "qwen4-long.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="long sample's"):
        sample.fetch(write(), tmp_path / "a", renderer, teacher, long_ids)


def test_fetch_refuses_long_ids_other_than_the_manifests(tmp_path, qwen, renderer):
    write, teacher, long_ids = qwen
    data = json.loads(long_ids.read_text())
    data["segments"][0]["ids"].pop()
    long_ids.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="long.ids.json"):
        sample.fetch(write(), tmp_path / "a", renderer, teacher, long_ids)


# check


@pytest.fixture
def fetched(tmp_path, qwen, renderer):
    _, teacher, long_ids = qwen
    _fetch(tmp_path, qwen, renderer, "set")
    return tmp_path / "set", teacher, long_ids


def _check(fetched, renderer):
    root, teacher, long_ids = fetched
    return calibration.check(root, teacher, renderer=renderer, long_ids=long_ids)


def _edit(path, change):
    data = json.loads(path.read_text())
    change(data)
    path.write_text(json.dumps(data))


def test_check_passes_the_fetched_set(fetched, renderer):
    cal = json.loads((fetched[0] / "calibration.json").read_text())
    what = "token 13-grams outside the stoplist shared with the Teacher texts and the long sample"
    assert _check(fetched, renderer) == calibration.verify.Findings([], 0, cal["overlap"]["dropped"], what)


def test_check_finds_a_gram_outside_the_stoplist(fetched, renderer):
    root = fetched[0]
    code = next(d for d in calibration.load(root) if d.category == "code" and d.tokens > 14)
    ids = np.fromfile(root / "ids.u32", dtype="<u4")
    ids[code.offset + 1 : code.offset + 14] = renderer.teacher_ids(TEACHER)[:13]
    ids.tofile(root / "ids.u32")
    _edit(root / "calibration.json", lambda c: c.update(ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest()))
    found = _check(fetched, renderer)
    assert found.shared == 1
    assert found.problems == ["1 token 13-grams outside the stoplist shared with the Teacher texts and the long sample"]


def test_check_finds_a_reserved_row_among_the_documents(fetched, renderer):
    root = fetched[0]
    cal = json.loads((root / "calibration.json").read_text())
    reserved = next(r for r in cal["overlap"]["stoplist"]["reference"] if r.startswith("data/claudecode/"))
    lines = [json.loads(line) for line in (root / "documents.jsonl").read_text().splitlines()]
    doc = next(d for d in lines if d["dataset"] == "open-swe-traces")
    doc["row"] = reserved
    (root / "documents.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    assert _check(fetched, renderer).problems == [f"document {doc['index']} is the reference session {reserved}"]


@pytest.mark.parametrize(
    "change",
    [
        lambda c: c["overlap"]["stoplist"].update(min_docs=2),
        lambda c: c["overlap"]["stoplist"].update(grams_sha256="0" * 64),
        lambda c: c["overlap"]["stoplist"]["reference"].reverse(),
    ],
)
def test_check_finds_a_changed_stoplist(fetched, renderer, change):
    _edit(fetched[0] / "calibration.json", change)
    assert any("the stoplist rebuilt" in p for p in _check(fetched, renderer).problems)


def test_check_finds_an_exempt_share_over_the_bound(fetched, renderer):
    _edit(fetched[0] / "calibration.json", lambda c: c["overlap"]["stoplist"].update(max_exempt_share=0.001))
    assert [p for p in _check(fetched, renderer).problems if "the stoplist exempts" in p]


@pytest.mark.parametrize("damage", ["remove", "change"])
@pytest.mark.parametrize("path", ["data/opencode/a.parquet", "data/claudecode/b.parquet"])
def test_check_names_a_missing_or_changed_cached_file_and_never_downloads(fetched, renderer, damage, path):
    cached = next((fetched[0] / "sources").glob(f"*/*/{path}"))
    if damage == "remove":
        cached.unlink()
    else:
        cached.write_bytes(cached.read_bytes()[:-1] + b"!")
    problems = _check(fetched, renderer).problems
    assert problems and str(cached) in problems[-1] and "run profile fetch" in problems[-1]
    assert cached.exists() == (damage == "change")  # the file stays as it was: no download
    if damage == "change":
        assert cached.read_bytes().endswith(b"!")


def test_check_refuses_a_long_sample_of_another_sha256(fetched, renderer):
    long_ids = fetched[2]
    _edit(long_ids, lambda d: d["segments"][0]["ids"].pop())
    problems = _check(fetched, renderer).problems
    assert "the Teacher texts" in problems[0] and "long.ids.json" in problems[-1]


# DeepSeek's path


DEEPSEEK_KEYS = [
    "name", "seed", "sources_sha256", "ids_sha256", "tokenizer_sha256", "tokenizers_version", "commit", "dirty",
    "tokens", "limits", "categories", "languages", "datasets", "overlap",
]  # fmt: skip


def _deepseek_tokenizer(path):
    """test_calibration's `tok`: one id per byte, BOS 0 and EOS 1, the control strings as added tokens."""
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    backend = tokenizers.Tokenizer(models.BPE(vocab={c: i for i, c in enumerate([BOS, EOS, *alphabet])}, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    backend.decoder = decoders.ByteLevel()
    backend.add_special_tokens(CONTROLS)
    backend.save(str(path))
    return tokenizer.load(path)


def test_a_deepseek_fetch_keeps_its_keys_rule_and_drops(tmp_path, qwen):
    write, teacher, _ = qwen
    doc = json.loads(write().read_text())
    for key in ("model", "stoplist"):
        doc.pop(key)
    doc["categories"].pop(sources.CODING_SESSION)
    doc["datasets"] = [d for d in doc["datasets"] if d["category"] != sources.CODING_SESSION]
    deepseek = render.Renderer(_deepseek_tokenizer(tmp_path / "tokenizer.json"), stand_in_encode)
    cal = sample.fetch(_write(tmp_path, doc, "deepseek.json"), tmp_path / "d", deepseek, teacher).calibration
    assert list(cal) == DEEPSEEK_KEYS
    assert list(cal["overlap"]) == ["method", "teacher", "dropped"]
    assert cal["overlap"]["method"] == "token 13-grams vs the 5 Teacher texts, tokenized raw"
    for ds in cal["datasets"].values():
        assert list(ds["drops"]) == ["filter", "special token", "no line boundary", "duplicate", "overlap"]
        assert "max_tokens" not in ds
    assert not (tmp_path / "d/sources/org/swe").exists()  # no stoplist file


def test_cli_trace_build_compare_and_all_refuse_a_qwen_set(tmp_path, capsys):
    root = tmp_path / "set"
    root.mkdir()
    (root / "calibration.json").write_text(json.dumps({"model": "qwen4"}))
    for argv in (
        ["profile", "trace", "--calibration", str(root)],
        ["profile", "build", "--calibration", str(root)],
        ["profile", "compare", "--calibration", str(root)],
        ["profile", "all", "--calibration", str(root)],
    ):
        assert cli.main(argv) == 1, argv
        err = capsys.readouterr().err
        assert "qwen4" in err and "DeepSeek's only" in err, argv


def test_cli_all_refuses_a_qwen_sources_file(tmp_path, capsys):
    sources_file = _write(tmp_path, _qwen_doc(tmp_path))
    argv = ["profile", "all", "--calibration", str(tmp_path / "none"), "--sources", str(sources_file)]
    assert cli.main(argv) == 1
    assert "qwen4" in capsys.readouterr().err


# the real sources file and the built set


def test_real_qwen_sources_file_pins_deepseeks_six_and_the_coding_sessions():
    src, deepseek = sources.load(sources.COMMITTED_QWEN4), sources.load()
    assert (src.model, src.name, src.seed) == ("qwen4", "ttiom-calibration-qwen4-1", "ttiom-calibration-1")
    assert src.datasets[:6] == deepseek.datasets
    assert src.limits == deepseek.limits | {"total_tokens": [2_110_000, 2_210_000]}
    assert src.categories == deepseek.categories | {sources.CODING_SESSION: 360_000}
    (swe,) = src.datasets[6:]
    assert (swe.key, swe.category, swe.repo, swe.license) == (
        "open-swe-traces", sources.CODING_SESSION, "nvidia/Open-SWE-Traces", ("CC-BY",)
    )  # fmt: skip
    assert (swe.target, swe.stop_gap, swe.max_tokens, swe.thinking_mode) == (360_000, 3_600, 32_768, "thinking")
    assert swe.revision == "4fa4c2ae9afc6b397bc50391d43450c79993c138"
    assert (swe.filters["resolved"], swe.filters["licenses"]) == (1, FILTERS["licenses"])
    (f,) = swe.files
    assert f.path == "data/claudecode/qwen38_flash_next/swe-rebench-v2/train-00000-of-00008.parquet"
    assert (f.size, f.sha256) == (388_601_580, "4ed33fa8fda30871d1482b9cb0b779cf3d2a49be11e7092f4452978cfdb2d978")
    assert f.url == sources.hub_url(swe.repo, swe.revision, f.path)
    sl = src.stoplist
    assert (sl.rows, sl.min_docs, sl.max_tokens, sl.max_exempt_share) == (200, 3, 32_768, 0.05)
    pin = {"repo": sl.file.repo, "revision": sl.revision, "path": sl.file.path, "size": sl.file.size}
    overlap.check_pin(pin | {"sha256": sl.file.sha256}, json.loads(sessions.MANIFEST.read_text()))


def _built(name):
    from ttiom import paths

    root = paths.data_dir() / name
    if not (root / "calibration.json").is_file():
        pytest.skip(f"{root} not built")
    return root


@pytest.mark.needs("TTIOM_DATA_DIR", "TTIOM_QWEN4_CHECKPOINT_DIR")
def test_the_built_qwen_set_matches_its_ids_and_the_production_renderer():
    # the fast default part of the long check below (~0.3 s): the set's ids, its pins and the production renderer's
    # provenance; a changed tokenizer, checkpoint or encoder pin means the set must be rebuilt
    root = _built("calibration-qwen4")
    cal = json.loads((root / "calibration.json").read_text())
    ids = (root / "ids.u32").read_bytes()
    assert cal["model"] == "qwen4" and np.frombuffer(ids, dtype="<u4").max() < 248_320
    assert hashlib.sha256(ids).hexdigest() == cal["ids_sha256"]
    made = render_qwen.production().provenance()
    keys = ("tokenizer_sha256", "encoder_sha256")
    assert {k: made[k] for k in keys} == {k: cal[k] for k in keys}
    assert verify.set_problems(cal) == []


def _rerun(name, sources_path, scratch_name):
    """fetch into a scratch directory under $TTIOM_DATA_DIR/staging/ (hard links need the set's filesystem), its
    cache seeded with hard links from the built set's; the scratch's files and calibration.json."""
    import shutil
    import subprocess

    from ttiom import paths

    built = _built(name)
    scratch = paths.data_dir() / "staging" / scratch_name
    shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir(parents=True)
    try:
        subprocess.run(["cp", "-al", str(built / "sources"), str(scratch / "sources")], check=True)
        sample.fetch(sources_path, scratch)
        for file in ("ids.u32", "documents.jsonl"):
            assert (scratch / file).read_bytes() == (built / file).read_bytes(), file
        a, b = (json.loads((d / "calibration.json").read_text()) for d in (scratch, built))
        for cal in (a, b):
            cal.pop("commit")
            cal.pop("dirty")
        assert a == b
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


# Run: uv run --project python pytest -m long python/tests/ref/test_calibration_qwen.py -k built_qwen_set_passes.
# ~7-9 s quiet, 11-34 s under Quickcheck load, > 450 s under memory pressure (2026-12-06, REF-CALIB-QWEN-CHECK-TIMEOUT):
# the stoplist's rebuild renders 400 reference sessions of <= 32,768 ids from ~580 MB of cached parquet; RSS 2.4 GB,
# reads ~600 MB, writes nothing.
@pytest.mark.long
@pytest.mark.needs("TTIOM_DATA_DIR", "TTIOM_QWEN4_CHECKPOINT_DIR")
def test_the_built_qwen_set_passes_check():
    root = _built("calibration-qwen4")
    cal = json.loads((root / "calibration.json").read_text())
    assert cal["model"] == "qwen4" and np.fromfile(root / "ids.u32", dtype="<u4").max() < 248_320
    assert calibration.check(root).problems == []


# Run: uv run --project python pytest -m long python/tests/ref/test_calibration_qwen.py. CPU only, warm cache: Qwen
# ~27 s / peak RSS 6.3 GB, DeepSeek ~22 s / 5.8 GB (2026-12-06); writes <= 20 MB to $TTIOM_DATA_DIR/staging/ besides
# hard links.
@pytest.mark.long
@pytest.mark.needs("TTIOM_DATA_DIR", "TTIOM_QWEN4_CHECKPOINT_DIR")
def test_the_qwen_fetch_reproduces_the_built_set():
    _rerun("calibration-qwen4", sources.COMMITTED_QWEN4, "calibration-qwen4-rerun")


@pytest.mark.long
@pytest.mark.needs("TTIOM_DATA_DIR", "TTIOM_CHECKPOINT_DIR")
def test_the_deepseek_fetch_reproduces_the_built_set():
    _rerun("calibration", sources.COMMITTED, "calibration-rerun")
