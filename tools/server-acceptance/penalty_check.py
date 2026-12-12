# SPDX-License-Identifier: Apache-2.0
"""Presence and frequency penalties through ttiom-server, on both endpoints (007-QWEN4-35B/QWEN-RUNS/SERVING spec
§ Penalties).

    penalty_check.py [--fake] [--set KEY=VALUE]...

One run with `reproducible=true` (greedy, seed 0) and `log.traffic` `all`. Per endpoint (`chat`: Chat Completions,
`responses`: Responses), in chat mode, `temperature` 0, `top_p` 1 and `max_tokens` 128, both penalties explicit:
the story prompt at (frequency, presence) (0, 0) twice, (2, 0) and (0, 2); when it fails `precondition`
(only then), the repetition prompt at (0, 0) twice and (2, 0) for those and `repeat` (presence keeps the story).
R = completion ids − distinct completion ids, from the engine's `token` events of the Request. Then two Requests
with no sampling fields (chat and thinking mode, `max_tokens` 16), whose `generate` lines must carry docs/SERVER.md
§ Generation's sampling table for the served name. Checks per endpoint:

- `precondition`: R(0, 0) ≥ 16 (else the prompt is changed, not the check; the fake always takes the fallback);
- `frequency`: R(frequency 2) < R(0, 0); `presence`: the ids at presence 2 differ from those at (0, 0), and
  R(presence 2) ≤ R(0, 0); `repeat`: the (0, 0) Request twice gives identical ids;
- `generate-fields`: a nonzero penalty is in the `generate` line, a zero one absent;
- `defaults`: the no-sampling Requests' `generate` lines hold the table's temperature, top_p, top_k and
  presence_penalty (absent where the table says `–`);

and once: `no-warnings`: no `penalties_ignored` in the server log, no `sampling_overridden` for the repetition
Requests. With `--fake` the content checks (`precondition`, `frequency`, `presence`, `repeat`) are `SKIP (fake)`.
Uses only urllib (its pure helpers are tested in python/tests/test_server_acceptance.py).
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from dataclasses import dataclass, field
from typing import Any

import serverrun
from serverrun import Report, Run

# the first prompt for every content check; on Qwen presence 2 left REPETITION_PROMPT's greedy ids unchanged (every
# token is present after the first copy, the margins stay above 2 nats), so presence needs free text
STORY_PROMPT = "Write a short paragraph about a cat who lives in a lighthouse."
# the fallback for precondition, frequency and repeat when the story prompt fails precondition
REPETITION_PROMPT = "Repeat the sentence 'The cat sat on the mat.' twenty times, one per line, and nothing else."
DEFAULTS_PROMPT = "Name a prime number."
MIN_REPEATS = 16
MAX_TOKENS = 128
DEFAULTS_MAX_TOKENS = 16
PATHS = {"chat": "/v1/chat/completions", "responses": "/v1/responses"}
SAMPLING_FIELDS = ("temperature", "top_p", "top_k", "presence_penalty")


# -- pure helpers on the server log ------------------------------------------------------------------------------
def completion_ids(lines: list[dict[str, Any]], engine_id: str) -> list[int]:
    """The ids the engine generated for a request: its `token` events (`engine_traffic` `out`), in order."""
    return [e["token"] for e in serverrun.engine_events(lines, engine_id, "out") if e.get("type") == "token"]


def repeats(ids: list[int]) -> int:
    """R: the ids that repeat an earlier one (len − distinct)."""
    return len(ids) - len(set(ids))


def penalty_fields_ok(generate: dict[str, Any], frequency: float, presence: float) -> bool:
    """A nonzero penalty is sent with its value, a zero one not at all."""
    return all(
        (generate.get(key) == value) if value else key not in generate
        for key, value in (("frequency_penalty", frequency), ("presence_penalty", presence))
    )


def defaults_diff(generate: dict[str, Any], want: dict[str, float | None]) -> list[str]:
    """The sampling fields of a `generate` line that differ from the table's (None: the field absent)."""
    out = []
    for key in SAMPLING_FIELDS:
        value = want.get(key)
        have = generate.get(key)
        if (value is None and key in generate) or (value is not None and (have is None or abs(have - value) > 1e-6)):
            out.append(f"{key} {have if key in generate else 'absent'} (table {'–' if value is None else value})")
    return out


def overridden_ids(lines: list[dict[str, Any]]) -> set[str]:
    """The engine ids the engine's `sampling_overridden` warnings name (`engine_traffic` `err`)."""
    out = set()
    for line in lines:
        if line.get("type") == "engine_traffic" and line.get("dir") == "err" and "sampling_overridden" in line["line"]:
            try:
                event = json.loads(line["line"])
            except ValueError:
                continue
            out.add(str(event.get("message", "")).split(":", 1)[0])
    return out


# -- the run -------------------------------------------------------------------------------------------------------
@dataclass
class Sent:
    label: str
    engine_id: str | None
    frequency: float = 0
    presence: float = 0
    ids: list[int] = field(default_factory=list)


def post(run: Run, path: str, body: dict[str, Any], timeout: float = 900) -> dict[str, Any]:
    req = urllib.request.Request(
        run.http_base + path,
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {run.api_key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def request_body(api: str, served: str, prompt: str, mode: str, max_tokens: int, sampling: dict[str, Any]) -> dict:
    if api == "chat":
        body: dict[str, Any] = {"model": served, "messages": [{"role": "user", "content": prompt}]}
        body["thinking"] = {"type": "disabled" if mode == "chat" else "enabled"}
        body["max_tokens"] = max_tokens
    else:
        body = {"model": served, "input": prompt, "max_output_tokens": max_tokens}
        body["reasoning"] = {"effort": "none" if mode == "chat" else "high"}
    return body | sampling


def use_repetition_prompt(fake: bool, story_base_repeats: int) -> bool:
    """The repetition prompt replaces the story prompt only when the story misses the precondition (R(0, 0) <
    MIN_REPEATS, the prompt is changed, not the check), or under --fake. A failing `frequency` is not retried."""
    return fake or story_base_repeats < MIN_REPEATS


def send(run: Run, api: str, label: str, body: dict[str, Any]) -> Sent:
    before = len(run.access_lines())
    post(run, PATHS[api], body)
    eid = run.engine_id_after(before, PATHS[api])
    sent = Sent(label, eid, body.get("frequency_penalty", 0), body.get("presence_penalty", 0))
    sent.ids = completion_ids(run.log_lines(), eid) if eid else []
    run.say(f"penalty_check: {api} {label}: engine id {eid}, {len(sent.ids)} ids, R {repeats(sent.ids)}")
    return sent


def check_endpoint(run: Run, report: Report, api: str, served: str, table: dict[str, Any]) -> dict[str, Any]:
    def content(name: str, ok: bool, detail: str) -> None:
        if run.fake:
            report.skip_fake(f"{api}/{name}", detail)
        else:
            report.check(f"{api}/{name}", ok, detail)

    greedy = {"temperature": 0, "top_p": 1}

    def series(prompt: str, name: str, settings: tuple[tuple[str, float, float], ...]) -> dict[str, Sent]:
        body = request_body(api, served, prompt, "chat", MAX_TOKENS, greedy)
        return {
            label: send(run, api, f"{name} {label}", body | {"frequency_penalty": f, "presence_penalty": p})
            for label, f, p in settings
        }

    story = series(
        STORY_PROMPT, "story", (("base", 0, 0), ("base-again", 0, 0), ("frequency", 2, 0), ("presence", 0, 2))
    )
    rs = {k: repeats(s.ids) for k, s in story.items()}
    sent, prompts = story, {"precondition": "story", "frequency": "story", "repeat": "story", "presence": "story"}
    if use_repetition_prompt(run.fake, rs["base"]):
        rep = series(REPETITION_PROMPT, "repetition", (("base", 0, 0), ("base-again", 0, 0), ("frequency", 2, 0)))
        sent = rep | {"presence": story["presence"]}
        prompts |= {"precondition": "repetition", "frequency": "repetition", "repeat": "repetition"}
    r = {k: repeats(s.ids) for k, s in sent.items()}
    content(
        "precondition",
        r["base"] >= MIN_REPEATS,
        f"{prompts['precondition']}: R(0, 0) {r['base']} of {len(sent['base'].ids)} ids",
    )
    content(
        "frequency",
        r["frequency"] < r["base"],
        f"{prompts['frequency']}: R(frequency 2) {r['frequency']}, R(0, 0) {r['base']}",
    )
    differ = story["presence"].ids != story["base"].ids
    content(
        "presence",
        differ and rs["presence"] <= rs["base"],
        f"story: ids differ: {differ}; R(presence 2) {rs['presence']}, R(0, 0) {rs['base']}",
    )
    content(
        "repeat",
        sent["base"].ids == sent["base-again"].ids and bool(sent["base"].ids),
        f"{prompts['repeat']}: {len(sent['base'].ids)} ids",
    )
    every = list(story.values()) + [s for k, s in sent.items() if s not in story.values()]
    lines = run.log_lines()
    bad = []
    for s in every:
        gen = serverrun.generate_line(lines, s.engine_id) if s.engine_id else None
        if gen is None or not penalty_fields_ok(gen, s.frequency, s.presence):
            fields = {k: gen.get(k) for k in ("frequency_penalty", "presence_penalty") if k in gen} if gen else None
            bad.append(f"{s.label}: {fields}")
    report.check(f"{api}/generate-fields", not bad, "; ".join(bad) or "as sent")
    diffs = []
    for mode in ("chat", "thinking"):
        s = send(
            run, api, f"defaults-{mode}", request_body(api, served, DEFAULTS_PROMPT, mode, DEFAULTS_MAX_TOKENS, {})
        )
        gen = serverrun.generate_line(run.log_lines(), s.engine_id) if s.engine_id else None
        d = defaults_diff(gen, table[mode]) if gen else ["no generate line"]
        diffs += [f"{mode}: {x}" for x in d]
    report.check(f"{api}/defaults", not diffs, "; ".join(diffs) or f"{served}: {json.dumps(table)}")
    return {
        "prompts": prompts,
        "repeats": {s.label: repeats(s.ids) for s in every},
        "ids": {s.label: len(s.ids) for s in every},
        "engine_ids": [s.engine_id for s in every],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fake", action="store_true")
    serverrun.add_run_args(parser)
    args = parser.parse_args()
    run = Run(
        "penalty-fake" if args.fake else "penalty",
        extra={"log.traffic": "all"},
        budget_s=1800,
        fake=args.fake,
        fake_keys={"step_ms": 20, "eos_after": -1},
        engine_set=args.engine_set + ["reproducible=true"],
    )

    def body(run: Run, report: Report) -> None:
        served = run.served_model()
        table = serverrun.sampling_table()[served]
        run.say(f"penalty_check: model {served}, sampling table {json.dumps(table)}")
        numbers = {api: check_endpoint(run, report, api, served, table) for api in PATHS}
        run.say(f"penalty_check: {json.dumps(numbers)}")
        (run.dir / "penalties.json").write_text(json.dumps(numbers, indent=2) + "\n")
        lines = run.log_lines()
        ignored = sum("penalties_ignored" in json.dumps(line) for line in lines)
        repetition = {e for n in numbers.values() for e in n["engine_ids"] if e}
        overridden = sorted(overridden_ids(lines) & repetition)
        report.check(
            "no-warnings",
            not ignored and not overridden,
            f"penalties_ignored lines {ignored}; sampling_overridden for repetition Requests {overridden}",
        )

    return serverrun.run_script(run, body)


if __name__ == "__main__":
    sys.exit(main())
