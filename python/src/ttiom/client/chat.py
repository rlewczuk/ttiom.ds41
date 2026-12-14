# SPDX-License-Identifier: Apache-2.0
"""A chat on the engine: python -m ttiom.client.chat [--fake] [--thinking [--effort E]] [--system TEXT] ...

Each turn renders the history with the chat encoder of the engine's Model (ttiom.models, by ready.model), sends it
and streams the reply. A reply is kept only when it ended with stop and parses; otherwise its turn is dropped. Ctrl-C
while a reply streams cancels it; EOF, or Ctrl-C at the prompt, ends the session."""

import argparse
import sys
from collections.abc import Iterable
from typing import TextIO

from ttiom.client import Engine, EngineError, RequestError
from ttiom.models import model_data

__all__ = ["main", "run_session"]


def _stream(generation, out: TextIO, ends: tuple[str, ...]) -> bool:
    """Writes every piece as it arrives, without an end token, then a newline. Returns whether a KeyboardInterrupt
    cancelled the reply (the rest is then drained unprinted; a second one propagates)."""
    cancelled = False
    try:
        for token in generation:
            # The end piece may begin with the U+FFFD of bytes left incomplete before it (ByteCodec's flush).
            text = token.text
            for end in ends:
                text = text.removesuffix(end)
            out.write(text)
            out.flush()
    except KeyboardInterrupt:
        cancelled = True
        generation.cancel()
        for _ in generation:
            pass
    out.write("\n")
    out.flush()
    return cancelled


def run_session(
    engine: Engine,
    lines: Iterable[str],
    out: TextIO,
    *,
    thinking: bool = False,
    effort: int | str | None = None,
    system: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    err: TextIO | None = None,
) -> list[dict]:
    """One user turn per line (blank lines skipped); returns the history. Raises EngineError."""
    err = sys.stderr if err is None else err
    encoder = model_data(engine.ready_event["model"]).encoder()
    history = [] if system is None else [{"role": "system", "content": system}]
    for line in lines:
        line = line.rstrip("\r\n")
        if not line.strip():
            continue
        history.append({"role": "user", "content": line})
        prompt = encoder.prompt(history, thinking=thinking, effort=effort)
        try:
            generation = engine.generate(**prompt, temperature=temperature, max_tokens=max_tokens)
            cancelled = _stream(generation, out, encoder.ends)
        except RequestError as e:
            history.pop()
            print(e.final.get("error", {}).get("message", str(e)), file=err, flush=True)
            continue
        reason = "cancel" if cancelled else generation.final.get("finish_reason")
        if reason == "stop":
            reply = encoder.parse(generation.tokens, thinking=thinking)
            if reply is not None:
                history.append(reply)
                continue
            reason = "parse"
        history.pop()
        print(f"[reply not kept: {reason}]", file=err, flush=True)
    return history


def _prompt_lines() -> Iterable[str]:
    while True:
        try:
            yield input("> ")
        except EOFError:
            print()
            return


def _positive_int(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError(f"{value} is not ≥ 1")
    return n


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m ttiom.client.chat", description=__doc__.split("\n\n")[1])
    parser.add_argument("--model", help="portable GGUF file or shard (default: ttiom.paths.model())")
    parser.add_argument("--host-model", help="optional quantized GGUF overlay (default: $TTIOM_HOST_MODEL)")
    parser.add_argument("--engine", help="the engine binary (default: build/ttiom)")
    parser.add_argument("--fake", action="store_true", help="run the engine with --fake-backend (no device)")
    parser.add_argument("--thinking", action="store_true", help="thinking mode (default: chat)")
    parser.add_argument("--effort", help="reasoning effort, in the Model's own names (with --thinking)")
    parser.add_argument("--system", help="a system message first")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--max-tokens", type=_positive_int)
    parser.add_argument("--set", action="append", default=[], metavar="K=V", help="an engine config key (repeatable)")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.effort is not None and not args.thinking:
        parser.error("--effort needs --thinking")
    if any("=" not in s for s in args.set):
        parser.error("--set takes K=V")
    engine = Engine(args.model, host_model=args.host_model, engine=args.engine, sets=args.set, fake=args.fake)
    try:
        ready = engine.wait_ready()
        try:
            encoder = model_data(ready["model"]).encoder()
        except KeyError as e:
            print(e.args[0], file=sys.stderr)
            engine.close(timeout=0)
            return 1
        if args.effort is not None:
            try:
                encoder.prompt([{"role": "user", "content": ""}], thinking=True, effort=args.effort)
            except ValueError as e:
                engine.close(timeout=0)
                parser.error(f"--effort {args.effort}: {e}")
        if sys.stdin.isatty():
            import readline  # noqa: F401 -- line editing for input()

            lines = _prompt_lines()
        else:
            lines = sys.stdin
        try:
            run_session(
                engine,
                lines,
                sys.stdout,
                thinking=args.thinking,
                effort=args.effort,
                system=args.system,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
            )
        except KeyboardInterrupt:  # at the prompt, or a second one while a cancelled reply drains
            print(file=sys.stderr)
    except EngineError as e:
        print(e, file=sys.stderr)
        engine.close(timeout=0)
        return 1
    except BaseException:
        engine.close(timeout=0)
        raise
    return 0 if engine.close() == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
