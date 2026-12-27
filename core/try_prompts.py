"""
core/try_prompts.py

Asks Hestia every request in a file and writes the answers to a log: ``python main.py --try prompts.txt``.

Piping a file into the terminal works too, but PowerShell then writes the log in its own encoding, breaks long lines and
mixes in error text, and a run that is stopped has to start from the beginning. Here each answer is written as soon as
it is there, with the time it took, who answered and any error; a stopped run goes on where it was.
"""
from __future__ import annotations

import logging
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

_HEAD = re.compile(r"^### (\d+)\. (.*)$", re.M)


class _Collect(logging.Handler):
    """Keeps warnings and errors while one request runs."""

    def __init__(self) -> None:
        """Start empty."""
        super().__init__(logging.WARNING)
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        """Keep one record, with the last line of its traceback.

        Args:
            record (logging.LogRecord): The line of the log.
        """
        try:
            text = f"{record.levelname} {record.name}: {' '.join(record.getMessage().split())[:300]}"
            if record.exc_info and record.exc_info[1] is not None:
                text += f" [{type(record.exc_info[1]).__name__}: {str(record.exc_info[1])[:200]}]"
            self.lines.append(text)
        except Exception:
            self.handleError(record)


def prompts(path: Path) -> list[str]:
    """The requests in a file, one a line. Empty lines and lines starting with # are left out.

    Args:
        path (Path): The file.

    Returns:
        list[str]: The requests.
    """
    raw = path.read_bytes()
    text = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8-sig", "replace")
    return [t for t in (line.strip() for line in text.splitlines()) if t and not t.startswith("#")]


def already(log: Path, wanted: list[str]) -> int:
    """How many requests from the start of the list the log holds, in the same order.

    Args:
        log (Path): The file with the results.
        wanted (list[str]): The requests.

    Returns:
        int: How many to skip; 0 when the log belongs to another list.
    """
    if not log.exists():
        return 0
    done = [m[2] for m in _HEAD.finditer(log.read_text(encoding="utf-8", errors="replace"))]
    return len(done) if done and done == wanted[:len(done)] else 0


def run(hestia: Any, source: Path, log: Path, again: bool = False, say: Callable[[str], Any] = print, clock: Callable[[], float] = time.perf_counter) -> dict:
    """Ask every request and write the log.

    Args:
        hestia (Any): The assistant; ``process_text`` answers a request.
        source (Path): The requests.
        log (Path): The file with the results.
        again (bool): Start from the beginning even if the log holds a part. Defaults to ``False``.
        say (Callable[[str], Any]): Shows the progress. Defaults to ``print``.
        clock (Callable[[], float]): Seconds; for tests.

    Returns:
        dict: ``asked``, ``skipped``, ``errors``, ``slow`` and ``stopped``.
    """
    wanted = prompts(source)
    skip = 0 if again else already(log, wanted)
    if skip >= len(wanted):
        skip = 0                                                       # a finished run: begin a new one
    if not skip:
        log.write_text(f"Hestia, {len(wanted)} requests from {source.name}, started {datetime.now():%Y-%m-%d %H:%M}\n\n", encoding="utf-8")
    seen: _Collect = _Collect()
    logging.getLogger().addHandler(seen)
    took: list[float] = []
    failed = 0
    stopped = False
    say(f"{len(wanted) - skip} requests" + (f", going on after number {skip}" if skip else "") + f". The answers go to {log}. Ctrl+C stops; the same command goes on later.")
    try:
        for n, q in enumerate(wanted[skip:], skip + 1):
            seen.lines.clear()
            began = clock()
            try:
                answer = str(hestia.process_text(q))
            except KeyboardInterrupt:
                stopped = True
                break
            except Exception as exc:
                answer = f"(no answer: {type(exc).__name__}: {exc})"
                seen.lines.append(f"ERROR {type(exc).__name__}: {exc}")
            seconds = clock() - began
            took.append(seconds)
            trace: Optional[dict] = getattr(getattr(hestia, "_trace_local", None), "trace", None)
            who = f"{trace.get('module', '?')} / {trace.get('intent', '?')} / {trace.get('source', '?')}" if isinstance(trace, dict) else "?"
            errors = [x for x in seen.lines if x.startswith(("ERROR", "CRITICAL"))]
            failed += bool(errors)
            with log.open("a", encoding="utf-8") as fh:
                fh.write(f"### {n}. {q}\n[{seconds:.1f} s, {who}]\n{answer.strip()}\n" + "".join(f"! {x}\n" for x in seen.lines[:12]) + "\n")
            say(f"{n}/{len(wanted)} {seconds:5.1f} s  {q[:70]}" + ("  (error, see the log)" if errors else ""))
    except KeyboardInterrupt:
        stopped = True
    finally:
        logging.getLogger().removeHandler(seen)
    slow = sum(t > 15 for t in took)
    middle = sorted(took)[len(took) // 2] if took else 0.0
    with log.open("a", encoding="utf-8") as fh:
        fh.write(f"\nAsked {len(took)}{' (stopped)' if stopped else ''}. Half were answered within {middle:.1f} s; {slow} took longer than 15 s; {failed} logged an error.\n\n")
    say(f"{'Stopped' if stopped else 'Finished'}: {len(took)} answered, {failed} with an error in the log. {log}")
    return {"asked": len(took), "skipped": skip, "errors": failed, "slow": slow, "stopped": stopped}
