"""
modules/tethys/hands/check.py

Tries Hestia's hands on this computer, step by step, and says what works: ``python -m modules.tethys.hands.check``. It opens the calculator and
types a sum; it saves, sends and deletes nothing. Add ``--model`` to try the language model that works out steps as well.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Callable

from modules.tethys.hands.drive import Run
from modules.tethys.hands.rules import View


def _shown(view: View) -> str:
    """Everything a window says, for looking up a result.

    Args:
        view (View): The window.

    Returns:
        str: Names and contents without separators in numbers.
    """
    return " ".join(i.name + " " + i.value for i in view.items).replace(",", "").replace("\u202f", "").replace("\u200e", "")


def main() -> int:
    """Run the checks.

    Returns:
        int: 0 when all went well.
    """
    ap = argparse.ArgumentParser(description="Tries Hestia's hands on this computer")
    ap.add_argument("--model", action="store_true", help="also let the language model work out a small job")
    args = ap.parse_args()
    bad: list[str] = []
    held: dict[str, Any] = {}

    def check(name: str, fn: Callable[[], str]) -> None:
        """Run one check and print how it went.

        Args:
            name (str): What is tried.
            fn (Callable[[], str]): Does it, and gives a remark; raises when it fails.
        """
        try:
            print(f"  ok      {name}: {fn()}")
        except Exception as exc:
            bad.append(name)
            print(f"  FAILED  {name}: {type(exc).__name__}: {exc}")

    def connect() -> str:
        """Connect to the desktop.

        Returns:
            str: What it found.
        """
        from modules.tethys.hands_skills import hands
        held["h"] = hands()
        way = getattr(held["h"], "way", "")
        return type(held["h"]).__module__.rsplit(".", 1)[-1] + (f", reading through {way}" if way else "")

    def see() -> str:
        """Read the window in front.

        Returns:
            str: Its title and how much is in it.
        """
        t = time.perf_counter()
        v = held["h"].read(None)
        return f"\"{v.title[:50]}\" with {len(v.items)} named things in {(time.perf_counter() - t) * 1000:.0f} ms"

    def second() -> str:
        """Read the same window the other way Windows offers.

        Returns:
            str: How both compare.
        """
        h = held["h"]
        if not hasattr(h, "shell"):
            return "only Windows has one"
        v = h.read(h.window("calculator"))
        t = time.perf_counter()
        rows = h.shell.rows(v.id)
        t2 = time.perf_counter()
        h.shell.rows(v.id)
        names = {r[1] for r in rows}
        assert any(i.name in names for i in v.items if i.kind == "button"), "PowerShell sees none of the same buttons"
        return f"PowerShell sees {len(rows)} things, {(t2 - t):.1f} s the first time and {(time.perf_counter() - t2):.1f} s after that"

    def mouse() -> str:
        """Move the mouse a little and back.

        Returns:
            str: Where it is.
        """
        h = held["h"]
        x, y = h.pointer()
        h.move(x + 30, y + 20)
        time.sleep(0.05)
        now = h.pointer()
        h.move(x, y)
        assert abs(now[0] - x - 30) <= 1 and abs(now[1] - y - 20) <= 1 or now != (x, y), f"it stayed at {now}"
        return f"it follows, at {x}, {y}"

    def calc() -> str:
        """Open the calculator and type a sum.

        Returns:
            str: The result it shows.
        """
        r = Run(held["h"], "open calculator, press esc, type 12*30 and press enter").go()
        assert r.state == "done", r.say
        time.sleep(0.7)
        text = _shown(held["h"].read(held["h"].window("calculator")))
        if "360" not in text:                                       # once more, now that it surely is open: was it only too early?
            Run(held["h"], "switch to calculator, press esc, type 12*30 and press enter").go()
            time.sleep(0.7)
            again = _shown(held["h"].read(held["h"].window("calculator")))
            assert "360" not in again, "the first time it typed too early; the second time it worked"
            raise AssertionError(f"typing doesn't arrive, also the second time. It shows: {again[-160:]}")
        return "12*30 shows 360"

    def buttons() -> str:
        """Click a button by its name.

        Returns:
            str: What was clicked.
        """
        h = held["h"]
        v = h.read(h.window("calculator"))
        for name in ("Seven", "7"):
            if any(i.name == name and i.kind == "button" for i in v.items):
                r = Run(h, f"switch to calculator, click {name}").go()
                assert r.state == "done", r.say
                time.sleep(0.4)
                assert "7" in _shown(h.read(h.window("calculator")))
                return f"clicked \"{name}\""
        raise AssertionError("no button for seven; names seen: " + ", ".join(i.name for i in v.items if i.kind == "button")[:300])

    def esc() -> str:
        """Stop a run with Esc.

        Returns:
            str: How it ended.
        """
        print("          >>> Now you: press Esc twice, quickly. You have 15 seconds. <<<")
        r = Run(held["h"], "", steps=[], seconds=16)
        import threading
        over = threading.Event()
        threading.Thread(target=r._watch, args=(over,), daemon=True).start()
        r.stop.wait(15)
        over.set()
        assert r.stop.is_set(), f"I saw {r.presses} press{'' if r.presses == 1 else 'es'} of Esc, and no two within a second and a half"
        return "seen"

    def notice() -> str:
        """Show the notice.

        Returns:
            str: What to look for.
        """
        from modules.tethys.hands.banner import Banner
        b = Banner()
        b.say("this is the notice")
        time.sleep(2.5)
        alive = b._p is not None and b._p.poll() is None
        b.close()
        assert alive, "it closed by itself; is tkinter installed?"
        return "it was above the taskbar for two seconds"

    def model() -> str:
        """Let the language model add two numbers.

        Returns:
            str: What it did.
        """
        import yaml
        from core.llm import HestiaLLM
        from modules.tethys import TethysEngine
        from modules.tethys.hands_skills import brain
        cfg = yaml.safe_load(Path("config/laptop_config.yaml").read_text(encoding="utf-8")) or {}
        o = cfg.get("ollama") or {}
        te = TethysEngine(config=cfg.get("tethys"), llm=HestiaLLM(o.get("host", "127.0.0.1"), int(o.get("port", 11434)), o.get("model", "mistral")))
        t = time.perf_counter()
        run = Run(held["h"], "open calculator and find the total of 45 and 55", brain(te), share=True)
        r = run.go()
        if r.state != "done" and "language model" in r.say:
            import requests
            got = requests.post(f"http://{te.llm.host}:{te.llm.port}/api/generate", json={"model": te.llm.model, "prompt": "Say hi", "stream": False}, timeout=120)
            raise AssertionError(f"{te.llm.model} doesn't run. Ollama says: {got.text[:400]}" if not got.ok else f"{te.llm.model} answers a short question but not this longer one")
        assert r.state == "done", r.say + f". Its steps: {'; '.join(map(str, r.steps))}. The model wrote: {run.wrote or 'nothing strange'}"
        assert "100" in _shown(held["h"].read(held["h"].window("calculator"))), f"100 isn't on the calculator. Its steps: {'; '.join(map(str, r.steps))}"
        return f"{r.say} ({len(r.steps)} steps, {time.perf_counter() - t:.0f} s)"

    print("Hestia's hands on this computer. Keep your hands off the mouse.")
    check("connect", connect)
    if "h" in held:
        for name, fn in (("move the mouse", mouse), ("open and type", calc), ("read a window", see), ("the second way of reading", second), ("click by name", buttons), ("the notice", notice), *([("work out steps", model)] if args.model else []), ("Esc twice", esc)):
            check(name, fn)
    print("Everything works." if not bad else f"Not working: {', '.join(bad)}. Send me these lines to get it fixed.")
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
