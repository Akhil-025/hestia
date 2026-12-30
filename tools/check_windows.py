"""Try Tethys's Windows operations on this laptop and write down what happened.

    python -m tools.check_windows            looks only: every question that needs no details and no administrator rights
    python -m tools.check_windows --admin    also the questions that make Windows ask for permission, one prompt each
    python -m tools.check_windows --change   also seven small changes of your own settings; each is checked, undone and checked again

The report goes to data/tethys/reports. Nothing leaves the laptop.
"""
from __future__ import annotations

import argparse
import re
import sys
import tempfile
import time
from pathlib import Path

from modules.tethys import readback
from modules.tethys.catalog import CATALOG, READ
from modules.tethys.engine import TethysEngine
from modules.tethys.runner import PowerShellRunner, RunnerError, on_windows
from modules.tethys.store import TethysStore


def looks(runner, admin: bool) -> list[tuple[str, str, str]]:
    """Ask every question that needs no details.

    Args:
        runner (Any): Runs the PowerShell.
        admin (bool): Whether to include those that need administrator rights.

    Returns:
        list[tuple[str, str, str]]: Operation, ``ok`` or ``failed``, and the error.
    """
    out = []
    for o in CATALOG.values():
        if o.risk != READ or "$P." in o.script or o.admin and not admin:
            continue
        try:
            r = runner.run(o.script, {}, admin=o.admin, timeout=max(o.timeout, 180))
            out.append((o.id, "ok" if r["ok"] else "failed", r["error"]))
        except RunnerError as exc:
            out.append((o.id, "failed", str(exc)))
        print(f"{out[-1][1]:7} {o.id} {out[-1][2][:100]}", flush=True)
    return out


def changes(runner) -> list[tuple[str, str, str]]:
    """Make small changes, see them, undo them and see that too.

    Args:
        runner (Any): Runs the PowerShell.

    Returns:
        list[tuple[str, str, str]]: The request, ``ok`` or ``failed``, and what was said.
    """
    out = []
    with tempfile.TemporaryDirectory(prefix="hestia-check-") as tmp:
        t = TethysEngine(store=TethysStore(str(Path(tmp) / "check.db")), runner=runner)
        place = Path(tmp) / "made by the check"
        for said in ("enable clipboard history", "disable clipboard history", "show file extensions", "enable transparency effects", "set environment variable HESTIA_CHECK to 1", f"create folder {place}", "when the lid closes do nothing when plugged in"):
            reply = t.handle("change", {"raw_query": said}, {})
            if not reply.get("needs_confirmation"):
                out.append((said, "failed", reply["response"][:200]))
            else:
                done = t.handle("change", {**reply["confirm_entities"], "_confirmed": True}, {})
                back = t.handle("undo", {"raw_query": "undo the last laptop change"}, {})
                undone = t.handle("undo", {**back.get("confirm_entities", {}), "_confirmed": True}, {}) if back.get("needs_confirmation") else back
                good = "Done and checked" in done["response"] and "Undone and checked" in undone["response"]
                out.append((said, "ok" if good else "failed", "" if good else f"{done['response']} | {undone['response']}"[:400]))
            print(f"{out[-1][1]:7} {said} {out[-1][2][:160]}", flush=True)
    return out


def main(argv=None) -> int:
    """Run the check.

    Args:
        argv (Optional[list[str]]): Arguments; those of the command line when omitted. Optional.

    Returns:
        int: 0 when everything worked.
    """
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--admin", action="store_true")
    p.add_argument("--change", action="store_true")
    a = p.parse_args(argv)
    if not on_windows():
        print("This check only makes sense on Windows.")
        return 2
    runner = PowerShellRunner()
    rows = looks(runner, a.admin) + (changes(runner) if a.change else [])
    bad = [r for r in rows if r[1] != "ok"]
    path = Path("data/tethys/reports") / f"windows-check-{time.strftime('%Y%m%d-%H%M%S')}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    gaps = re.compile(r"[|\s]+")
    text = [f"# Windows check, {time.strftime('%d %b %Y %H:%M')}", "", f"{len(rows) - len(bad)} of {len(rows)} worked.", "", f"The catalogue: {readback.summary()}", ""] + [f"- {s}: {n}" + (f". {gaps.sub(' ', e)}" if e else "") for n, s, e in sorted(rows, key=lambda r: r[1])]
    path.write_text("\n".join(text) + "\n", encoding="utf-8")
    print(f"\n{len(rows) - len(bad)} of {len(rows)} worked. The report is {path.resolve()}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
