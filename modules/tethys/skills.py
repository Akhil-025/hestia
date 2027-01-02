"""
modules/tethys/skills.py

Tethys's deeper care of the laptop: a diagnosis that runs many read-only checks and connects what they say, and a
forecast of when a drive will be full. Neither changes anything; every fix it names is a request you can make next,
which is then shown and confirmed as always.
"""
from __future__ import annotations

import re
import shutil
import string
import time
from typing import Any, Optional

from core.skills import Skills, listed, plural

SKILLS = Skills("tethys")
_CHECKS = ("disks.volumes", "events.resources", "process.list", "startup.list", "thermal.show", "power.plans", "power.battery", "hw.problems", "events.crashes", "events.drivers", "events.services", "events.shutdown", "defender.status", "firewall.show")
#: What people call a problem, and the checks that bear on it most.
_FOCUS = {"slow|sluggish|lag|freez|hang|stutter": ("events.resources", "process.list", "startup.list", "thermal.show", "power.plans", "disks.volumes", "events.drivers"),
          "hot|heat|fan|loud|noisy": ("thermal.show", "process.list", "power.plans"), "battery|drain": ("power.battery", "power.plans", "process.list", "startup.list"),
          "crash|restart|blue|shut": ("events.shutdown", "events.crashes", "events.drivers", "thermal.show", "events.resources", "disks.volumes"), "safe|secure|virus|hack": ("defender.status", "firewall.show", "startup.list")}


def _rows(out: Any) -> list[dict]:
    """The records in an operation's output.

    Args:
        out (Any): The output.

    Returns:
        list[dict]: Its objects.
    """
    return [x for x in (out if isinstance(out, list) else [out]) if isinstance(x, dict)]


def _num(x: Any) -> float:
    """A number in some text.

    Args:
        x (Any): Such as ``"87%"``.

    Returns:
        float: The number, or 0.
    """
    m = re.search(r"-?\d+(?:\.\d+)?", str(x if x is not None else ""))
    return float(m[0]) if m else 0.0


def findings(got: dict[str, Any]) -> list[dict]:
    """What the checks mean, taken together.

    Args:
        got (dict[str, Any]): Operation -> output.

    Returns:
        list[dict]: ``weight`` (3 is urgent), ``text``, ``fix`` (a request, or empty) and ``about``, the check behind it.
    """
    out: list[dict] = []

    def add(weight: int, about: str, text: str, fix: str = "") -> None:
        """Keep a finding.

        Args:
            weight (int): How much it matters, 1 to 3.
            about (str): The check.
            text (str): In words.
            fix (str): What to say to fix it. Defaults to ``''``.
        """
        out.append({"weight": weight, "about": about, "text": text, "fix": fix})
    for v in _rows(got.get("disks.volumes")):
        size, free, drive = _num(v.get("Size")), _num(v.get("SizeRemaining")), v.get("DriveLetter")
        if size > 5e9 and free / size < 0.1:
            add(3 if free / size < 0.05 else 2, "disks.volumes", f"Drive {drive}: has only {free / 1e9:.0f} GB free of {size / 1e9:.0f}. Windows slows down and updates fail when it fills up.", "clean temporary files")
        if v.get("HealthStatus") not in (None, "Healthy", 0, "0"):
            add(3, "disks.volumes", f"Windows calls drive {drive}: {v['HealthStatus']}. Back up what matters first.", f"scan {drive}: for errors")
    res = _rows(got.get("events.resources"))
    memory = next((_num(r["memory_used"]) for r in res if "memory_used" in r), 0.0)
    commit = next((_num(r["commit_used"]) for r in res if "commit_used" in r), 0.0)
    procs = [p for p in _rows(got.get("process.list")) if p.get("ProcessName")]
    by: dict[str, float] = {}
    for p in procs:
        by[p["ProcessName"]] = by.get(p["ProcessName"], 0.0) + _num(p.get("MemoryMB"))
    heavy = sorted(by.items(), key=lambda x: -x[1])[:3]
    if memory >= 85 or commit >= 90:
        add(3 if memory >= 93 or commit >= 95 else 2, "events.resources", f"Memory is {max(memory, commit):.0f}% used" + (f"; the largest are {listed([f'{n} ({mb / 1024:.1f} GB)' for n, mb in heavy])}" if heavy else "") + ". When it runs out, Windows swaps to the disk and everything waits.", f"force close {heavy[0][0]}" if heavy and heavy[0][1] > 1500 else "")
    start = _rows(got.get("startup.list"))
    if len(start) >= 10:
        add(2 if len(start) >= 16 else 1, "startup.list", f"{len(start)} programs start with Windows, such as {listed([str(s.get('Name')) for s in start[:4]])}.", f"remove {start[0].get('Name')} from startup")
    heat = _rows(got.get("thermal.show"))
    hottest = max((_num(h["celsius"]) for h in heat if "celsius" in h), default=0.0)
    if any(h.get("throttled") is True or str(h.get("throttled")).lower() == "true" for h in heat):
        add(3, "thermal.show", "The processor is being held back" + (f" at {hottest:.0f} °C" if hottest > 60 else "") + ". Clear the air vents, use a hard surface, and check the busiest programs.", "list running processes")
    elif hottest >= 90:
        add(2, "thermal.show", f"It is running at {hottest:.0f} °C, which is hot.")
    plans = "\n".join(str(x) for x in (got.get("power.plans") or []))
    if re.search(r"Power saver\)\s*\*", plans, re.I):
        add(2, "power.plans", "The power saver plan is on, which keeps the processor slow.", "use the balanced power plan")
    for b in _rows(got.get("power.battery")):
        health = _num(b.get("health"))
        if 0 < health < 70:
            add(2 if health < 55 else 1, "power.battery", f"The battery holds {health:.0f}% of what it did when new" + (f" after {_num(b.get('cycles')):.0f} cycles" if _num(b.get("cycles")) else "") + ". Only a new battery changes that.")
    bad = _rows(got.get("hw.problems"))
    if bad:
        add(2, "hw.problems", f"{plural(len(bad), 'device')} not working: {listed([str(d.get('Name') or d.get('DeviceID')) for d in bad[:3]])}.", "check for driver updates")

    def names(op: str, key: str = "message") -> list[str]:
        """The programs named in event log entries.

        Args:
            op (str): The check.
            key (str): Where to look. Defaults to ``'message'``.

        Returns:
            list[str]: Names, most frequent first.
        """
        from collections import Counter
        c = Counter(m[1] for r in _rows(got.get(op)) if (m := re.search(r"(?:application name:|Application:|The program)\s*([\w .+-]+?\.exe)", str(r.get(key) or ""), re.I)))
        return [n for n, _ in c.most_common(3)]
    crash = _rows(got.get("events.crashes"))
    if len(crash) >= 3:
        add(2, "events.crashes", f"{len(crash)} program crashes in the last week" + (f", most often {listed(names('events.crashes'))}" if names("events.crashes") else "") + ".", "which programs have crashed")
    drv = _rows(got.get("events.drivers"))
    disk = [r for r in drv if re.search(r"\b(?:disk|volmgr)\b", str(r.get("source") or r.get("ProviderName") or ""), re.I)]
    whea = [r for r in drv if "WHEA" in str(r.get("source") or r.get("ProviderName") or "")]
    if disk:
        add(3, "events.drivers", f"Windows logged {plural(len(disk), 'disk error')} this week. Back up now, then check the disk.", "check the disk health")
    if whea:
        add(3, "events.drivers", f"{plural(len(whea), 'hardware error')} from the processor, memory or bus this week.", "show driver errors")
    if len(drv) - len(disk) - len(whea) >= 3:
        add(1, "events.drivers", f"{len(drv) - len(disk) - len(whea)} driver warnings this week.", "check for driver updates")
    off = [r for r in _rows(got.get("events.shutdown")) if int(_num(r.get("Id") or r.get("id"))) in (41, 6008)]
    if off:
        add(2, "events.shutdown", f"It went off without shutting down {plural(len(off), 'time')} in 30 days: power loss, overheating or a crash.", "explain recent blue screens")
    guard = next((r for r in _rows(got.get("defender.status")) if "AntivirusEnabled" in r), None)
    if guard and (guard.get("RealTimeProtectionEnabled") is False or str(guard.get("RealTimeProtectionEnabled")).lower() == "false"):
        add(2, "defender.status", "Microsoft Defender's live protection is off. That is fine only if another antivirus runs.", "check the windows security status")
    if [r for r in _rows(got.get("defender.status")) if r.get("ThreatName") and str(r.get("IsActive")).lower() == "true"]:
        add(3, "defender.status", "Defender reports an active threat.", "run a full virus scan")
    open_ = [str(r.get("Name")) for r in _rows(got.get("firewall.show")) if str(r.get("Enabled")).lower() in ("false", "0")]
    if open_:
        add(2, "firewall.show", f"The firewall is off for {listed(open_)} networks.", "turn on the firewall")
    if memory >= 85 and len(start) >= 10:
        add(3, "events.resources", "These two belong together: fewer programs at start-up frees the memory you are missing.")
    out.sort(key=lambda f: -f["weight"])
    return out


@SKILLS.add("tethys_diagnose", r"(?:why is|why's|what makes) (?:my |this |the )(?:laptop|pc|computer) (?:so |getting |running |always )*(?P<p>slow|sluggish|lagging|laggy|freezing|hanging|hot|overheating|loud|noisy|crashing|restarting|shutting down|draining)(?: (?:so (?:fast|much|often)|all the time|lately))?",
            r"(?:diagnose|troubleshoot|examine|give a check-?up to) (?:my |this |the )(?:laptop|pc|computer)(?P<p2>(?:'s)? (?:battery|speed|crashes|security))?", r"what(?:'s| is) wrong with (?:my |this |the )(?:laptop|pc|computer)", r"(?:give|do) (?:my |this |the )(?:laptop|pc|computer) a (?:health check|check-?up|diagnosis)")
def diagnose(te: Any, text: str, m: dict) -> tuple[str, dict]:
    """Run the read-only checks that bear on a problem and say what they mean together.

    Say, for example: "why is my laptop so slow".

    Args:
        te (Any): Tethys.
        text (str): The request.
        m (dict): ``p``, the complaint.

    Returns:
        tuple[str, dict]: Findings with the most important first, each with a request that would help.
    """
    from modules.tethys.catalog import CATALOG
    from modules.tethys.runner import RunnerError
    if not te._windows():
        raise ValueError("I can only examine a Windows laptop, and this isn't Windows")
    said = f"{m.get('p', '')} {m.get('p2', '')} {text}".lower()
    first = next((ops for rx, ops in _FOCUS.items() if re.search(rf"\b(?:{rx})", said)), ())
    todo = list(first) or list(_CHECKS)
    got, failed = {}, []
    for op in todo:
        o = CATALOG[op]
        if o.admin:                                        # a diagnosis shouldn't open a row of permission prompts
            continue
        try:
            r = te._runner.run(o.script, {}, timeout=min(o.timeout, 90))
        except RunnerError:
            failed.append(o.title)
            continue
        if r["ok"]:
            got[op] = r["output"]
        else:
            failed.append(o.title)
    if not got:
        raise ValueError("None of the checks gave an answer, so I can't say what is wrong. \"Show the recent errors\" may still work")
    measure(te)
    rows = findings(got)
    if not rows:
        lines = [f"I ran {plural(len(got), 'check')} and found nothing out of order." + (" If it only happens at times, ask me while it does." if first else "")]
    else:
        lines = [f"I ran {plural(len(got), 'check')}. " + ("Most likely behind it:" if first else "What I found, most important first:")]
        for i, f in enumerate(rows[:7], 1):
            lines.append(f"{i}. {f['text']}" + (f" Say \"{f['fix']}\"." if f["fix"] else ""))
        lines.append("I changed nothing. Each fix is shown to you before it runs.")
    if failed:
        lines.append(f"No answer from: {listed(failed[:4])}.")
    return "\n".join(lines), {"findings": rows, "checks": sorted(got)}


def measure(te: Any, usage: Optional[Any] = None) -> list[tuple[str, int, int]]:
    """Note how full each drive is, at most every six hours.

    Args:
        te (Any): Tethys.
        usage (Optional[Any]): Reads one drive; the system's own when omitted. Optional.

    Returns:
        list[tuple[str, int, int]]: Drive, free and total bytes.
    """
    read, out = usage or shutil.disk_usage, []
    drives = [f"{c}:\\" for c in string.ascii_uppercase] if te._windows() else ["/"]
    for d in drives:
        try:
            u = read(d)
        except OSError:
            continue
        if u.total > 2e9:
            out.append((d.rstrip("\\"), int(u.free), int(u.total)))
    te.store.note_space(out)
    return out


@SKILLS.add("tethys_disk_forecast", r"when will (?:my |the )?(?:disk|drive|drives|ssd|storage|(?P<d>[a-z]) ?:?(?: drive)?|drive (?P<d2>[a-z]):?) (?:be |get |run )(?:full|out of space)", r"(?:forecast|predict) (?:my |the )?(?:disk|drive|storage) space")
def disk_forecast(te: Any, text: str, m: dict) -> tuple[str, dict]:
    """How fast each drive fills and when it will be full.

    Say, for example: "when will my disk be full".

    Args:
        te (Any): Tethys.
        text (str): The request.
        m (dict): ``d``, one drive.

    Returns:
        tuple[str, dict]: How fast each drive fills and when it will be full.
    """
    now, rows = measure(te), []
    want = (m.get("d") or m.get("d2") or "").upper()
    lines = []
    for drive, free, total in now:
        if want and drive[0].upper() != want:
            continue
        pts = te.store.space(drive)
        span = (pts[-1][0] - pts[0][0]) / 86400 if pts else 0
        head = f"{drive} {free / 1e9:.0f} GB free of {total / 1e9:.0f}"
        if len(pts) < 4 or span < 5:
            lines.append(f"- {head}. I began watching it {'today' if span < 1 else plural(round(span), 'day') + ' ago'}; ask again in a week for a forecast.")
            rows.append({"drive": drive, "free": free})
            continue
        # The middle of all slopes between points: one big download or clean-up doesn't bend it.
        slopes = sorted((b[1] - a[1]) / (b[0] - a[0]) * 86400 for i, a in enumerate(pts) for b in pts[i + 1:] if b[0] - a[0] > 43200)
        mid = slopes[len(slopes) // 2]
        rows.append({"drive": drive, "free": free, "per_day": mid})
        if mid > -2e7:
            lines.append(f"- {head}, and it isn't filling up." if mid < 2e7 else f"- {head}, and it is gaining space.")
        else:
            days = free / -mid
            when = time.localtime(time.time() + days * 86400)
            fast, slow = free / max(1.0, -slopes[len(slopes) // 5]), free / max(1.0, -slopes[4 * len(slopes) // 5])
            lines.append(f"- {head}, losing about {-mid / 1e9:.2g} GB a day: full around {time.strftime('%B %Y', when)}" + (f" (in {fast:.0f} to {slow:.0f} days)" if slow < 5 * days else "") + "." + (" \"Clean temporary files\" and \"what's using space in my Downloads\" are good starts." if days < 90 else ""))
    if not lines:
        raise ValueError(f"I see no drive {want}:" if want else "I can't read the drives")
    return "\n".join(lines), {"drives": rows}


from modules.tethys import app_time, basic_skills, file_skills, gpu_skills, hands_skills, office_skills, phone_screen  # noqa: E402  (these files use the frame above)

for _more in (basic_skills, file_skills, app_time, gpu_skills, hands_skills, office_skills, phone_screen):
    SKILLS.items.update(_more.SKILLS.items)
