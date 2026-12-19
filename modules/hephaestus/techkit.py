"""
modules/hephaestus/techkit.py - Hephaestus' workshop: the machine, the network, your code, and the small tools

Everything here is deterministic and works offline unless you ask about a website. No browser needed.

* ``system_status()``        CPU, memory, disk, uptime, battery, top processes (psutil if installed, else /proc + os)
* ``site_check(url)``        is it up: status, latency, redirects, TLS certificate expiry
* ``port_check(host, port)`` is something listening; on this machine, which process
* ``repo_health(path)``      git branch, uncommitted work, ahead/behind, last commit, stashes, TODO/FIXME counts
* ``large_files(path)``      what is eating the disk under a folder
* ``dev_tool(text)``         JSON, base64, URL encode, hashes, UUID, timestamps, regex, cron, chmod, JWT, CIDR,
                             colours, HTTP status codes, unit sizes
* ``explain_error(text)``    a traceback or error line -> what broke, where, the usual causes, what to try

Nothing here changes anything: it reads, measures and explains.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import ipaddress
import json
import logging
import os
import re
import shutil
import socket
import ssl
import subprocess
import time
import urllib.parse
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

try:  # optional
    import psutil  # type: ignore
except Exception:  # pragma: no cover - depends on the machine
    psutil = None


# ---------------------------------------------------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------------------------------------------------

def human_bytes(n: float) -> str:
    """Return the human bytes.

    Args:
        n (float): How many items to return.

    Returns:
        str: The human bytes.
    """
    n = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB", "PB"):
        if abs(n) < 1024 or unit == "PB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


def human_duration(seconds: float) -> str:
    """Return the human duration.

    Args:
        seconds (float): Duration in seconds.

    Returns:
        str: The human duration.
    """
    s = int(max(0, seconds))
    d, s = divmod(s, 86400)
    h, s = divmod(s, 3600)
    m, _ = divmod(s, 60)
    parts = [f"{d}d"] * bool(d) + [f"{h}h"] * bool(h) + [f"{m}m"]
    return " ".join(parts[:2]) if d or h else f"{m}m"


# ---------------------------------------------------------------------------------------------------------------------
# System status
# ---------------------------------------------------------------------------------------------------------------------

def _meminfo() -> dict[str, int]:
    """Return the meminfo.

    Returns:
        dict[str, int]: The meminfo.
    """
    out: dict[str, int] = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, v = line.split(":", 1)
            out[k] = int(v.split()[0]) * 1024
    except (OSError, ValueError):
        pass
    return out


def _uptime() -> Optional[float]:
    """Return the uptime.

    Returns:
        Optional[float]: The uptime.
    """
    if psutil is not None:
        try:
            return time.time() - psutil.boot_time()
        except Exception:
            logger.debug("techkit: optional probe failed", exc_info=True)
    try:
        return float(Path("/proc/uptime").read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return None


def _battery() -> Optional[dict]:
    """Return the battery.

    Returns:
        Optional[dict]: The battery.
    """
    if psutil is not None:
        try:
            b = psutil.sensors_battery()
            if b is not None:
                return {"percent": round(b.percent), "plugged": bool(b.power_plugged),
                        "secs_left": b.secsleft if isinstance(b.secsleft, (int, float)) and b.secsleft > 0 else None}
        except Exception:
            logger.debug("techkit: optional probe failed", exc_info=True)
    for d in Path("/sys/class/power_supply").glob("BAT*") if Path("/sys/class/power_supply").exists() else []:
        try:
            pct = int((d / "capacity").read_text().strip())
            status = (d / "status").read_text().strip().lower()
            return {"percent": pct, "plugged": status in ("charging", "full", "not charging"), "secs_left": None}
        except (OSError, ValueError):
            continue
    return None


def system_status(top: int = 5, disk_path: str = os.path.expanduser("~")) -> dict:
    """A snapshot of this machine. Never raises; missing pieces are None.

    Args:
        top (int): The top. Defaults to ``5``.
        disk_path (str): Path of the disk. Defaults to ``os.path.expanduser('~')``.

    Returns:
        dict: The system status.
    """
    info: dict[str, Any] = {"host": socket.gethostname(), "cpu_count": os.cpu_count()}
    # CPU
    cpu = None
    if psutil is not None:
        try:
            cpu = psutil.cpu_percent(interval=0.3)
        except Exception:
            cpu = None
    try:
        load = os.getloadavg()
        info["load"] = [round(x, 2) for x in load]
        if cpu is None and info["cpu_count"]:
            cpu = min(100.0, round(load[0] / info["cpu_count"] * 100, 1))
    except (OSError, AttributeError):
        info["load"] = None
    info["cpu_percent"] = cpu
    # Memory
    if psutil is not None:
        try:
            vm = psutil.virtual_memory()
            info["mem"] = {"total": vm.total, "used": vm.total - vm.available, "percent": round(vm.percent, 1)}
        except Exception:
            info["mem"] = None
    else:
        mi = _meminfo()
        if mi.get("MemTotal"):
            used = mi["MemTotal"] - mi.get("MemAvailable", mi.get("MemFree", 0))
            info["mem"] = {"total": mi["MemTotal"], "used": used, "percent": round(used / mi["MemTotal"] * 100, 1)}
        else:
            info["mem"] = None
    # Disk
    try:
        du = shutil.disk_usage(disk_path)
        info["disk"] = {"path": disk_path, "total": du.total, "used": du.used, "free": du.free,
                        "percent": round(du.used / du.total * 100, 1) if du.total else None}
    except OSError:
        info["disk"] = None
    info["uptime_s"] = _uptime()
    info["battery"] = _battery()
    # Processes
    procs: list[dict] = []
    if psutil is not None:
        try:
            for p in psutil.process_iter(["pid", "name", "memory_info", "cpu_percent"]):
                mi = p.info.get("memory_info")
                procs.append({"pid": p.info["pid"], "name": p.info.get("name") or "?",
                              "rss": getattr(mi, "rss", 0) or 0, "cpu": p.info.get("cpu_percent") or 0.0})
        except Exception:
            procs = []
    else:
        for d in Path("/proc").glob("[0-9]*") if Path("/proc").exists() else []:
            try:
                name = (d / "comm").read_text().strip()
                rss_pages = int((d / "statm").read_text().split()[1])
                procs.append({"pid": int(d.name), "name": name, "rss": rss_pages * os.sysconf("SC_PAGE_SIZE"),
                              "cpu": None})
            except (OSError, ValueError, IndexError):
                continue
    info["top_memory"] = sorted(procs, key=lambda p: p["rss"], reverse=True)[:top]
    info["warnings"] = status_warnings(info)
    return info


def status_warnings(info: dict) -> list[str]:
    """Return the status warnings.

    Args:
        info (dict): The info.

    Returns:
        list[str]: The status warnings.
    """
    w = []
    disk, mem, bat, cpu = info.get("disk"), info.get("mem"), info.get("battery"), info.get("cpu_percent")
    if disk and disk.get("percent") is not None and disk["percent"] >= 90:
        w.append(f"disk is {disk['percent']:.0f}% full ({human_bytes(disk['free'])} free)")
    if mem and mem.get("percent", 0) >= 90:
        w.append(f"memory is at {mem['percent']:.0f}%")
    if cpu is not None and cpu >= 90:
        w.append(f"CPU is at {cpu:.0f}%")
    if bat and not bat.get("plugged") and bat.get("percent", 100) <= 15:
        w.append(f"battery is at {bat['percent']}% and not charging")
    return w


def format_status(info: dict) -> str:
    """Format status as text.

    Args:
        info (dict): The info.

    Returns:
        str: The formatted status.
    """
    parts = []
    if info.get("cpu_percent") is not None:
        parts.append(f"CPU {info['cpu_percent']:.0f}%")
    if info.get("mem"):
        m = info["mem"]
        parts.append(f"memory {m['percent']:.0f}% ({human_bytes(m['used'])} of {human_bytes(m['total'])})")
    if info.get("disk"):
        d = info["disk"]
        parts.append(f"disk {d['percent']:.0f}% used, {human_bytes(d['free'])} free")
    if info.get("battery"):
        b = info["battery"]
        parts.append(f"battery {b['percent']}%" + (" charging" if b["plugged"] else ""))
    if info.get("uptime_s"):
        parts.append(f"up {human_duration(info['uptime_s'])}")
    text = (info.get("host") or "This machine") + ": " + ", ".join(parts) + "."
    if info.get("top_memory"):
        text += " Biggest memory users: " + ", ".join(
            f"{p['name']} ({human_bytes(p['rss'])})" for p in info["top_memory"][:3]) + "."
    if info.get("warnings"):
        text += " Heads up: " + "; ".join(info["warnings"]) + "."
    return text


# ---------------------------------------------------------------------------------------------------------------------
# Network: sites and ports
# ---------------------------------------------------------------------------------------------------------------------

def normalise_url(raw: str) -> str:
    """Normalise url.

    Args:
        raw (str): The raw.

    Returns:
        str: The cleaned url.
    """
    raw = (raw or "").strip().strip("\"'<>")
    if not raw:
        return ""
    if not re.match(r"^[a-z][a-z0-9+.-]*://", raw, re.I):
        raw = "https://" + raw
    return raw


def tls_expiry(host: str, port: int = 443, timeout: float = 5.0) -> Optional[datetime]:
    """When the certificate served by host expires (UTC), or None if it can't be read.

    Args:
        host (str): Host name or address.
        port (int): TCP port. Defaults to ``443``.
        timeout (float): Timeout in seconds. Defaults to ``5.0``.

    Returns:
        Optional[datetime]: The tls expiry.
    """
    ctx = ssl.create_default_context()
    try:
        with socket.create_connection((host, port), timeout=timeout) as sock:
            with ctx.wrap_socket(sock, server_hostname=host) as tls:
                cert = tls.getpeercert()
        return datetime.fromtimestamp(ssl.cert_time_to_seconds(cert["notAfter"]), tz=timezone.utc)
    except Exception:
        logger.debug("tls_expiry(%s) failed", host, exc_info=True)
        return None


def site_check(url: str, *, get: Optional[Callable] = None, cert: Optional[Callable] = None,
               timeout: float = 10.0) -> dict:
    """Fetch a URL once. *get* defaults to requests.get; *cert* to tls_expiry (both injectable for tests).

    Args:
        url (str): URL to fetch or open.
        get (Optional[Callable]): *get* defaults to requests.get; *cert* to tls_expiry (both injectable for
            tests).
        cert (Optional[Callable]): *get* defaults to requests.get; *cert* to tls_expiry (both injectable for
            tests).
        timeout (float): Timeout in seconds. Defaults to ``10.0``.

    Returns:
        dict: The site check.
    """
    url = normalise_url(url)
    if not url:
        return {"ok": False, "error": "no address"}
    host = urllib.parse.urlparse(url).hostname or ""
    if get is None:
        import requests
        get = requests.get
    t0 = time.perf_counter()
    try:
        resp = get(url, timeout=timeout, allow_redirects=True, headers={"User-Agent": "Hestia-Hephaestus/1.0"})
    except Exception as exc:
        kind = type(exc).__name__
        reason = ("the name doesn't resolve" if "NameResolution" in str(exc) or "getaddrinfo" in str(exc)
                  else "it timed out" if "Timeout" in kind
                  else "the connection was refused" if "refused" in str(exc).lower()
                  else "the TLS certificate is invalid" if "SSL" in kind or "certificate" in str(exc).lower()
                  else kind)
        return {"ok": False, "url": url, "host": host, "error": reason}
    ms = round((time.perf_counter() - t0) * 1000)
    out = {"ok": 200 <= resp.status_code < 400, "url": url, "host": host, "status": resp.status_code,
           "ms": ms, "final_url": getattr(resp, "url", url),
           "redirects": len(getattr(resp, "history", []) or [])}
    if url.startswith("https://") and host:
        exp = (cert or tls_expiry)(host)
        if exp is not None:
            out["tls_expires"] = exp.isoformat()
            out["tls_days_left"] = (exp - datetime.now(timezone.utc)).days
    return out


def format_site(r: dict) -> str:
    """Format site as text.

    Args:
        r (dict): The r.

    Returns:
        str: The formatted site.
    """
    if not r.get("url"):
        return "Which site should I check?"
    if "status" not in r:
        return f"{r['host'] or r['url']} looks down: {r.get('error', 'no response')}."
    state = "is up" if r["ok"] else "answered with an error"
    text = f"{r['host']} {state}: HTTP {r['status']} {HTTP_STATUS.get(r['status'], ('', ''))[0]}".rstrip() + \
           f" in {r['ms']} ms"
    if r.get("redirects"):
        text += f" after {r['redirects']} redirect{'s' if r['redirects'] > 1 else ''} to {r['final_url']}"
    text += "."
    if "tls_days_left" in r:
        d = r["tls_days_left"]
        text += (f" Its certificate EXPIRED {-d} days ago." if d < 0 else
                 f" Its certificate expires in {d} days - renew soon." if d <= 14 else
                 f" Certificate valid for {d} more days.")
    return text


def port_check(host: str, port: int, timeout: float = 2.0) -> dict:
    """Return the port check.

    Args:
        host (str): Host name or address.
        port (int): TCP port.
        timeout (float): Timeout in seconds. Defaults to ``2.0``.

    Returns:
        dict: The port check.
    """
    host = (host or "localhost").strip()
    out: dict[str, Any] = {"host": host, "port": int(port)}
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            out["open"] = True
    except socket.timeout:
        out["open"], out["why"] = False, "timed out (filtered or the host is down)"
    except ConnectionRefusedError:
        out["open"], out["why"] = False, "refused (nothing is listening)"
    except OSError as exc:
        out["open"], out["why"] = False, str(exc.strerror or exc)
    if host in ("localhost", "127.0.0.1", "::1", "0.0.0.0") and out.get("open") and psutil is not None:
        try:
            for c in psutil.net_connections(kind="inet"):
                if c.laddr and c.laddr.port == int(port) and c.status == "LISTEN" and c.pid:
                    out["process"] = {"pid": c.pid, "name": psutil.Process(c.pid).name()}
                    break
        except Exception:
            logger.debug("techkit: optional probe failed", exc_info=True)
    return out


def format_port(r: dict) -> str:
    """Format port as text.

    Args:
        r (dict): The r.

    Returns:
        str: The formatted port.
    """
    known = WELL_KNOWN_PORTS.get(r["port"])
    label = f"port {r['port']}" + (f" ({known})" if known else "")
    if r.get("open"):
        who = f", used by {r['process']['name']} (pid {r['process']['pid']})" if r.get("process") else ""
        return f"Something is listening on {r['host']} {label}{who}."
    return f"{r['host']} {label} is closed: {r.get('why', 'no answer')}."


WELL_KNOWN_PORTS = {20: "FTP data", 21: "FTP", 22: "SSH", 25: "SMTP", 53: "DNS", 80: "HTTP", 110: "POP3",
                    143: "IMAP", 443: "HTTPS", 465: "SMTPS", 587: "SMTP submission", 993: "IMAPS", 1433: "SQL Server",
                    1883: "MQTT", 2375: "Docker", 3000: "dev server", 3306: "MySQL", 3389: "RDP",
                    5000: "Flask", 5173: "Vite", 5432: "PostgreSQL", 5672: "RabbitMQ", 6333: "Qdrant",
                    6379: "Redis", 8000: "dev server", 8080: "HTTP alt", 8443: "HTTPS alt", 8888: "Jupyter",
                    9000: "dev server", 9200: "Elasticsearch", 11434: "Ollama", 27017: "MongoDB"}


# ---------------------------------------------------------------------------------------------------------------------
# Code: repo health and disk hogs
# ---------------------------------------------------------------------------------------------------------------------

_SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "env", "dist", "build", ".mypy_cache",
              ".pytest_cache", ".tox", ".idea", ".vscode", "target", ".next", ".upgrade_backups"}
_CODE_EXT = {".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".rs", ".java", ".kt", ".c", ".h", ".cpp", ".hpp", ".cs",
             ".rb", ".php", ".swift", ".m", ".sh", ".sql", ".yaml", ".yml", ".toml", ".md", ".html", ".css", ".vue"}
_MARKER = re.compile(r"\b(TODO|FIXME|HACK|XXX)\b")


def _git(path: str, *args: str, timeout: float = 10.0) -> Optional[str]:
    """Return the git.

    Args:
        path (str): Filesystem path to work on.
        *args (str): Extra positional arguments, passed through.
        timeout (float): Timeout in seconds. Defaults to ``10.0``.

    Returns:
        Optional[str]: The git.
    """
    try:
        r = subprocess.run(["git", "-C", path, *args], capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def repo_health(path: str, max_files: int = 5000) -> dict:
    """Return the repo health.

    Args:
        path (str): Filesystem path to work on.
        max_files (int): Maximum files. Defaults to ``5000``.

    Returns:
        dict: The repo health.
    """
    out: dict[str, Any] = {"path": path, "git": False}
    top = _git(path, "rev-parse", "--show-toplevel")
    if top is not None:
        out["git"] = True
        out["root"] = top
        out["branch"] = _git(path, "rev-parse", "--abbrev-ref", "HEAD")
        status = _git(path, "status", "--porcelain") or ""
        lines = [l for l in status.splitlines() if l.strip()]
        out["untracked"] = sum(1 for l in lines if l.startswith("??"))
        out["changed"] = len(lines) - out["untracked"]
        ab = _git(path, "rev-list", "--left-right", "--count", "@{upstream}...HEAD")
        if ab and len(ab.split()) == 2:
            behind, ahead = (int(x) for x in ab.split())
            out["ahead"], out["behind"] = ahead, behind
        last = _git(path, "log", "-1", "--format=%h%x1f%s%x1f%cr%x1f%an")
        if last:
            h, subj, when, who = (last.split("\x1f") + ["", "", "", ""])[:4]
            out["last_commit"] = {"hash": h, "subject": subj, "when": when, "author": who}
        stash = _git(path, "stash", "list")
        out["stashes"] = len(stash.splitlines()) if stash else 0
    counts = {"TODO": 0, "FIXME": 0, "HACK": 0, "XXX": 0}
    where: list[str] = []
    seen = 0
    for root, dirs, files in os.walk(path):
        dirs[:] = [d for d in dirs if d not in _SKIP_DIRS and not d.startswith(".")]
        for f in files:
            if Path(f).suffix.lower() not in _CODE_EXT:
                continue
            seen += 1
            if seen > max_files:
                break
            fp = os.path.join(root, f)
            try:
                with open(fp, encoding="utf-8", errors="ignore") as fh:
                    for n, line in enumerate(fh, 1):
                        for m in _MARKER.finditer(line):
                            counts[m.group(1)] += 1
                            if m.group(1) in ("FIXME", "HACK") and len(where) < 5:
                                where.append(f"{os.path.relpath(fp, path)}:{n}")
            except OSError:
                continue
        if seen > max_files:
            break
    out["markers"] = counts
    out["fixme_at"] = where
    out["files_scanned"] = min(seen, max_files)
    return out


def format_repo(r: dict) -> str:
    """Format repo as text.

    Args:
        r (dict): The r.

    Returns:
        str: The formatted repo.
    """
    name = os.path.basename(r.get("root") or r["path"].rstrip(os.sep)) or r["path"]
    if not r.get("git"):
        text = f"{name} isn't a git repository."
    else:
        text = f"{name} is on {r.get('branch') or 'a detached HEAD'}"
        dirty = []
        if r.get("changed"):
            dirty.append(f"{r['changed']} changed file{'s' if r['changed'] != 1 else ''}")
        if r.get("untracked"):
            dirty.append(f"{r['untracked']} untracked")
        text += (" with " + " and ".join(dirty)) if dirty else ", working tree clean"
        if "ahead" in r:
            if r["ahead"] or r["behind"]:
                text += f"; {r['ahead']} ahead, {r['behind']} behind upstream"
            else:
                text += "; in sync with upstream"
        else:
            text += "; no upstream branch"
        text += "."
        if r.get("last_commit"):
            c = r["last_commit"]
            text += f" Last commit {c['when']}: \"{c['subject']}\"."
        if r.get("stashes"):
            text += f" {r['stashes']} stash{'es' if r['stashes'] != 1 else ''} waiting."
    m = r.get("markers") or {}
    total = sum(m.values())
    if total:
        text += " Code notes: " + ", ".join(f"{v} {k}" for k, v in m.items() if v) + "."
        if r.get("fixme_at"):
            text += " First FIXMEs: " + ", ".join(r["fixme_at"][:3]) + "."
    if r.get("changed") and "ahead" in r and r.get("behind"):
        text += " Commit or stash before pulling."
    elif r.get("ahead"):
        text += " You have unpushed commits."
    return text


def large_files(path: str, top: int = 10, max_entries: int = 200_000) -> dict:
    """Biggest files and the biggest immediate subfolders under *path*.

    Args:
        path (str): Biggest files and the biggest immediate subfolders under *path*.
        top (int): The top. Defaults to ``10``.
        max_entries (int): Maximum entries. Defaults to ``200000``.

    Returns:
        dict: The large files.
    """
    files: list[tuple[int, str]] = []
    folders: dict[str, int] = {}
    seen = 0
    base = os.path.abspath(path)
    for root, dirs, fs in os.walk(base):
        dirs[:] = [d for d in dirs if not os.path.islink(os.path.join(root, d))]
        rel_top = os.path.relpath(root, base).split(os.sep)[0]
        for f in fs:
            seen += 1
            if seen > max_entries:
                break
            fp = os.path.join(root, f)
            try:
                if os.path.islink(fp):
                    continue
                size = os.path.getsize(fp)
            except OSError:
                continue
            files.append((size, fp))
            key = rel_top if rel_top != "." else "(files here)"
            folders[key] = folders.get(key, 0) + size
        if seen > max_entries:
            break
    files.sort(reverse=True)
    return {"path": base, "total": sum(folders.values()), "truncated": seen > max_entries,
            "files": [{"path": os.path.relpath(p, base), "size": s} for s, p in files[:top]],
            "folders": [{"name": k, "size": v} for k, v in sorted(folders.items(), key=lambda kv: -kv[1])[:top]]}


def format_large(r: dict) -> str:
    """Format large as text.

    Args:
        r (dict): The r.

    Returns:
        str: The formatted large.
    """
    if not r["files"]:
        return f"{r['path']} is empty."
    text = f"{r['path']} holds {human_bytes(r['total'])}"
    text += " (stopped counting early; it's huge)." if r["truncated"] else "."
    text += " Biggest folders: " + ", ".join(f"{f['name']} {human_bytes(f['size'])}" for f in r["folders"][:4]) + "."
    text += " Biggest files: " + ", ".join(f"{f['path']} {human_bytes(f['size'])}" for f in r["files"][:4]) + "."
    return text


# ---------------------------------------------------------------------------------------------------------------------
# Developer tools
# ---------------------------------------------------------------------------------------------------------------------

HTTP_STATUS: dict[int, tuple[str, str]] = {
    200: ("OK", "the request worked"), 201: ("Created", "a new resource was made"),
    204: ("No Content", "it worked and there's nothing to return"),
    301: ("Moved Permanently", "the address changed for good; update links"),
    302: ("Found", "a temporary redirect"), 304: ("Not Modified", "your cached copy is still good"),
    307: ("Temporary Redirect", "redirect, keep the method"), 308: ("Permanent Redirect", "moved for good, keep the method"),
    400: ("Bad Request", "the server couldn't parse what was sent; check the body and parameters"),
    401: ("Unauthorized", "no or bad credentials; log in or send a valid token"),
    403: ("Forbidden", "you're known but not allowed; check permissions or scopes"),
    404: ("Not Found", "nothing at that path; check the URL and route"),
    405: ("Method Not Allowed", "wrong HTTP verb for this route (GET vs POST?)"),
    408: ("Request Timeout", "the client was too slow sending"), 409: ("Conflict", "clashes with the current state"),
    410: ("Gone", "removed on purpose"), 413: ("Payload Too Large", "the upload is over the server limit"),
    415: ("Unsupported Media Type", "wrong Content-Type header"),
    418: ("I'm a teapot", "an April Fools' joke from RFC 2324"),
    422: ("Unprocessable Entity", "well-formed but failed validation"),
    429: ("Too Many Requests", "rate limited; slow down and honour Retry-After"),
    500: ("Internal Server Error", "the server crashed handling it; check its logs"),
    501: ("Not Implemented", "the server doesn't support this"),
    502: ("Bad Gateway", "a proxy got a bad answer from the app behind it (often: the app is down)"),
    503: ("Service Unavailable", "overloaded or in maintenance; try later"),
    504: ("Gateway Timeout", "the app behind the proxy took too long"),
}

_CRON_FIELDS = ("minute", "hour", "day of month", "month", "day of week")
_DOW = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
_MON = ["", "January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
        "November", "December"]


def explain_cron(expr: str) -> str:
    """Explain cron.

    Args:
        expr (str): The expr.

    Returns:
        str: The text.

    Raises:
        ValueError: If ``len(parts) != 5``.
    """
    parts = expr.split()
    macros = {"@yearly": "once a year (1 Jan, midnight)", "@annually": "once a year (1 Jan, midnight)",
              "@monthly": "at midnight on the 1st of every month", "@weekly": "at midnight every Sunday",
              "@daily": "every day at midnight", "@midnight": "every day at midnight",
              "@hourly": "at the start of every hour", "@reboot": "once, when the machine starts"}
    if len(parts) == 1 and parts[0] in macros:
        return f"'{expr}' runs {macros[parts[0]]}."
    if len(parts) != 5:
        raise ValueError("a cron expression has 5 fields: minute hour day-of-month month day-of-week")

    def field(val: str, i: int) -> str:
        """Helper used by ``explain_cron``: field.

        Args:
            val (str): The val.
            i (int): The i.

        Returns:
            str: The field.
        """
        names = _DOW if i == 4 else _MON if i == 3 else None
        if val == "*":
            return ""
        if val.startswith("*/"):
            return f"every {val[2:]} {_CRON_FIELDS[i]}s"
        out = []
        for chunk in val.split(","):
            if "-" in chunk and names:
                a, b = chunk.split("-", 1)
                out.append(f"{names[int(a) % len(names) if i == 4 else int(a)]} to "
                           f"{names[int(b) % len(names) if i == 4 else int(b)]}")
            elif names and chunk.isdigit():
                out.append(names[int(chunk) % 7] if i == 4 else names[int(chunk)])
            else:
                out.append(chunk)
        return ", ".join(out)

    m, h, dom, mon, dow = parts
    if m.isdigit() and h.isdigit():
        when = f"at {int(h):02d}:{int(m):02d}"
    elif m.isdigit() and h == "*":
        when = f"at minute {m} of every hour"
    elif m == "*" and h == "*":
        when = "every minute"
    else:
        bits = [b for b in (field(m, 0) and f"minute {field(m, 0)}" if not m.startswith("*/") else field(m, 0),
                            field(h, 1) and (f"hour {field(h, 1)}" if not h.startswith("*/") else field(h, 1))) if b]
        when = ", ".join(bits) or "every minute"
    days = []
    if dom != "*":
        days.append(f"on day {field(dom, 2)} of the month")
    if mon != "*":
        days.append(f"in {field(mon, 3)}")
    if dow != "*":
        days.append(f"on {field(dow, 4)}")
    return f"'{expr}' runs {when}" + (" " + " ".join(days) if days else " every day") + "."


def explain_chmod(mode: str) -> str:
    """Explain chmod.

    Args:
        mode (str): Mode to run in.

    Returns:
        str: The text.

    Raises:
        ValueError: When this point is reached.
    """
    mode = mode.strip()
    who = ("owner", "group", "others")
    if re.fullmatch(r"[0-7]{3,4}", mode):
        digits = mode[-3:]
        sym = "".join(("r" if int(d) & 4 else "-") + ("w" if int(d) & 2 else "-") + ("x" if int(d) & 1 else "-")
                      for d in digits)
        desc = []
        for w, d in zip(who, digits):
            d = int(d)
            perms = [p for bit, p in ((4, "read"), (2, "write"), (1, "execute")) if d & bit]
            desc.append(f"{w}: {', '.join(perms) or 'nothing'}")
        warn = " Anyone can write to it - usually a mistake." if int(digits[2]) & 2 else ""
        return f"chmod {mode} = {sym} ({'; '.join(desc)}).{warn}"
    if re.fullmatch(r"[rwx-]{9}", mode):
        digits = "".join(str(sum(b for b, c in zip((4, 2, 1), mode[i:i + 3]) if c != "-")) for i in (0, 3, 6))
        return f"{mode} = chmod {digits}."
    raise ValueError("give a mode like 755 or rwxr-xr-x")


def _b64decode(s: str) -> bytes:
    """Return the b64decode.

    Args:
        s (str): The s.

    Returns:
        bytes: The b64decode.
    """
    s = s.strip()
    s += "=" * (-len(s) % 4)
    try:
        return base64.b64decode(s, validate=True)
    except binascii.Error:
        return base64.urlsafe_b64decode(s)


def decode_jwt(token: str) -> dict:
    """Decode jwt.

    Args:
        token (str): The token.

    Returns:
        dict: The parsed jwt.

    Raises:
        ValueError: If ``len(parts) != 3``.
    """
    parts = token.strip().split(".")
    if len(parts) != 3:
        raise ValueError("a JWT has three dot-separated parts")
    header = json.loads(_b64decode(parts[0]))
    payload = json.loads(_b64decode(parts[1]))
    out = {"header": header, "payload": payload}
    now = time.time()
    for k in ("exp", "iat", "nbf"):
        if isinstance(payload.get(k), (int, float)):
            out[k] = datetime.fromtimestamp(payload[k], tz=timezone.utc).isoformat()
    if isinstance(payload.get("exp"), (int, float)):
        out["expired"] = payload["exp"] < now
    return out


def _strip_quotes(s: str) -> str:
    """Strip quotes.

    Args:
        s (str): The s.

    Returns:
        str: The cleaned quotes.
    """
    s = s.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'`":
        return s[1:-1]
    return s


_OPS: list[tuple[str, re.Pattern]] = [
    ("jwt", re.compile(r"\b(?:decode\s+)?(?:jwt|token)\b[:\s]*(.+)$", re.I)),
    ("json_format", re.compile(r"\b(?:format|pretty[- ]?print|prettify|beautify)\s+(?:this\s+)?json[:\s]*(.+)$", re.I | re.S)),
    ("json_validate", re.compile(r"\b(?:validate|check|is (?:this|it) valid)\s+(?:this\s+)?json[:\s?]*(.+)$", re.I | re.S)),
    ("json_minify", re.compile(r"\bminify\s+(?:this\s+)?json[:\s]*(.+)$", re.I | re.S)),
    ("urle", re.compile(r"\burl[- ]?encode[:\s]*(.+)$", re.I | re.S)),
    ("urld", re.compile(r"\burl[- ]?decode[:\s]*(.+)$", re.I | re.S)),
    ("b64e", re.compile(r"\bbase ?64[- ]?encode[:\s]*(.+)$|\bencode\s+(.+?)\s+(?:in|to|as)\s+base ?64\s*$", re.I | re.S)),
    ("b64d", re.compile(r"\bbase ?64[- ]?decode[:\s]*(.+)$|\bdecode\s+(?:base ?64\s+)?(.+?)(?:\s+from\s+base ?64)?\s*$", re.I | re.S)),
    ("hash", re.compile(r"\b(md5|sha-?1|sha-?256|sha-?512)\b(?:\s+(?:hash|of|for))*[:\s]+(.+)$", re.I | re.S)),
    ("uuid", re.compile(r"\b(?:new|generate|make|give me)\s+(?:an?\s+)?(?:uuid|guid)s?\b|^\s*uuid\s*$", re.I)),
    ("cron", re.compile(r"\bcron\b[^:]*?[:\s]+((?:@\w+)|(?:[\d*/,\-]+\s+){4}[\d*/,\-]+)\s*$", re.I)),
    ("chmod", re.compile(r"\bchmod\s+([0-7]{3,4}|[rwx-]{9})(?![\w-])|\b(?:permission|mode)s?\s+([0-7]{3,4}|[rwx-]{9})(?![\w-])", re.I)),
    ("epoch", re.compile(r"\b(?:unix|epoch)\s*(?:time(?:stamp)?)?[:\s]+(\d{9,13})\b|^\s*(\d{10}|\d{13})\s*$", re.I)),
    ("now_epoch", re.compile(r"\b(?:current|now)\b.*\b(?:unix|epoch)\b|\b(?:unix|epoch)\b.*\bnow\b", re.I)),
    ("regex", re.compile(r"\b(?:test|try|does)\s+(?:the\s+)?regex\s+(.+?)\s+(?:on|against|match(?:es)?)\s+(.+)$", re.I | re.S)),
    ("cidr", re.compile(r"\b(\d{1,3}(?:\.\d{1,3}){3}/\d{1,2}|[0-9a-f:]+:[0-9a-f:]*/\d{1,3})\b", re.I)),
    ("color", re.compile(r"(#[0-9a-f]{6}\b|#[0-9a-f]{3}\b|\brgb\s*\(\s*\d{1,3}\s*,\s*\d{1,3}\s*,\s*\d{1,3}\s*\))", re.I)),
    ("http", re.compile(r"\b(?:http|status)\s*(?:code|status)?\s*([1-5]\d\d)\b|\b([1-5]\d\d)\s+(?:error|status|response)\b", re.I)),
    ("bytes", re.compile(r"\b(\d+(?:\.\d+)?)\s*(b|kb|mb|gb|tb|kib|mib|gib|tib)\s+(?:in|to)\s+(b|kb|mb|gb|tb|kib|mib|gib|tib)\b", re.I)),
]

_UNITS = {"b": 1, "kb": 1000, "mb": 1000 ** 2, "gb": 1000 ** 3, "tb": 1000 ** 4,
          "kib": 1024, "mib": 1024 ** 2, "gib": 1024 ** 3, "tib": 1024 ** 4}


def detect_op(text: str) -> Optional[tuple[str, tuple]]:
    """Detect op.

    Args:
        text (str): The text to work on.

    Returns:
        Optional[tuple[str, tuple]]: The result of detect op.
    """
    for name, rx in _OPS:
        m = rx.search(text or "")
        if m:
            return name, tuple(g for g in m.groups() if g is not None)
    stripped = (text or "").strip()
    if stripped[:1] in "{[":
        return "json_validate", (stripped,)
    if stripped.count(".") == 2 and stripped.startswith("eyJ"):
        return "jwt", (stripped,)
    return None


def dev_tool(text: str, op: Optional[str] = None, value: Optional[str] = None) -> dict:
    """Run one small developer conversion. Returns {"op", "result", "text"}; raises ValueError on bad input.

    Args:
        text (str): The text to work on.
        op (Optional[str]): The op. Optional.
        value (Optional[str]): The value to work on. Optional.

    Returns:
        dict: The dev tool.

    Raises:
        LookupError: When this point is reached.
        ValueError: When the wrapped operation fails.
    """
    if op is None:
        found = detect_op(text)
        if not found:
            raise LookupError("unknown tool")
        op, groups = found
    else:
        groups = (value if value is not None else text,)
    arg = _strip_quotes(groups[0]) if groups else ""

    if op in ("json_validate", "json_format", "json_minify"):
        try:
            obj = json.loads(arg)
        except json.JSONDecodeError as e:
            raise ValueError(f"invalid JSON: {e.msg} at line {e.lineno}, column {e.colno}")
        if op == "json_minify":
            res = json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
            return {"op": op, "result": res, "text": f"Minified ({len(res)} chars):\n{res}"}
        pretty = json.dumps(obj, indent=2, ensure_ascii=False)
        kind = type(obj).__name__.replace("dict", "object").replace("list", "array")
        size = f"{len(obj)} {'keys' if isinstance(obj, dict) else 'items'}" if isinstance(obj, (dict, list)) else kind
        head = "Valid JSON" + (f" ({kind}, {size})" if isinstance(obj, (dict, list)) else f" ({kind})")
        return {"op": op, "result": pretty, "text": head + (":\n" + pretty if op == "json_format" else ".")}
    if op == "b64e":
        res = base64.b64encode(arg.encode()).decode()
        return {"op": op, "result": res, "text": f"Base64: {res}"}
    if op == "b64d":
        try:
            raw = _b64decode(arg)
        except (binascii.Error, ValueError):
            raise ValueError("that isn't valid base64")
        try:
            res = raw.decode("utf-8")
        except UnicodeDecodeError:
            return {"op": op, "result": raw.hex(), "text": f"Decoded to {len(raw)} bytes of binary (hex): {raw.hex()[:200]}"}
        return {"op": op, "result": res, "text": f"Decoded: {res}"}
    if op == "urle":
        res = urllib.parse.quote(arg, safe="")
        return {"op": op, "result": res, "text": f"URL-encoded: {res}"}
    if op == "urld":
        res = urllib.parse.unquote_plus(arg)
        return {"op": op, "result": res, "text": f"URL-decoded: {res}"}
    if op == "hash":
        algo = groups[0].lower().replace("-", "")
        data = _strip_quotes(groups[1]).encode()
        res = hashlib.new(algo, data).hexdigest()
        return {"op": op, "result": res, "text": f"{algo.upper()}: {res}"}
    if op == "uuid":
        res = str(uuid.uuid4())
        return {"op": op, "result": res, "text": f"New UUID (v4): {res}"}
    if op == "cron":
        res = explain_cron(arg)
        return {"op": op, "result": res, "text": res}
    if op == "chmod":
        res = explain_chmod(arg)
        return {"op": op, "result": res, "text": res}
    if op == "epoch":
        n = int(arg)
        secs = n / 1000 if len(arg) == 13 else n
        dt = datetime.fromtimestamp(secs, tz=timezone.utc)
        return {"op": op, "result": dt.isoformat(),
                "text": f"{arg} is {dt.strftime('%a %d %b %Y, %H:%M:%S')} UTC"
                        + (" (milliseconds)" if len(arg) == 13 else "") + "."}
    if op == "now_epoch":
        n = int(time.time())
        return {"op": op, "result": n, "text": f"Unix time now: {n} (ms: {n * 1000})."}
    if op == "regex":
        pattern, subject = _strip_quotes(groups[0]), _strip_quotes(groups[1])
        try:
            rx = re.compile(pattern)
        except re.error as e:
            raise ValueError(f"the regex doesn't compile: {e}")
        ms = list(rx.finditer(subject))
        if not ms:
            return {"op": op, "result": [], "text": f"/{pattern}/ doesn't match."}
        shown = [m.group(0) for m in ms[:5]]
        groups_txt = f" Groups in first match: {ms[0].groups()}." if ms[0].groups() else ""
        return {"op": op, "result": shown,
                "text": f"/{pattern}/ matches {len(ms)} time{'s' if len(ms) != 1 else ''}: "
                        + ", ".join(repr(s) for s in shown) + "." + groups_txt}
    if op == "cidr":
        net = ipaddress.ip_network(arg, strict=False)
        hosts = net.num_addresses - (2 if net.version == 4 and net.prefixlen < 31 else 0)
        text = f"{net}: {net.num_addresses:,} addresses ({hosts:,} usable hosts)"
        if net.version == 4:
            text += f", netmask {net.netmask}, range {net.network_address} - {net.broadcast_address}"
        text += f"; {'private' if net.is_private else 'public'}."
        return {"op": op, "result": str(net), "text": text}
    if op == "color":
        c = arg.strip()
        if c.startswith("#"):
            h = c[1:]
            if len(h) == 3:
                h = "".join(ch * 2 for ch in h)
            r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
            return {"op": op, "result": [r, g, b], "text": f"{c} = rgb({r}, {g}, {b})."}
        r, g, b = (int(x) for x in re.findall(r"\d+", c)[:3])
        if max(r, g, b) > 255:
            raise ValueError("RGB values go from 0 to 255")
        hx = f"#{r:02x}{g:02x}{b:02x}"
        return {"op": op, "result": hx, "text": f"{c} = {hx}."}
    if op == "http":
        code = int(arg)
        name, why = HTTP_STATUS.get(code, ("", ""))
        if not name:
            cls = {1: "informational", 2: "success", 3: "redirect", 4: "client error", 5: "server error"}[code // 100]
            return {"op": op, "result": code, "text": f"HTTP {code} is a {cls} code."}
        return {"op": op, "result": name, "text": f"HTTP {code} {name}: {why}."}
    if op == "bytes":
        n, a, b = float(groups[0]), groups[1].lower(), groups[2].lower()
        res = n * _UNITS[a] / _UNITS[b]
        return {"op": op, "result": res, "text": f"{groups[0]} {groups[1].upper()} = {res:,.4g} {groups[2].upper()}."}
    if op == "jwt":
        try:
            d = decode_jwt(arg)
        except (ValueError, binascii.Error) as e:
            raise ValueError(f"that doesn't decode as a JWT ({e})")
        text = f"JWT ({d['header'].get('alg', '?')}). Claims: " + json.dumps(d["payload"], ensure_ascii=False)
        if "exp" in d:
            text += f" Expires {d['exp']}" + (" - already EXPIRED." if d.get("expired") else ".")
        text += " (Signature not checked.)"
        return {"op": op, "result": d, "text": text}
    raise LookupError(op)


DEV_TOOL_HELP = ("I can: format/validate/minify JSON, base64 or URL encode/decode, md5/sha1/sha256 hashes, make a "
                 "UUID, read a unix timestamp, test a regex, explain a cron line or chmod mode, decode a JWT, work "
                 "out a CIDR range, convert hex/rgb colours, explain an HTTP status, and convert MB/GB/GiB.")


# ---------------------------------------------------------------------------------------------------------------------
# Error explainer
# ---------------------------------------------------------------------------------------------------------------------

# (pattern on the error text, what it means, what to try)
_KNOWN: list[tuple[re.Pattern, str, str]] = [(re.compile(p, re.I | re.M), a, b) for p, a, b in [
    (r"ModuleNotFoundError: No module named '([\w.]+)'", "Python can't find the package '{0}'.",
     "Install it in the environment you're running (`pip install {0}`; the pip name can differ), and check you "
     "activated the right venv."),
    (r"ImportError: cannot import name '(\w+)'", "The module exists but has no '{0}' (renamed, removed, or a circular "
     "import).", "Check the installed version's docs, and look for two modules importing each other."),
    (r"AttributeError: 'NoneType' object has no attribute '(\w+)'", "Something you expected to be an object is None, "
     "so .{0} fails.", "Find where that variable is set; a function probably returned None (missing return, failed "
     "lookup)."),
    (r"AttributeError: '(\w+)' object has no attribute '(\w+)'", "A {0} has no .{1}.",
     "Check the spelling and the type you actually got (print type(x)); the API may have changed between versions."),
    (r"KeyError: (.+)$", "A dict lookup for {0} found no such key.",
     "Use .get() with a default, or check where the dict is filled; the key may differ in case or type."),
    (r"IndexError: (?:list )?index out of range", "You indexed past the end of a list.",
     "Check the length first; an empty result is the usual cause."),
    (r"TypeError: '(\w+)' object is not (subscriptable|iterable|callable)", "A {0} isn't {1}.",
     "Usually None or a number where a list/dict/function was expected; check the value just before this line."),
    (r"TypeError: (\w+)\(\) (?:missing \d+ required positional argument|takes \d+ positional arguments? but \d+ "
     r"(?:were|was) given)", "{0}() was called with the wrong arguments.",
     "Compare the call with the function's signature (a missing `self` is common)."),
    (r"TypeError: unsupported operand type\(s\) for (.+)", "An operation mixed incompatible types ({0}).",
     "Convert one side (int(), str(), float()); a None often sneaks in."),
    (r"ValueError: invalid literal for int\(\) with base 10: (.+)", "int() got {0}, which isn't a whole number.",
     "Strip whitespace, handle empty strings, or use float() for decimals."),
    (r"(?:json\.decoder\.)?JSONDecodeError: (.+)", "The text isn't valid JSON ({0}).",
     "Print the raw text: it's often an HTML error page or an empty response, not JSON."),
    (r"FileNotFoundError: .*?'(.+?)'", "No file at '{0}'.",
     "Relative paths depend on the folder you run from; use an absolute path or Path(__file__).parent."),
    (r"PermissionError: .*?'(.+?)'", "Not allowed to access '{0}'.",
     "Check ownership/permissions (ls -l), whether another program has it open, or if it's a folder."),
    (r"IsADirectoryError", "A folder was opened as if it were a file.", "Point at a file inside it."),
    (r"UnicodeDecodeError: '(\w+)' codec", "The file isn't in {0} encoding.",
     "Open it with encoding='utf-8' (or the real encoding), or errors='replace'."),
    (r"RecursionError", "A function called itself too deeply.", "Look for a missing base case or two functions "
     "calling each other."),
    (r"IndentationError|TabError", "Inconsistent indentation.", "Use 4 spaces everywhere; your editor can convert "
     "tabs."),
    (r"SyntaxError: (.+)", "Python couldn't parse the code ({0}).", "Look at the line shown and the one before it: "
     "an unclosed bracket or quote is the usual culprit."),
    (r"NameError: name '(\w+)' is not defined", "'{0}' is used before it exists.",
     "A typo, a missing import, or it's defined in another scope."),
    (r"ZeroDivisionError", "Division by zero.", "Guard the divisor (if x == 0)."),
    (r"MemoryError|CUDA out of memory|OutOfMemoryError", "Ran out of memory.",
     "Process in smaller batches, free unused objects, or lower the batch/model size."),
    (r"ConnectionRefusedError|ECONNREFUSED|Connection refused", "Nothing is listening at that address.",
     "Start the server, and check host/port (localhost vs the container name, the right port)."),
    (r"(?:Name or service not known|getaddrinfo failed|NameResolutionError|ENOTFOUND)", "The hostname doesn't resolve.",
     "Check the spelling, your internet/DNS, or VPN."),
    (r"(?:TimeoutError|timed out|ETIMEDOUT|ReadTimeout)", "Something took too long to answer.",
     "Check the service is up and reachable; raise the timeout only if it is just slow."),
    (r"SSLError|CERTIFICATE_VERIFY_FAILED|certificate verify failed", "The TLS certificate couldn't be verified.",
     "Update certifi/CA certificates, or check for a proxy intercepting HTTPS. Don't turn verification off."),
    (r"(?:EADDRINUSE|Address already in use)", "The port is already taken.",
     "Stop the other process or use another port (ask me \"is port N in use\" to see what holds it)."),
    (r"OperationalError: database is locked", "SQLite is locked by another writer.",
     "Close other connections, keep transactions short, or enable WAL mode."),
    (r"(?:command not found|is not recognized as an internal or external command)", "The shell can't find that "
     "program.", "Install it or add its folder to PATH."),
    (r"fatal: not a git repository", "You're not inside a git repository.", "cd into the project, or run git init."),
    (r"(?:non-fast-forward|Updates were rejected because the tip)", "The remote has commits you don't.",
     "git pull --rebase, fix any conflicts, then push. Avoid --force on shared branches."),
    (r"CONFLICT \(content\)", "A merge conflict.", "Edit the files with <<<<<<< markers, git add them, then continue."),
    (r"npm ERR! code ERESOLVE|ERESOLVE unable to resolve", "npm found conflicting peer dependencies.",
     "Align the versions; --legacy-peer-deps works around it."),
    (r"Cannot find module '(.+?)'", "Node can't find '{0}'.", "npm install it, and check the path and file "
     "extension."),
    (r"TypeError: Cannot read propert(?:y|ies) of (undefined|null)", "JavaScript read a property of {0}.",
     "Optional chaining (a?.b) or check the value first; the data usually hasn't loaded yet."),
    (r"ReferenceError: (\w+) is not defined", "'{0}' doesn't exist in this scope.", "Import or declare it."),
    (r"NullPointerException", "Java used a null reference.", "Check which variable on that line is null."),
    (r"Segmentation fault|SIGSEGV", "The program touched memory it doesn't own.",
     "In C/C++ check pointers and bounds; in Python it's usually a native extension, so update or reinstall it."),
    (r"Killed$|exit code 137|OOMKilled", "The OS killed the process, almost always for using too much memory.",
     "Reduce memory use or give it more."),
]]

_PY_FRAME = re.compile(r'File "(.+?)", line (\d+)(?:, in (.+))?')
_JS_FRAME = re.compile(r"at (?:(.+?) \()?(.+?):(\d+):(\d+)\)?$", re.M)
_EXC_LINE = re.compile(r"^(?:[\w.]+\.)?([A-Z]\w*(?:Error|Exception|Exit|Interrupt|Warning)|KeyError)(?::\s*(.*))?$",
                       re.M)


def explain_error(text: str) -> dict:
    """Explain error.

    Args:
        text (str): The text to work on.

    Returns:
        dict: The text.
    """
    text = (text or "").strip()
    out: dict[str, Any] = {"exception": None, "message": None, "where": None, "meaning": None, "fix": None,
                           "your_frame": None}
    frames = _PY_FRAME.findall(text)
    if frames:
        mine = [f for f in frames if "site-packages" not in f[0] and "/lib/python" not in f[0]
                and "<frozen" not in f[0]]
        f = (mine or frames)[-1]
        out["where"] = f"{f[0]}, line {f[1]}" + (f", in {f[2]}" if f[2] else "")
        if mine and mine[-1] != frames[-1]:
            out["your_frame"] = out["where"]
            last = frames[-1]
            out["where"] = f"{last[0]}, line {last[1]} (raised inside a library; your code called it from " \
                           f"{f[0]}, line {f[1]})"
    else:
        js = _JS_FRAME.findall(text)
        if js:
            f = next((j for j in js if "node_modules" not in j[1] and not j[1].startswith("node:")), js[0])
            out["where"] = f"{f[1]}, line {f[2]}, column {f[3]}" + (f", in {f[0]}" if f[0] else "")
    exc = None
    for m in _EXC_LINE.finditer(text):
        exc = m
    if exc:
        out["exception"], out["message"] = exc.group(1), (exc.group(2) or "").strip() or None
    for rx, meaning, fix in _KNOWN:
        m = rx.search(text)
        if m:
            g = [x.strip() for x in m.groups() if x] if m.groups() else []
            try:
                out["meaning"], out["fix"] = meaning.format(*g), fix.format(*g)
            except (IndexError, KeyError):
                out["meaning"], out["fix"] = meaning, fix
            break
    out["recognised"] = out["meaning"] is not None
    return out


def format_error(r: dict) -> str:
    """Format error as text.

    Args:
        r (dict): The r.

    Returns:
        str: The formatted error.
    """
    if not r["exception"] and not r["recognised"]:
        return ("I couldn't recognise that error. Paste the full traceback (from \"Traceback\" to the last line) and "
                "I'll pinpoint it.")
    head = r["exception"] or "Error"
    text = head + (f": {r['message']}" if r.get("message") else "") + "."
    if r.get("where"):
        text += f" It happened at {r['where']}."
    if r.get("meaning"):
        text += f" Meaning: {r['meaning']} Try: {r['fix']}"
    else:
        text += " I don't have a stock explanation for this one; the message and that line are the place to start."
    return text
