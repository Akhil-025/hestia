"""
core/sandbox.py

Runs generated Python away from your files.

With Docker the program gets its own container: no network, a read-only system, no privileges, limited memory and
processors. On Linux without Docker it gets namespaces without a network plus hard limits. Anywhere else it only runs in an
empty folder with a time limit, which keeps out accidents but not malice, so that is refused unless you say it is fine.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path


@dataclass
class Ran:
    """What came of a program."""

    ok: bool
    out: str
    err: str = ""
    level: str = ""
    files: dict[str, bytes] = field(default_factory=dict)


@lru_cache(maxsize=1)
def level() -> str:
    """How well programs can be shut in on this computer.

    Returns:
        str: ``container``, ``namespace`` or ``folder``.
    """
    if shutil.which("docker"):
        try:
            if subprocess.run(["docker", "info", "--format", "{{.OSType}}"], capture_output=True, text=True, timeout=10, encoding="utf-8", errors="replace").stdout.strip() == "linux":
                return "container"
        except (OSError, subprocess.TimeoutExpired):
            pass
    if sys.platform.startswith("linux") and shutil.which("unshare") and shutil.which("setpriv"):
        try:
            if subprocess.run(["unshare", "--user", "--map-root-user", "--net", "--pid", "--mount", "--fork", "sh", "-c", "mount -o remount,bind,ro /"], capture_output=True, timeout=10).returncode == 0:
                return "namespace"
        except (OSError, subprocess.TimeoutExpired):
            pass
    return "folder"


_LIMITS = """
import resource, sys, runpy
m = {memory} * 1024 * 1024
for what, n in ((resource.RLIMIT_AS, m), (resource.RLIMIT_CPU, {seconds}), (resource.RLIMIT_FSIZE, 50 * 1024 * 1024), (resource.RLIMIT_NOFILE, 128)):
    resource.setrlimit(what, (n, n))
sys.argv = ["main.py"]
runpy.run_path("main.py", run_name="__main__")
"""


def run(code: str, *, files: dict[str, bytes] | None = None, seconds: int = 20, memory: int = 1024, allow_weak: bool = False, image: str = "python:3.12-slim") -> Ran:
    """Run a Python program.

    Args:
        code (str): The program.
        files (dict[str, bytes] | None): Files it may read, by name. Optional.
        seconds (int): Longest run. Defaults to ``20``.
        memory (int): Most memory in MB. Defaults to ``1024``.
        allow_weak (bool): Run it even where it can only be put in a folder. Defaults to ``False``.
        image (str): The container image. Defaults to ``'python:3.12-slim'``.

    Returns:
        Ran: Its output and the files it wrote.
    """
    how = level()
    if how == "folder" and not allow_weak:
        return Ran(False, "", "This computer can't shut a program in properly. Install Docker Desktop, or allow it with sandbox.allow_weak in the config.", how)
    with tempfile.TemporaryDirectory(prefix="hestia-box-") as tmp:
        box = Path(tmp)
        (box / "main.py").write_text(code, encoding="utf-8")
        for name, data in (files or {}).items():
            (box / Path(name).name).write_bytes(data)
        before = {p.name for p in box.iterdir()}
        env = {"PATH": os.environ.get("PATH", ""), "HOME": tmp, "TMPDIR": tmp, "PYTHONDONTWRITEBYTECODE": "1", "MPLCONFIGDIR": tmp, "OPENBLAS_NUM_THREADS": "2", **({"SYSTEMROOT": os.environ["SYSTEMROOT"]} if "SYSTEMROOT" in os.environ else {})}
        name = f"hestia-{uuid.uuid4().hex[:10]}"
        if how == "container":
            cmd = ["docker", "run", "--rm", "--name", name, "--network", "none", "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--pids-limit", "64", "--memory", f"{memory}m", "--cpus", "2",
                   "--tmpfs", "/tmp:size=64m", "-v", f"{tmp}:/work", "-w", "/work", "-e", "HOME=/tmp", image, "python", "-I", "main.py"]
        elif how == "namespace":
            (box / ".start.py").write_text(_LIMITS.format(memory=memory, seconds=seconds), encoding="utf-8")
            before.add(".start.py")
            # Show the program's folder in a new place, hide the home folders, Hestia's own data, everyone's temporary files
            # and the other processes (whose environment holds keys), make the rest read-only, and give up every privilege,
            # so that it can't undo any of this.
            spot = next((p for p in ("/mnt", "/srv", "/media", "/home") if Path(p).is_dir() and not Path(sys.prefix).resolve().is_relative_to(p) and not Path(tmp).is_relative_to(p)), "")
            if not spot:
                return Ran(False, "", "This computer has no place to shut a program in.", how)
            env.update(HOME=f"{spot}/box", TMPDIR=f"{spot}/box", MPLCONFIGDIR=f"{spot}/box")
            hide = " && ".join(f"mount -t tmpfs none '{p}'" for p in [*(p for p in _private() if p != spot), *(p for p in ("/tmp", "/var/tmp", "/dev/shm", "/run") if Path(p).is_dir() and not Path(p).is_symlink())] if "'" not in p)
            inner = (f"mount --make-rprivate / 2>/dev/null; mount -t tmpfs none {spot} && mkdir {spot}/box && mount --bind '{tmp}' {spot}/box && {hide} && {{ mount -t proc none /proc 2>/dev/null || mount -t tmpfs none /proc; }} && "
                     f"mount -o remount,bind,ro / && cd {spot}/box && "
                     f"exec setpriv --bounding-set=-all --inh-caps=-all --ambient-caps=-all --no-new-privs '{sys.executable}' -s -E .start.py")
            cmd = ["unshare", "--user", "--map-root-user", "--net", "--pid", "--ipc", "--mount", "--fork", "--kill-child", "sh", "-c", inner]
        else:
            cmd = [sys.executable, "-I", "main.py"]
        try:
            r = subprocess.run(cmd, cwd=tmp, env=env if how != "container" else None, capture_output=True, timeout=seconds + (30 if how == "container" else 5), stdin=subprocess.DEVNULL)
            ok, out, err = r.returncode == 0, r.stdout, r.stderr
        except subprocess.TimeoutExpired as exc:
            if how == "container":
                subprocess.run(["docker", "kill", name], capture_output=True)
            ok, out, err = False, exc.stdout or b"", f"Stopped after {seconds} seconds.".encode()
        made = {}
        for p in box.iterdir():
            if p.name not in before and p.is_file() and not p.is_symlink() and p.stat().st_size < 50_000_000:
                made[p.name] = p.read_bytes()
        return Ran(ok, out.decode("utf-8", "replace")[:20000], err.decode("utf-8", "replace")[-4000:], how, made)


def _private() -> list[str]:
    """Folders a program has no business in.

    Returns:
        list[str]: Home folders and Hestia's own, those that exist and don't hold Python itself.
    """
    out = []
    for p in ("/home", "/root", "/mnt", "/media", "/srv", str(Path.cwd())):
        if Path(p).is_dir() and not Path(sys.executable).resolve().is_relative_to(p) and not Path(sys.prefix).resolve().is_relative_to(p) and not any(p.startswith(o + "/") for o in out):
            out.append(p)
    return out
