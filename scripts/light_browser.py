#!/usr/bin/env python3
"""
scripts/light_browser.py

Installs the light browser (Obscura) that Hestia reads web pages with. Without it she uses Chromium for all of them, as before.

    python scripts/light_browser.py --install    download it (about 73 MB), check it and unpack it into data/light_browser
    python scripts/light_browser.py --test       read a page with it
    python scripts/light_browser.py --remove     delete it
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
_FILES = frozenset({"obscura", "obscura-worker", "obscura.exe", "obscura-worker.exe", "vcruntime140.dll", "vcruntime140_1.dll"})


def unpack(archive: Path, to: Path) -> list[str]:
    """Take the program out of its archive, and nothing else.

    Args:
        archive (Path): The download.
        to (Path): The folder.

    Returns:
        list[str]: What was unpacked.
    """
    to.mkdir(parents=True, exist_ok=True)
    done = []
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            for n in z.namelist():
                if n in _FILES:
                    with z.open(n) as src, (to / n).open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    done.append(n)
    else:
        with tarfile.open(archive) as t:
            for m in t.getmembers():
                if m.isfile() and m.name.removeprefix("./") in _FILES and (src2 := t.extractfile(m)) is not None:
                    n = m.name.removeprefix("./")
                    with src2, (to / n).open("wb") as dst:
                        shutil.copyfileobj(src2, dst)
                    (to / n).chmod(0o755)
                    done.append(n)
    return done


def install(get: Optional[Callable[[str, Path], object]] = None) -> int:
    """Download, check and unpack it.

    Args:
        get (Optional[Callable[[str, Path], object]]): Saves an address into a file. Optional.

    Returns:
        int: 0 when it worked.
    """
    from core import light_browser as lb
    b = lb.build()
    if b is None:
        print("There is no build for this computer. Hestia goes on with Chromium.")
        return 1
    if lb.program() is not None:
        print("It is installed already.")
        return 0
    name, want = b
    url = lb.ADDRESS.format(version=lb.VERSION, name=name)
    print(f"Downloading {url}\n(Apache-2.0, by h4ckf0r0day. The packages called \"obscura\" on npm and PyPI are other programs.)")
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / name
        try:
            (get or urllib.request.urlretrieve)(url, f)                          # type: ignore[operator]
        except OSError as exc:
            print(f"The download didn't work: {type(exc).__name__}.")
            return 1
        h = hashlib.sha256()
        with f.open("rb") as src:
            while part := src.read(1 << 20):
                h.update(part)
        if h.hexdigest() != want:
            print("The download isn't the file that was checked for Hestia, so I deleted it and installed nothing.")
            return 1
        fresh = lb.FOLDER / (lb.VERSION + ".new")
        shutil.rmtree(fresh, ignore_errors=True)
        unpack(f, fresh)
        shutil.rmtree(lb.FOLDER / lb.VERSION, ignore_errors=True)
        os.replace(fresh, lb.FOLDER / lb.VERSION)
    print("Installed. Restart Hestia; she uses it by herself.")
    return 0


def test() -> int:
    """Read a page.

    Returns:
        int: 0 when it worked.
    """
    from core.light_browser import LightBrowser
    b = LightBrowser()
    if not b.ready():
        print("It isn't installed. Run: python scripts/light_browser.py --install")
        return 1
    b.text("https://pypi.org/project/numpy/", 200)                  # the first start is slower: Windows looks through a new program
    b = LightBrowser()
    t = b.text("https://pypi.org/project/scipy/", 200)
    print(f"It works, {b.state()['seconds']} seconds: {t}" if t else "It started, but couldn't read the test page. Are you online? Windows may also have blocked it: look into Windows Security > Protection history.")
    return 0 if t else 1


def main(argv: Optional[list[str]] = None) -> int:
    """The command line.

    Args:
        argv (Optional[list[str]]): The arguments. Optional.

    Returns:
        int: 0 when it worked.
    """
    ap = argparse.ArgumentParser(description="The light browser for reading web pages.")
    ap.add_argument("--install", action="store_true", help="download, check and unpack it")
    ap.add_argument("--test", action="store_true", help="read a page with it")
    ap.add_argument("--remove", action="store_true", help="delete it")
    a = ap.parse_args(argv)
    from core import light_browser as lb
    if a.remove:
        shutil.rmtree(lb.FOLDER, ignore_errors=True)
        print("Removed. Hestia reads with Chromium again after a restart.")
        return 0
    if a.install:
        return install() or test()
    return test()


if __name__ == "__main__":
    raise SystemExit(main())
