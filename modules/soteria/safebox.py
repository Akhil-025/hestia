"""
modules/soteria/safebox.py

Copies of your documents that ransomware can't use against you: encrypted, in versions, on a disk or in a cloud folder of your
choice. Only what changed is copied. When many files suddenly turn into noise, no old copy is thrown away and you hear of it.
"""
from __future__ import annotations

import hmac
import json
import logging
import os
import re
import time
import zlib
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

logger = logging.getLogger(__name__)
_PIECE = 4 << 20
_SKIP = {"node_modules", "__pycache__", ".git", "venv", ".venv", "$recycle.bin", "system volume information", "appdata", ".cache"}
_DENSE = {".zip", ".7z", ".rar", ".gz", ".jpg", ".jpeg", ".png", ".webp", ".heic", ".mp3", ".mp4", ".mkv", ".mov", ".m4a", ".docx", ".xlsx", ".pptx", ".pdf", ".epub", ".apk", ".gif", ".avi", ".flac", ".ogg", ".odt"}
#: How a file of each kind begins; an encrypted one doesn't.
_BEGIN = {".pdf": b"%PDF", ".docx": b"PK", ".xlsx": b"PK", ".pptx": b"PK", ".zip": b"PK", ".jpg": b"\xff\xd8", ".jpeg": b"\xff\xd8", ".png": b"\x89PNG", ".gif": b"GIF", ".mp3": (b"ID3", b"\xff"), ".epub": b"PK", ".odt": b"PK"}


class SafeBox:
    """A folder with encrypted copies."""

    def __init__(self, folder: Any, words: str, clock: Callable[[], float] = time.time) -> None:
        """Open it, or make it.

        Args:
            folder (Any): The disk or folder that you chose; the copies go into ``hestia-safebox`` there.
            words (str): The recovery phrase.
            clock (Callable[[], float]): The time; for tests. Defaults to ``time.time``.

        Raises:
            ValueError: When the folder isn't there, or the phrase is another one.
        """
        root = Path(folder).expanduser()
        if not root.is_dir():
            raise ValueError(f"{root} isn't there. Is the disk plugged in?")
        self.home, self._clock = root / "hestia-safebox", clock
        (self.home / "pieces").mkdir(parents=True, exist_ok=True)
        (self.home / "days").mkdir(exist_ok=True)
        f = self.home / "box.json"
        if f.is_file():
            d = json.loads(f.read_text(encoding="utf-8"))
            self._keys(words, bytes.fromhex(d["salt"]))
            if not hmac.compare_digest(d["check"], self._check()):
                raise ValueError("This safe box was made with another recovery phrase")
        else:
            salt = os.urandom(16)
            self._keys(words, salt)
            f.write_text(json.dumps({"about": "Encrypted copies made by Hestia. Say \"restore from my safe box\", or see docs/OPERATIONS.md.", "salt": salt.hex(), "check": self._check()}), encoding="utf-8")

    def _keys(self, words: str, salt: bytes) -> None:
        """Make the keys from the phrase.

        Args:
            words (str): It.
            salt (bytes): The box's own salt.
        """
        k = Scrypt(salt=salt, length=64, n=2 ** 15, r=8, p=1).derive(" ".join(words.lower().split()).encode())
        self._box, self._name = AESGCM(k[:32]), k[32:]

    def _check(self) -> str:
        """Tells whether the phrase is right without giving it away.

        Say, for example: "check the security of my laptop".

        Returns:
            str: A mark.
        """
        return hmac.new(self._name, b"hestia safe box", "sha256").hexdigest()

    # -- pieces ----------------------------------------------------------------------------------------------------------------
    def _put(self, data: bytes) -> str:
        """Keep a piece, once.

        Args:
            data (bytes): It.

        Returns:
            str: Its name.
        """
        name = hmac.new(self._name, data, "sha256").hexdigest()
        p = self.home / "pieces" / name[:2] / name
        if not p.is_file():
            p.parent.mkdir(exist_ok=True)
            n = os.urandom(12)
            part = p.with_suffix(".part")
            part.write_bytes(n + self._box.encrypt(n, zlib.compress(data, 3), name.encode()))
            part.replace(p)
        return name

    def _get(self, name: str) -> bytes:
        """Read a piece.

        Args:
            name (str): Its name.

        Returns:
            bytes: It.

        Raises:
            ValueError: When it is damaged or missing.
        """
        try:
            raw = (self.home / "pieces" / name[:2] / name).read_bytes()
            data = zlib.decompress(self._box.decrypt(raw[:12], raw[12:], name.encode()))
        except (OSError, InvalidTag, zlib.error) as exc:
            raise ValueError("A piece in the safe box is damaged or missing") from exc
        return data

    # -- days ------------------------------------------------------------------------------------------------------------------
    def days(self) -> list[str]:
        """The copies there are.

        Returns:
            list[str]: Their names, "2026-12-27 183000", the oldest first.
        """
        return sorted(p.stem for p in (self.home / "days").glob("*.day"))

    def day(self, name: str) -> dict:
        """What one copy holds.

        Args:
            name (str): Its name.

        Returns:
            dict: ``files``: path to ``size``, ``at``, ``pieces`` and ``noise``; ``alarm`` and ``lost``.

        Raises:
            ValueError: When it can't be read.
        """
        try:
            raw = (self.home / "days" / f"{name}.day").read_bytes()
            return json.loads(zlib.decompress(self._box.decrypt(raw[:12], raw[12:], b"day")))
        except (OSError, InvalidTag, zlib.error, ValueError) as exc:
            raise ValueError(f"The copy of {name} can't be read") from exc

    def _files(self, folders: Iterable[Path], most: int) -> Iterator[tuple[Path, os.stat_result]]:
        """The files to copy.

        Args:
            folders (Iterable[Path]): Where.
            most (int): The largest file in bytes.

        Yields:
            tuple[Path, os.stat_result]: Each with its size and time.
        """
        for root in folders:
            for at, dirs, names in os.walk(root):
                here = Path(at)
                dirs[:] = [d for d in dirs if d.lower() not in _SKIP and not (here / d).is_symlink() and (here / d) != self.home]
                for n in names:
                    p = here / n
                    try:
                        s = p.lstat()
                    except OSError:
                        continue
                    if p.is_symlink() or s.st_size > most or n.lower() in ("thumbs.db", "desktop.ini", ".ds_store") or getattr(s, "st_file_attributes", 0) & 0x400000:
                        continue                                 # 0x400000: only in the cloud; reading it would download it
                    yield p, s

    def copy(self, folders: Iterable[Path], keep: int = 30, most: int = 2 << 30, alive: Callable[[], None] = lambda: None) -> dict:
        """Make a copy of what changed.

        Args:
            folders (Iterable[Path]): Your folders.
            keep (int): How many copies stay. Defaults to ``30``.
            most (int): The largest file. Defaults to 2 GB.
            alive (Callable[[], None]): Called now and then; stops the work by raising. Optional.

        Returns:
            dict: ``name``, ``files``, ``new``, ``mb``, ``skipped``, ``noise`` and ``alarm`` (many files turned into noise).

        Raises:
            ValueError: When none of the folders is there.
        """
        roots = [Path(f).expanduser().resolve() for f in folders]
        roots = [r for r in roots if r.is_dir()]
        if not roots:
            raise ValueError("None of the folders for the safe box is there")
        days = self.days()
        try:
            old = self.day(days[-1])["files"] if days else {}
        except ValueError:
            old = {}
        files, new, size, skipped, turned = {}, 0, 0, 0, 0
        for p, s in self._files(roots, most):
            alive()
            key, was = str(p), old.get(str(p))
            if was and was["size"] == s.st_size and was["at"] == s.st_mtime_ns:
                files[key] = was
                continue
            pieces, first = [], b""
            try:
                with p.open("rb") as f:
                    while part := f.read(_PIECE):
                        first = first or part[:65536]
                        pieces.append(self._put(part))
                        size += len(part)
            except OSError:
                skipped += 1
                if was:
                    files[key] = was                             # locked right now: the last copy stays the valid one
                continue
            noise = _noisy(p.suffix.lower(), first)
            turned += bool(noise and was and not was.get("noise"))
            files[key] = {"size": s.st_size, "at": s.st_mtime_ns, "pieces": pieces, "noise": noise}
            new += 1
        lost = sum(1 for k in old if k not in files)
        fresh = [k for k in files if k not in old]
        odd = len(old) >= 20 and lost >= max(20, len(old) * 0.3) and sum(files[k].get("noise", False) or bool(re.search(r"\.(?:locked|encrypted|crypt\w*|enc|lock\w*|\w*ransom\w*)$", k, re.I)) for k in fresh) >= lost * 0.5
        alarm = turned >= max(15, len(old) * 0.1) or odd
        name = time.strftime("%Y-%m-%d %H%M%S", time.localtime(self._clock()))
        n = os.urandom(12)
        to = self.home / "days" / f"{name}.day"
        to.with_suffix(".part").write_bytes(n + self._box.encrypt(n, zlib.compress(json.dumps({"files": files, "alarm": alarm, "lost": lost, "at": self._clock()}).encode()), b"day"))
        to.with_suffix(".part").replace(to)
        if not alarm:
            self.thin(keep)
        return {"name": name, "files": len(files), "new": new, "mb": round(size / 1e6, 1), "skipped": skipped, "noise": turned, "alarm": alarm}

    def thin(self, keep: int = 30) -> int:
        """Throw away the oldest copies and the pieces that no copy needs. Nothing goes for 45 days after an alarm.

        Args:
            keep (int): How many stay. Defaults to ``30``.

        Returns:
            int: How many copies went.
        """
        days = self.days()
        gone = days[:-keep] if keep > 0 else []
        if not gone:
            return 0
        try:
            every = {d: self.day(d) for d in days}
        except ValueError:
            logger.warning("A copy in the safe box can't be read, so nothing is thrown away.")
            return 0
        if any(d.get("alarm") and self._clock() - float(d.get("at") or 0) < 45 * 86400 for d in every.values()):
            return 0                                             # what came before the alarm may be all that is left
        stay = [v for d, v in every.items() if d not in gone]
        need = {x for d in stay for f in d["files"].values() for x in f["pieces"]}
        for d in gone:
            (self.home / "days" / f"{d}.day").unlink(missing_ok=True)
        for p in (self.home / "pieces").glob("??/*"):
            if p.name not in need:
                p.unlink(missing_ok=True)
        return len(gone)

    def find(self, words: str, day: str = "") -> tuple[str, list[str]]:
        """Files in a copy by their name.

        Args:
            words (str): Part of the name; "" for all.
            day (str): The copy; the newest without an alarm when empty. Defaults to ``''``.

        Returns:
            tuple[str, list[str]]: The copy and the paths.

        Raises:
            ValueError: When there is no copy.
        """
        days = [d for d in self.days() if d.startswith(day)]
        for d in reversed(days):
            got = self.day(d)
            if got.get("alarm") and not day:
                continue
            hit = [k for k in got["files"] if words.lower() in Path(k.replace("\\", "/")).name.lower()]
            if hit or not words:
                return d, sorted(hit)
        if not days:
            raise ValueError("There is no copy" + (f" of {day}" if day else " yet. Say \"copy my documents to the safe box\""))
        return days[-1], []

    def back(self, day: str, paths: Iterable[str], to: Path) -> tuple[int, list[str]]:
        """Take files out into a new folder; nothing is overwritten.

        Args:
            day (str): The copy.
            paths (Iterable[str]): As they are named there.
            to (Path): The folder.

        Returns:
            tuple[int, list[str]]: How many came back, and those that couldn't.
        """
        rows, n, bad = self.day(day)["files"], 0, []
        for k in paths:
            clean = [re.sub(r"[<>:\"|?*]", "_", x) for x in k.replace("\\", "/").split("/") if x not in ("", ".", "..")]
            p = to.joinpath(*clean[-6:])
            i = 2
            while p.exists():
                p = p.with_name(f"{Path(clean[-1]).stem} ({i}){Path(clean[-1]).suffix}")
                i += 1
            try:
                p.parent.mkdir(parents=True, exist_ok=True)
                h = 0
                with p.open("xb") as f:
                    for x in rows[k]["pieces"]:
                        h += f.write(self._get(x))
                if h != rows[k]["size"]:
                    raise ValueError("incomplete")
                os.utime(p, ns=(rows[k]["at"], rows[k]["at"]))
                n += 1
            except (OSError, ValueError, KeyError):
                p.unlink(missing_ok=True)
                bad.append(k)
        return n, bad

    def prove(self, some: int = 20) -> int:
        """Open files of the newest copy at random and compare them with their marks.

        Args:
            some (int): How many. Defaults to ``20``.

        Returns:
            int: How many are whole.

        Raises:
            ValueError: When one isn't.
        """
        import random
        day = self.days()
        rows = list(self.day(day[-1])["files"].values()) if day else []
        for f in random.sample(rows, min(some, len(rows))):
            for x in f["pieces"]:
                if hmac.new(self._name, self._get(x), "sha256").hexdigest() != x:
                    raise ValueError("A piece in the safe box is damaged")
        return min(some, len(rows))


def _noisy(ending: str, first: bytes) -> bool:
    """Whether a file looks encrypted.

    Args:
        ending (str): Its ending.
        first (bytes): How it begins.

    Returns:
        bool: True if so.
    """
    if len(first) < 1024:
        return False
    if ending in _BEGIN:
        return not first.startswith(_BEGIN[ending])
    return ending not in _DENSE and len(zlib.compress(first, 1)) > 0.985 * len(first)


def places() -> list[tuple[str, str]]:
    """Where a safe box could go on this computer: other disks, and folders that a cloud keeps in step.

    Returns:
        list[tuple[str, str]]: What it is and its path.
    """
    import psutil
    out = []
    for name, ps in (("Google Drive", ("G:/My Drive", "~/Google Drive/My Drive", "~/My Drive")), ("OneDrive", (os.environ.get("OneDrive", ""), "~/OneDrive")), ("Dropbox", ("~/Dropbox",))):
        for p in ps:
            if p and Path(p).expanduser().is_dir():
                out.append((name, str(Path(p).expanduser())))
                break
    own = Path.home().anchor.lower()
    for d in psutil.disk_partitions():
        if d.fstype and d.mountpoint.lower() != own and "cdrom" not in d.opts and (os.name == "nt" or d.mountpoint.startswith(("/media/", "/run/media/", "/mnt/", "/Volumes/"))):
            out.append(("Disk", d.mountpoint))
    return out
