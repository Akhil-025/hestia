"""
core/safe_backup.py

Encrypted copies of everything Hestia knows, made to be kept somewhere else: a USB disk, a synchronised folder, another
computer. Each copy is opened and checked before it counts, and old ones are thinned out.

The key comes from a recovery phrase. Hestia keeps the phrase in the vault; **write it down as well**, because without it
nobody can open a copy, Hestia included. ``python scripts/backup.py restore FILE`` works on an empty computer.
"""
from __future__ import annotations

import os
import secrets
import tempfile
import time
from pathlib import Path
from typing import Optional

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

_MARK, _PART = b"HESTIA-BACKUP-1\n", 4 << 20
_WORDS = "amber anchor apple arrow autumn basil beacon birch bridge bronze cactus candle canyon cedar cinder clover cobalt comet copper coral cotton crane crystal dawn delta desert drum eagle ember falcon feather fern flint forest fossil garnet ginger glacier granite harbor harvest hazel heron honey island ivory jasmine kettle lantern laurel lemon lilac linen lotus lunar maple marble meadow mint mirror mosaic nectar nickel north oak oasis ocean olive onyx opal orbit orchid otter pearl pebble pepper pine planet plum prairie quartz quill raven reef river robin saffron sage salmon sand sapphire shadow silver slate smoke snow sparrow spring stone storm sugar summit sunset thistle thunder tide timber topaz tulip tundra valley velvet violet walnut water willow winter zephyr zinc".split()


def phrase() -> str:
    """A new recovery phrase.

    Returns:
        str: Ten words, about seventy bits, which is far more than can be guessed against a slow key.
    """
    return " ".join(secrets.choice(_WORDS) for _ in range(10))


def _key(words: str, salt: bytes) -> bytes:
    """The key made from a phrase.

    Args:
        words (str): The phrase.
        salt (bytes): Random bytes that make each key different.

    Returns:
        bytes: 32 bytes.
    """
    return Scrypt(salt=salt, length=32, n=2 ** 15, r=8, p=1).derive(" ".join(words.lower().split()).encode())


def seal(source: Path, target: Path, words: str) -> None:
    """Encrypt a file.

    Args:
        source (Path): The file.
        target (Path): The encrypted copy.
        words (str): The recovery phrase.
    """
    salt = os.urandom(16)
    box, part = AESGCM(_key(words, salt)), target.with_name(target.name + ".part")
    with source.open("rb") as f, part.open("wb") as out:
        out.write(_MARK + salt)
        n, chunk = 0, f.read(_PART)
        while True:
            after = f.read(_PART)
            head = n.to_bytes(8, "big") + (b"\x01" if not after else b"\x00")       # order and end can't be changed unnoticed
            nonce = os.urandom(12)
            data = box.encrypt(nonce, chunk, head)
            out.write(nonce + len(data).to_bytes(4, "big") + data)
            if not after:
                break
            n, chunk = n + 1, after
    part.replace(target)


def unseal(source: Path, target: Path, words: str) -> None:
    """Decrypt a copy.

    Args:
        source (Path): The encrypted copy.
        target (Path): Where the archive goes.
        words (str): The recovery phrase.

    Raises:
        ValueError: When the phrase is wrong or the file is damaged.
    """
    with source.open("rb") as f, target.open("wb") as out:
        if f.read(len(_MARK)) != _MARK:
            raise ValueError("That is not an encrypted Hestia backup")
        box, n, ended = AESGCM(_key(words, f.read(16))), 0, False
        while nonce := f.read(12):
            data = f.read(int.from_bytes(f.read(4), "big"))
            here = f.tell()
            last = not f.read(1)
            f.seek(here)
            try:
                out.write(box.decrypt(nonce, data, n.to_bytes(8, "big") + (b"\x01" if last else b"\x00")))
            except InvalidTag:
                raise ValueError("The recovery phrase is wrong" if n == 0 else "The file is damaged or incomplete") from None
            n, ended = n + 1, last
        if not ended:
            raise ValueError("The file is incomplete")


def make(root: Path, folder: Path, words: str, keep: int = 8) -> dict:
    """Make a copy, open it again to prove that it can be restored, and thin out old ones.

    Args:
        root (Path): Hestia's folder.
        folder (Path): Where copies are kept.
        words (str): The recovery phrase.
        keep (int): How many to keep. Defaults to ``8``.

    Returns:
        dict: ``file``, ``mb`` and ``seconds``.

    Raises:
        RuntimeError: When the check fails; the bad copy is deleted.
    """
    from core import data_export
    folder.mkdir(parents=True, exist_ok=True)
    started, to = time.time(), folder / f"hestia-{time.strftime('%Y%m%d-%H%M%S')}.hestia"
    with tempfile.TemporaryDirectory(prefix="hestia-backup-") as tmp:
        plain = data_export.export(root=root, out_dir=Path(tmp), include_config=True)
        seal(plain, to, words)
        again = Path(tmp) / "check.zip"
        try:
            unseal(to, again, words)
            found = data_export.verify(again)
        except ValueError as exc:
            to.unlink(missing_ok=True)
            raise RuntimeError(f"The new backup can't be opened: {exc}") from exc
        if not found.ok:
            to.unlink(missing_ok=True)
            raise RuntimeError(f"The new backup is not complete: {found.summary()}")
    rows = sorted(folder.glob("hestia-*.hestia"))
    for old in rows[:-keep] if keep > 0 else []:
        old.unlink()
    return {"file": str(to), "mb": round(to.stat().st_size / 1e6, 1), "seconds": round(time.time() - started, 1)}


def restore(file: Path, root: Path, words: str) -> Optional[object]:
    """Bring everything back from a copy. What is there now is kept aside by ``core.data_export``.

    Args:
        file (Path): The copy.
        root (Path): Hestia's folder.
        words (str): The recovery phrase.

    Returns:
        Optional[object]: What ``data_export.restore`` says.
    """
    from core import data_export
    with tempfile.TemporaryDirectory(prefix="hestia-restore-") as tmp:
        plain = Path(tmp) / "archive.zip"
        unseal(file, plain, words)
        return data_export.restore(plain, root=root, yes=True)
