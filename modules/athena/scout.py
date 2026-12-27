"""Athena Scout: index every document on the laptop and on any connected drive, so Hestia can answer from files you
have forgotten you have.

How it stays cheap:

* Two passes. A fast walk records names, sizes and dates of every file (os.scandir, cached stat, one database query
  per folder, unchanged folders cost almost nothing). Then text is read from document files in priority order
  (recent, in Documents/Desktop/Downloads, small, PDF/Word first) with a sleep between files, a time budget per run,
  and a pause while the CPU is busy or the laptop is on battery.
* Only what changed is re-read (size + modification time). Identical copies are read once.
* Text goes into a SQLite FTS5 index (BM25 ranking, porter stemming): searching hundreds of thousands of files takes
  milliseconds and needs no embedding model. Only the passages that answer a question are sent to the language model.
* A drive that isn't plugged in keeps its entries (shown as "not connected"); its files are checked again next time.

What it never does: read system folders, program folders, other users' folders, browser profiles, mail stores, key
stores or hidden folders; read files that look like secrets (.env, keys, certificates, password vaults, anything
named credential/secret/password/token); keep text that contains private keys or API tokens; download cloud-only
OneDrive/Dropbox placeholders. Everything stays in data/athena/laptop_index.db on this machine.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import logging
import os
import re
import sqlite3
import string
import sys
import threading
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional
from core.safe_sqlite import SafeConnection

logger = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parents[2]

DOC_EXT = {
    ".pdf", ".docx", ".pptx", ".xlsx", ".odt", ".odp", ".ods", ".epub", ".rtf",
    ".txt", ".md", ".rst", ".tex", ".csv", ".tsv", ".html", ".htm", ".ipynb", ".eml",
}
CODE_EXT = {".py", ".m", ".c", ".cpp", ".h", ".hpp", ".java", ".js", ".ts", ".f90", ".f", ".sce", ".jl", ".r"}
# CAD/engineering files: the name is indexed, and STEP/IGES headers (product names, author, description) are read.
CAD_EXT = {".step", ".stp", ".iges", ".igs", ".stl", ".3mf", ".obj", ".sldprt", ".sldasm", ".slddrw", ".ipt", ".iam",
           ".idw", ".f3d", ".dwg", ".dxf", ".catpart", ".catproduct", ".prt", ".x_t", ".x_b", ".scad", ".fcstd", ".gcode",
           ".inp", ".cdb", ".msh", ".cas", ".dat"}
_HEADER_TEXT = {".step", ".stp", ".iges", ".igs", ".scad", ".inp"}

EXCLUDED_DIRS = {
    # operating systems and programs
    "windows", "program files", "program files (x86)", "programdata", "$recycle.bin", "system volume information",
    "recovery", "msocache", "perflogs", "$windows.~bt", "$windows.~ws", "windows.old", "$sysreset", "intel", "amd",
    "nvidia", "drivers", "boot", "efi",
    "proc", "sys", "dev", "run", "usr", "bin", "sbin", "lib", "lib32", "lib64", "libx32", "etc", "var", "tmp", "srv",
    "opt", "snap", "lost+found", "applications", "system", "cores", "private",
    # per-user program data, caches, mail, browser profiles
    "appdata", "library", "temp", "cache", "caches", ".cache", "thumbnails",
    # developer churn
    "node_modules", "__pycache__", "site-packages", "dist-packages", "venv", ".venv", "env", ".tox", ".mypy_cache",
    ".pytest_cache", ".gradle", ".m2", ".nuget", ".cargo", ".rustup", ".npm", ".yarn", "anaconda3", "miniconda3",
    ".conda", "build", "dist", "target", ".idea", ".vscode",
    # version control, trash
    ".git", ".svn", ".hg", ".trash", ".trashes", "trash", ".trash-1000",
    # secrets
    ".ssh", ".gnupg", ".aws", ".azure", ".kube", ".docker", ".password-store", "keychains",
    # games and media libraries (huge, no documents)
    "steamapps", "steamlibrary", "epic games", "riot games", "origin games",
    # Hestia's own data (indexes, caches, uploaded secrets)
    ".upgrade_backups",
}
_OTHER_USER_DIRS = {"default", "default user", "public", "all users", "defaultapppool", "shared", "guest"}

SECRET_NAMES = [
    ".env", ".env.*", "*.env", "*.pem", "*.key", "*.p12", "*.pfx", "*.jks", "*.keystore", "*.kdbx", "*.kdb", "*.agilekeychain",
    "*.ovpn", "*.gpg", "*.asc", "*.ppk", "id_rsa*", "id_dsa*", "id_ecdsa*", "id_ed25519*", "known_hosts",
    "*credential*", "*secret*", "*password*", "*passwd*", "*token*", "*wallet*", "*recovery*code*", "*.cer", "*.crt",
    "laptop_config.yaml", "google_credentials.json",
]
_SECRET_TEXT = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|\bAKIA[0-9A-Z]{16}\b|\bgh[pousr]_[A-Za-z0-9]{30,}\b|\bsk-[A-Za-z0-9_\-]{20,}\b|"
    r"\bxox[abpr]-[A-Za-z0-9\-]{10,}\b|\bAIza[0-9A-Za-z_\-]{30,}\b")

# Windows: files that exist only in the cloud (OneDrive/Dropbox Files On-Demand). Reading them downloads them.
_FILE_ATTRIBUTE_OFFLINE = 0x1000
_FILE_ATTRIBUTE_RECALL_ON_OPEN = 0x40000
_FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS = 0x400000
_FILE_ATTRIBUTE_HIDDEN, _FILE_ATTRIBUTE_SYSTEM = 0x2, 0x4

PAGE_MARK = "\u27e6p.{}\u27e7"           # ⟦p.3⟧ in stored PDF text, so answers can cite pages
_PAGE_RE = re.compile(r"\u27e6p\.(\d+)\u27e7")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS files (
    id INTEGER PRIMARY KEY,
    path TEXT NOT NULL UNIQUE,
    dir TEXT NOT NULL,
    name TEXT NOT NULL,
    ext TEXT,
    root TEXT,
    size INTEGER,
    mtime REAL,
    kind TEXT,                       -- doc | code | cad | other
    status TEXT,                     -- pending | indexed | named | empty | skipped | secret | error | dup | cloud
    priority REAL DEFAULT 0,
    fingerprint TEXT,
    dup_of INTEGER,
    chars INTEGER DEFAULT 0,
    pages INTEGER DEFAULT 0,
    indexed_at REAL,
    seen_at REAL
);
CREATE INDEX IF NOT EXISTS idx_files_dir ON files(dir);
CREATE INDEX IF NOT EXISTS idx_files_status ON files(status, priority);
CREATE INDEX IF NOT EXISTS idx_files_fp ON files(fingerprint);
CREATE TABLE IF NOT EXISTS roots (
    root TEXT PRIMARY KEY,
    label TEXT,
    kind TEXT,
    last_seen REAL,
    last_scan REAL,
    files INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT);
CREATE VIRTUAL TABLE IF NOT EXISTS doc_fts USING fts5(name, path, body, tokenize='porter unicode61 remove_diacritics 2');
"""


# ------------------------------------------------------------------ settings
@dataclass
class ScoutConfig:
    """Scout config record."""
    db_path: str = str(_ROOT / "data" / "athena" / "laptop_index.db")
    roots: list[str] = field(default_factory=list)        # empty = discover (home + every drive)
    extra_excludes: list[str] = field(default_factory=list)
    include_code: bool = True
    include_network_drives: bool = False
    include_hidden: bool = False
    index_all_names: bool = True                          # find any file by name, documents get their text read
    max_file_mb: float = 60.0
    max_text_file_mb: float = 8.0
    max_chars: int = 200_000                              # text kept per file
    max_pdf_pages: int = 80
    throttle_s: float = 0.02                              # pause between files
    batch_seconds: float = 0.0                            # 0 = no time limit per run
    pause_on_battery: bool = True
    cpu_busy_percent: float = 75.0
    auto_rescan_hours: float = 24.0                       # after your first scan; 0 = only when you ask

    @classmethod
    def load(cls, path: str = "config/laptop_config.yaml") -> "ScoutConfig":
        """Read the settings for the search over your files.

        Args:
            path (str): Filesystem path to work on. Defaults to ``'config/laptop_config.yaml'``.

        Returns:
            'ScoutConfig': What was read.
        """
        cfg = cls()
        try:
            import yaml
            with open(path, "r", encoding="utf-8") as f:
                data = ((yaml.safe_load(f) or {}).get("athena") or {}).get("laptop_scan") or {}
        except Exception:
            data = {}
        for k, v in data.items():
            if hasattr(cfg, k) and v is not None:
                setattr(cfg, k, type(getattr(cfg, k))(v) if not isinstance(getattr(cfg, k), list) else list(v))
        return cfg


# ------------------------------------------------------------------ drives
def _windows_drives(include_network: bool) -> list[tuple[str, str]]:
    """List the drives of a Windows computer.

    Args:
        include_network (bool): Whether to add network drives.

    Returns:
        list[tuple[str, str]]: The drives of a Windows computer.
    """
    import ctypes
    out = []
    mask = ctypes.windll.kernel32.GetLogicalDrives()
    for i, letter in enumerate(string.ascii_uppercase):
        if not mask & (1 << i):
            continue
        root = f"{letter}:\\"
        kind = ctypes.windll.kernel32.GetDriveTypeW(ctypes.c_wchar_p(root))
        # 2 removable, 3 fixed, 4 network, 5 cd-rom, 6 ram disk
        if kind in (2, 3) or (kind == 4 and include_network):
            out.append((root, {2: "removable", 3: "fixed", 4: "network"}[kind]))
    return out


def discover_roots(cfg: ScoutConfig | None = None) -> list[tuple[str, str]]:
    """(path, kind) for the home folder and every connected drive. Kinds: home, fixed, removable, network, volume.

    Args:
        cfg (ScoutConfig | None): Configuration mapping. Optional.

    Returns:
        list[tuple[str, str]]: The entries, each a ``tuple``.
    """
    cfg = cfg or ScoutConfig()
    if cfg.roots:
        return [(str(Path(r).expanduser()), "custom") for r in cfg.roots if Path(r).expanduser().exists()]
    home = str(Path.home())
    roots: list[tuple[str, str]] = [(home, "home")]
    if os.name == "nt":
        try:
            for root, kind in _windows_drives(cfg.include_network_drives):
                roots.append((root, kind))
        except Exception:
            logger.debug("drive discovery failed", exc_info=True)
    else:
        user = os.environ.get("USER") or Path.home().name
        for base in (f"/media/{user}", f"/run/media/{user}", "/media", "/mnt", "/Volumes"):
            try:
                for e in os.scandir(base):
                    if e.is_dir(follow_symlinks=False) and not e.name.startswith("."):
                        if base == "/Volumes" and os.path.realpath(e.path) == "/":
                            continue                    # "Macintosh HD" is the system disk
                        if base == "/media" and e.name == user:
                            continue
                        roots.append((e.path, "removable" if base != "/mnt" else "volume"))
            except OSError:
                continue
    seen, out = set(), []
    for r, k in roots:
        key = os.path.normcase(os.path.abspath(r))
        if key not in seen:
            seen.add(key)
            out.append((r, k))
    return out


# ------------------------------------------------------------------ rules
def is_secret_name(name: str) -> bool:
    """Return whether secret name.

    Args:
        name (str): Name to use.

    Returns:
        bool: True if secret name, otherwise False.
    """
    low = name.lower()
    return any(fnmatch.fnmatch(low, pat) for pat in SECRET_NAMES)


def looks_secret(text: str) -> bool:
    """Whether a text seems to hold a password or key.

    Args:
        text (str): The text to work on.

    Returns:
        bool: True if a text seems to hold a password or key, otherwise False.
    """
    return bool(_SECRET_TEXT.search(text or ""))


def kind_of(ext: str, include_code: bool = True) -> str:
    """Sort a file by its ending: document, code, drawing or other.

    Args:
        ext (str): The ending of the file, such as ``.pdf``.
        include_code (bool): Whether source code counts as a document. Defaults to ``True``.

    Returns:
        str: The group it belongs to.
    """
    if ext in DOC_EXT:
        return "doc"
    if include_code and ext in CODE_EXT:
        return "code"
    if ext in CAD_EXT:
        return "cad"
    return "other"


_BOOST_DIRS = ("documents", "desktop", "downloads", "onedrive", "dropbox", "google drive", "university", "college",
               "thesis", "project", "projects", "papers", "notes", "study", "work", "reports", "course")


def priority(path: str, size: int, mtime: float, ext: str, now: float | None = None) -> float:
    """Higher = read sooner: recent, in a documents-like folder, PDF/Word, not huge.

    Args:
        path (str): Filesystem path to work on.
        size (int): The size of the file in bytes.
        mtime (float): When the file was last changed.
        ext (str): The ending of the file, such as ``.pdf``.
        now (float | None): Current time (injectable for tests). Optional.

    Returns:
        float: Higher = read sooner: recent, in a documents-like folder, PDF/Word, not huge.
    """
    now = now or time.time()
    age_days = max(0.0, (now - (mtime or 0)) / 86400)
    p = 3.0 / (1.0 + age_days / 90)
    low = path.lower()
    if any(f"{os.sep}{d}" in low or f"/{d}" in low for d in _BOOST_DIRS):
        p += 2.0
    p += {".pdf": 1.5, ".docx": 1.5, ".pptx": 1.0, ".md": 1.0, ".txt": 0.6, ".xlsx": 0.6}.get(ext, 0.3)
    p -= min(2.0, (size or 0) / 20_000_000)
    return round(p, 4)


# ------------------------------------------------------------------ text extraction
def _zip_xml_text(path: str, members: Callable[[list[str]], list[str]], limit: int) -> str:
    """Read the text of an Office file.

    Args:
        path (str): Filesystem path to work on.
        members (Callable[[list[str]], list[str]]): Chooses the parts of the file that hold text.
        limit (int): How many characters to read.

    Returns:
        str: The text of an Office file.
    """
    from xml.etree import ElementTree as ET
    out, total = [], 0
    with zipfile.ZipFile(path) as z:
        for m in members(z.namelist()):
            try:
                data = z.read(m)
            except KeyError:
                continue
            if len(data) > 40_000_000:
                continue
            try:
                root = ET.fromstring(data)
            except ET.ParseError:
                continue
            parts, para = [], []
            for el in root.iter():
                tag = el.tag.rsplit("}", 1)[-1]
                if el.text and tag in ("t", "v", "p", "span", "h", "s", "a") and el.text.strip():
                    para.append(el.text)
                if tag in ("p", "si", "row", "tr", "h") and para:
                    parts.append(" ".join(para))
                    para = []
            if para:
                parts.append(" ".join(para))
            chunk = "\n".join(parts)
            out.append(chunk)
            total += len(chunk)
            if total >= limit:
                break
    return "\n\n".join(out)


def _pdf_text(path: str, max_pages: int, limit: int) -> tuple[str, int]:
    """Read the text of a PDF, up to a limit.

    Args:
        path (str): Filesystem path to work on.
        max_pages (int): Maximum pages.
        limit (int): Maximum number of items to return.

    Returns:
        tuple[str, int]: The text of a PDF.
    """
    try:
        import pymupdf as fitz
    except ImportError:
        import fitz
    out, total = [], 0
    with fitz.open(path) as doc:
        if doc.needs_pass:
            return "", 0
        n = doc.page_count
        for i in range(min(n, max_pages)):
            t = doc.load_page(i).get_text("text") or ""
            if t.strip():
                out.append(PAGE_MARK.format(i + 1) + "\n" + t)
                total += len(t)
            if total >= limit:
                break
    return "\n".join(out), n


def _read_text_file(path: str, limit: int) -> str:
    """Read a text file in whichever encoding fits; empty for anything else.

    Args:
        path (str): Filesystem path to work on.
        limit (int): How many bytes to read.

    Returns:
        str: A text file in whichever encoding fits.
    """
    with open(path, "rb") as f:
        raw = f.read(limit * 2)
    if b"\x00" in raw[:4096]:
        return ""
    for enc in ("utf-8", "utf-16", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return ""


def _html_text(s: str) -> str:
    """Take the text out of a page.

    Args:
        s (str): The text.

    Returns:
        str: The text.
    """
    s = re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", " ", s)
    s = re.sub(r"(?s)<br\s*/?>|</p>|</div>|</h\d>|</li>|</tr>", "\n", s)
    s = re.sub(r"(?s)<[^>]+>", " ", s)
    import html
    return html.unescape(s)


def _step_header(text: str) -> str:
    """Read what a STEP file says about itself.

    Args:
        text (str): The text to work on.

    Returns:
        str: What a STEP file says about itself.
    """
    keep = []
    for m in re.finditer(r"(FILE_DESCRIPTION|FILE_NAME|PRODUCT|PRODUCT_DEFINITION|SHAPE_REPRESENTATION)\s*\((.{0,400}?)\)\s*;",
                         text, re.S):
        vals = re.findall(r"'([^']{2,200})'", m.group(2))
        if vals:
            keep.append(f"{m.group(1).title()}: " + " | ".join(vals))
    return "\n".join(dict.fromkeys(keep))


def extract_text(path: str, ext: str, cfg: ScoutConfig) -> tuple[str, int]:
    """(text, pages). Empty text means nothing readable (scanned PDF, encrypted, binary).

    Args:
        path (str): Filesystem path to work on.
        ext (str): The ending of the file, such as ``.pdf``.
        cfg (ScoutConfig): Configuration mapping.

    Returns:
        tuple[str, int]: The parsed text.
    """
    limit = cfg.max_chars
    if ext == ".pdf":
        return _pdf_text(path, cfg.max_pdf_pages, limit)
    if ext == ".docx":
        return _zip_xml_text(path, lambda ns: [n for n in ns if re.match(r"word/(document|footnotes|endnotes|header\d*|footer\d*)\.xml$", n)], limit), 0
    if ext == ".pptx":
        key = lambda n: int(re.search(r"(\d+)", n).group(1))
        return _zip_xml_text(path, lambda ns: sorted((n for n in ns if re.match(r"ppt/(slides/slide|notesSlides/notesSlide)\d+\.xml$", n)), key=key), limit), 0
    if ext == ".xlsx":
        return _zip_xml_text(path, lambda ns: [n for n in ns if n == "xl/sharedStrings.xml" or re.match(r"xl/worksheets/sheet\d+\.xml$", n)], limit), 0
    if ext in (".odt", ".odp", ".ods"):
        return _zip_xml_text(path, lambda ns: [n for n in ns if n == "content.xml"], limit), 0
    if ext == ".epub":
        text = _zip_xml_text(path, lambda ns: sorted(n for n in ns if n.lower().endswith((".xhtml", ".html", ".htm"))), limit)
        return text, 0
    if ext in _HEADER_TEXT:
        head = _read_text_file(path, 40_000)
        return (_step_header(head) if ext in (".step", ".stp", ".iges", ".igs") else head[:limit]), 0
    raw = _read_text_file(path, limit)
    if ext in (".html", ".htm"):
        return _html_text(raw), 0
    if ext == ".ipynb":
        try:
            nb = json.loads(raw)
            return "\n\n".join("".join(c.get("source") or []) for c in nb.get("cells", [])), 0
        except Exception:
            return "", 0
    if ext == ".rtf":
        txt = re.sub(r"\\'[0-9a-f]{2}", " ", raw)
        txt = re.sub(r"\\[a-z]+-?\d* ?|[{}]", " ", txt)
        return txt, 0
    if ext == ".eml":
        import email
        from email import policy
        msg = email.message_from_string(raw, policy=policy.default)
        body = msg.get_body(preferencelist=("plain", "html"))
        content = body.get_content() if body is not None else ""
        if body is not None and body.get_content_type() == "text/html":
            content = _html_text(content)
        return f"Subject: {msg.get('subject', '')}\nFrom: {msg.get('from', '')}\nDate: {msg.get('date', '')}\n\n{content}", 0
    return raw, 0


def _clean(text: str, limit: int) -> str:
    """Tidy a text and cut it to length.

    Args:
        text (str): The text to work on.
        limit (int): How many characters to keep.

    Returns:
        str: The cleaned value.
    """
    text = re.sub(r"[ \t\r\f\v]+", " ", text or "")
    text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text)
    return text.strip()[:limit]


def fingerprint(path: str, size: int) -> str:
    """Fingerprint a file by its size and first megabyte, to notice copies.

    Args:
        path (str): Filesystem path to work on.
        size (int): The size of the file in bytes.

    Returns:
        str: Fingerprint a file by its size and first megabyte, to notice copies.
    """
    h = hashlib.sha1(str(size).encode())
    with open(path, "rb") as f:
        h.update(f.read(1 << 20))
    return h.hexdigest()


# ------------------------------------------------------------------ results
@dataclass
class Hit:
    """Hit record."""
    id: int
    path: str
    name: str
    ext: str
    root: str
    mtime: float
    size: int
    status: str
    snippet: str
    score: float
    online: bool

    @property
    def where(self) -> str:
        """Where the file lies, and whether its drive is connected.

        Returns:
            str: Where the file lies, and whether its drive is connected.
        """
        return self.path if self.online else f"{self.path} (drive not connected)"


# ------------------------------------------------------------------ the scout
class Scout:
    """Searches every document on the laptop, quietly and without copying any."""
    def __init__(self, cfg: ScoutConfig | None = None, *, roots_fn: Callable[[ScoutConfig], list] | None = None,
                 clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep) -> None:
        """Initialise the ``Scout``.

        Args:
            cfg (ScoutConfig | None): Configuration mapping. Optional.
            roots_fn (Callable[[ScoutConfig], list] | None): Gives the folders to search. Optional.
            clock (Callable[[], float]): Clock function returning the current time. Defaults to ``time.time``.
            sleep (Callable[[float], None]): Waits; for tests. Defaults to ``time.sleep``.
        """
        self.cfg = cfg or ScoutConfig.load()
        Path(self.cfg.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self.cfg.db_path, check_same_thread=False, factory=SafeConnection, timeout=30)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.executescript(_SCHEMA)
        self._lock = threading.RLock()
        self._roots_fn = roots_fn or discover_roots
        self._clock, self._sleep = clock, sleep
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._auto: Optional[threading.Thread] = None
        self.progress = {"phase": "idle", "walked": 0, "read": 0, "queued": 0, "current": "", "started": None,
                         "finished": None, "error": None}
        excl = {e.lower() for e in self.cfg.extra_excludes}
        self._excluded = EXCLUDED_DIRS | {e for e in excl if os.sep not in e and "/" not in e}
        self._excluded_paths = [os.path.normcase(os.path.abspath(os.path.expanduser(e))) for e in self.cfg.extra_excludes
                                if os.sep in e or "/" in e]
        self._excluded_paths.append(os.path.normcase(str(_ROOT / "data")))

    # ---------------------------------------------------------- small helpers
    def _meta(self, k: str, v: str | None = None) -> str | None:
        """Read or set a note of the search, such as when it last ran.

        Args:
            k (str): The name of the note.
            v (str | None): The value to save; left out for reading.

        Returns:
            str | None: The text.
        """
        with self._lock:
            if v is None:
                row = self._db.execute("SELECT v FROM meta WHERE k=?", (k,)).fetchone()
                return row[0] if row else None
            self._db.execute("INSERT OR REPLACE INTO meta(k, v) VALUES (?, ?)", (k, v))
            self._db.commit()
            return v

    @property
    def has_index(self) -> bool:
        """Whether it has index.

        Returns:
            bool: True if it has index, otherwise False.
        """
        return self._meta("first_scan") is not None

    def _skip_dir(self, entry_name: str, full: str, home: str) -> bool:
        """Whether a folder is left out: system folders, caches and the like.

        Args:
            entry_name (str): The name of the folder.
            full (str): Where the folder is.
            home (str): Your own folder.

        Returns:
            bool: True if a folder is left out, otherwise False.
        """
        low = entry_name.lower()
        if low in self._excluded:
            return True
        if not self.cfg.include_hidden and entry_name.startswith((".", "$", "~")):
            return True
        norm = os.path.normcase(full)
        if any(norm == p or norm.startswith(p + os.sep) for p in self._excluded_paths):
            return True
        parent = os.path.normcase(os.path.dirname(full))
        users_dir = os.path.normcase(os.path.dirname(home))
        if parent == users_dir and norm != os.path.normcase(home):
            return True                       # other people's home folders (and Public/Default)
        if low in _OTHER_USER_DIRS and os.path.basename(parent) in ("users", "home"):
            return True
        return False

    def _skip_file(self, entry: os.DirEntry, st: os.stat_result) -> str | None:
        """Why a file is left out, such as one with passwords; None when it is read.

        Args:
            entry (os.DirEntry): The file found on the disk.
            st (os.stat_result): Size and date of the file.

        Returns:
            str | None: Why a file is left out, such as one with passwords; None when it is read.
        """
        if is_secret_name(entry.name):
            return "secret"
        attrs = getattr(st, "st_file_attributes", 0) or 0
        if attrs & (_FILE_ATTRIBUTE_OFFLINE | _FILE_ATTRIBUTE_RECALL_ON_OPEN | _FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS):
            return "cloud"
        if not self.cfg.include_hidden and (entry.name.startswith(("~$", ".")) or attrs & (_FILE_ATTRIBUTE_HIDDEN | _FILE_ATTRIBUTE_SYSTEM)):
            return "hidden"
        return None

    # ---------------------------------------------------------- pass 1: walk
    def walk(self, roots: Iterable[tuple[str, str]] | None = None) -> dict:
        """Record every file under *roots*. Returns counts. Cheap on a second run (only changed folders write).

        Args:
            roots (Iterable[tuple[str, str]] | None): The folders to go through. Optional.

        Returns:
            dict: A dictionary with ``files``, ``new``, ``changed``, ``removed`` and ``roots``.
        """
        roots = list(roots if roots is not None else self._roots_fn(self.cfg))
        home = str(Path.home())
        now = self._clock()
        counts = {"files": 0, "new": 0, "changed": 0, "removed": 0, "roots": len(roots)}
        nested = {os.path.normcase(os.path.abspath(r)) for r, _ in roots}
        for root, kind in roots:
            if self._stop.is_set():
                break
            root_abs = os.path.abspath(root)
            others = {n for n in nested if n != os.path.normcase(root_abs) and n.startswith(os.path.normcase(root_abs) + os.sep)}
            n_root = 0
            stack = [root_abs]
            while stack and not self._stop.is_set():
                d = stack.pop()
                try:
                    with os.scandir(d) as it:
                        entries = list(it)
                except OSError:
                    continue
                with self._lock:
                    known = {r["path"]: r for r in self._db.execute(
                        "SELECT id, path, size, mtime, status FROM files WHERE dir=?", (d,))}
                present, writes = set(), []
                for e in entries:
                    try:
                        if e.is_dir(follow_symlinks=False):
                            if not self._skip_dir(e.name, e.path, home) and os.path.normcase(e.path) not in others:
                                stack.append(e.path)
                            continue
                        if not e.is_file(follow_symlinks=False):
                            continue
                        st = e.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    ext = os.path.splitext(e.name)[1].lower()
                    kind_f = kind_of(ext, self.cfg.include_code)
                    if kind_f == "other" and not self.cfg.index_all_names:
                        continue
                    present.add(e.path)
                    counts["files"] += 1
                    n_root += 1
                    old = known.get(e.path)
                    if old is not None and old["size"] == st.st_size and abs((old["mtime"] or 0) - st.st_mtime) < 1e-3:
                        continue
                    skip = self._skip_file(e, st)
                    if skip == "hidden":
                        present.discard(e.path)
                        continue
                    limit = self.cfg.max_text_file_mb if ext not in (".pdf", ".docx", ".pptx", ".xlsx", ".epub", ".odt", ".odp", ".ods") else self.cfg.max_file_mb
                    if skip:
                        status = skip
                    elif kind_f in ("doc", "code") or ext in _HEADER_TEXT:
                        status = "pending" if st.st_size <= limit * 1_000_000 else "named"
                    else:
                        status = "named"
                    writes.append((e.path, d, e.name, ext, root_abs, st.st_size, st.st_mtime, kind_f, status,
                                   priority(e.path, st.st_size, st.st_mtime, ext, now), now, old is None))
                gone = [r["id"] for p, r in known.items() if p not in present]
                with self._lock:
                    for w in writes:
                        cur = self._db.execute(
                            "INSERT INTO files(path, dir, name, ext, root, size, mtime, kind, status, priority, seen_at) "
                            "VALUES (?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(path) DO UPDATE SET size=excluded.size, "
                            "mtime=excluded.mtime, kind=excluded.kind, status=excluded.status, priority=excluded.priority, "
                            "seen_at=excluded.seen_at, dup_of=NULL, fingerprint=NULL RETURNING id", w[:11])
                        fid = cur.fetchone()[0]
                        self._db.execute("DELETE FROM doc_fts WHERE rowid=?", (fid,))
                        if w[8] in ("named", "pending", "cloud"):     # the name is searchable straight away
                            self._db.execute("INSERT INTO doc_fts(rowid, name, path, body) VALUES (?,?,?,'')",
                                             (fid, _name_words(w[2]), w[0]))
                        counts["new" if w[11] else "changed"] += 1
                    for fid in gone:
                        self._remove(fid)
                    counts["removed"] += len(gone)
                    if writes or gone:
                        self._db.commit()
                self.progress["walked"] = counts["files"]
                self.progress["current"] = d
            with self._lock:
                self._db.execute("INSERT INTO roots(root, label, kind, last_seen, last_scan, files) VALUES (?,?,?,?,?,?) "
                                 "ON CONFLICT(root) DO UPDATE SET kind=excluded.kind, last_seen=excluded.last_seen, "
                                 "last_scan=excluded.last_scan, files=excluded.files",
                                 (root_abs, os.path.basename(root_abs.rstrip("\\/")) or root_abs, kind, now, now, n_root))
                self._db.commit()
        return counts

    def _remove(self, fid: int) -> None:
        """Remove a file from the index.

        Args:
            fid (int): The number of the file.
        """
        self._db.execute("DELETE FROM doc_fts WHERE rowid=?", (fid,))
        self._db.execute("UPDATE files SET dup_of=NULL, status='pending' WHERE dup_of=?", (fid,))
        self._db.execute("DELETE FROM files WHERE id=?", (fid,))

    # ---------------------------------------------------------- pass 2: read
    def _should_pause(self) -> float:
        """How long to rest now, because the computer is busy or on battery.

        Returns:
            float: How long to rest now, because the computer is busy or on battery.
        """
        try:
            import psutil
        except ImportError:
            return 0.0
        try:
            if self.cfg.pause_on_battery:
                bat = psutil.sensors_battery()
                if bat is not None and not bat.power_plugged and bat.percent < 95:
                    return 30.0
            if psutil.cpu_percent(interval=None) > self.cfg.cpu_busy_percent:
                return 2.0
        except Exception:
            return 0.0
        return 0.0

    def read_pending(self, budget_s: float = 0.0, max_files: int = 0) -> dict:
        """Read the text of waiting documents, most useful first. Returns counts.

        Args:
            budget_s (float): How many seconds this may take. Defaults to ``0.0``.
            max_files (int): Maximum files. Defaults to ``0``.

        Returns:
            dict: A dictionary with ``read``, ``empty``, ``secret``, ``dup`` and ``error``.
        """
        start = self._clock()
        done = {"read": 0, "empty": 0, "secret": 0, "dup": 0, "error": 0}
        while not self._stop.is_set():
            if budget_s and self._clock() - start > budget_s:
                break
            if max_files and sum(done.values()) >= max_files:
                break
            with self._lock:
                batch = self._db.execute("SELECT id, path, name, ext, size, mtime FROM files WHERE status='pending' "
                                         "ORDER BY priority DESC LIMIT 50").fetchall()
                self.progress["queued"] = self._db.execute("SELECT COUNT(*) FROM files WHERE status='pending'").fetchone()[0]
            if not batch:
                break
            for row in batch:
                if self._stop.is_set() or (budget_s and self._clock() - start > budget_s):
                    break
                pause = self._should_pause()
                while pause and not self._stop.is_set():
                    self.progress["phase"] = "paused (busy or on battery)"
                    self._stop.wait(pause)
                    pause = self._should_pause()
                self.progress["phase"] = "reading"
                self.progress["current"] = row["path"]
                done[self._read_one(row)] += 1
                self.progress["read"] += 1
                if self.cfg.throttle_s:
                    self._sleep(self.cfg.throttle_s)
        return done

    def _read_one(self, row: sqlite3.Row) -> str:
        """Read one file into the index and note how that went.

        Args:
            row (sqlite3.Row): Database row.

        Returns:
            str: How it went.
        """
        fid, path, ext = row["id"], row["path"], row["ext"]
        now = self._clock()
        try:
            fp = fingerprint(path, row["size"] or 0)
            with self._lock:
                twin = self._db.execute("SELECT id FROM files WHERE fingerprint=? AND id<>? AND status='indexed' LIMIT 1",
                                        (fp, fid)).fetchone()
            if twin:
                with self._lock:
                    self._db.execute("UPDATE files SET status='dup', dup_of=?, fingerprint=?, indexed_at=? WHERE id=?",
                                     (twin[0], fp, now, fid))
                    self._db.commit()
                return "dup"
            text, pages = extract_text(path, ext, self.cfg)
            text = _clean(text, self.cfg.max_chars)
            status = "indexed" if len(text) >= 20 else "empty"
            if status == "indexed" and looks_secret(text):
                status, text = "secret", ""
            with self._lock:
                self._db.execute("UPDATE files SET status=?, fingerprint=?, chars=?, pages=?, indexed_at=? WHERE id=?",
                                 (status, fp, len(text), pages, now, fid))
                self._db.execute("DELETE FROM doc_fts WHERE rowid=?", (fid,))
                self._db.execute("INSERT INTO doc_fts(rowid, name, path, body) VALUES (?,?,?,?)",
                                 (fid, _name_words(row["name"]), path, text))
                self._db.commit()
            return "read" if status == "indexed" else ("secret" if status == "secret" else "empty")
        except Exception as exc:
            logger.debug("scout could not read %s: %s", path, exc)
            with self._lock:
                self._db.execute("UPDATE files SET status='error', indexed_at=? WHERE id=?", (now, fid))
                self._db.commit()
            return "error"

    # ---------------------------------------------------------- running
    def scan(self, roots: Iterable[tuple[str, str]] | None = None, budget_s: float = 0.0) -> dict:
        """Look for new, changed and deleted files, and read them.

        Args:
            roots (Iterable[tuple[str, str]] | None): The folders to go through. Optional.
            budget_s (float): How many seconds this may take. Defaults to ``0.0``.

        Returns:
            dict: A dictionary with ``walk`` and ``read``.
        """
        self.progress.update(phase="finding files", walked=0, read=0, started=self._clock(), finished=None, error=None)
        try:
            walked = self.walk(roots)
            self.progress["phase"] = "reading"
            read = self.read_pending(budget_s or self.cfg.batch_seconds)
            if self._meta("first_scan") is None:
                self._meta("first_scan", str(self._clock()))
            self._meta("last_scan", str(self._clock()))
            return {"walk": walked, "read": read}
        except Exception as exc:
            logger.exception("laptop scan failed")
            self.progress["error"] = type(exc).__name__
            raise
        finally:
            self.progress.update(phase="idle", finished=self._clock(), current="")

    def start(self, roots: Iterable[tuple[str, str]] | None = None) -> bool:
        """Scan in the background. False when a scan is already running.

        Args:
            roots (Iterable[tuple[str, str]] | None): The folders to go through. Optional.

        Returns:
            bool: True for yes, False for no.
        """
        if self.running:
            return False
        self._stop.clear()
        roots = list(roots) if roots is not None else None
        self._thread = threading.Thread(target=self._run_safe, args=(roots,), daemon=True, name="AthenaScout")
        self._thread.start()
        return True

    def _run_safe(self, roots) -> None:
        """Scan, and note an error instead of raising it.

        Args:
            roots: The folders to go through.
        """
        try:
            self.scan(roots)
        except Exception:
            logger.debug("background laptop scan ended with an error (logged above)", exc_info=True)

    @property
    def running(self) -> bool:
        """Whether a scan runs.

        Returns:
            bool: True if a scan runs, otherwise False.
        """
        return bool(self._thread and self._thread.is_alive())

    def stop(self) -> bool:
        """End the search for files.

        Returns:
            bool: True for yes, False for no.
        """
        was = self.running
        self._stop.set()
        return was

    def start_auto(self) -> bool:
        """Rescan every auto_rescan_hours, but only once you have asked for a first scan.

        Returns:
            bool: True for yes, False for no.
        """
        if self._auto or not self.cfg.auto_rescan_hours or not self.has_index:
            return False

        def loop():
            """Scan again whenever the time has come."""
            while True:
                last = float(self._meta("last_scan") or 0)
                wait = max(60.0, last + self.cfg.auto_rescan_hours * 3600 - self._clock())
                time.sleep(wait)
                if not self.running:
                    self._stop.clear()
                    self._run_safe(None)
        self._auto = threading.Thread(target=loop, daemon=True, name="AthenaScoutAuto")
        self._auto.start()
        return True

    # ---------------------------------------------------------- status
    def status(self) -> dict:
        """Say how many files are known and how far the search is.

        Say, for example: "how many documents have I indexed".

        Returns:
            dict: A dictionary with ``files``, ``by_status``, ``roots``, ``chars``, ``running``,
                ``progress`` and ``last_scan``.
        """
        with self._lock:
            rows = dict(self._db.execute("SELECT status, COUNT(*) FROM files GROUP BY status").fetchall())
            roots = [dict(r) for r in self._db.execute("SELECT root, kind, files, last_scan FROM roots ORDER BY files DESC")]
            size = self._db.execute("SELECT COALESCE(SUM(chars),0) FROM files WHERE status='indexed'").fetchone()[0]
        connected = {os.path.normcase(os.path.abspath(r)) for r, _ in self._safe_roots()}
        for r in roots:
            r["connected"] = os.path.normcase(r["root"]) in connected or os.path.exists(r["root"])
        return {"files": sum(rows.values()), "by_status": rows, "roots": roots, "chars": size, "running": self.running,
                "progress": dict(self.progress), "last_scan": self._meta("last_scan")}

    def _safe_roots(self) -> list:
        """The folders to search.

        Returns:
            list: The folders to search.
        """
        try:
            return self._roots_fn(self.cfg)
        except Exception:
            return []

    # ---------------------------------------------------------- search
    def search(self, query: str, limit: int = 20, names_only: bool = False, kinds: tuple[str, ...] = ()) -> list[Hit]:
        """Find passages in your files.

        Args:
            query (str): The user's query.
            limit (int): Maximum number of items to return. Defaults to ``20``.
            names_only (bool): Whether to look at file names only. Defaults to ``False``.
            kinds (tuple[str, ...]): Which kinds to include. Defaults to ``()``.

        Returns:
            list[Hit]: The entries, each a ``Hit``.
        """
        expr = fts_query(query)
        if not expr:
            return []
        col = "{name path}" if names_only else None
        match = f"{col} : ({expr})" if col else expr
        sql = ("SELECT f.id, f.path, f.name, f.ext, f.root, f.mtime, f.size, f.status, "
               "snippet(doc_fts, 2, '[', ']', ' … ', 14) AS snip, bm25(doc_fts, 4.0, 1.5, 1.0) AS score "
               "FROM doc_fts JOIN files f ON f.id = doc_fts.rowid WHERE doc_fts MATCH ? "
               + ("AND f.kind IN (%s) " % ",".join("?" * len(kinds)) if kinds else "")
               + "ORDER BY score LIMIT ?")
        try:
            with self._lock:
                rows = self._db.execute(sql, (match, *kinds, limit)).fetchall()
        except sqlite3.OperationalError:
            logger.debug("fts query failed: %s", match, exc_info=True)
            return []
        online_cache: dict[str, bool] = {}
        out = []
        for r in rows:
            root = r["root"] or ""
            if root not in online_cache:
                online_cache[root] = os.path.exists(root)
            out.append(Hit(r["id"], r["path"], r["name"], r["ext"], root, r["mtime"] or 0, r["size"] or 0, r["status"],
                           _PAGE_RE.sub("", r["snip"] or "").strip(), -float(r["score"]), online_cache[root]))
        return out

    def text_of(self, fid: int) -> str:
        """The text of a file.

        Args:
            fid (int): The number of the file.

        Returns:
            str: The text of a file.
        """
        with self._lock:
            row = self._db.execute("SELECT body FROM doc_fts WHERE rowid=?", (fid,)).fetchone()
        return row[0] if row else ""

    def passages(self, hit: Hit, query: str, k: int = 2, size: int = 900):
        """The *k* passages of a found file that best match *query*, as Athena SourceDocuments (with PDF pages).

        Args:
            hit (Hit): The file that was found.
            query (str): The words to look for.
            k (int): How many to give. Defaults to ``2``.
            size (int): The size of the file in bytes. Defaults to ``900``.

        Returns:
            The *k* passages of a found file that best match *query*, as Athena SourceDocuments
                (with PDF pages).
        """
        from modules.athena.models import SourceDocument
        from core.text_rank import BM25
        body = self.text_of(hit.id)
        if not body:
            return []
        pieces: list[tuple[str, Optional[int]]] = []
        page = None
        for seg in re.split(r"(\u27e6p\.\d+\u27e7)", body):
            m = _PAGE_RE.fullmatch(seg)
            if m:
                page = int(m.group(1))
                continue
            seg = seg.strip()
            for i in range(0, len(seg), size):
                part = seg[max(0, i - 120): i + size]
                if len(part.strip()) > 12:
                    pieces.append((part.strip(), page))
        if not pieces:
            return []
        scores = BM25([p for p, _ in pieces]).score(query)
        order = sorted(range(len(pieces)), key=lambda i: -scores[i])[:k]
        top = max(scores) if scores else 0.0
        if top > 0:
            order = [i for i in order if scores[i] > 0]
        return [SourceDocument(text=pieces[i][0], file_name=hit.name, file_path=hit.path, page_number=pieces[i][1],
                               subject="laptop", module=None, chunk_number=i,
                               score=round(0.5 + 0.5 * (scores[i] / top if top else 0), 3))
                for i in order]                      # best first

    def close(self) -> None:
        """End the work and close the index."""
        self.stop()
        with self._lock:
            self._db.close()


def _name_words(name: str) -> str:
    """'Gearbox_Assembly-v3.SLDASM' -> 'Gearbox Assembly v3 SLDASM Gearbox_Assembly-v3.SLDASM'.

    Args:
        name (str): Name to use.

    Returns:
        str: The text.
    """
    stem = re.sub(r"([a-z])([A-Z])", r"\1 \2", name)
    return re.sub(r"[_\-.]+", " ", stem) + " " + name


_STOP = {"the", "a", "an", "of", "in", "on", "for", "to", "and", "or", "is", "are", "was", "were", "do", "does", "did",
         "i", "my", "me", "have", "has", "any", "anything", "something", "about", "what", "which", "where", "who", "how",
         "when", "why", "with", "from", "that", "this", "it", "be", "can", "could", "find", "search", "look", "files",
         "file", "documents", "document", "laptop", "computer", "drive", "drives", "anywhere", "somewhere", "on", "say",
         "says", "tell", "there", "all", "show", "me", "please", "whole", "entire", "pc", "disk", "storage", "know"}


def fts_query(query: str) -> str:
    """Safe FTS5 expression: quoted phrases stay phrases, other words are OR-ed (BM25 ranks files with more of them
    first), short words get prefix matching ("gear" finds "gearbox").

    Args:
        query (str): The user's query.

    Returns:
        str: The text.
    """
    q = query or ""
    phrases = re.findall(r'"([^"]{2,80})"', q)
    q = re.sub(r'"[^"]*"', " ", q)
    words = [w for w in re.findall(r"[\w\u00c0-\u024f]+", q.lower()) if w not in _STOP and len(w) > 1]
    parts = ['"%s"' % p.replace('"', "") for p in phrases]
    for w in dict.fromkeys(words):
        parts.append(f'"{w}"*' if 3 <= len(w) <= 6 and not w.isdigit() else f'"{w}"')
    return " OR ".join(parts[:24])


# ------------------------------------------------------------------ module singleton
_SCOUT: Optional[Scout] = None
_SCOUT_LOCK = threading.Lock()


def get_scout() -> Scout:
    """The one search of this process.

    Returns:
        Scout: The one search of this process.
    """
    global _SCOUT
    with _SCOUT_LOCK:
        if _SCOUT is None:
            _SCOUT = Scout()
        return _SCOUT


def set_scout(scout: Optional[Scout]) -> None:
    """Replace the search; for tests.

    Args:
        scout (Optional[Scout]): The search over your files.
    """
    global _SCOUT
    _SCOUT = scout
