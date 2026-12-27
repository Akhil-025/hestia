"""Mnemosyne's memory web: everything Hestia remembers, connected the way a mind connects things.

Every memory (a fact, a conversation, a summary, a note, a document in your library, a photo) is a node. So is every
concept it mentions (names, places, projects, technical terms). Memories link to their concepts, concepts that turn
up together link to each other, and conversations link to the one before. Recall then works by spreading activation:
the words of a question light up their concepts, activation flows along the links (weakening each step, and split
across busy hubs so "Hestia" or "today" doesn't drown everything), and the memories that end up most active are the
ones recalled. That finds things that share no words with the question: "my thesis" -> PEMFC -> the conversation
where you chose Nafion 212.

It also learns: memories recalled together get a direct link (Hebbian, "fire together, wire together") that fades
if it isn't used again, and each recall says which path it came through, so answers can show why something came up.

Pure SQLite (FTS5 for the first hit), no embedding model, incremental: only new or changed memories are added.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import sqlite3
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional
from core.safe_sqlite import SafeConnection

logger = logging.getLogger(__name__)

KINDS = ("fact", "summary", "talk", "note", "doc", "photo", "concept")
KIND_COLOUR = {"concept": "#7c8cff", "fact": "#2bb673", "summary": "#f2a93b", "talk": "#9aa5b1", "note": "#c86dd7",
               "doc": "#3fa7d6", "photo": "#ef6461"}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS mw_nodes (
    id INTEGER PRIMARY KEY,
    ref TEXT NOT NULL UNIQUE,      -- fact:<key>, summary:<id>, talk:<id>, doc:<name>, photo:<id>, c:<norm>
    kind TEXT NOT NULL,
    label TEXT NOT NULL,
    text TEXT DEFAULT '',
    created REAL,
    importance REAL DEFAULT 0.5,
    uses INTEGER DEFAULT 0,
    last_used REAL,
    hash TEXT
);
CREATE INDEX IF NOT EXISTS idx_mw_kind ON mw_nodes(kind);
CREATE TABLE IF NOT EXISTS mw_links (
    a INTEGER NOT NULL,
    b INTEGER NOT NULL,
    kind TEXT NOT NULL,            -- mentions | co | next | recalled
    weight REAL NOT NULL,
    updated REAL,
    PRIMARY KEY (a, b, kind)
);
CREATE INDEX IF NOT EXISTS idx_mw_links_b ON mw_links(b);
CREATE TABLE IF NOT EXISTS mw_meta (k TEXT PRIMARY KEY, v TEXT);
CREATE VIRTUAL TABLE IF NOT EXISTS mw_fts USING fts5(label, text, tokenize='porter unicode61 remove_diacritics 2');
"""

_STOP = set("""a about above after again against all also am an and any are as at be because been before being below
between both but by can could did do does doing done down during each else even ever every few for from further get
gets got had has have having he her here hers him his how i if in into is it its itself just know let like made make
many may me might more most much must my myself need never new no nor not now of off often on once one only or other
our out over own please put quite rather really said same say see she should show since so some still such take tell
than thank thanks that the their them then there these they thing things think this those though through to today
told too under until up upon us use used very want was way we well were what when where which while who whom why will
with within without would yes yet you your yours yourself hestia okay ok hi hello hey right sure going gonna also
something anything everything nothing someone time times day days week weeks year years ago last next first second
summary summaries conversation topic topics user users favourite favorite powered based using type kind lot lots
typical roughly""".split())

_WORD = re.compile(r"[A-Za-z][A-Za-z0-9+\-]{2,}|\d+(?:\.\d+)?\s?(?:mm|cm|kg|kw|w|v|mpa|gpa|rpm|nm)\b", re.I)


def _stem(w: str) -> str:
    """Cut a word's ending.

    Args:
        w (str): The word.

    Returns:
        str: The finished text.
    """
    try:
        from core.text_rank import stem
        return stem(w)
    except Exception:
        return w.rstrip("s")


def concepts_in(text: str, limit: int = 12) -> list[tuple[str, str]]:
    """(norm, label) concepts in *text*: proper names and #tags first, then distinctive content words.

    Args:
        text (str): The text.
        limit (int): Maximum number of items to return. Defaults to ``12``.

    Returns:
        list[tuple[str, str]]: The entries, each a ``tuple``.
    """
    out: dict[str, str] = {}
    try:
        from .knowledge_graph import extract_entities_heuristic, normalise_name
        for name, _t in extract_entities_heuristic(text or ""):
            norm = normalise_name(name)
            if norm and norm not in _STOP and len(norm) > 2 and len(norm.split()) <= 4:
                out.setdefault(norm, name)
    except Exception:
        logger.debug("entity extraction failed", exc_info=True)
    counts: dict[str, int] = defaultdict(int)
    labels: dict[str, str] = {}
    for m in _WORD.finditer(text or ""):
        w = m.group(0)
        low = w.lower()
        if low in _STOP or low.isdigit():
            continue
        st = _stem(low)
        if len(st) < 3:
            continue
        counts[st] += 1
        labels.setdefault(st, low)
    singles = {n for n in out if " " not in n}
    for st, _c in sorted(counts.items(), key=lambda kv: (-kv[1], -len(kv[0]))):
        if len(out) >= limit:
            break
        if st in out or labels[st] in singles or any(labels[st] in n.split() for n in out):
            continue
        out[st] = labels[st]
    return list(out.items())[:limit]


@dataclass
class Recalled:
    """Recalled record."""
    ref: str
    kind: str
    label: str
    text: str
    score: float
    via: list[str] = field(default_factory=list)       # concept labels the activation flowed through
    created: float | None = None

    def why(self) -> str:
        """The path on which a memory was reached.

        Returns:
            str: The path on which a memory was reached.
        """
        return " -> ".join(self.via) if self.via else ""


class MemoryWeb:
    """The web. *db_path* may be ':memory:' for tests."""

    HOP_DECAY = 0.55            # activation kept per step
    HOPS = 3
    FRONTIER = 60               # most-active nodes spread per step
    RECALL_LINK = 0.3           # Hebbian link added between memories recalled together
    RECALL_LINK_MAX = 2.0
    RECALL_HALF_LIFE_DAYS = 90.0

    def __init__(self, db_path: str, clock: Callable[[], float] = time.time) -> None:
        """Initialise the ``MemoryWeb``.

        Args:
            db_path (str): *db_path* may be ':memory:' for tests.
            clock (Callable[[], float]): Clock function returning the current time. Defaults to ``time.time``.
        """
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(db_path, check_same_thread=False, factory=SafeConnection, timeout=30)
        self._db.row_factory = sqlite3.Row
        if db_path != ":memory:":
            self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(_SCHEMA)
        self._lock = threading.RLock()
        self._clock = clock

    # ---------------------------------------------------------- writing
    def _node(self, ref: str, kind: str, label: str, text: str = "", created: float | None = None,
              importance: float = 0.5, h: str | None = None) -> int:
        """Add a memory or update it.

        Args:
            ref (str): The reference.
            kind (str): Kind of item.
            label (str): Label text.
            text (str): The text to work on. Defaults to ``''``.
            created (float | None): When it was made; now when left out.
            importance (float): How important it is. Defaults to ``0.5``.
            h (str | None): The fingerprint of the text. Optional.

        Returns:
            int: The number of the new entry.
        """
        row = self._db.execute("SELECT id FROM mw_nodes WHERE ref=?", (ref,)).fetchone()
        if row:
            self._db.execute("UPDATE mw_nodes SET label=?, text=?, importance=MAX(importance, ?), hash=COALESCE(?, hash) "
                             "WHERE id=?", (label[:200], text[:4000], importance, h, row[0]))
            nid = row[0]
        else:
            nid = self._db.execute("INSERT INTO mw_nodes(ref, kind, label, text, created, importance, hash) "
                                   "VALUES (?,?,?,?,?,?,?)", (ref, kind, label[:200], text[:4000],
                                                              created or self._clock(), importance, h)).lastrowid
        self._db.execute("DELETE FROM mw_fts WHERE rowid=?", (nid,))
        self._db.execute("INSERT INTO mw_fts(rowid, label, text) VALUES (?,?,?)", (nid, label[:200], text[:4000]))
        return nid

    def _link(self, a: int, b: int, kind: str, w: float, cap: float | None = None) -> None:
        """Connect two memories, or strengthen their connection.

        Args:
            a (int): The number of the first memory.
            b (int): The number of the second memory.
            kind (str): Kind of item.
            w (float): How strong the connection is.
            cap (float | None): The greatest strength of a connection. Optional.
        """
        if a == b:
            return
        a, b = min(a, b), max(a, b)
        now = self._clock()
        self._db.execute("INSERT INTO mw_links(a, b, kind, weight, updated) VALUES (?,?,?,?,?) ON CONFLICT(a, b, kind) "
                         "DO UPDATE SET weight = MIN(COALESCE(?, 1e9), weight + excluded.weight), updated=excluded.updated",
                         (a, b, kind, w, now, cap))

    def add(self, ref: str, kind: str, label: str, text: str = "", created: float | None = None,
            importance: float = 0.5, extra_concepts: Iterable[str] = ()) -> bool:
        """Add or refresh one memory. False when it is already in the web unchanged.

        Args:
            ref (str): The reference.
            kind (str): Kind of item.
            label (str): Label text.
            text (str): The text to work on. Defaults to ``''``.
            created (float | None): When it was made; now when left out.
            importance (float): How important it is. Defaults to ``0.5``.
            extra_concepts (Iterable[str]): Terms that belong to it as well. Defaults to ``()``.

        Returns:
            bool: True if that was done, otherwise False.
        """
        body = f"{label}\n{text}".strip()
        h = hashlib.sha1(body.encode("utf-8", "ignore")).hexdigest()[:16]
        with self._lock:
            row = self._db.execute("SELECT id, hash FROM mw_nodes WHERE ref=?", (ref,)).fetchone()
            if row and row["hash"] == h:
                return False
            if row:                                       # changed: its old concept links go
                self._db.execute("DELETE FROM mw_links WHERE (a=? OR b=?) AND kind IN ('mentions')", (row["id"], row["id"]))
            nid = self._node(ref, kind, label, text, created, importance, h)
            cs = concepts_in(body)
            for extra in extra_concepts:
                if extra and extra.strip():
                    cs.insert(0, (extra.strip().lower(), extra.strip()))
            cids = []
            for norm, lab in dict(cs).items():
                cid = self._node(f"c:{norm}", "concept", lab)
                if cid not in cids:
                    cids.append(cid)
                    self._link(nid, cid, "mentions", 1.0, cap=1.0)
            top = cids[:8]
            if len(top) > 1:
                share = 1.0 / (len(top) - 1)
                for i in range(len(top)):
                    for j in range(i + 1, len(top)):
                        self._link(top[i], top[j], "co", share)
            self._db.commit()
        return True

    def link_sequence(self, ref_a: str, ref_b: str, weight: float = 0.5) -> None:
        """Conversations that followed each other (same sitting) are linked.

        Args:
            ref_a (str): The earlier memory.
            ref_b (str): The later memory.
            weight (float): How strong it is. Defaults to ``0.5``.
        """
        with self._lock:
            ids = [self._db.execute("SELECT id FROM mw_nodes WHERE ref=?", (r,)).fetchone() for r in (ref_a, ref_b)]
            if all(ids):
                self._link(ids[0][0], ids[1][0], "next", weight, cap=1.0)
                self._db.commit()

    def remove(self, ref: str) -> bool:
        """Remove a memory from the web.

        Args:
            ref (str): The reference.

        Returns:
            bool: True if that was done, otherwise False.
        """
        with self._lock:
            row = self._db.execute("SELECT id FROM mw_nodes WHERE ref=?", (ref,)).fetchone()
            if not row:
                return False
            nid = row[0]
            self._db.execute("DELETE FROM mw_links WHERE a=? OR b=?", (nid, nid))
            self._db.execute("DELETE FROM mw_fts WHERE rowid=?", (nid,))
            self._db.execute("DELETE FROM mw_nodes WHERE id=?", (nid,))
            # concepts that no memory mentions any more go too
            self._db.execute("DELETE FROM mw_fts WHERE rowid IN (SELECT id FROM mw_nodes n WHERE kind='concept' AND NOT EXISTS "
                             "(SELECT 1 FROM mw_links l WHERE (l.a=n.id OR l.b=n.id) AND l.kind='mentions'))")
            orphans = [r[0] for r in self._db.execute(
                "SELECT id FROM mw_nodes n WHERE kind='concept' AND NOT EXISTS "
                "(SELECT 1 FROM mw_links l WHERE (l.a=n.id OR l.b=n.id) AND l.kind='mentions')")]
            for o in orphans:
                self._db.execute("DELETE FROM mw_links WHERE a=? OR b=?", (o, o))
                self._db.execute("DELETE FROM mw_nodes WHERE id=?", (o,))
            self._db.commit()
            return True

    def refs(self, prefix: str) -> set[str]:
        """The marks of all memories of a kind.

        Args:
            prefix (str): How the marks begin.

        Returns:
            set[str]: The marks of all memories of a kind.
        """
        with self._lock:
            return {r[0] for r in self._db.execute("SELECT ref FROM mw_nodes WHERE ref LIKE ?", (prefix + "%",))}

    def meta(self, k: str, v: str | None = None) -> str | None:
        """Read or set a note of the web, such as when it was last updated.

        Args:
            k (str): The name of the note.
            v (str | None): The value to save; left out for reading.

        Returns:
            str | None: The text.
        """
        with self._lock:
            if v is None:
                row = self._db.execute("SELECT v FROM mw_meta WHERE k=?", (k,)).fetchone()
                return row[0] if row else None
            self._db.execute("INSERT OR REPLACE INTO mw_meta(k, v) VALUES (?,?)", (k, v))
            self._db.commit()
            return v

    # ---------------------------------------------------------- reading
    def _weight(self, row: sqlite3.Row, now: float) -> float:
        """How strong a connection is now; those from use fade.

        Args:
            row (sqlite3.Row): Database row.
            now (float): Current time (injectable for tests).

        Returns:
            float: How strong a connection is now; those from use fade.
        """
        w = row["weight"]
        if row["kind"] == "recalled":
            age = max(0.0, (now - (row["updated"] or now)) / 86400)
            w *= 0.5 ** (age / self.RECALL_HALF_LIFE_DAYS)
        elif row["kind"] == "next":
            w *= 0.6
        return w

    def _neighbours(self, ids: list[int], now: float) -> dict[int, list[tuple[int, float]]]:
        """What is directly connected with some memories.

        Args:
            ids (list[int]): The marks of the entries.
            now (float): Current time (injectable for tests).

        Returns:
            dict[int, list[tuple[int, float]]]: What is directly connected with some memories.
        """
        out: dict[int, list[tuple[int, float]]] = defaultdict(list)
        if not ids:
            return out
        qs = ",".join("?" * len(ids))
        for r in self._db.execute(f"SELECT a, b, kind, weight, updated FROM mw_links WHERE a IN ({qs}) OR b IN ({qs})",
                                  (*ids, *ids)):
            w = self._weight(r, now)
            if r["a"] in ids:
                out[r["a"]].append((r["b"], w))
            if r["b"] in ids:
                out[r["b"]].append((r["a"], w))
        return out

    def seeds(self, query: str, k: int = 12) -> dict[int, float]:
        """Starting activation: the question's own concepts, plus memories that share its words (FTS5).

        Args:
            query (str): The user's query.
            k (int): How many items to return. Defaults to ``12``.

        Returns:
            dict[int, float]: Starting activation: the question's own concepts, plus memories that
                share its words (FTS5).
        """
        act: dict[int, float] = {}
        cs = concepts_in(query, limit=8)
        with self._lock:
            for norm, _lab in cs:
                row = self._db.execute("SELECT id FROM mw_nodes WHERE ref=?", (f"c:{norm}",)).fetchone()
                if row:
                    act[row[0]] = act.get(row[0], 0) + 1.0
            words = [w for w in re.findall(r"[\w]+", (query or "").lower()) if w not in _STOP and len(w) > 2]
            if words:
                expr = " OR ".join(f'"{w}"' for w in dict.fromkeys(words))
                try:
                    rows = self._db.execute("SELECT rowid, bm25(mw_fts) AS s FROM mw_fts WHERE mw_fts MATCH ? "
                                            "ORDER BY s LIMIT ?", (expr, k)).fetchall()
                except sqlite3.OperationalError:
                    rows = []
                if rows:
                    best = -rows[0]["s"] or 1.0
                    for r in rows:
                        act[r["rowid"]] = max(act.get(r["rowid"], 0), 0.8 * (-r["s"]) / best)
        return act

    def activate(self, seeds: dict[int, float]) -> tuple[dict[int, float], dict[int, int]]:
        """Spreading activation from *seeds*. Returns (activation per node, best parent per node).

        Args:
            seeds (dict[int, float]): Spreading activation from *seeds*.

        Returns:
            tuple[dict[int, float], dict[int, int]]: In this order: ``act`` and ``parent``.
        """
        now = self._clock()
        act = dict(seeds)
        parent: dict[int, int] = {}
        frontier = dict(seeds)
        with self._lock:
            for _hop in range(self.HOPS):
                if not frontier:
                    break
                top = sorted(frontier.items(), key=lambda kv: -kv[1])[: self.FRONTIER]
                nbrs = self._neighbours([n for n, _ in top], now)
                nxt: dict[int, float] = defaultdict(float)
                best_gain: dict[int, float] = {}
                for node, a in top:
                    links = nbrs.get(node, [])
                    fan = sum(w for _, w in links) or 1.0
                    fan = max(1.0, fan) ** 0.75          # big hubs pass on less to each neighbour
                    for other, w in links:
                        gain = a * self.HOP_DECAY * w / fan
                        if gain < 1e-4:
                            continue
                        nxt[other] += gain
                        if other not in seeds and gain > best_gain.get(other, 0):
                            best_gain[other] = gain
                            parent[other] = node
                for n, g in nxt.items():
                    act[n] = act.get(n, 0) + g
                frontier = {n: g for n, g in nxt.items() if g > 1e-3}
        return act, parent

    def recall(self, query: str, n: int = 5, kinds: Iterable[str] | None = None, learn: bool = True) -> list[Recalled]:
        """Find memories that belong to a question, also over several steps.

        Args:
            query (str): The user's query.
            n (int): How many items to return. Defaults to ``5``.
            kinds (Iterable[str] | None): Which kinds to include. Optional.
            learn (bool): Whether to strengthen the connections that were used. Defaults to
                ``True``.

        Returns:
            list[Recalled]: The entries, each a ``Recalled``.
        """
        seeds = self.seeds(query)
        if not seeds:
            return []
        act, parent = self.activate(seeds)
        want = set(kinds or [k for k in KINDS if k != "concept"])
        ids = [i for i in act if act[i] > 0]
        if not ids:
            return []
        now = self._clock()
        with self._lock:
            qs = ",".join("?" * len(ids))
            rows = {r["id"]: r for r in self._db.execute(
                f"SELECT id, ref, kind, label, text, created, importance, uses FROM mw_nodes WHERE id IN ({qs})", ids)}
            labels = {}
            scored = []
            for i, r in rows.items():
                if r["kind"] not in want:
                    continue
                age = max(0.0, (now - (r["created"] or now)) / 86400)
                recency = 0.75 + 0.25 * 0.5 ** (age / 120)
                s = act[i] * (0.8 + 0.4 * (r["importance"] or 0.5)) * recency * (1 + 0.05 * min(10, r["uses"] or 0))
                scored.append((s, i))
            scored.sort(reverse=True)
            out: list[Recalled] = []
            top_s = scored[0][0] if scored else 1.0
            # Memories reached only through links score far below direct hits; they get their own bar, relative to
            # the best of them, so association can bring up what shares no words with the question.
            assoc = [s for s, i in scored if i not in seeds]
            best_assoc = assoc[0] if assoc else 0.0
            keep = [(s, i) for s, i in scored
                    if s >= 0.08 * top_s or (i not in seeds and s >= 0.3 * best_assoc and s > 0.01)]
            for s, i in keep[:n]:
                r = rows[i]
                via, cur, guard = [], parent.get(i), 0
                while cur is not None and guard < 4:
                    if cur not in labels:
                        lr = self._db.execute("SELECT label, kind FROM mw_nodes WHERE id=?", (cur,)).fetchone()
                        labels[cur] = (lr["label"], lr["kind"]) if lr else ("?", "")
                    if labels[cur][1] == "concept":
                        via.insert(0, labels[cur][0])
                    cur = parent.get(cur)
                    guard += 1
                out.append(Recalled(r["ref"], r["kind"], r["label"], r["text"], round(s, 4), via, r["created"]))
            if learn and out:
                self._strengthen([i for _, i in scored[: len(out)]], now)
        return out

    def _strengthen(self, ids: list[int], now: float) -> None:
        """Strengthen the connections between memories that were used together.

        Args:
            ids (list[int]): The marks of the entries.
            now (float): Current time (injectable for tests).
        """
        for i in ids:
            self._db.execute("UPDATE mw_nodes SET uses=uses+1, last_used=? WHERE id=?", (now, i))
        top = ids[:3]
        for x in range(len(top)):
            for y in range(x + 1, len(top)):
                self._link(top[x], top[y], "recalled", self.RECALL_LINK, cap=self.RECALL_LINK_MAX)
        self._db.commit()

    def concept(self, name: str) -> Optional[dict]:
        """Find a term in the web.

        Args:
            name (str): Name to use.

        Returns:
            Optional[dict]: A term in the web.
        """
        from .knowledge_graph import normalise_name
        norm = normalise_name(name)
        with self._lock:
            row = self._db.execute("SELECT id, label FROM mw_nodes WHERE ref=?", (f"c:{norm}",)).fetchone()
            if row is None:
                st = _stem(norm)
                row = self._db.execute("SELECT id, label FROM mw_nodes WHERE ref=?", (f"c:{st}",)).fetchone()
            if row is None:
                row = self._db.execute("SELECT id, label FROM mw_nodes WHERE kind='concept' AND label LIKE ? "
                                       "ORDER BY length(label) LIMIT 1", (f"%{name.strip()}%",)).fetchone()
        return dict(row) if row else None

    def associations(self, name: str, n: int = 8) -> tuple[list[tuple[str, float]], list[Recalled]]:
        """Concepts most associated with *name* and the memories that tie them together.

        Args:
            name (str): The name.
            n (int): How many items to return. Defaults to ``8``.

        Returns:
            tuple[list[tuple[str, float]], list[Recalled]]: Concepts most associated with *name* and
                the memories that tie them together.
        """
        c = self.concept(name)
        seeds = {c["id"]: 1.0} if c else self.seeds(name)
        if not seeds:
            return [], []
        act, _ = self.activate(seeds)
        with self._lock:
            ids = [i for i in act if i not in seeds]
            if not ids:
                return [], []
            qs = ",".join("?" * len(ids))
            rows = self._db.execute(f"SELECT id, label FROM mw_nodes WHERE kind='concept' AND id IN ({qs})", ids).fetchall()
        best: dict[str, float] = {}
        for r in rows:
            lab = r["label"]
            if lab.lower() != (name or "").strip().lower():
                best[lab.lower()] = max(best.get(lab.lower(), 0.0), act[r["id"]])
        shown = {r["label"].lower(): r["label"] for r in rows}
        concepts = [(shown[k], v) for k, v in sorted(best.items(), key=lambda kv: -kv[1])][:n]
        return concepts, self.recall(name, n=4, learn=False)

    def path(self, a: str, b: str, max_depth: int = 5) -> list[str]:
        """Shortest chain of concepts and memories linking two things.

        Args:
            a (str): Where to start.
            b (str): Where to go.
            max_depth (int): Maximum depth. Defaults to ``5``.

        Returns:
            list[str]: Shortest chain of concepts and memories linking two things.
        """
        ca, cb = self.concept(a), self.concept(b)
        if not ca or not cb:
            return []
        start, goal = ca["id"], cb["id"]
        prev = {start: None}
        frontier = [start]
        now = self._clock()
        with self._lock:
            for _ in range(max_depth):
                nbrs = self._neighbours(frontier, now)
                nxt = []
                for node in frontier:
                    for other, w in sorted(nbrs.get(node, []), key=lambda x: -x[1])[:40]:
                        if other not in prev:
                            prev[other] = node
                            nxt.append(other)
                if goal in prev:
                    break
                frontier = nxt
            if goal not in prev:
                return []
            chain, cur = [], goal
            while cur is not None:
                r = self._db.execute("SELECT label, kind FROM mw_nodes WHERE id=?", (cur,)).fetchone()
                chain.append(r["label"] if r["kind"] == "concept" else f"({r['kind']}: {r['label'][:60]})")
                cur = prev[cur]
        return list(reversed(chain))

    def stats(self) -> dict:
        """Count the memories and connections by kind.

        Returns:
            dict: A dictionary with ``nodes``, ``by_kind`` and ``links``.
        """
        with self._lock:
            kinds = dict(self._db.execute("SELECT kind, COUNT(*) FROM mw_nodes GROUP BY kind").fetchall())
            links = self._db.execute("SELECT COUNT(*) FROM mw_links").fetchone()[0]
        return {"nodes": sum(kinds.values()), "by_kind": kinds, "links": links}

    def graph(self, max_nodes: int = 200, focus: str | None = None) -> dict:
        """Nodes and links for drawing: the most connected part of the web, or the neighbourhood of *focus*.

        Args:
            max_nodes (int): How many points to draw at most. Defaults to ``200``.
            focus (str | None): What to put in the middle. Optional.

        Returns:
            dict: A dictionary with ``nodes`` and ``links``.
        """
        with self._lock:
            if focus:
                seeds = self.seeds(focus)
                act, _ = self.activate(seeds) if seeds else ({}, {})
                ids = [i for i, _ in sorted(act.items(), key=lambda kv: -kv[1])[:max_nodes]]
            else:
                ids = [r[0] for r in self._db.execute(
                    "SELECT n.id FROM mw_nodes n LEFT JOIN (SELECT a AS id, SUM(weight) w FROM mw_links GROUP BY a "
                    "UNION ALL SELECT b, SUM(weight) FROM mw_links GROUP BY b) d ON d.id=n.id GROUP BY n.id "
                    "ORDER BY COALESCE(SUM(d.w),0) DESC LIMIT ?", (max_nodes,))]
            if not ids:
                return {"nodes": [], "links": []}
            qs = ",".join("?" * len(ids))
            nodes = [{"id": r["id"], "label": r["label"][:60], "kind": r["kind"], "text": (r["text"] or "")[:300]}
                     for r in self._db.execute(f"SELECT id, label, kind, text FROM mw_nodes WHERE id IN ({qs})", ids)]
            links = [{"source": r["a"], "target": r["b"], "kind": r["kind"], "weight": round(r["weight"], 3)}
                     for r in self._db.execute(f"SELECT a, b, kind, weight FROM mw_links WHERE a IN ({qs}) AND b IN ({qs})",
                                               (*ids, *ids))]
        return {"nodes": nodes, "links": links}

    def close(self) -> None:
        """Close the web of memories."""
        with self._lock:
            self._db.close()


# ------------------------------------------------------------------ syncing Mnemosyne's stores into the web
_META_INTENTS = {"recall", "remember", "get_history", "get_memory_stats", "export_memory", "graph_connections",
                 "memory_web", "recall_on_date", "review_stale_facts", "set_fact_importance", "greeting", "chat_smalltalk"}


def _ts(v) -> float | None:
    """Read a time in any of the stored forms.

    Args:
        v: The value.

    Returns:
        float | None: A time in any of the stored forms. None when there is nothing to give.
    """
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    from datetime import datetime, timezone
    s = str(v).replace("Z", "+00:00")
    for fmt in (None, "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            d = datetime.fromisoformat(s) if fmt is None else datetime.strptime(s[:19], fmt)
            if d.tzinfo is None:
                d = d.replace(tzinfo=timezone.utc)
            return d.timestamp()
        except ValueError:
            continue
    return None


def sync_from(web: MemoryWeb, db, *, documents: Optional[list] = None, photos: Optional[list] = None,
              readable: Callable[[str], str] | None = None, max_talk: int = 2000) -> dict:
    """Bring new or changed memories into the web. Cheap to call often: unchanged ones are skipped by hash.

    Args:
        web (MemoryWeb): The web of memories.
        db: Database handle.
        documents: Library documents from Athena's ``library_documents`` query (name and subject only). Optional.
        photos: Photo records from Iris's ``media_index`` query. Optional.
        readable (Callable[[str], str] | None): Turns stored text into readable text. Optional.
        max_talk (int): Maximum talk. Defaults to ``2000``.

    Returns:
        dict: A dictionary with the details.
    """
    readable = readable or (lambda k: k.replace("_", " "))
    done = defaultdict(int)
    # facts
    try:
        facts = db.get_all_facts(1000)
    except Exception:
        facts = []
    live = set()
    for f in facts:
        key = f.get("key") or ""
        if not key or key == "user_name" or key.startswith(("ares_", "orpheus_", "metis_", "apollo_", "device_location")):
            continue
        ref = f"fact:{key}"
        live.add(ref)
        imp = float(f.get("importance") or 0.5) if isinstance(f.get("importance"), (int, float)) else 0.5
        if web.add(ref, "fact", f"{readable(key)}: {f.get('value')}", "", _ts(f.get("created_at")), imp,
                   extra_concepts=[readable(key)] if not key.startswith("user_") else []):
            done["facts"] += 1
    for ref in web.refs("fact:") - live:          # forgotten facts leave the web too
        web.remove(ref)
        done["removed"] += 1
    # summaries
    try:
        for s in db.get_recent_summaries(500):
            content = s.get("content") or ""
            if content and web.add(f"summary:{s.get('id')}", "summary", (s.get("topic") or "conversation") + " summary",
                                   content, _ts(s.get("created_at") or s.get("period_end")), 0.6,
                                   extra_concepts=[s["topic"]] if s.get("topic") and s["topic"] != "general" else []):
                done["summaries"] += 1
    except Exception:
        logger.debug("summary sync failed", exc_info=True)
    # conversations, newest first, linked to the previous one when within half an hour
    try:
        talks = db.get_recent_interactions(max_talk) or []
    except Exception:
        talks = []
    talks = [t for t in talks if (t.get("intent") or "") not in _META_INTENTS and len((t.get("query") or "")) > 12]
    talks.sort(key=lambda t: t.get("id") or 0)
    prev = None
    for t in talks:
        q, r = (t.get("query") or "").strip(), (t.get("response") or "").strip()
        ref = f"talk:{t.get('id') or hashlib.sha1(q.encode()).hexdigest()[:10]}"
        ts = _ts(t.get("timestamp") or t.get("created_at"))
        if web.add(ref, "talk", q[:120], f"You: {q}\nHestia: {r[:600]}", ts, 0.4):
            done["talks"] += 1
        if prev and ts and prev[1] and 0 <= ts - prev[1] <= 1800:
            web.link_sequence(prev[0], ref)
        prev = (ref, ts)
    # your library (names and subjects only; the text stays in Athena)
    if documents:
        try:
            for d in documents:
                name = d.get("file_name")
                if name and web.add(f"doc:{name}", "doc", name, f"Document in your library ({d.get('subject') or 'unsorted'}): "
                                    + re.sub(r"[_\-.]+", " ", name), None, 0.5):
                    done["docs"] += 1
        except Exception:
            logger.debug("library sync failed", exc_info=True)
    # photos: caption, place, text in the photo
    if photos:
        try:
            for r in photos:
                place = r.get("location_name") or ""
                text = " ".join(x for x in (r.get("caption"), r.get("tags"), place, (r.get("ocr_text") or "")[:300]) if x)
                if web.add(f"photo:{r['id']}", "photo", Path(r.get("file_path") or "").name, text,
                           _ts(r.get("date_taken")), 0.4, extra_concepts=[place.split(",")[0]] if place else []):
                    done["photos"] += 1
        except Exception:
            logger.debug("photo sync failed", exc_info=True)
    web.meta("last_sync", str(time.time()))
    return dict(done)


def describe(recalled: Iterable[Recalled]) -> str:
    """Write memories as a list, with how each was reached.

    Args:
        recalled (Iterable[Recalled]): The memories that were found.

    Returns:
        str: The text.
    """
    lines = []
    for r in recalled:
        body = r.text if r.kind != "fact" else ""
        line = r.label if r.kind == "fact" else (body.split("\n")[0][:220] if r.kind != "photo" else f"photo {r.label}: {body[:160]}")
        why = f" (via {r.why()})" if r.why() else ""
        lines.append(f"- [{r.kind}] {line}{why}")
    return "\n".join(lines)


# ------------------------------------------------------------------ the picture
_VIEW = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Hestia - memory web</title>
<style>body{margin:0;background:#0f1115;color:#e6e6e6;font:14px system-ui,sans-serif;overflow:hidden}
#bar{position:fixed;top:0;left:0;right:0;padding:8px 12px;background:#161a22cc;display:flex;gap:12px;align-items:center;z-index:2}
#bar input{background:#0f1115;border:1px solid #333;color:#eee;padding:5px 8px;border-radius:6px;width:260px}
#info{position:fixed;right:12px;bottom:12px;max-width:380px;background:#161a22ee;border:1px solid #2a2f3a;border-radius:8px;padding:10px;display:none;white-space:pre-wrap}
.k{display:inline-flex;align-items:center;gap:4px;font-size:12px;color:#aaa}.k i{width:10px;height:10px;border-radius:50%;display:inline-block}
canvas{display:block}</style></head><body>
<div id="bar"><b>Memory web</b><input id="q" placeholder="highlight... (e.g. thesis)"><span id="legend"></span><span id="st" style="color:#888"></span></div>
<canvas id="c"></canvas><div id="info"></div>
<script>
const DATA=__DATA__, COL=__COLOURS__;
const cv=document.getElementById('c'),cx=cv.getContext('2d');let W,H;function rs(){W=cv.width=innerWidth;H=cv.height=innerHeight}rs();onresize=rs;
document.getElementById('legend').innerHTML=Object.entries(COL).map(([k,c])=>`<span class="k"><i style="background:${c}"></i>${k}</span>`).join(' ');
document.getElementById('st').textContent=DATA.nodes.length+' nodes, '+DATA.links.length+' links';
const N=DATA.nodes.map((n,i)=>({...n,x:W/2+Math.cos(i)*200*Math.random(),y:H/2+Math.sin(i)*200*Math.random(),vx:0,vy:0,deg:0}));
const idx=new Map(N.map((n,i)=>[n.id,i]));const L=DATA.links.filter(l=>idx.has(l.source)&&idx.has(l.target)).map(l=>({...l,s:idx.get(l.source),t:idx.get(l.target)}));
L.forEach(l=>{N[l.s].deg++;N[l.t].deg++});let hi=null,sel=null,cam={x:0,y:0,z:1},drag=null;
function step(){for(let i=0;i<N.length;i++){const a=N[i];for(let j=i+1;j<N.length;j++){const b=N[j];let dx=a.x-b.x,dy=a.y-b.y,d=dx*dx+dy*dy+0.01;if(d>90000)continue;const f=900/d;dx*=f;dy*=f;a.vx+=dx;a.vy+=dy;b.vx-=dx;b.vy-=dy}}
L.forEach(l=>{const a=N[l.s],b=N[l.t];const dx=b.x-a.x,dy=b.y-a.y,d=Math.sqrt(dx*dx+dy*dy)+0.01,k=(d-60)*0.004*Math.min(2,l.weight+0.3);a.vx+=dx/d*k*d*0.1;a.vy+=dy/d*k*d*0.1;b.vx-=dx/d*k*d*0.1;b.vy-=dy/d*k*d*0.1});
N.forEach(n=>{n.vx+=(W/2-n.x)*0.0008;n.vy+=(H/2-n.y)*0.0008;if(n!==drag){n.x+=n.vx*0.5;n.y+=n.vy*0.5}n.vx*=0.6;n.vy*=0.6})}
function tr(n){return[(n.x-W/2)*cam.z+W/2+cam.x,(n.y-H/2)*cam.z+H/2+cam.y]}
function draw(){step();cx.clearRect(0,0,W,H);const q=document.getElementById('q').value.toLowerCase().trim();
const lit=new Set();if(q)N.forEach((n,i)=>{if((n.label+' '+n.text).toLowerCase().includes(q))lit.add(i)});if(sel!==null){lit.add(sel);L.forEach(l=>{if(l.s===sel)lit.add(l.t);if(l.t===sel)lit.add(l.s)})}
L.forEach(l=>{const[a1,a2]=tr(N[l.s]),[b1,b2]=tr(N[l.t]);const on=lit.size&&lit.has(l.s)&&lit.has(l.t);cx.strokeStyle=on?'#ffffffaa':(lit.size?'#ffffff10':'#ffffff26');cx.lineWidth=Math.min(3,0.4+l.weight)*(l.kind==='recalled'?1.5:1);cx.setLineDash(l.kind==='next'?[3,3]:[]);cx.beginPath();cx.moveTo(a1,a2);cx.lineTo(b1,b2);cx.stroke()});cx.setLineDash([]);
N.forEach((n,i)=>{const[x,y]=tr(n);const r=(n.kind==='concept'?3:4)+Math.min(8,Math.sqrt(n.deg))*cam.z*0.8;const dim=lit.size&&!lit.has(i);cx.globalAlpha=dim?0.15:1;cx.fillStyle=COL[n.kind]||'#ccc';cx.beginPath();cx.arc(x,y,r,0,7);cx.fill();
if(!dim&&(n.deg>4||lit.has(i)||i===hi||cam.z>1.6)){cx.fillStyle='#ddd';cx.font=(n.kind==='concept'?'bold ':'')+'11px system-ui';cx.fillText(n.label.slice(0,40),x+r+2,y+3)}cx.globalAlpha=1});requestAnimationFrame(draw)}
function pick(e){let b=-1,bd=1e9;N.forEach((n,i)=>{const[x,y]=tr(n);const d=(x-e.clientX)**2+(y-e.clientY)**2;if(d<bd){bd=d;b=i}});return bd<200?b:-1}
cv.onmousedown=e=>{const i=pick(e);if(i>=0){drag=N[i];sel=i;const n=N[i];const box=document.getElementById('info');box.style.display='block';box.textContent=`[${n.kind}] ${n.label}\n\n${n.text||''}`}else{drag={pan:true,x:e.clientX,y:e.clientY};sel=null;document.getElementById('info').style.display='none'}};
cv.onmousemove=e=>{if(drag&&drag.pan){cam.x+=e.clientX-drag.x;cam.y+=e.clientY-drag.y;drag.x=e.clientX;drag.y=e.clientY}else if(drag){drag.x=(e.clientX-W/2-cam.x)/cam.z+W/2;drag.y=(e.clientY-H/2-cam.y)/cam.z+H/2}else hi=pick(e)};
cv.onmouseup=()=>drag=null;cv.onwheel=e=>{cam.z=Math.max(0.2,Math.min(5,cam.z*(e.deltaY<0?1.1:0.9)));e.preventDefault()};draw();
</script></body></html>"""


def render_html(graph: dict) -> str:
    """Draw the web as a page that needs nothing from the internet.

    Args:
        graph (dict): The graph to work on.

    Returns:
        str: The web as a page that needs nothing from the internet.
    """
    data = json.dumps(graph).replace("</", "<\\/")
    return _VIEW.replace("__DATA__", data).replace("__COLOURS__", json.dumps(KIND_COLOUR))
