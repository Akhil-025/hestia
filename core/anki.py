"""
core/anki.py

Writes cards to learn from as a package that Anki imports.
"""
from __future__ import annotations

import hashlib
import html
import json
import sqlite3
import tempfile
import time
import zipfile
from pathlib import Path


def deck(title: str, rows: list[tuple[str, str]], path: Path) -> None:
    """A deck for Anki.

    Args:
        title (str): Its name.
        rows (list[tuple[str, str]]): Front and back of each card.
        path (Path): The .apkg to write.
    """
    now, home, model = int(time.time()), int(time.time() * 1000), int(time.time() * 1000) + 7
    fields = [{"name": n, "ord": i, "sticky": False, "rtl": False, "font": "Arial", "size": 20, "media": []} for i, n in enumerate(("Front", "Back"))]
    kind = {str(model): {"id": model, "name": "Hestia card", "type": 0, "mod": now, "usn": -1, "sortf": 0, "did": home, "latexPre": "", "latexPost": "", "tags": [], "vers": [], "flds": fields, "req": [[0, "all", [0]]],
                         "tmpls": [{"name": "Card 1", "ord": 0, "qfmt": "{{Front}}", "afmt": "{{FrontSide}}<hr id=answer>{{Back}}", "bqfmt": "", "bafmt": "", "did": None}], "css": ".card{font-family:arial;font-size:22px;text-align:center}"}}
    one = {"id": 1, "name": "Default", "mod": now, "usn": -1, "lrnToday": [0, 0], "revToday": [0, 0], "newToday": [0, 0], "timeToday": [0, 0], "collapsed": False, "browserCollapsed": False, "desc": "", "dyn": 0, "conf": 1, "extendNew": 10, "extendRev": 50}
    conf = {"1": {"id": 1, "name": "Default", "mod": 0, "usn": 0, "maxTaken": 60, "autoplay": True, "timer": 0, "replayq": True, "dyn": False, "new": {"bury": True, "delays": [1, 10], "initialFactor": 2500, "ints": [1, 4, 7], "order": 1, "perDay": 20, "separate": True}, "lapse": {"delays": [10], "leechAction": 0, "leechFails": 8, "minInt": 1, "mult": 0}, "rev": {"bury": True, "ease4": 1.3, "fuzz": 0.05, "ivlFct": 1, "maxIvl": 36500, "minSpace": 1, "perDay": 100}}}
    with tempfile.TemporaryDirectory() as at:
        f = Path(at) / "collection.anki2"
        db = sqlite3.connect(f)
        db.executescript("CREATE TABLE col(id integer primary key,crt integer not null,mod integer not null,scm integer not null,ver integer not null,dty integer not null,usn integer not null,ls integer not null,conf text not null,models text not null,decks text not null,dconf text not null,tags text not null);"
                         "CREATE TABLE notes(id integer primary key,guid text not null,mid integer not null,mod integer not null,usn integer not null,tags text not null,flds text not null,sfld integer not null,csum integer not null,flags integer not null,data text not null);"
                         "CREATE TABLE cards(id integer primary key,nid integer not null,did integer not null,ord integer not null,mod integer not null,usn integer not null,type integer not null,queue integer not null,due integer not null,ivl integer not null,factor integer not null,reps integer not null,lapses integer not null,left integer not null,odue integer not null,odid integer not null,flags integer not null,data text not null);"
                         "CREATE TABLE revlog(id integer primary key,cid integer not null,usn integer not null,ease integer not null,ivl integer not null,lastIvl integer not null,factor integer not null,time integer not null,type integer not null);CREATE TABLE graves(usn integer not null,oid integer not null,type integer not null);"
                         "CREATE INDEX ix_notes_usn on notes(usn);CREATE INDEX ix_cards_usn on cards(usn);CREATE INDEX ix_revlog_usn on revlog(usn);CREATE INDEX ix_cards_nid on cards(nid);CREATE INDEX ix_cards_sched on cards(did,queue,due);CREATE INDEX ix_revlog_cid on revlog(cid);CREATE INDEX ix_notes_csum on notes(csum);")
        db.execute("INSERT INTO col VALUES(1,?,?,?,11,0,0,0,?,?,?,?,'{}')", (now, now * 1000, now * 1000, json.dumps({"nextPos": len(rows) + 1, "estTimes": True, "activeDecks": [1], "sortType": "noteFld", "timeLim": 0, "sortBackwards": False, "addToCur": True, "curDeck": 1, "newBury": True, "newSpread": 0, "dueCounts": True, "curModel": str(model), "collapseTime": 1200}), json.dumps(kind), json.dumps({"1": one, str(home): {**one, "id": home, "name": title}}), json.dumps(conf)))
        for i, (a, b) in enumerate(rows, 1):
            a, b = html.escape(a, quote=False).replace("\n", "<br>"), html.escape(b, quote=False).replace("\n", "<br>")
            db.execute("INSERT INTO notes VALUES(?,?,?,?,-1,'',?,?,?,0,'')", (home + i, hashlib.sha1(f"{home}{a}".encode()).hexdigest()[:10], model, now, f"{a}\x1f{b}", a, int(hashlib.sha1(a.encode()).hexdigest()[:8], 16)))
            db.execute("INSERT INTO cards VALUES(?,?,?,0,?,-1,0,0,?,0,0,0,0,0,0,0,0,'')", (home + 100_000 + i, home + i, home, now, i))
        db.commit()
        db.close()
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            z.write(f, "collection.anki2")
            z.writestr("media", "{}")
