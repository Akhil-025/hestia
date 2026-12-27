#!/usr/bin/env python3
"""
scripts/export_training.py

Turns your own use of Hestia into a data set for adapting a language model (LoRA fine-tuning, with a tool such as Unsloth or
Axolotl). Only the data is made here; training needs a graphics card with 8 GB or more and happens outside Hestia.

    python scripts/export_training.py understanding.jsonl                sentence to intent, from the examples and your corrections
    python scripts/export_training.py answers.jsonl --answers            your questions and the answers you didn't complain about

Names, numbers, addresses and anything about health or money are replaced or left out. Look through the file before you use
it anywhere else; this can't recognise everything.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_OUT = re.compile(r"\b(?:password|passcode|otp|pin|salary|loan|bank|doctor|medicine|diagnos\w*|allerg\w*|blood|therapy|pregnan\w*|depress\w*|aadhaar|passport)\b", re.I)
_BAD = re.compile(r"\b(?:wrong|no,|not what i|that's not|incorrect|you misunderstood|stop)\b", re.I)


def understanding() -> list[dict]:
    """Sentence to intent, from the examples that ship with Hestia.

    Returns:
        list[dict]: Chats of one question and one answer.
    """
    import yaml
    doc = yaml.safe_load((ROOT / "config/nlu_examples.yaml").read_text(encoding="utf-8"))
    out = []
    for e in (doc.get("examples") if isinstance(doc, dict) else doc) or []:
        if not isinstance(e, dict):
            continue
        said, got = str(e.get("user") or e.get("utterance") or ""), e.get("output") if isinstance(e.get("output"), dict) else e
        if said and got.get("intent"):
            out.append({"messages": [{"role": "user", "content": said}, {"role": "assistant", "content": json.dumps({"intent": got["intent"], "entities": got.get("entities") or {}}, ensure_ascii=False)}]})
    return out


def answers(db: Path, names: list[str]) -> list[dict]:
    """Your questions with the answers that nothing suggests were wrong.

    Args:
        db (Path): Mnemosyne's database.
        names (list[str]): Names to replace.

    Returns:
        list[dict]: Chats of one question and one answer.
    """
    from scripts.replay_queries import anonymise
    c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        rows = c.execute("SELECT user_text, hestia_response, intent FROM interaction_log ORDER BY id").fetchall()
    finally:
        c.close()
    out, seen = [], set()
    for i, (q, a, intent) in enumerate(rows):
        after = rows[i + 1] if i + 1 < len(rows) else ("", "", "")
        if not q or not a or str(q).startswith("gAAAA") or intent == "take_note" or not 40 <= len(a) <= 3000 or _OUT.search(q + " " + a) or _BAD.search(after[0] or "") or after[2] == "report_mistake" or q.lower() in seen:
            continue
        seen.add(q.lower())
        out.append({"messages": [{"role": "user", "content": anonymise(q, names)}, {"role": "assistant", "content": anonymise(a, names)}]})
    return out


def main(argv: "list[str] | None" = None) -> int:
    """The command line.

    Args:
        argv (list[str] | None): Arguments. Optional.

    Returns:
        int: The exit status.
    """
    ap = argparse.ArgumentParser(description="Makes a data set for adapting a language model.")
    ap.add_argument("file")
    ap.add_argument("--answers", action="store_true")
    ap.add_argument("--db", default=str(ROOT / "data/hestia.db"))
    ap.add_argument("--name", action="append", default=[], help="a name to replace (repeatable)")
    ap.add_argument("--keep", type=float, default=0.1, help="share kept aside for testing")
    a = ap.parse_args(argv)
    if a.answers and not Path(a.db).exists():
        print(f"{a.db} doesn't exist", file=sys.stderr)
        return 1
    rows = answers(Path(a.db), a.name) if a.answers else understanding()
    random.Random(7).shuffle(rows)
    n = int(len(rows) * min(0.5, max(0.0, a.keep)))
    out = Path(a.file)
    for p, part in ((out, rows[n:]), (out.with_name(out.stem + "-test" + out.suffix), rows[:n])):
        p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in part), encoding="utf-8")
        print(f"{p}: {len(part)} examples")
    if a.answers and len(rows) < 300:
        print("That is too little to train on; a few hundred good answers are the least. Prompts and examples help more until then.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
