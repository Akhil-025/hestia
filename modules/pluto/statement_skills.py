"""
modules/pluto/statement_skills.py

How to bring in the mutual fund statement. The file has a password, and a password never goes through the chat: a small script asks for it
in the terminal and forgets it.
"""
from __future__ import annotations

from typing import Any

from core.skills import Skills, plural
from modules.pluto.fund_statement import code_of

SKILLS = Skills("pluto")


@SKILLS.add("pluto_fund_statement", r"(?:how (?:do|can) i )?(?:import|read|load|add|upload|bring in|sync) (?:my |the |a )?(?:latest |new )?(?:mutual funds?|cas|cams|kfin(?:tech)?|consolidated account|fund)(?: account)?(?: statements?| pdf| holdings?)+(?: .*)?", r"(?:import|load|sync) (?:my )?(?:mutual funds|sips?|folios?)")
def statement(pl: Any, text: str, m: dict) -> tuple[str, dict]:
    """How to import the statement of your mutual funds without giving its password to the chat.

    Say, for example: "import my mutual fund statement".

    Args:
        pl (Any): Pluto.
        text (str): The request.
        m (dict): Nothing.

    Returns:
        tuple[str, dict]: The steps, and how many funds are known already.
    """
    rows = [r for r in pl.pf_manager.db.get_investments() if r.get("type") == "mutual_fund" and code_of(r["name"])]
    head = f"I know {plural(len(rows), 'fund')} from an earlier statement; a new one updates them.\n" if rows else ""
    return head + ("1. Order the statement at camsonline.com: Investors, Statements, CAS - CAMS + KFintech. Choose Detailed, \"without zero balance folios\", and a password of your own. It comes by e-mail as a PDF.\n"
                   "2. In a terminal in my folder, run: python scripts/import_funds.py \"path to the statement.pdf\"\n"
                   "3. It asks for the PDF's password there, shows what it found, and saves only after you say yes.\n"
                   "Don't type the password to me. The PDF is read on this computer, and I keep only funds, units and cost: no PAN, folio number or address."), {"known": len(rows)}
