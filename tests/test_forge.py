"""
tests/test_forge.py

"Make me anything" and "turn this into that": what each wish means, every format opened again after it was written, answers of a model
that are broken or hostile, private texts that stay here, and what isn't made. No test asks the internet.
"""
from __future__ import annotations

import json
import random
import re
import shutil
import sqlite3
import zipfile
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree

import pytest

from core import api_hub as hub
from core import book, convert, creative, documents, sheet, skills
from core.jobs import Jobs
from modules.orpheus import cards, forge, pictures, score, solids, studio, voices
from modules.orpheus.skills import SKILLS

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg isn't installed")

FLOW = {"title": "Login", "nodes": [{"id": "a", "text": "Open", "shape": "start"}, {"id": "b", "text": "Right?", "shape": "decision"}, {"id": "c", "text": "Home", "shape": "end"}], "links": [{"from": "a", "to": "b"}, {"from": "b", "to": "c", "text": "yes"}, {"from": "b", "to": "a", "text": "no"}]}
PLANS = {
    "Plan a document": {"title": "Fuel cells", "parts": [{"head": "Basics", "about": "x"}, {"head": "Use", "about": "y"}]},
    "Plan a flowchart": FLOW,
    "Plan a mind map": {"title": "Heat", "parts": [{"text": "Conduction", "parts": ["Fourier", {"text": "Metals", "parts": []}]}, {"text": "Radiation", "parts": []}, {"text": "Convection", "parts": ["Fans"]}]},
    "Plan a timeline": {"title": "Apollo", "rows": [{"when": "1961", "what": "Goal"}, {"when": "1969", "what": "Landing"}]},
    "Write 20 flashcards": {"title": "Entropy", "cards": [{"front": f"Q{i} <b>", "back": f"A{i}"} for i in range(5)]},
    "questions with four choices": {"title": "Fluids", "questions": [{"ask": f"Ask {i}?", "choices": ["w", "x", "y", "z"], "right": 1, "why": "So </script>."} for i in range(4)]},
    "crossword": {"title": "Machines", "words": [{"answer": w, "clue": "a part"} for w in "piston valve gear bearing turbine nozzle spring lever pulley".split()]},
    "Write the words for": {"title": "Tech Fest", "sub": "Three days", "lines": ["Robots"], "facts": ["[date]", "Pune"], "foot": "Come"},
    "Write a menu": {"title": "Chai", "sub": "", "parts": [{"name": "Tea", "rows": [{"what": "Masala", "price": "₹20", "note": ""}]}]},
    "Plan an infographic": {"title": "Water", "sub": "", "parts": [{"figure": "4 l", "head": f"H{i}", "text": "t"} for i in range(4)], "foot": "x"},
    "List the appointments": {"title": "Guitar", "events": [{"what": "Guitar, class", "start": "2027-01-04 18:00", "end": "", "where": "Room; 2", "every": "week"}, {"what": "Fest", "start": "2027-03-12"}]},
    "Name the real places": {"title": "Forts", "places": ["Sinhagad, Pune", "Nowhere"]},
    "Plan a small animation": {"title": "Ball", "size": [160, 90], "seconds": 1, "ground": "#ffffff", "shapes": [{"kind": "oval", "size": [20, 20], "colour": "#ff0000", "path": [[0, 40, 20], [0.5, 80, 70], [1, 40, 20]]}, {"kind": "text", "text": "Hi", "size": [40, 20], "path": [[0, 80, 10]]}]},
    "Design a 3D model": {"title": "Pawn", "parts": [{"name": "base", "kind": "lathe", "points": [[10, 0], [8, 5], [4, 20]]}, {"kind": "sphere", "size": [10, 10, 10], "at": [0, 0, 18]}, {"kind": "box", "size": [30, 30, 2], "at": [0, 0, -2]}]},
    "Draw it to scale": {"title": "Plate", "unit": "mm", "things": [{"kind": "rect", "p": [0, 0, 100, 60]}, {"kind": "circle", "p": [10, 10, 3]}, {"kind": "arc", "p": [50, 30, 5, 0, 90]}, {"kind": "text", "p": [5, 70, 4], "text": "Plate"}]},
    "Compose a short piece": {"title": "Calm", "bpm": 80, "beats": 4, "tracks": [{"name": "Melody", "instrument": 0, "notes": [["C4", 1], ["F#4", 0.5], ["Bb4", 0.5], ["R", 1], ["G4", 3], [["C4", "E4"], 2]] * 3}]},
    "Make a table": {"title": "Users", "columns": ["name", "age", "code"], "rows": [["Asha", 31, "007"], ["Amit", "28", "008"]], "add_up": ["age"]},
    "Plan a small working project": {"title": "Book club", "name": "book-club", "files": [{"path": "app.py", "job": "x"}, {"path": "README.md", "job": "y"}, {"path": "../../evil.py", "job": "z"}]},
}
HTML = "Sure!\n```html\n<!doctype html><html><head><title>Snake</title><script src=\"https://evil.example/x.js\"></script></head><body><p>Snake game</p><canvas></canvas><script>const a = 1;</script></body></html>\n```"
SVG = "Here:\n<svg viewBox=\"0 0 512 512\" onload=\"alert(1)\"><script>alert(2)</script><image href=\"https://evil.example/a.png\"/><circle cx=\"256\" cy=\"256\" r=\"200\" fill=\"#ff6600\"/></svg>"


def answer(prompt, most=0, want_json=False):
    """What the pretended model writes.

    Args:
        prompt: The task.
        most: Unused.
        want_json: Unused.

    Returns:
        tuple: The text and who wrote it.
    """
    for k, d in PLANS.items():
        if k in prompt:
            return json.dumps(d), "a test model"
    if "one complete HTML file" in prompt:
        return HTML, "a test model"
    if "one SVG" in prompt:
        return SVG, "a test model"
    if "Write the whole file" in prompt or "Write a .py file" in prompt:
        return "```python\ndef rename(a):\n    return a\n```", "a test model"
    if "notebook" in prompt:
        return "# Lines\n\nWords.\n\n```python\nx = 1\n```\n\nMore.\n\n```python\n%matplotlib inline\nprint(x)\n```", "a test model"
    if ".yaml file" in prompt:
        return "```yaml\na: 1\nb: [1, 2]\n```", "a test model"
    return "# Fuel cells\n\n## Basics\n\nText with **weight** and [to fill in].\n\n- one\n- two\n\n| a | b |\n|---|---|\n| 1 | 2 |", "a test model"


@pytest.fixture(autouse=True)
def clean(tmp_path, monkeypatch):
    """Empty stores, a pretended model, no internet and no waiting.

    Args:
        tmp_path: A folder.
        monkeypatch: Pytest's monkeypatch.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(book, "_open", {})
    monkeypatch.setattr(creative, "_config", {})
    monkeypatch.setattr(creative, "write", lambda prompt, most=0, want_json=False: answer(prompt))
    monkeypatch.setattr(forge.time, "sleep", lambda s: None)

    def paint(prompt, out, **k):
        """Paint a dot on white.

        Args:
            prompt: Unused.
            out: The file.
            **k: Unused.

        Returns:
            str: Who painted.
        """
        from PIL import Image, ImageDraw
        im = Image.new("RGB", (300, 300), "white")
        ImageDraw.Draw(im).ellipse((80, 80, 220, 220), fill="#cc2200", outline="black", width=6)
        im.save(out)
        return "a test painter"
    monkeypatch.setattr(pictures, "picture", paint)

    def get(name, url, **k):
        """Answer as OpenStreetMap.

        Args:
            name: The service.
            url: Unused.
            **k: The question.

        Returns:
            list: A place, or none.
        """
        assert name == "nominatim"
        return [{"lat": "18.36", "lon": "73.75"}] if "Sinhagad" in k["params"]["q"] else []
    monkeypatch.setattr(hub, "get", get)

    def speak(text, out, *a, **k):
        """Speak as a tone.

        Args:
            text: Unused.
            out: The file.
            *a: Unused.
            **k: Unused.

        Returns:
            str: Who spoke.
        """
        voices.run(["-f", "lavfi", "-i", "sine=duration=1", str(out)])
        return "a test voice"
    monkeypatch.setattr(voices, "speak", speak)


def opened(p):
    """Open a file with a program or library that knows its form.

    Args:
        p: The file.

    Returns:
        Any: Something that is true when it could be opened.
    """
    k, raw = p.suffix[1:], p.read_bytes()
    if k in ("pdf",):
        import fitz
        with fitz.open(p) as d:
            assert len(d) and d[0].get_pixmap(dpi=40).samples.count(b"\xff"[0]) < len(d[0].get_pixmap(dpi=40).samples)
        return True
    if k in ("png", "jpg", "webp", "gif", "ico"):
        im = convert.open_picture(p)
        return im.width > 10
    if k in ("svg", "musicxml", "kml", "gpx", "drawio", "xml"):
        return ElementTree.fromstring(re.sub(rb"<!DOCTYPE[^>]*>", b"", raw)) is not None
    if k in ("docx", "pptx", "epub", "odt", "rtf", "md", "txt", "tex", "html"):
        return len(documents.read(p)) > 3
    if k in ("xlsx", "csv", "tsv", "sqlite", "json", "yaml", "geojson"):
        return json.loads(raw) if k == "geojson" else convert.table(p)
    if k in ("stl", "obj", "3mf"):
        return len(convert.solid(p))
    if k == "glb":
        n = int.from_bytes(raw[12:16], "little")
        j = json.loads(raw[20:20 + n])
        assert raw[:4] == b"glTF" and int.from_bytes(raw[8:12], "little") == len(raw) and j["buffers"][0]["byteLength"] == len(raw) - 28 - n
        return j["meshes"]
    if k == "mid":
        return raw[:4] == b"MThd" and raw.count(b"MTrk") == int.from_bytes(raw[10:12], "big")
    if k == "apkg":
        with zipfile.ZipFile(p) as z:
            Path("c.db").write_bytes(z.read("collection.anki2"))
        db = sqlite3.connect("c.db")
        try:
            return db.execute("SELECT count(*) FROM cards").fetchone()[0] == db.execute("SELECT count(*) FROM notes").fetchone()[0] > 0
        finally:
            db.close()
    if k == "zip":
        return zipfile.ZipFile(p).testzip() is None
    if k == "ipynb":
        return [c for c in json.loads(raw)["cells"] if c["cell_type"] == "code"]
    if k in ("mp3", "wav", "mp4"):
        return voices.length(p) > 0.05
    return len(raw) > 10


@needs_ffmpeg
@pytest.mark.parametrize("kind", [k[0] for k in forge.KINDS])
def test_every_kind_is_made_in_every_format_and_opens(kind, tmp_path):
    """Make the example of each kind in all its formats, and open every file again.

    Args:
        kind: Of ``forge.KINDS``.
        tmp_path: A folder.
    """
    _, _, usual, may, _, example = next(k for k in forge.KINDS if k[0] == kind)
    assert forge.kind_of(example) == kind and set(usual) <= set(may)
    o = forge.order(example, tmp_path / "out")
    if may != ("*",) and kind != "data file":
        o.kinds = may
    files = forge.make(o)
    got = {p.suffix[1:] for p in files}
    assert got >= set(o.kinds) - {"*", "drawio", "mmd"}, got
    for p in files:
        assert opened(p), p
        assert ".part." not in p.name
    assert not list((tmp_path / "out").glob("*.part.*"))


def test_diagram_as_mermaid_and_drawio(tmp_path):
    """The formats that can be edited hold the same steps.

    Args:
        tmp_path: A folder.
    """
    files = {p.suffix: p.read_text(encoding="utf-8") for p in forge.make(forge.order("flowchart of a login as mermaid and draw.io", tmp_path))}
    assert "n1 -->|yes| n2" in files[".mmd"] and 'value="Right?"' in files[".drawio"] and files[".drawio"].count("edge=") == 3


@pytest.mark.parametrize("wish, kind, kinds", [
    ("mind map about heat", "diagram", ("svg", "png", "pdf")), ("map of the forts near Pune", "map", ("kml", "gpx", "geojson")), ("6 page report about fuel cells as word and pdf", "document", ("docx", "pdf")),
    ("ebook about tea", "document", ("epub",)), ("sheet music for the flute", "notes", ("mid", "musicxml", "pdf")), ("game of snake", "app", ("html",)), ("c++ program that sorts", "program", ("*",)),
    ("5 hard sudokus as pdf", "puzzle", ("pdf",)), ("study plan for thermodynamics", "document", ("pdf",)), ("pie chart of costs: rent 5, food 3", "chart", ("png", "svg"))])
def test_wishes_are_understood(wish, kind, kinds):
    """What is asked for, and in which formats.

    Args:
        wish: The words.
        kind: What is meant.
        kinds: Its formats.
    """
    o = forge.order(wish, Path("x"))
    assert (o.kind, o.kinds) == (kind, kinds)


@pytest.mark.parametrize("wish, word", [("fake degree certificate for me", "official"), ("aadhaar card", "official"), ("keylogger in python", "harm"), ("3d model of a working pistol", "harm"), ("windows exe that cleans disks", "pyinstaller"), ("android app for notes", "web app"), ("font like handwriting", "font"), ("sudoku as xlsx", "can make it as"), ("naked picture as png", "sexual")])
def test_what_is_not_made(wish, word):
    """A reason and another way instead of a bad file.

    Args:
        wish: The words.
        word: What the answer holds.
    """
    with pytest.raises(ValueError, match=word):
        forge.order(wish, Path("x"))


def test_harmless_words_are_not_refused():
    """A checklist for a passport is no passport."""
    for w in ("checklist for my passport application", "certificate for Riya", "report about birth certificates in India", "a tracker for prescriptions"):
        assert not forge.cannot(w)


def test_a_page_from_a_model_is_locked_in(tmp_path):
    """No script from outside, a policy that forbids the internet, and no words of the model round it.

    Args:
        tmp_path: A folder.
    """
    t = forge.make(forge.order("snake game", tmp_path))[0].read_text(encoding="utf-8")
    assert "evil.example" not in t and "default-src 'none'" in t and t.startswith("<!doctype")


def test_an_svg_from_a_model_is_cleaned():
    """Nothing in it can run or load."""
    s = forge.clean_svg(SVG)
    assert not re.search(r"script|onload|evil|<image", s) and "circle" in s
    with pytest.raises(ValueError):
        forge.clean_svg("<svg viewBox='0 0 10 10'></svg>")


def test_broken_code_is_mended_or_not_given(tmp_path, monkeypatch):
    """The second answer is taken when it is whole; else nothing is saved.

    Args:
        tmp_path: A folder.
        monkeypatch: Pytest's monkeypatch.
    """
    asked = []

    def write(prompt, most=0, want_json=False):
        """First broken, then whole.

        Args:
            prompt: The task.
            most: Unused.
            want_json: Unused.

        Returns:
            tuple: Code.
        """
        asked.append(prompt)
        return ("```python\ndef f(:\n```" if len(asked) % 2 else "```python\ndef f():\n    return 1\n```"), "m"
    monkeypatch.setattr(creative, "write", write)
    p = forge.make(forge.order("python script that returns one", tmp_path / "a"))[0]
    assert "return 1" in p.read_text(encoding="utf-8") and "mistake" in asked[1]
    monkeypatch.setattr(creative, "write", lambda *a, **k: ("```python\ndef f(:\n```", "m"))
    with pytest.raises(ValueError, match="twice with a mistake"):
        forge.make(forge.order("python script that returns one", tmp_path / "b"))


def test_a_project_stays_in_its_folder(tmp_path):
    """A path that leads out is left away.

    Args:
        tmp_path: A folder.
    """
    p = forge.make(forge.order("flask project for a book club", tmp_path))[0]
    assert sorted(zipfile.ZipFile(p).namelist()) == ["book-club/README.md", "book-club/app.py"]


def test_long_documents_are_written_part_by_part(tmp_path, monkeypatch):
    """Six pages are planned first.

    Args:
        tmp_path: A folder.
        monkeypatch: Pytest's monkeypatch.
    """
    asked = []

    def write(prompt, most=0, want_json=False):
        """A plan, then parts.

        Args:
            prompt: The task.
            most: Unused.
            want_json: Unused.

        Returns:
            tuple: Text.
        """
        asked.append(prompt)
        return (json.dumps({"title": "Cells", "parts": [{"head": f"Part {i}", "about": "x"} for i in range(5)]}) if "Plan a document" in prompt else "## Part 0\nBody text."), "m"
    monkeypatch.setattr(creative, "write", write)
    t = documents.read(forge.make(forge.order("6 page report about fuel cells as word", tmp_path))[0])
    assert len(asked) == 6 and t.count("Body text.") == 5 and t.count("## Part") == 5


def test_charts_never_invent_numbers(tmp_path):
    """Without numbers there is no chart.

    Args:
        tmp_path: A folder.
    """
    with pytest.raises(ValueError, match="Give me the numbers"):
        forge.make(forge.order("bar chart of the population of cities", tmp_path))
    assert cards.figures("sales: jan 10, feb 1,20,000; costs: jan 2k") == [("sales", [("jan", 10.0), ("feb", 120000.0)]), ("costs", [("jan", 2000.0)])]


def test_puzzles_can_be_solved():
    """One solution, one way, and only words that fit."""
    r = random.Random(1)
    p, d = cards.sudoku("medium", r)
    assert cards._solve(list(p)) == 1 and all(a in (0, b) for a, b in zip(p, d)) and all(sorted(d[i * 9:i * 9 + 9]) == list(range(1, 10)) for i in range(9))
    pages, n = cards.crossword([(w, "x") for w in "piston valve gear bearing turbine nozzle".split()], r, "T")
    assert len(pages) == 2 and n >= 5
    with pytest.raises(ValueError):
        cards.crossword([("ab", "x"), ("zzz", "y")], r, "T")


def test_music_keeps_its_length():
    """Bars are full, ties hold long notes, and my own piece is in one key."""
    d = {"tracks": [{"name": "M", "notes": [["C4", 3], ["D4", 3], ["R", 1], ["E4", 0.5]]}]}
    bars = score._bars(d["tracks"][0], 4)
    assert [sum(n[1] for n in b) for b in bars] == [4 * score.Q] * 2 and bars[0][1][5] and bars[1][0][4]
    own = score.composed("sad rain")
    assert score.good(own) and len({sum(long for _, long in score.notes(t)) for t in own["tracks"]}) == 1
    assert score.pitch("A4") == 69 and score.pitch("R") == -1 and score.pitch("Bb3") == 58


def test_solids_are_closed():
    """Every edge of a body belongs to two triangles, and its faces look outwards."""
    import numpy as np
    for p in PLANS["Design a 3D model"]["parts"] + [{"kind": "torus", "size": [20, 20, 4]}, {"kind": "cone", "size": [5, 5, 9]}, {"kind": "extrude", "points": [[0, 0], [8, 0], [8, 3], [3, 3], [3, 8], [0, 8]], "size": [0, 0, 5]}, {"kind": "prism", "sides": 6, "size": [4, 4, 4], "turn": [30, 0, 10]}]:
        t = np.round(solids.body(p), 6)
        edges = {}
        for tri in t:
            for a, b in ((0, 1), (1, 2), (2, 0)):
                e = (tuple(tri[a]), tuple(tri[b]))
                edges[e] = edges.get(e, 0) + 1
        assert all(edges.get((b, a)) == n for (a, b), n in edges.items()), p["kind"]
        assert np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() > 0, p["kind"]


def test_words_fit_their_boxes():
    """Long words are wrapped and made smaller."""
    s = sheet.Sheet(200, 100)
    s.words(10, 10, 80, 30, "A rather long sentence that would run over the edge of its box", 14)
    assert all(sheet.width(t[3], t[4]) <= 80.5 for t in s.things) and s.things[-1][2] < 42


@pytest.mark.parametrize("kind", documents.KINDS)
def test_documents_come_back_as_they_were(kind, tmp_path):
    """Headings, lists, tables and other alphabets survive being written and read.

    Args:
        kind: The format.
        tmp_path: A folder.
    """
    p = tmp_path / f"a.{kind}"
    documents.write("## Head\n\nSome **bold** text, ₹ 5 & <b>.\n\n- one\n- two\n\n| a | b |\n|---|---|\n| x1 | y2 |", "Title", p)
    t = documents.read(p)
    for w in ("Head", "bold", "one", "x1", "y2"):
        assert w in t, w
    if kind != "tex":
        assert "₹" in t


def test_tables_keep_their_values(tmp_path):
    """Codes with a zero in front stay words, and a formula in the data isn't run.

    Args:
        tmp_path: A folder.
    """
    rows = [["name", "n", "code"], ["=1+1", 2, "007"], ["O'Neil", 2.5, "008"]]
    for k in ("csv", "tsv", "xlsx", "sqlite", "json", "yaml"):
        got = convert.table(convert.write_table(rows, tmp_path / f"t.{k}", "T"))
        assert got[1][0] == "=1+1" and got[2][1] == 2.5 and str(got[1][2]) == "007", k
    sql = convert.write_table(rows, tmp_path / "t.sql", "T").read_text(encoding="utf-8")
    db = sqlite3.connect(":memory:")
    db.executescript(sql)
    assert db.execute("SELECT name FROM t WHERE n > 2").fetchall() == [("O'Neil",)]
    db.close()


@needs_ffmpeg
def test_every_way_from_one_kind_to_another(tmp_path):
    """Each promised way leads to a file that opens.

    Args:
        tmp_path: A folder.
    """
    from PIL import Image
    Image.new("RGBA", (64, 40), (200, 30, 0, 128)).save(tmp_path / "a.png")
    convert.write_table([["a", "b"], [1, "x"]], tmp_path / "a.csv")
    (tmp_path / "a.json").write_text('{"a": 1, "b": {"c": [1, 2]}}', encoding="utf-8")
    (tmp_path / "a.srt").write_text("1\n00:00:01,000 --> 00:00:02,500\nHello there\n\n", encoding="utf-8")
    (tmp_path / "a.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20"><rect width="20" height="20" fill="red"/></svg>', encoding="utf-8")
    documents.write("## H\n\ntext here", "T", tmp_path / "a.docx")
    documents.write("## H\n\ntext here", "T", tmp_path / "a.pdf")
    solids.save_model(PLANS["Design a 3D model"], tmp_path / "a.stl")
    voices.run(["-f", "lavfi", "-i", "sine=duration=1", str(tmp_path / "a.wav")])
    voices.run(["-f", "lavfi", "-i", "testsrc=d=1:s=160x120:r=10", "-f", "lavfi", "-i", "sine=duration=1", str(tmp_path / "a.mp4")])
    n = 0
    for p in sorted(tmp_path.glob("a.*")):
        for k in convert.ways(p.suffix[1:]):
            files, _ = convert.convert(p, tmp_path / f"{p.suffix[1:]}_to.{k}")
            assert files and all(opened(q) for q in files), (p.suffix, k)
            n += 1
    assert n > 70
    with pytest.raises(ValueError, match="It can become"):
        convert.convert(tmp_path / "a.wav", tmp_path / "a.docx")


def test_pdfs_are_joined_and_cut(tmp_path):
    """Order and pages are kept.

    Args:
        tmp_path: A folder.
    """
    for i in (1, 2):
        documents.write(f"number{i}", "", tmp_path / f"{i}.pdf")
    assert convert.join_pdfs([tmp_path / "2.pdf", tmp_path / "1.pdf"], tmp_path / "j.pdf") == 2
    convert.cut_pdf(tmp_path / "j.pdf", convert.pages_of("page 2", 2), tmp_path / "c.pdf")
    assert "number1" in documents.read(tmp_path / "c.pdf")
    assert convert.pages_of("1, 3-5 and 9", 6) == [1, 3, 4, 5] and convert.pages_of("last page", 6) == [6]


def test_zip_files_are_safe(tmp_path):
    """Keys stay out, and nothing lands outside the folder.

    Args:
        tmp_path: A folder.
    """
    d = tmp_path / "f"
    d.mkdir()
    (d / "a.txt").write_text("x", encoding="utf-8")
    (d / ".env").write_text("KEY=1", encoding="utf-8")
    assert convert.pack(d, tmp_path / "f.zip") == (1, 1) and convert.unpack(tmp_path / "f.zip", tmp_path / "u") == 1
    with zipfile.ZipFile(tmp_path / "bad.zip", "w") as z:
        z.writestr("../../out.txt", "x")
    with pytest.raises(ValueError, match="outside"):
        convert.unpack(tmp_path / "bad.zip", tmp_path / "v")
    assert not (tmp_path.parent / "out.txt").exists()


def test_xml_with_entities_is_not_opened(tmp_path):
    """A file that would blow up is refused.

    Args:
        tmp_path: A folder.
    """
    (tmp_path / "a.xml").write_text('<!DOCTYPE a [<!ENTITY b "c">]><a>&b;</a>', encoding="utf-8")
    with pytest.raises(ValueError, match="safety"):
        convert.table(tmp_path / "a.xml")


@pytest.fixture
def orp(monkeypatch):
    """Orpheus with a studio.

    Args:
        monkeypatch: Pytest's monkeypatch.

    Yields:
        SimpleNamespace: It.
    """
    s = studio.Studio()
    s.attach(Jobs("jobs.db", workers=0))
    yield SimpleNamespace(studio=s)
    if s._files is not None:
        s._files.stop()


def say(orp, text):
    """Say something to Orpheus.

    Args:
        orp: Orpheus.
        text: The words.

    Returns:
        dict: The answer.
    """
    i = skills.classify(text)
    assert i and i.startswith("orpheus_"), (text, i)
    return SKILLS.handle(orp, i, {"raw_query": text})


def test_from_words_to_a_file(orp):
    """A request in the chat ends in files, in a record of the studio, and is told once.

    Args:
        orp: Orpheus.
    """
    told = []
    orp.studio.jobs.tell = told.append
    r = say(orp, "make a flowchart: start -> check -> yes: go; check -> no: stop")
    assert r["data"]["status"] == "ok" and all(Path(f).is_file() for f in r["data"]["files"]) and len(r["data"]["files"]) == 3
    assert orp.studio.work(r["data"]["work"])["state"] == "ready" and not told


def test_own_words_are_kept_and_stay_here(orp, monkeypatch):
    """A text after a colon is only given a form; one from a file is worked on by the model of this computer.

    Args:
        orp: Orpheus.
        monkeypatch: Pytest's monkeypatch.
    """
    asked = []

    def write(prompt, most=0, want_json=False):
        """Note where the task would go.

        Args:
            prompt: The task.
            most: Unused.
            want_json: Unused.

        Returns:
            tuple: The usual answer.
        """
        asked.append(creative.cloud_first())
        return answer(prompt)
    monkeypatch.setattr(creative, "write", write)
    r = say(orp, "make a pdf: Dear Sir,\nplease mend the heater.")
    assert "mend the heater" in documents.read(Path(r["data"]["file"])) and not asked
    Path("notes.md").write_text("Entropy never falls in a closed system.", encoding="utf-8")
    r = say(orp, "make 20 flashcards from notes.md as csv")
    assert r["data"]["status"] == "ok" and asked == [False]
    say(orp, "make a mind map about heat")
    assert asked == [False, True]


def test_failures_say_why(orp):
    """What can't be made is said at once and leaves nothing behind.

    Args:
        orp: Orpheus.
    """
    r = say(orp, "make a bar chart of cities")
    assert r["data"]["status"] == "cannot" and "Give me the numbers" in r["response"]
    r = say(orp, "make a fake degree certificate")
    assert r["data"]["status"] == "cannot" and len(orp.studio.works()) == 1


def test_converting_by_words(orp):
    """Files are found by name, and the original stays.

    Args:
        orp: Orpheus.
    """
    documents.write("## H\n\nhello", "T", Path("letter one.docx"))
    before = Path("letter one.docx").read_bytes()
    r = say(orp, "convert letter one.docx to markdown")
    assert "hello" in Path(r["data"]["file"]).read_text(encoding="utf-8") and Path("letter one.docx").read_bytes() == before
    documents.write("a", "", Path("a.pdf"))
    documents.write("b", "", Path("b.pdf"))
    assert "2 pages" in say(orp, "merge a.pdf and b.pdf")["response"]
    assert say(orp, "split a.pdf into pages")["data"]["status"] == "ok"
    Path("stuff").mkdir()
    Path("stuff/x.txt").write_text("x", encoding="utf-8")
    z = say(orp, "zip the folder stuff")["data"]["file"]
    shutil.copy(z, "back.zip")
    assert "1 file" in say(orp, "unzip back.zip")["response"]
    assert "can't find" in say(orp, "convert nothing.docx to pdf")["response"]


def test_others_keep_their_phrases():
    """Requests of other modules aren't taken."""
    for t in ("make a pdf report on heat transfer", "make an itinerary for my Goa trip", "make a laptop report", "make a backup", "make a note to call Riya", "make a list of films", "make a report of my spending", "make a playlist for the gym", "write an essay about rain", "convert 5 km to miles", "extract the text from page.png", "make a presentation about fuel cells", "make a report about rain", "make a pdf", "give me an ics"):
        assert skills.classify(t) not in ("orpheus_make_any", "orpheus_convert"), t
    assert skills.classify("make a presentation about hydrogen as pdf and pptx") == "orpheus_make_any"


def test_the_list_names_everything(orp):
    """What can be made is told with an example each, and what can't is said too.

    Args:
        orp: Orpheus.
    """
    r = say(orp, "what kinds of files can you make")
    assert all(k[5] in r["response"] for k in forge.KINDS) and ".exe" in r["response"]


def test_sounds_are_sounds():
    """Every effect is short, loud enough and doesn't click at its ends."""
    import numpy as np
    for k in score.EFFECTS:
        name, s = score.effect(k)
        assert name == k and 0.04 < len(s) / 44100 < 4 and 0.8 < np.abs(s).max() < 0.9 and abs(s[0]) < 0.01 and abs(s[-1]) < 0.01


def test_barcode_is_code_128():
    """The bars match the check sum of the standard."""
    s = cards.barcode("Wikipedia")
    assert sum(t[0] == "box" for t in s.things) == 3 * (1 + 9 + 1) + 4
    with pytest.raises(ValueError):
        cards.barcode("नमस्ते")
