"""Athena's whole-laptop index, Mnemosyne's memory web, Iris photo identification and Hephaestus' object
analysis. Offline: fake drives in tmp folders, a fake vision model, synthetic photos drawn with OpenCV."""
from __future__ import annotations

import io
import os
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from modules.athena import scout as sc

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")


# ================================================================= Athena: the laptop
@pytest.fixture
def laptop(tmp_path, monkeypatch):
    """Provide laptop for the tests.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
        monkeypatch: Pytest fixture for patching attributes and environment variables.

    Yields:
        The prepared laptop.
    """
    monkeypatch.setenv("HOME", str(tmp_path / "nohome"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "nohome"))
    home = tmp_path / "home"
    docs = home / "Documents" / "thesis"
    docs.mkdir(parents=True)
    (home / "AppData").mkdir()
    (home / ".ssh").mkdir()
    (home / ".ssh" / "id_rsa").write_text("-----BEGIN RSA PRIVATE KEY-----", encoding="utf-8")
    (home / "AppData" / "cache.txt").write_text("Nafion appdata noise", encoding="utf-8")
    (docs / "notes.md").write_text("Nafion 212 membrane gave peak power density 0.82 W/cm2 at 80 C.", encoding="utf-8")
    (home / "Documents" / ".env").write_text("API_TOKEN=abc", encoding="utf-8")
    (home / "Documents" / "keys.txt").write_text("server key -----BEGIN OPENSSH PRIVATE KEY----- xyz", encoding="utf-8")
    (home / "Documents" / "Gearbox_Assembly-v3.SLDASM").write_bytes(b"\x00\x01binary")
    (home / "Documents" / "bracket.step").write_text(
        "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('Motor mount bracket'),'2;1');\nFILE_NAME('bracket.step','2026',('Arjun'),(''),'','','');\n"
        "ENDSEC;\nDATA;\n#1=PRODUCT('MOTOR_MOUNT','Motor mount','',(#2));\nENDSEC;", encoding="utf-8")
    with zipfile.ZipFile(home / "Documents" / "report.docx", "w") as z:
        z.writestr("word/document.xml", '<w:document xmlns:w="x"><w:body><w:p><w:r><w:t>Bipolar plates were graphite '
                                        'composite.</w:t></w:r></w:p></w:body></w:document>')
    with zipfile.ZipFile(home / "Documents" / "slides.pptx", "w") as z:
        z.writestr("ppt/slides/slide1.xml", '<p:sld xmlns:p="p" xmlns:a="a"><a:p><a:r><a:t>Hydrogen tank at 350 bar</a:t></a:r></a:p></p:sld>')
    pymupdf = pytest.importorskip("pymupdf")
    d = pymupdf.open()
    d.new_page().insert_text((72, 72), "Hydrogen consumption was 7.2 g per hour")
    d.new_page().insert_text((72, 72), "Stack voltage 48 V at full load")
    d.save(home / "Documents" / "test.pdf")
    usb = tmp_path / "usb"
    usb.mkdir()
    (usb / "old_lab.txt").write_text("Lab 3 tensile test: yield strength of 6061-T6 was 276 MPa.", encoding="utf-8")
    (usb / "copy_notes.md").write_text((docs / "notes.md").read_text(encoding="utf-8"), encoding="utf-8")
    cfg = sc.ScoutConfig(cpu_busy_percent=101.0, db_path=str(tmp_path / "idx.db"), throttle_s=0, pause_on_battery=False)
    roots = [(str(home), "home"), (str(usb), "removable")]
    s = sc.Scout(cfg, roots_fn=lambda c: [r for r in roots if os.path.exists(r[0])])
    yield SimpleNamespace(scout=s, home=home, usb=usb, tmp=tmp_path)
    s.close()


class TestScout:
    """Tests for scout."""
    def test_scan_reads_documents_and_skips_secrets(self, laptop):
        """Check that scan reads documents and skips secrets.

        Args:
            laptop: The laptop.
        """
        r = laptop.scout.scan()
        st = laptop.scout.status()["by_status"]
        assert r["walk"]["roots"] == 2
        assert st.get("indexed", 0) >= 6                 # md, docx, pptx, pdf, step header, usb txt
        assert st.get("dup") == 1                        # the copy on the USB stick is read once
        assert st.get("secret") == 2                     # .env by name, keys.txt by content
        names = {laptop.scout.search(q)[0].name for q in ("nafion membrane", "bipolar plates", "hydrogen consumption",
                                                           "6061 yield strength", "350 bar tank")}
        assert names == {"notes.md", "report.docx", "test.pdf", "old_lab.txt", "slides.pptx"}

    def test_never_indexed(self, laptop):
        """Check behaviour with never indexed.

        Args:
            laptop: The laptop.
        """
        laptop.scout.scan()
        assert laptop.scout.search("appdata noise") == []          # AppData skipped
        assert laptop.scout.search("API_TOKEN") == []
        assert laptop.scout.search("OPENSSH") == []
        paths = [r[0] for r in laptop.scout._db.execute("SELECT path FROM files")]
        assert not any(".ssh" in p or "AppData" in p for p in paths)

    def test_names_of_cad_files_and_step_headers(self, laptop):
        """Check that it names of cad files and step headers.

        Args:
            laptop: The laptop.
        """
        laptop.scout.scan()
        assert laptop.scout.search("gearbox assembly")[0].name == "Gearbox_Assembly-v3.SLDASM"
        assert laptop.scout.search("motor mount")[0].name == "bracket.step"

    def test_pdf_passages_keep_page_numbers(self, laptop):
        """Check that pdf passages keep page numbers.

        Args:
            laptop: The laptop.
        """
        laptop.scout.scan()
        hit = laptop.scout.search("stack voltage")[0]
        ps = laptop.scout.passages(hit, "stack voltage full load")
        assert ps and ps[0].page_number == 2 and "48 V" in ps[0].text and ps[0].file_path == hit.path

    def test_rescan_is_incremental_and_sees_changes(self, laptop):
        """Check that rescan is incremental and sees changes.

        Args:
            laptop: The laptop.
        """
        laptop.scout.scan()
        again = laptop.scout.scan()
        assert again["walk"]["new"] == again["walk"]["changed"] == 0 and sum(again["read"].values()) == 0
        f = laptop.usb / "old_lab.txt"
        f.write_text("Lab 3: the yield strength of 7075-T6 was 503 MPa, much higher.", encoding="utf-8")
        os.utime(f, (time.time() + 5, time.time() + 5))
        again = laptop.scout.scan()
        assert again["walk"]["changed"] == 1
        assert laptop.scout.search("7075")[0].name == "old_lab.txt"
        (laptop.home / "Documents" / "slides.pptx").unlink()
        assert laptop.scout.scan()["walk"]["removed"] == 1

    def test_unplugged_drive_keeps_its_files(self, laptop):
        """Check that unplugged drive keeps its files.

        Args:
            laptop: The laptop.
        """
        laptop.scout.scan()
        import shutil
        shutil.move(str(laptop.usb), str(laptop.tmp / "usb_away"))
        laptop.scout.scan()
        hit = laptop.scout.search("6061 yield strength")[0]
        assert not hit.online and "not connected" in hit.where
        roots = {r["root"]: r for r in laptop.scout.status()["roots"]}
        assert roots[str(laptop.usb)]["connected"] is False

    def test_background_start_and_stop(self, laptop):
        """Check that background start and stop.

        Args:
            laptop: The laptop.
        """
        assert laptop.scout.start()
        laptop.scout._thread.join(10)
        assert laptop.scout.has_index and not laptop.scout.running

    def test_auto_rescan_only_after_first_scan(self, laptop):
        """Check that auto rescan only after first scan.

        Args:
            laptop: The laptop.
        """
        assert laptop.scout.start_auto() is False

    def test_rules(self, tmp_path):
        """Test rules.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        assert sc.is_secret_name(".env") and sc.is_secret_name("my_passwords.xlsx") and sc.is_secret_name("id_rsa")
        assert not sc.is_secret_name("thesis.pdf")
        assert sc.looks_secret("key AKIAABCDEFGHIJKLMNOP here") and not sc.looks_secret("Nafion 212")
        assert sc.fts_query('the "fuel cell" gearbox') == '"fuel cell" OR "gearbox"'
        assert sc.priority("/h/Documents/x.pdf", 1000, time.time(), ".pdf") > sc.priority("/h/x/y.pdf", 1000, 0, ".pdf")
        assert sc.kind_of(".sldprt") == "cad" and sc.kind_of(".docx") == "doc" and sc.kind_of(".exe") == "other"

    def test_other_users_folders_skipped(self, tmp_path, monkeypatch):
        """Test other users folders skipped.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
            monkeypatch: Pytest fixture for patching attributes and environment variables.
        """
        users = tmp_path / "Users"
        me, other = users / "arjun", users / "guest2"
        (me / "Documents").mkdir(parents=True)
        (other / "Documents").mkdir(parents=True)
        (me / "Documents" / "mine.txt").write_text("my own thesis notes", encoding="utf-8")
        (other / "Documents" / "theirs.txt").write_text("someone else's thesis notes", encoding="utf-8")
        monkeypatch.setattr(sc.Path, "home", classmethod(lambda cls: me))
        s = sc.Scout(sc.ScoutConfig(db_path=str(tmp_path / "i.db"), throttle_s=0, pause_on_battery=False),
                     roots_fn=lambda c: [(str(users), "fixed")])
        s.scan()
        assert [h.name for h in s.search("thesis notes")] == ["mine.txt"]
        s.close()

    def test_cloud_only_files_not_downloaded(self, laptop, monkeypatch):
        """Check that cloud only files not downloaded.

        Args:
            laptop: The laptop.
            monkeypatch: Pytest fixture for patching attributes and environment variables.
        """
        real = sc.Scout._skip_file
        monkeypatch.setattr(sc.Scout, "_skip_file",
                            lambda self, e, st: "cloud" if e.name == "notes.md" else real(self, e, st))
        laptop.scout.scan()
        row = laptop.scout._db.execute("SELECT status FROM files WHERE name='notes.md'").fetchone()
        assert row[0] == "cloud"

    def test_config_from_yaml(self, tmp_path):
        """Test config from yaml.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        p = tmp_path / "c.yaml"
        p.write_text("athena:\n  laptop_scan:\n    roots: ['/x']\n    max_chars: 1000\n    include_code: false\n", encoding="utf-8")
        cfg = sc.ScoutConfig.load(str(p))
        assert cfg.roots == ["/x"] and cfg.max_chars == 1000 and cfg.include_code is False


class _LLM:
    """LLM."""
    def generate(self, prompt, options=None):
        """Generate the ``_LLM``.

        Args:
            prompt: Prompt sent to the language model.
            options: Settings. Optional.

        Returns:
            The generated result.
        """
        return "Peak power density was 0.82 W/cm2 with Nafion 212 [1]."


def _athena(scout):
    """Return the athena.

    Args:
        scout: The scout.

    Returns:
        The athena.
    """
    from modules.athena.engine import AthenaEngine
    e = AthenaEngine.__new__(AthenaEngine)
    e._scout_obj = scout
    e.llm = _LLM()
    ingested = []
    e.rag = SimpleNamespace(ingest_file=lambda fi, rebuild_bm25=True: (ingested.append(fi) or (3, "new")),
                            enable_bm25=False)
    e._ingested = ingested
    return e


class TestAthenaLaptop:
    """Tests for athena laptop."""
    def test_registered(self):
        """Test registered."""
        from modules.athena.engine import AthenaEngine
        e = AthenaEngine.__new__(AthenaEngine)
        for i in ("athena_scan_laptop", "scan_status", "athena_find_anywhere", "add_found"):
            assert e.can_handle(i)

    def test_find_before_scan_asks(self, laptop):
        """Check that it find before scan asks.

        Args:
            laptop: The laptop.
        """
        r = _athena(laptop.scout).handle("athena_find_anywhere", {"raw_query": "search my laptop for nafion"}, {})
        assert r["data"]["needs_scan"]

    def test_scan_status_stop(self, laptop):
        """Check that scan status stop.

        Args:
            laptop: The laptop.
        """
        e = _athena(laptop.scout)
        r = e.handle("athena_scan_laptop", {"raw_query": "scan my laptop"}, {})
        assert "background" in r["response"]
        laptop.scout._thread.join(10)
        st = e.handle("athena_scan_status", {"raw_query": "how's the laptop scan going"}, {})
        assert "searchable by content" in st["response"] and "secret-looking" in st["response"]
        assert "No laptop scan is running" in e.handle("scan_laptop", {"raw_query": "stop the laptop scan"}, {})["response"]

    def test_find_anywhere_answers_with_citations_and_add(self, laptop):
        """Check that it find anywhere answers with citations and add.

        Args:
            laptop: The laptop.
        """
        laptop.scout.scan()
        e = _athena(laptop.scout)
        r = e.handle("athena_find_anywhere", {"raw_query": "search my whole laptop for nafion membrane power density"}, {})
        assert "[1]" in r["response"] and "notes.md" in r["response"] and "Found in:" in r["response"]
        assert r["data"]["verification"]["supported"] >= 1
        r2 = e.handle("athena_add_found", {"raw_query": "add those to my library"}, {})
        assert "Added" in r2["response"] and e._ingested[0]["subject"] == "Laptop"

    def test_name_only_hit(self, laptop):
        """Check that it name only hit.

        Args:
            laptop: The laptop.
        """
        laptop.scout.scan()
        r = _athena(laptop.scout).handle("find_anywhere", {"raw_query": "where's my gearbox assembly file"}, {})
        assert "Gearbox_Assembly-v3.SLDASM" in r["response"]

    def test_library_miss_points_to_laptop(self, laptop, monkeypatch):
        """Check that library miss points to laptop.

        Args:
            laptop: The laptop.
            monkeypatch: Pytest fixture for patching attributes and environment variables.
        """
        laptop.scout.scan()
        e = _athena(laptop.scout)
        monkeypatch.setattr(sc.ScoutConfig, "load", classmethod(lambda cls, path="": laptop.scout.cfg))
        hint = e._laptop_hint("tensile yield strength 6061", "Your documents don't cover this.", [])
        assert hint and "old_lab.txt" in hint["text"]
        assert e._laptop_hint("x", "A fine answer [1].", [{"file_name": "a"}]) is None


# ================================================================= Mnemosyne: the memory web
class _MemDB:
    """Mem DB."""
    facts = [{"key": "user_name", "value": "Arjun", "created_at": "2026-01-01"},
             {"key": "thesis_topic", "value": "PEM fuel cell powered UAV", "created_at": "2026-02-01", "importance": 0.9},
             {"key": "favourite_cad_tool", "value": "SolidWorks", "created_at": "2026-02-01"}]

    def get_all_facts(self, n):
        """Return the all facts.

        Args:
            n: How many items to return.

        Returns:
            The all facts.
        """
        return list(self.facts)

    def get_recent_summaries(self, n):
        """Return the recent summaries.

        Args:
            n: How many items to return.

        Returns:
            The recent summaries.
        """
        return [{"id": 1, "topic": "membranes", "content": "Compared Nafion 212 and Nafion 117 membranes for the fuel "
                 "cell stack and chose Nafion 212 for lower resistance.", "created_at": "2026-03-01"},
                {"id": 2, "topic": "printer", "content": "Tuned the Prusa MK4 retraction to 0.8 mm to stop stringing "
                 "on PETG.", "created_at": "2026-03-05"}]

    def get_recent_interactions(self, n):
        """Return the recent interactions.

        Args:
            n: How many items to return.

        Returns:
            The recent interactions.
        """
        return [{"id": 10, "query": "what hydrogen tank pressure should the UAV use", "response": "350 bar is typical.",
                 "intent": "chat", "timestamp": "2026-03-02 10:00:00"},
                {"id": 11, "query": "how heavy is a 350 bar carbon tank of 2 litres", "response": "About 1.1 kg.",
                 "intent": "chat", "timestamp": "2026-03-02 10:05:00"}][:n]

    def get_fact(self, key):
        """Return the fact.

        Args:
            key: Lookup key.

        Returns:
            The fact.
        """
        return next((f["value"] for f in self.facts if f["key"] == key), None)


@pytest.fixture
def web():
    """Provide web for the tests.

    Yields:
        The prepared web.
    """
    from modules.mnemosyne.memory_web import MemoryWeb, sync_from
    w = MemoryWeb(":memory:")
    sync_from(w, _MemDB())
    yield w
    w.close()


class TestMemoryWeb:
    """Tests for memory web."""
    def test_sync_is_incremental(self, web):
        """Check that sync is incremental.

        Args:
            web: The web.
        """
        from modules.mnemosyne.memory_web import sync_from
        assert sync_from(web, _MemDB()) == {}
        st = web.stats()
        assert st["by_kind"]["fact"] == 2 and st["by_kind"]["summary"] == 2 and st["by_kind"]["talk"] == 2

    def test_recall_by_association(self, web):
        """Test recall by association.

        Args:
            web: The web.
        """
        got = web.recall("my thesis", 5)
        kinds = [r.ref for r in got]
        assert kinds[0] == "fact:thesis_topic"
        assert "summary:1" in kinds and "talk:10" in kinds          # no shared words with "my thesis"
        assert next(r for r in got if r.ref == "summary:1").via       # and it says which link it came through

    def test_unrelated_stays_out(self, web):
        """Check that unrelated stays out.

        Args:
            web: The web.
        """
        assert "summary:2" not in [r.ref for r in web.recall("my thesis", 5)]

    def test_hebbian_link_and_fading(self, web):
        """Test hebbian link and fading.

        Args:
            web: The web.
        """
        web.recall("my thesis", 3)
        row = web._db.execute("SELECT kind, weight, updated FROM mw_links WHERE kind='recalled' LIMIT 1").fetchone()
        assert row and row["weight"] > 0
        fresh = web._weight(row, row["updated"])
        assert web._weight(row, row["updated"] + 90 * 86400) == pytest.approx(fresh / 2)

    def test_forgotten_fact_leaves_the_web(self, web):
        """Check that forgotten fact leaves the web.

        Args:
            web: The web.
        """
        from modules.mnemosyne.memory_web import sync_from
        db = _MemDB()
        db.facts = [f for f in db.facts if f["key"] != "favourite_cad_tool"]
        sync_from(web, db)
        assert "fact:favourite_cad_tool" not in web.refs("fact:")
        assert web.concept("SolidWorks") is None

    def test_path_and_associations(self, web):
        """Test path and associations.

        Args:
            web: The web.
        """
        assert web.path("Nafion", "UAV")[0] == "Nafion" and web.path("Nafion", "UAV")[-1] == "UAV"
        concepts, mems = web.associations("fuel cell")
        assert concepts and mems

    def test_graph_and_html(self, web):
        """Test graph and html.

        Args:
            web: The web.
        """
        from modules.mnemosyne.memory_web import render_html
        g = web.graph(50)
        assert g["nodes"] and g["links"]
        assert "Memory web" in render_html(g) and "</script>" in render_html({"nodes": [{"id": 1, "label": "</script>",
                                                                                         "kind": "concept", "text": ""}],
                                                                              "links": []}).split("const DATA=")[0] + "</script>"
        assert "<\\/script>" in render_html({"nodes": [{"id": 1, "label": "</script>", "kind": "concept", "text": ""}],
                                             "links": []})

    def test_concepts(self):
        """Test concepts."""
        from modules.mnemosyne.memory_web import concepts_in
        names = dict(concepts_in("Arjun compared Nafion 212 membranes in the PEM fuel cell"))
        assert "Nafion" in names.values() and all(w not in names for w in ("the", "in"))


@pytest.fixture
def mnemo(tmp_path):
    """Provide mnemo for the tests.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.

    Returns:
        The mnemo.
    """
    from modules.mnemosyne.engine import MnemosyneEngine
    m = MnemosyneEngine.__new__(MnemosyneEngine)
    m.db = _MemDB()
    m.vector_store = None
    m.config = SimpleNamespace(db_path=str(tmp_path / "mnemosyne.db"))
    m._athena = None
    m.knowledge_graph = None
    return m


class TestMnemosyneWithWeb:
    """Tests for mnemosyne with web."""
    def test_remember_includes_associations(self, mnemo):
        """Check that it remember includes associations.

        Args:
            mnemo: The mnemo.
        """
        out = mnemo.remember("my thesis")
        assert "Nafion 212" in out and "this came up through" in out

    def test_personal_context_lists_related(self, mnemo):
        """Check that personal context lists related.

        Args:
            mnemo: The mnemo.
        """
        ctx = mnemo.personal_context("my thesis")
        assert "Related memories" in ctx and "Nafion" in ctx

    def test_connections_from_web(self, mnemo):
        """Test connections from web.

        Args:
            mnemo: The mnemo.
        """
        from modules.mnemosyne.extensions import _TOPIC_PATTERNS
        assert _TOPIC_PATTERNS["graph"].search("what do you associate with Nafion")
        r = mnemo._connections({"entity": "Nafion"}, "what's connected to Nafion")
        assert "most connected to" in r["response"]

    def test_memory_web_intent_writes_page(self, mnemo, tmp_path):
        """Check that memory web intent writes page.

        Args:
            mnemo: The mnemo.
            tmp_path: Pytest fixture giving a temporary directory.
        """
        r = mnemo._memory_web_intent({}, "show my memory web")
        assert Path(r["data"]["file"]).is_file() and "links" in r["response"]
        r = mnemo._memory_web_intent({}, "rebuild my memory web")
        assert "updated" in r["response"]

    def test_web_routes(self, mnemo):
        """Check that web routes.

        Args:
            mnemo: The mnemo.
        """
        pytest.importorskip("flask")
        from web_ui import HestiaWebUI
        c = HestiaWebUI(memory=mnemo).app.test_client()
        assert c.get("/api/mnemosyne/web").get_json()["nodes"]
        page = c.get("/api/mnemosyne/web/view?focus=thesis")
        assert page.status_code == 200 and b"Memory web" in page.data


# ================================================================= Iris: what is it, how big
def _gear_photo(path: Path, with_card: bool = True) -> Path:
    """Return the gear photo.

    Args:
        path (Path): Filesystem path to work on.
        with_card (bool): If True, with card. Defaults to ``True``.

    Returns:
        Path: The gear photo.
    """
    from modules.hephaestus.mech import geometry as geo
    img = np.full((900, 1400, 3), 235, np.uint8)
    s = 6.0
    pts = (np.array(geo.gear_profile(2.0, 20))[:, :2] * s + [450, 450]).astype(np.int32)
    cv2.fillPoly(img, [pts], (60, 60, 60))
    cv2.circle(img, (450, 450), int(5 * s), (235, 235, 235), -1)
    if with_card:
        cv2.rectangle(img, (800, 300), (800 + int(85.6 * s) - 1, 300 + int(53.98 * s) - 1), (90, 40, 40), -1)
    cv2.imwrite(str(path), cv2.GaussianBlur(img, (3, 3), 0))
    return path


_VISION_GEAR = ('```json\n{"object": "spur gear", "category": "mechanical part", "part_type": "gear", "material": "steel",'
                ' "teeth": null, "holes": 1, "markings": "", "reference": "credit card", "confidence": 0.8,}\n```')


class TestIdentify:
    """Tests for identify."""
    def test_parse_vision_lenient(self):
        """Check that it parse vision lenient."""
        from modules.iris.identify import parse_vision
        assert parse_vision(_VISION_GEAR)["part_type"] == "gear"
        assert parse_vision("Sure! {'object': 'bolt', 'threaded': True, 'teeth': None}")["threaded"] is True
        assert parse_vision("object: hex nut\nmaterial: brass")["object"] == "hex nut"
        assert parse_vision("") == {}

    def test_known_size(self):
        """Test known size."""
        from modules.iris.identify import known_size
        assert known_size("it's 40 mm across") == ("diameter", 40.0)
        assert known_size("the long side is 12 cm") == ("length", 120.0)
        assert known_size("5mm thick") == ("thickness", 5.0)
        assert known_size("2 inch wide") == ("width", 50.8)

    def test_measure_gear_with_card(self, tmp_path):
        """Test measure gear with card.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        from modules.iris.identify import measure
        m = measure(str(_gear_photo(tmp_path / "g.jpg")), note="next to a credit card")
        assert m.teeth == 20 and m.holes == 1
        assert m.diameter_mm == pytest.approx(44, rel=0.04) and m.to_dict()["hole_mm"][0] == pytest.approx(10, rel=0.08)
        assert "credit card" in m.scale_from

    def test_measure_without_scale_is_in_pixels(self, tmp_path):
        """Check that measure without scale is in pixels.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        from modules.iris.identify import measure
        m = measure(str(_gear_photo(tmp_path / "g.jpg", with_card=False)))
        assert m.ok and m.mm_per_px is None and "pixels" in m.note

    def test_coin_and_given_size(self, tmp_path):
        """Test coin and given size.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        from modules.iris.identify import measure
        img = np.full((800, 1200, 3), 230, np.uint8)
        cv2.rectangle(img, (100, 200), (700, 400), (50, 50, 50), -1)            # 120 x 40 mm at 5 px/mm
        cv2.circle(img, (1000, 600), int(13.5 * 5), (120, 110, 60), -1)         # ₹10 coin
        p = tmp_path / "p.jpg"
        cv2.imwrite(str(p), img)
        m = measure(str(p), note="with a Rs 10 coin")
        assert m.length_mm == pytest.approx(120, rel=0.04) and m.width_mm == pytest.approx(40, rel=0.05)
        m2 = measure(str(p), note="the long side is 120 mm")
        assert m2.width_mm == pytest.approx(40, rel=0.03)

    def test_identify_and_describe(self, tmp_path):
        """Test identify and describe.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        from modules.iris.identify import describe, identify
        ident = identify(str(_gear_photo(tmp_path / "g.jpg")), lambda p, prompt: _VISION_GEAR, note="next to a credit card")
        assert ident.part_type == "gear" and ident.teeth == 20 and ident.engineering and ident.model_used
        assert "20 teeth" in describe(ident) and "mm across" in describe(ident)

    def test_identify_without_vision(self, tmp_path):
        """Check that identify without vision.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        from modules.iris.identify import describe, identify
        ident = identify(str(_gear_photo(tmp_path / "g.jpg")), None)
        assert not ident.model_used and "isn't answering" in describe(ident)

    def test_not_engineering(self):
        """Check behaviour with not engineering."""
        from modules.iris.identify import Identification
        assert not Identification(path="x", category="plant", part_type="none").engineering
        assert Identification(path="x", category="other", part_type="bolt").engineering


# ================================================================= Hephaestus: everything about it
def _ident(**k):
    """Return the ident.

    Args:
        **k: Extra keyword arguments, passed through.

    Returns:
        The ident.
    """
    m = k.pop("m", {})
    base = {"path": "x.jpg", "object": "part", "material": "steel", "markings": "", "text": "", "teeth": None, "holes": 0,
            "measurement": {"mm_per_px": 0.1, "scale_from": "the credit card", "length_mm": None, "width_mm": None,
                            "diameter_mm": None, "circularity": 0.5, "hole_mm": []}}
    base.update(k)
    base["measurement"].update(m)
    return base


class TestObjects:
    """Tests for objects."""
    def test_gear_everything(self, tmp_path):
        """Test gear everything.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        from modules.hephaestus.mech import objects as ob
        sp = ob.spec_from_identification(_ident(object="spur gear", part_type="gear", teeth=20,
                                                m={"diameter_mm": 44.0, "circularity": 0.85, "hole_mm": [10.0]}))
        assert ob.missing(sp) == ["its thickness (face width)"]
        assert ob.apply_text(sp, "it's 10 mm thick") == ["thickness 10 mm"]
        r = ob.analyse(sp, tmp_path)
        assert r["data"]["gear"]["module"] == 2.0 and r["data"]["mass_kg"] > 0 and "print" in r["data"]
        assert any(f.endswith(".stl") for f in r["files"]) and any(f.endswith(".scad") for f in r["files"])
        assert "Tooth strength" in r["text"] and not r["missing"]

    def test_bolt_from_measured_diameter(self):
        """Test bolt from measured diameter."""
        from modules.hephaestus.mech import objects as ob
        sp = ob.spec_from_identification(_ident(object="hex bolt", part_type="bolt", markings="10.9",
                                                m={"length_mm": 40, "width_mm": 7.9}))
        r = ob.analyse(sp)
        assert "M8" in r["text"] and "class 10.9" in r["text"] and "tap drill" in r["text"]
        assert "standard part" in r["text"] and "machining" not in r["data"]

    def test_bearing_from_markings(self):
        """Test bearing from markings."""
        from modules.hephaestus.mech import objects as ob
        sp = ob.spec_from_identification(_ident(object="ball bearing", part_type="bearing", text="SKF 6204-2RS"))
        assert sp.bearing == "6204" and sp.dims["bore"] == 20 and sp.dims["diameter"] == 47
        assert "dynamic load rating" in ob.analyse(sp)["text"]

    def test_shaft_capacity(self):
        """Test shaft capacity."""
        from modules.hephaestus.mech import objects as ob
        sp = ob.spec_from_identification(_ident(object="shaft", part_type="shaft", m={"length_mm": 200, "width_mm": 20}))
        d = ob.analyse(sp)["data"]["rod"]
        # S235: τy = 117.5 MPa, SF 2 -> 58.75 MPa x πd³/16 = 92.3 N·m
        assert d["torque_Nm"] == pytest.approx(92.3, rel=0.01) and d["buckling_N"] > d["tension_N"]

    def test_bracket_with_material_correction(self):
        """Test bracket with material correction."""
        from modules.hephaestus.mech import objects as ob
        sp = ob.spec_from_identification(_ident(object="bracket", part_type="bracket", holes=2,
                                                m={"length_mm": 80, "width_mm": 30, "hole_mm": [6.5]}))
        changed = ob.apply_text(sp, "it's 5 mm thick and made of 7075")
        assert "thickness 5 mm" in changed and any("7075" in c for c in changed)
        r = ob.analyse(sp)
        assert "Aluminium 7075" in r["text"] and "cantilever" in r["text"] and r["data"]["plate"]["tip_load_flat_N"] > 0

    def test_no_scale_asks_for_a_dimension(self):
        """Check behaviour with no scale asks for a dimension."""
        from modules.hephaestus.mech import objects as ob
        sp = ob.spec_from_identification(_ident(part_type="plate", m={"mm_per_px": None}))
        assert ob.missing(sp)[0].startswith("one real dimension")

    def test_material_words(self):
        """Test material words."""
        from modules.hephaestus.mech.objects import material_from
        assert material_from("anodised aluminium").key == "6061-t6"
        assert material_from("7075").key == "7075-t6"
        assert material_from("stainless steel").key == "304"
        assert material_from("PLA print").key == "pla"


@pytest.fixture
def iris_engine(tmp_path):
    """Provide iris engine for the tests.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.

    Yields:
        The prepared iris engine.
    """
    from modules.iris.iris_engine import IrisEngine
    from modules.hephaestus.mech import objects as ob
    e = IrisEngine.__new__(IrisEngine)
    e.db = SimpleNamespace(get_file=lambda i: None, latest_file=lambda: None, get_all_files=lambda n: [])
    e.config = SimpleNamespace(ocr_lang="eng")
    e.analyser = SimpleNamespace(vision_prompt=lambda p, prompt: _VISION_GEAR if "JSON" in prompt else "")
    ob.configure(tmp_path / "objects")
    yield e
    ob._STATE.update(spec=None, out_dir=None, print_base=None, costs=None)


class TestPhotoToHephaestus:
    """Tests for photo to hephaestus."""
    def test_identify_runs_the_analysis_then_hephaestus_refines(self, iris_engine, tmp_path):
        """Check that identify runs the analysis then hephaestus refines.

        Args:
            iris_engine: The iris engine.
            tmp_path: Pytest fixture giving a temporary directory.
        """
        from modules.hephaestus.engine import HephaestusEngine
        h = HephaestusEngine.__new__(HephaestusEngine)
        h._workshop, h._engineering_cfg, h._repo_roots = None, {"output_dir": str(tmp_path / "eng")}, []

        class Actions:
            """Plan-step stand-in: hands the request to Hephaestus as Hecate would."""

            def request(self, intent, entities=None, label=""):
                """Run the intent on Hephaestus.

                Args:
                    intent: Registry intent to run.
                    entities: Its entities. Optional.
                    label: Short description. Defaults to ``''``.

                Returns:
                    dict: Hephaestus's response.
                """
                from modules.hecate.intent_registry import strip_module_prefix
                return h.handle(strip_module_prefix(intent), dict(entities or {}), {})

        iris_engine.actions = Actions()
        photo = _gear_photo(tmp_path / "upload.jpg")
        r = iris_engine.handle("iris_identify", {"image_path": str(photo), "raw_query": "next to a credit card"}, {})
        assert "spur gear" in r["response"] and "Hephaestus worked out" in r["response"]
        assert r["data"]["analysis"]["missing"] == ["its thickness (face width)"]
        assert r["data"]["part_observation"]["part_type"] == "gear"
        r2 = h.handle("hephaestus_analyse_object" if h.can_handle("hephaestus_analyse_object") else "analyse_object",
                      {"raw_query": "it's 8 mm thick, 6061"}, {})
        assert r2["response"].startswith("Updated:") and "module 2" in r2["response"] and "Aluminium 6061" in r2["response"]

    def test_hephaestus_without_a_photo(self, tmp_path):
        """Check that hephaestus without a photo.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        from modules.hephaestus.engine import HephaestusEngine
        from modules.hephaestus.mech import objects as ob
        ob._STATE["spec"] = None
        h = HephaestusEngine.__new__(HephaestusEngine)
        h._workshop, h._engineering_cfg, h._repo_roots = None, {"output_dir": str(tmp_path)}, []
        r = h._analyse_object({"raw_query": "calculate everything about it"})
        assert "photo" in r["response"]

    def test_identify_needs_a_photo(self, iris_engine):
        """Check that identify needs a photo.

        Args:
            iris_engine: The iris engine.
        """
        r = iris_engine.handle("identify", {"raw_query": "what is this"}, {})
        assert r["data"]["needs_clarification"]

    def test_upload_route(self, iris_engine, tmp_path, monkeypatch):
        """Check that upload route.

        Args:
            iris_engine: The iris engine.
            tmp_path: Pytest fixture giving a temporary directory.
            monkeypatch: Pytest fixture for patching attributes and environment variables.
        """
        pytest.importorskip("flask")
        from web_ui import HestiaWebUI
        monkeypatch.chdir(tmp_path)
        photo = _gear_photo(tmp_path / "g.jpg")
        c = HestiaWebUI(memory=None, iris=iris_engine).app.test_client()
        r = c.post("/api/iris/identify", data={"image": (io.BytesIO(photo.read_bytes()), "my gear.jpg"),
                                               "note": "next to a credit card"}, content_type="multipart/form-data")
        j = r.get_json()
        assert r.status_code == 200 and "20 teeth" in j["response"]
        saved = list((tmp_path / "data" / "iris" / "uploads").iterdir())
        assert len(saved) == 1 and "my gear" not in saved[0].name
        bad = c.post("/api/iris/identify", data={"image": (io.BytesIO(b"x"), "x.exe")}, content_type="multipart/form-data")
        assert bad.status_code == 400
        assert HestiaWebUI(memory=None, iris=None).app.test_client().post("/api/iris/identify").status_code == 503


def test_background_tasks_start_only_with_the_heartbeat():
    """Check that background tasks start only with the heartbeat."""
    src = (Path(__file__).resolve().parents[1] / "main.py").read_text(encoding="utf-8")
    block = src[src.index("        if prof.heartbeat:\n            self.heartbeat.start()"):]
    block = block[:block.index("        else:\n            logger.info(\"Heartbeat not started")]
    assert "start_background_tasks" in block and "athena_bg()" in block
