"""core/data_inventory.py and core/data_export.py."""
import json
import os
import sqlite3
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import data_export, data_inventory  # noqa: E402
from core.data_export import ExportError  # noqa: E402


def _db(path: Path, rows: int = 3, table: str = "items", dated: bool = True) -> Path:
    """Return the db.

    Args:
        path (Path): Filesystem path to work on.
        rows (int): Database rows. Defaults to ``3``.
        table (str): The table. Defaults to ``'items'``.
        dated (bool): If True, dated. Defaults to ``True``.

    Returns:
        Path: The db.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    cols = "id INTEGER PRIMARY KEY, body TEXT" + (", created_at TEXT" if dated else "")
    conn.execute(f"CREATE TABLE {table} ({cols})")
    for i in range(rows):
        vals = (i, f"secret-{i}", f"2026-0{1 + i % 9}-15T10:00:00") if dated else (i, f"secret-{i}")
        conn.execute(f"INSERT INTO {table} VALUES ({','.join('?' * len(vals))})", vals)
    conn.commit()
    conn.close()
    return path


@pytest.fixture
def root(tmp_path):
    """Provide root for the tests.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.

    Returns:
        The root.
    """
    _db(tmp_path / "data" / "pluto" / "pluto.db", rows=5, table="expenses")
    _db(tmp_path / "data" / "hestia.db", rows=2, table="facts")
    _db(tmp_path / "data" / "iris" / "chroma_db" / "chroma.sqlite3", rows=4, table="embeddings", dated=False)
    (tmp_path / "data" / "iris" / "chroma_db" / "index.bin").write_bytes(b"\x00" * 64)
    (tmp_path / "data" / "athena").mkdir(parents=True)
    (tmp_path / "data" / "athena" / "notes.txt").write_text("hello", encoding="utf-8")
    (tmp_path / "data" / "backups").mkdir()
    _db(tmp_path / "data" / "backups" / "old.db", rows=1)
    (tmp_path / "data" / "token.json").write_text('{"access": "x"}', encoding="utf-8")
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "laptop_config.yaml").write_text("telegram: {token: abc}\n", encoding="utf-8")
    (tmp_path / "modules" / "hecate").mkdir(parents=True)
    (tmp_path / "modules" / "hecate" / "intent_registry.py").write_text('REGISTRY_VERSION: str = "9.9.9"\n', encoding="utf-8")
    return tmp_path


# ------------------------------------------------------------------ inventory

class TestInventory:
    """Tests for inventory."""
    def test_groups_by_module_with_counts_and_dates(self, root):
        """Check that it groups by module with counts and dates.

        Args:
            root: Root directory to start from.
        """
        stores = data_inventory.collect(root)
        mods = data_inventory.by_module(stores)
        assert mods["pluto"]["rows"] == 5
        assert mods["pluto"]["first"].startswith("2026-01") and mods["pluto"]["last"].startswith("2026-05")
        assert "mnemosyne (core memory)" in mods            # data/hestia.db
        assert mods["iris"]["rows"] == 4                       # the vector store's embeddings
        kinds = {s.kind for s in stores if s.module == "iris"}
        assert kinds == {"vector store"}
        assert mods["athena"]["size_bytes"] == 5

    def test_never_includes_contents_or_housekeeping(self, root):
        """Check behaviour with never includes contents or housekeeping.

        Args:
            root: Root directory to start from.
        """
        stores = data_inventory.collect(root)
        blob = json.dumps(data_inventory.to_json(stores))
        assert "secret-" not in blob
        assert "backups" not in blob

    def test_spoken_summary_and_report(self, root):
        """Check that spoken summary and report.

        Args:
            root: Root directory to start from.
        """
        stores = data_inventory.collect(root)
        text = data_inventory.spoken_summary(stores)
        assert "records across" in text and "pluto 5 records" in text and "2026-01-15" in text
        report = data_inventory.format_report(stores)
        assert "expenses" in report and "5 rows" in report

    def test_empty_and_missing(self, tmp_path):
        """Check behaviour with empty and missing.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        assert data_inventory.collect(tmp_path) == []
        assert data_inventory.spoken_summary([]) == "I don't have any stored data yet."

    def test_unreadable_database_is_reported_not_raised(self, root):
        """Check that unreadable database is reported not raised.

        Args:
            root: Root directory to start from.
        """
        bad = root / "data" / "broken" / "x.db"
        bad.parent.mkdir()
        bad.write_bytes(b"SQLite format 3\x00" + b"garbage" * 50)
        stores = data_inventory.collect(root)
        broken = [s for s in stores if s.module == "broken"]
        assert broken and broken[0].error

    def test_cli_json(self, root, capsys):
        """Test cli json.

        Args:
            root: Root directory to start from.
            capsys: Pytest fixture capturing stdout and stderr.
        """
        assert data_inventory.main(["--root", str(root), "--json"]) == 0
        assert "pluto" in json.loads(capsys.readouterr().out)["modules"]


# ------------------------------------------------------------------ export / verify

class TestExport:
    """Tests for export."""
    def test_export_contains_data_and_a_checksummed_manifest(self, root):
        """Check that it export contains data and a checksummed manifest.

        Args:
            root: Root directory to start from.
        """
        arch = data_export.export(root, now=datetime(2026, 12, 18, 9, 0, 0))
        assert arch.name == "hestia_export_20261218-090000.zip"
        with zipfile.ZipFile(arch) as zf:
            names = set(zf.namelist())
            manifest = json.loads(zf.read("MANIFEST.json"))
        assert "data/pluto/pluto.db" in names and "data/iris/chroma_db/index.bin" in names
        assert manifest["registry_version"] == "9.9.9" and manifest["files"]["data/pluto/pluto.db"]["sqlite"]
        assert len(manifest["files"]["data/athena/notes.txt"]["sha256"]) == 64

    def test_secrets_backups_and_config_are_left_out(self, root):
        """Check that secrets backups and config are left out.

        Args:
            root: Root directory to start from.
        """
        arch = data_export.export(root)
        names = set(zipfile.ZipFile(arch).namelist())
        assert not any("backups" in n or n.endswith("token.json") or n.startswith("config/") for n in names)
        with_cfg = data_export.export(root, include_config=True)
        assert "config/laptop_config.yaml" in zipfile.ZipFile(with_cfg).namelist()

    def test_exports_do_not_include_earlier_exports(self, root):
        """Check that it exports do not include earlier exports.

        Args:
            root: Root directory to start from.
        """
        data_export.export(root)
        second = data_export.export(root)
        assert not any(n.startswith("data/exports") for n in zipfile.ZipFile(second).namelist())

    def test_verify_passes_and_catches_tampering(self, root, tmp_path):
        """Check that verify passes and catches tampering.

        Args:
            root: Root directory to start from.
            tmp_path: Pytest fixture giving a temporary directory.
        """
        arch = data_export.export(root)
        assert data_export.verify(arch).ok
        tampered = tmp_path / "tampered.zip"
        with zipfile.ZipFile(arch) as src, zipfile.ZipFile(tampered, "w") as dst:
            for item in src.infolist():
                data = src.read(item)
                if item.filename == "data/athena/notes.txt":
                    data = b"HELLO"
                dst.writestr(item, data)
        res = data_export.verify(tampered)
        assert not res.ok and any("checksum mismatch" in p for p in res.problems)

    def test_verify_reports_missing_extra_and_garbage(self, root, tmp_path):
        """Check that verify reports missing extra and garbage.

        Args:
            root: Root directory to start from.
            tmp_path: Pytest fixture giving a temporary directory.
        """
        arch = data_export.export(root)
        partial = tmp_path / "partial.zip"
        with zipfile.ZipFile(arch) as src, zipfile.ZipFile(partial, "w") as dst:
            for item in src.infolist():
                if item.filename != "data/athena/notes.txt":
                    dst.writestr(item, src.read(item))
            dst.writestr("data/extra.txt", "x")
        res = data_export.verify(partial)
        assert any(p.startswith("missing") for p in res.problems)
        assert any(p.startswith("not in the manifest") for p in res.problems)
        junk = tmp_path / "junk.zip"
        junk.write_bytes(b"not a zip")
        assert not data_export.verify(junk).ok

    def test_verify_catches_a_damaged_database(self, root, tmp_path):
        """Check that verify catches a damaged database.

        Args:
            root: Root directory to start from.
            tmp_path: Pytest fixture giving a temporary directory.
        """
        arch = data_export.export(root)
        bad = tmp_path / "bad.zip"
        with zipfile.ZipFile(arch) as src:
            manifest = json.loads(src.read("MANIFEST.json"))
            body = bytearray(src.read("data/pluto/pluto.db"))
            body[100:4096] = b"\xff" * (4096 - 100)
            import hashlib
            manifest["files"]["data/pluto/pluto.db"]["sha256"] = hashlib.sha256(bytes(body)).hexdigest()
            with zipfile.ZipFile(bad, "w") as dst:
                for item in src.infolist():
                    if item.filename == "MANIFEST.json":
                        dst.writestr(item, json.dumps(manifest))
                    elif item.filename == "data/pluto/pluto.db":
                        dst.writestr(item, bytes(body))
                    else:
                        dst.writestr(item, src.read(item))
        res = data_export.verify(bad)
        assert not res.ok and any("damaged" in p or "checksum" in p for p in res.problems)

    def test_unsafe_member_paths_are_rejected(self, root, tmp_path):
        """Check that unsafe member paths are rejected.

        Args:
            root: Root directory to start from.
            tmp_path: Pytest fixture giving a temporary directory.
        """
        evil = tmp_path / "evil.zip"
        with zipfile.ZipFile(evil, "w") as zf:
            zf.writestr("../outside.txt", "x")
            zf.writestr("MANIFEST.json", json.dumps({"files": {"../outside.txt": {"sha256": "0"}}}))
        res = data_export.verify(evil)
        assert not res.ok and any("unsafe" in p for p in res.problems)
        with pytest.raises(ExportError):
            data_export.restore(evil, root, yes=True)

    def test_snapshot_is_consistent_while_the_database_is_open(self, root):
        """Check that snapshot is consistent while the database is open.

        Args:
            root: Root directory to start from.
        """
        conn = sqlite3.connect(root / "data" / "pluto" / "pluto.db")
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("INSERT INTO expenses VALUES (99, 'late', '2026-12-01')")
        conn.commit()                       # committed, but still only in the -wal file
        arch = data_export.export(root)
        conn.close()
        out = root / "check.db"
        with zipfile.ZipFile(arch) as zf:
            out.write_bytes(zf.read("data/pluto/pluto.db"))
        assert sqlite3.connect(out).execute("SELECT COUNT(*) FROM expenses").fetchone()[0] == 6

    def test_empty_data_is_an_error(self, tmp_path):
        """Check behaviour with empty data is an error.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        with pytest.raises(ExportError):
            data_export.export(tmp_path)


# ------------------------------------------------------------------ checkpoint / restore / prune

class TestRestore:
    """Tests for restore."""
    def test_restore_needs_yes_and_round_trips(self, root):
        """Check that restore needs yes and round trips.

        Args:
            root: Root directory to start from.
        """
        cp = data_export.checkpoint("before trying X", root)
        assert "checkpoint" in cp.name
        db = root / "data" / "pluto" / "pluto.db"
        conn = sqlite3.connect(db)
        conn.execute("DELETE FROM expenses")
        conn.commit()
        conn.close()
        (root / "data" / "new_junk.txt").write_text("added after the checkpoint", encoding="utf-8")
        with pytest.raises(ExportError):
            data_export.restore(cp, root)              # no --yes
        out = data_export.restore(cp, root, yes=True)
        assert sqlite3.connect(db).execute("SELECT COUNT(*) FROM expenses").fetchone()[0] == 5
        assert not (root / "data" / "new_junk.txt").exists()
        # The pre-restore state was saved first, and it still has the deleted-rows version.
        assert out["safety_copy"] and Path(out["safety_copy"]).exists()
        assert data_export.verify(Path(out["safety_copy"])).manifest["label"] == "before restore"

    def test_restore_refuses_a_bad_archive_and_changes_nothing(self, root, tmp_path):
        """Check that restore refuses a bad archive and changes nothing.

        Args:
            root: Root directory to start from.
            tmp_path: Pytest fixture giving a temporary directory.
        """
        bad = tmp_path / "bad.zip"
        bad.write_bytes(b"nope")
        before = sorted(p.name for p in (root / "data").rglob("*"))
        with pytest.raises(ExportError):
            data_export.restore(bad, root, yes=True)
        assert sorted(p.name for p in (root / "data").rglob("*")) == before

    def test_list_and_prune_keep_checkpoints(self, root):
        """Check that it list and prune keep checkpoints.

        Args:
            root: Root directory to start from.
        """
        for i in range(4):
            data_export.export(root, now=datetime(2026, 12, 1 + i))
        data_export.checkpoint("keep me", root, now=datetime(2026, 11, 1))
        gone = data_export.prune(keep=2, root=root)
        assert len(gone) == 2
        labels = [r["label"] for r in data_export.list_archives(root)]
        assert "keep me" in labels and labels.count("") == 2

    def test_cli(self, root, capsys):
        """Test cli.

        Args:
            root: Root directory to start from.
            capsys: Pytest fixture capturing stdout and stderr.
        """
        assert data_export.main(["--root", str(root), "checkpoint", "cli test"]) == 0
        path = capsys.readouterr().out.split("wrote ", 1)[1].strip()
        assert data_export.main(["--root", str(root), "verify", path]) == 0
        assert data_export.main(["--root", str(root), "restore", path]) == 2       # refuses without --yes
        assert data_export.main(["--root", str(root), "list"]) == 0
        assert "cli test" in capsys.readouterr().out


def test_core_module_answers_data_inventory():
    """Check that core module answers data inventory."""
    from modules.hestia.core_module import CoreModule
    assert CoreModule._INTENTS >= {"data_inventory"}
