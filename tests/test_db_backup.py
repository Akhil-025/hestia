# tests/test_db_backup.py
"""
core/db_backup.py: verified daily snapshots of SQLite databases, retention, restore with a safety copy, a self-test, and the
heartbeat hook. All on real temporary SQLite files; no network, no models.
"""
from __future__ import annotations

import os
import sqlite3
import sys
import threading
from datetime import date, datetime, timedelta
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core import db_backup as B

NOW = datetime(2026, 12, 15, 3, 0, 0)


def make_db(path, rows=50, name="things"):
    """Build a db.

    Args:
        path: Filesystem path to work on.
        rows (int): Database rows. Defaults to ``50``.
        name (str): Name to use. Defaults to ``'things'``.

    Returns:
        The db.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.execute(f"CREATE TABLE {name} (id INTEGER PRIMARY KEY, label TEXT)")
    conn.executemany(f"INSERT INTO {name} (label) VALUES (?)", [(f"row {i}",) for i in range(rows)])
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
    make_db(tmp_path / "data" / "pluto" / "pluto.db", 50, "expenses")
    make_db(tmp_path / "data" / "mnemosyne.db", 20, "memories")
    return tmp_path


@pytest.fixture
def svc(root):
    """Provide svc for the tests.

    Args:
        root: Root directory to start from.

    Returns:
        The svc.
    """
    return B.DBBackup(root, keep=3)


# ------------------------------------------------------------ discovery and naming

class TestDiscovery:
    """Tests for discovery."""
    def test_finds_every_db_under_data(self, svc, root):
        """Check that it finds every db under data.

        Args:
            svc: The svc.
            root: Root directory to start from.
        """
        assert [p.name for p in svc.databases()] == ["mnemosyne.db", "pluto.db"]

    def test_keys_are_path_based_so_same_names_do_not_collide(self, svc, root):
        """Check that keys are path based so same names do not collide.

        Args:
            svc: The svc.
            root: Root directory to start from.
        """
        make_db(root / "data" / "ares" / "pluto.db")
        keys = {svc.key_for(p) for p in svc.databases()}
        assert keys == {"mnemosyne", "pluto__pluto", "ares__pluto"}

    def test_backups_are_not_discovered_or_backed_up_themselves(self, svc):
        """Check that backups are not discovered or backed up themselves.

        Args:
            svc: The svc.
        """
        svc.run(NOW)
        svc.run(NOW + timedelta(seconds=5))
        assert all(".bak" not in p.name for p in svc.databases())
        assert len(svc.databases()) == 2

    def test_a_db_ending_is_not_used_for_backups(self):
        """Check that a db ending is not used for backups."""
        assert B.SUFFIX == ".db.bak" and not B.SUFFIX.endswith(".db")

    def test_extra_paths_outside_data(self, root, tmp_path_factory):
        """Test extra paths outside data.

        Args:
            root: Root directory to start from.
            tmp_path_factory: Pytest fixture that creates temporary directories.
        """
        other = make_db(tmp_path_factory.mktemp("elsewhere") / "x.db")
        s = B.DBBackup(root, paths=[other])
        assert other.resolve() in s.databases()


# ------------------------------------------------------------ taking backups

class TestBackup:
    """Tests for backup."""
    def test_backs_up_every_database_and_verifies(self, svc):
        """Check that backs up every database and verifies.

        Args:
            svc: The svc.
        """
        rep = svc.run(NOW)
        assert rep.ok and len(rep.results) == 2
        for r in rep.results:
            assert r.ok and r.detail == "verified" and r.size > 0 and B.integrity(r.backup)[0]

    def test_the_backup_has_the_same_data(self, svc, root):
        """Check that the backup has the same data.

        Args:
            svc: The svc.
            root: Root directory to start from.
        """
        rep = svc.run(NOW)
        by = {os.path.basename(r.source): r.backup for r in rep.results}
        assert B.table_counts(by["pluto.db"]) == {"expenses": 50} and B.table_counts(by["mnemosyne.db"]) == {"memories": 20}

    def test_names_are_timestamped_in_a_per_database_folder(self, svc, root):
        """Check that it names are timestamped in a per database folder.

        Args:
            svc: The svc.
            root: Root directory to start from.
        """
        svc.run(NOW)
        f = svc.backups_for("pluto__pluto")
        assert [p.name for p in f] == ["pluto__pluto-20261215-030000.db.bak"]
        assert f[0].parent == root / "data" / "backups" / "pluto__pluto"

    def test_two_runs_in_the_same_second_do_not_overwrite(self, svc):
        """Check that two runs in the same second do not overwrite.

        Args:
            svc: The svc.
        """
        svc.run(NOW)
        svc.run(NOW)
        assert len(svc.backups_for("mnemosyne")) == 2

    def test_a_backup_is_consistent_while_another_connection_writes(self, svc, root):
        """Check that a backup is consistent while another connection writes.

        Args:
            svc: The svc.
            root: Root directory to start from.
        """
        db = root / "data" / "pluto" / "pluto.db"
        stop = threading.Event()

        def writer():
            """Stand-in for ``writer`` used by this test."""
            conn = sqlite3.connect(str(db), timeout=30)
            n = 0
            while not stop.is_set() and n < 400:
                conn.execute("INSERT INTO expenses (label) VALUES ('w')")
                conn.commit()
                n += 1
            conn.close()

        t = threading.Thread(target=writer)
        t.start()
        try:
            rep = svc.run(NOW)
        finally:
            stop.set()
            t.join()
        r = next(x for x in rep.results if x.source.endswith("pluto.db"))
        assert r.ok and B.integrity(r.backup)[0]
        assert B.table_counts(r.backup)["expenses"] >= 50

    def test_a_file_that_is_not_sqlite_is_reported_not_crashed(self, svc, root):
        """Check that a file that is not sqlite is reported not crashed.

        Args:
            svc: The svc.
            root: Root directory to start from.
        """
        (root / "data" / "junk.db").write_bytes(b"this is not a database" * 10)
        rep = svc.run(NOW)
        bad = [r for r in rep.results if r.source.endswith("junk.db")][0]
        assert not bad.ok and "not a SQLite file" in bad.detail and not rep.ok
        assert sum(r.ok for r in rep.results) == 2                        # the others were still backed up

    def test_a_corrupt_database_is_reported(self, svc, root):
        """Check that a corrupt database is reported.

        Args:
            svc: The svc.
            root: Root directory to start from.
        """
        db = root / "data" / "pluto" / "pluto.db"
        data = bytearray(db.read_bytes())
        for i in range(4096, min(len(data), 4096 + 2048)):
            data[i] = 0xFF
        db.write_bytes(bytes(data))
        rep = svc.run(NOW)
        r = [x for x in rep.results if x.source.endswith("pluto.db")][0]
        assert not r.ok and r.backup is None
        assert svc.backups_for("pluto__pluto") == []                    # the bad copy was discarded, none left behind
        assert not list((svc.backup_dir / "pluto__pluto").glob("*.partial"))

    def test_not_enough_disk_space_is_reported(self, svc):
        """Check behaviour with not enough disk space is reported.

        Args:
            svc: The svc.
        """
        with patch("core.db_backup.shutil.disk_usage", return_value=MagicMock(free=10)):
            rep = svc.run(NOW)
        assert not rep.ok and all("not enough disk space" in r.detail for r in rep.results)

    def test_a_locked_database_is_marked_for_retry(self, svc):
        """Check that a locked database is marked for retry.

        Args:
            svc: The svc.
        """
        with patch("core.db_backup.snapshot", side_effect=sqlite3.OperationalError("database is locked")):
            rep = svc.run(NOW)
        assert rep.needs_retry and not rep.ok
        assert svc.last_run() is None                                    # the day is not marked done

    def test_other_errors_do_not_retry(self, svc):
        """Check that other errors do not retry.

        Args:
            svc: The svc.
        """
        with patch("core.db_backup.snapshot", side_effect=OSError("disk exploded")):
            rep = svc.run(NOW)
        assert not rep.ok and not rep.needs_retry and svc.last_run() == NOW.date()

    def test_no_databases_is_not_an_error(self, tmp_path):
        """Check behaviour with no databases is not an error.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        rep = B.DBBackup(tmp_path).run(NOW)
        assert rep.ok and rep.results == []

    def test_the_source_is_never_modified(self, svc, root):
        """Check that the source is never modified.

        Args:
            svc: The svc.
            root: Root directory to start from.
        """
        db = root / "data" / "pluto" / "pluto.db"
        before = db.read_bytes()
        svc.run(NOW)
        assert db.read_bytes() == before


# ------------------------------------------------------------ retention

class TestRetention:
    """Tests for retention."""
    def test_keeps_only_the_newest(self, svc):
        """Check that it keeps only the newest.

        Args:
            svc: The svc.
        """
        for k in range(6):
            svc.run(NOW + timedelta(days=k))
        files = svc.backups_for("pluto__pluto")
        assert len(files) == 3 and files[-1].name.endswith("20261220-030000.db.bak") and files[0].name.endswith("20261218-030000.db.bak")

    def test_a_failed_run_never_prunes(self, svc):
        """Check that a failed run never prunes.

        Args:
            svc: The svc.
        """
        for k in range(3):
            svc.run(NOW + timedelta(days=k))
        with patch("core.db_backup.snapshot", side_effect=OSError("boom")):
            svc.run(NOW + timedelta(days=9))
        assert len(svc.backups_for("pluto__pluto")) == 3

    def test_keep_is_at_least_one(self, root):
        """Check that it keep is at least one.

        Args:
            root: Root directory to start from.
        """
        assert B.DBBackup(root, keep=0).keep == 1

    def test_report_lists_what_was_pruned(self, svc):
        """Check that it report lists what was pruned.

        Args:
            svc: The svc.
        """
        for k in range(3):
            svc.run(NOW + timedelta(days=k))
        assert len(svc.run(NOW + timedelta(days=3)).pruned) == 2          # one per database


# ------------------------------------------------------------ scheduling

class TestSchedule:
    """Tests for schedule."""
    def test_due_from_the_start_hour_until_a_run_completes(self, svc):
        """Check that due from the start hour until a run completes.

        Args:
            svc: The svc.
        """
        assert not svc.due(datetime(2026, 12, 15, 1, 59))
        assert svc.due(datetime(2026, 12, 15, 2, 0)) and svc.due(datetime(2026, 12, 15, 23, 0))
        svc.run(datetime(2026, 12, 15, 2, 5))
        assert not svc.due(datetime(2026, 12, 15, 23, 0))
        assert svc.due(datetime(2026, 12, 16, 2, 0))

    def test_catches_up_when_the_machine_was_asleep_overnight(self, svc):
        """Check that it catches up when the machine was asleep overnight.

        Args:
            svc: The svc.
        """
        svc.run(datetime(2026, 12, 14, 2, 5))
        assert svc.due(datetime(2026, 12, 16, 9, 30))

    def test_state_survives_a_restart(self, root):
        """Check that state survives a restart.

        Args:
            root: Root directory to start from.
        """
        B.DBBackup(root).run(NOW)
        assert B.DBBackup(root).last_run() == NOW.date()

    def test_a_corrupt_state_file_is_ignored(self, svc):
        """Check that a corrupt state file is ignored.

        Args:
            svc: The svc.
        """
        svc.state_path.parent.mkdir(parents=True, exist_ok=True)
        svc.state_path.write_text("{not json", encoding="utf-8")
        assert svc.last_run() is None and svc.due(NOW)


# ------------------------------------------------------------ restore

class TestRestore:
    """Tests for restore."""
    def test_round_trip_restores_the_data(self, svc, root):
        """Check that it round trip restores the data.

        Args:
            svc: The svc.
            root: Root directory to start from.
        """
        db = root / "data" / "pluto" / "pluto.db"
        backup = svc.run(NOW).results[1].backup
        conn = sqlite3.connect(str(db)); conn.execute("DELETE FROM expenses"); conn.commit(); conn.close()
        assert B.table_counts(db) == {"expenses": 0}
        safety = B.restore_backup(backup, db, now=NOW)
        assert B.table_counts(db) == {"expenses": 50} and B.integrity(db)[0]
        assert safety is not None and B.table_counts(safety) == {"expenses": 0}        # the old state is kept, not lost

    def test_restoring_to_a_new_place(self, svc, tmp_path):
        """Check that restoring to a new place.

        Args:
            svc: The svc.
            tmp_path: Pytest fixture giving a temporary directory.
        """
        backup = svc.run(NOW).results[0].backup
        target = tmp_path / "fresh" / "dir" / "m.db"
        assert B.restore_backup(backup, target) is None and B.table_counts(target) == {"memories": 20}

    def test_a_corrupt_backup_is_refused_and_nothing_changes(self, svc, root):
        """Check that a corrupt backup is refused and nothing changes.

        Args:
            svc: The svc.
            root: Root directory to start from.
        """
        db = root / "data" / "pluto" / "pluto.db"
        bad = root / "bad.db.bak"
        bad.write_bytes(b"garbage" * 1000)
        before = db.read_bytes()
        with pytest.raises(B.BackupError, match="refusing to restore"):
            B.restore_backup(bad, db)
        assert db.read_bytes() == before and not list(db.parent.glob("*.before-restore*")) and not list(db.parent.glob("*.restoring"))

    def test_a_missing_backup(self, root):
        """Test a missing backup.

        Args:
            root: Root directory to start from.
        """
        with pytest.raises(B.BackupError, match="does not exist"):
            B.restore_backup(root / "nope.bak", root / "x.db")

    def test_stale_wal_files_are_removed(self, svc, root):
        """Check that stale wal files are removed.

        Args:
            svc: The svc.
            root: Root directory to start from.
        """
        db = root / "data" / "pluto" / "pluto.db"
        backup = svc.run(NOW).results[1].backup
        (root / "data" / "pluto" / "pluto.db-wal").write_bytes(b"stale")
        (root / "data" / "pluto" / "pluto.db-shm").write_bytes(b"stale")
        B.restore_backup(backup, db)
        assert not (root / "data" / "pluto" / "pluto.db-wal").exists() and B.integrity(db)[0]

    def test_two_restores_in_one_second_keep_both_safety_copies(self, svc, root):
        """Check that two restores in one second keep both safety copies.

        Args:
            svc: The svc.
            root: Root directory to start from.
        """
        db = root / "data" / "pluto" / "pluto.db"
        backup = svc.run(NOW).results[1].backup
        a, b = B.restore_backup(backup, db, now=NOW), B.restore_backup(backup, db, now=NOW)
        assert a != b and a.exists() and b.exists()

    def test_restore_latest(self, svc, root):
        """Test restore latest.

        Args:
            svc: The svc.
            root: Root directory to start from.
        """
        db = root / "data" / "pluto" / "pluto.db"
        svc.run(NOW)
        conn = sqlite3.connect(str(db)); conn.execute("INSERT INTO expenses (label) VALUES ('new')"); conn.commit(); conn.close()
        svc.run(NOW + timedelta(days=1))
        conn = sqlite3.connect(str(db)); conn.execute("DELETE FROM expenses"); conn.commit(); conn.close()
        svc.restore_latest(db)
        assert B.table_counts(db) == {"expenses": 51}                    # the newest snapshot, not the oldest

    def test_restore_latest_without_a_backup(self, svc, root):
        """Check that restore latest without a backup.

        Args:
            svc: The svc.
            root: Root directory to start from.
        """
        with pytest.raises(B.BackupError, match="no backup exists"):
            svc.restore_latest(root / "data" / "pluto" / "pluto.db")


# ------------------------------------------------------------ self-test and status

class TestSelfTestAndStatus:
    """Tests for self test and status."""
    def test_selftest_passes_and_touches_nothing_real(self, svc, root):
        """Check that selftest passes and touches nothing real.

        Args:
            svc: The svc.
            root: Root directory to start from.
        """
        before = {p: p.read_bytes() for p in root.rglob("*.db")}
        rows = svc.selftest()
        assert len(rows) == 2 and all(r["backup_ok"] and r["restore_ok"] and r["same_tables"] for r in rows)
        assert before == {p: p.read_bytes() for p in root.rglob("*.db")}
        assert not (root / "data" / "backups").exists()                  # it used a temporary folder

    def test_selftest_notices_a_broken_database(self, svc, root):
        """Check that selftest notices a broken database.

        Args:
            svc: The svc.
            root: Root directory to start from.
        """
        (root / "data" / "junk.db").write_bytes(b"x" * 100)
        rows = svc.selftest()
        bad = [r for r in rows if r["database"] == "junk.db"][0]
        assert not bad["backup_ok"]

    def test_status_before_and_after(self, svc):
        """Test status before and after.

        Args:
            svc: The svc.
        """
        s = svc.status(NOW)
        assert s["stale"] and s["backups"] == 0 and s["databases_without_backup"] == ["mnemosyne.db", "pluto.db"]
        svc.run(NOW)
        s = svc.status(NOW + timedelta(hours=1))
        assert not s["stale"] and s["backups"] == 2 and s["databases_without_backup"] == [] and s["days_since_complete_run"] == 0
        assert svc.status(NOW + timedelta(days=3))["stale"]


class TestCli:
    """Tests for cli."""
    def test_run_list_verify_selftest_restore(self, root, capsys):
        """Check that it run list verify selftest restore.

        Args:
            root: Root directory to start from.
            capsys: Pytest fixture capturing stdout and stderr.
        """
        assert B.main(["--root", str(root), "run"]) == 0
        assert B.main(["--root", str(root), "list"]) == 0 and "pluto__pluto: 1 backup(s)" in capsys.readouterr().out
        backup = next((root / "data" / "backups" / "pluto__pluto").glob("*.bak"))
        assert B.main(["verify", str(backup)]) == 0 and "OK" in capsys.readouterr().out
        assert B.main(["--root", str(root), "selftest"]) == 0 and "PASS pluto.db" in capsys.readouterr().out
        target = root / "restored.db"
        assert B.main(["restore", str(backup), str(target)]) == 2 and not target.exists()      # needs --yes
        assert B.main(["restore", str(backup), str(target), "--yes"]) == 0 and target.exists()

    def test_verify_and_restore_report_bad_backups(self, root, tmp_path, capsys):
        """Check that verify and restore report bad backups.

        Args:
            root: Root directory to start from.
            tmp_path: Pytest fixture giving a temporary directory.
            capsys: Pytest fixture capturing stdout and stderr.
        """
        bad = tmp_path / "b.bak"; bad.write_bytes(b"nope" * 100)
        assert B.main(["verify", str(bad)]) == 1 and "BAD" in capsys.readouterr().out
        assert B.main(["restore", str(bad), str(tmp_path / "t.db"), "--yes"]) == 1

    def test_list_with_no_backups(self, root, capsys):
        """Check that it list with no backups.

        Args:
            root: Root directory to start from.
            capsys: Pytest fixture capturing stdout and stderr.
        """
        B.main(["--root", str(root), "list"])
        assert "no backups yet" in capsys.readouterr().out


# ------------------------------------------------------------ heartbeat and config

class TestHeartbeat:
    """Tests for heartbeat."""
    def _hb(self, backup):
        """Return the hb.

        Args:
            backup: The backup.

        Returns:
            The hb.
        """
        from core.heartbeat import HestiaHeartbeat
        return HestiaHeartbeat(backup=backup)

    def test_runs_when_due_and_stays_quiet_when_ok(self, svc):
        """Check that it runs when due and stays quiet when ok.

        Args:
            svc: The svc.
        """
        with patch("core.heartbeat.datetime") as dt, patch("core.heartbeat.bus.emit") as emit:
            dt.now.return_value = NOW
            self._hb(svc)._maybe_run_db_backup()
        assert svc.last_run() == NOW.date() and len(svc.backups_for("pluto__pluto")) == 1
        emit.assert_not_called()

    def test_does_not_run_twice_in_a_day(self, svc):
        """Check that it does not run twice in a day.

        Args:
            svc: The svc.
        """
        with patch("core.heartbeat.datetime") as dt:
            dt.now.return_value = NOW
            hb = self._hb(svc)
            hb._maybe_run_db_backup(); hb._maybe_run_db_backup(); hb._maybe_run_db_backup()
        assert len(svc.backups_for("pluto__pluto")) == 1

    def test_before_the_start_hour_nothing_happens(self, svc):
        """Check that before the start hour nothing happens.

        Args:
            svc: The svc.
        """
        with patch("core.heartbeat.datetime") as dt:
            dt.now.return_value = NOW.replace(hour=1)
            self._hb(svc)._maybe_run_db_backup()
        assert svc.backups_for("pluto__pluto") == []

    def test_a_failure_is_spoken_once(self, svc, root):
        """Check that a failure is spoken once.

        Args:
            svc: The svc.
            root: Root directory to start from.
        """
        (root / "data" / "junk.db").write_bytes(b"x" * 100)
        with patch("core.heartbeat.datetime") as dt, patch("core.heartbeat.bus.emit") as emit:
            dt.now.return_value = NOW
            hb = self._hb(svc)
            hb._maybe_run_db_backup(); hb._maybe_run_db_backup()
        assert emit.call_count == 1 and "backup failed" in emit.call_args[0][1]["text"] and "junk.db" in emit.call_args[0][1]["text"]

    def test_a_busy_database_is_retried_not_announced(self, svc):
        """Check that a busy database is retried not announced.

        Args:
            svc: The svc.
        """
        with patch("core.heartbeat.datetime") as dt, patch("core.heartbeat.bus.emit") as emit, \
                patch("core.db_backup.snapshot", side_effect=sqlite3.OperationalError("database is locked")):
            dt.now.return_value = NOW
            self._hb(svc)._maybe_run_db_backup()
        emit.assert_not_called()
        assert svc.due(NOW)                                   # the day was not marked done, so the next tick retries

    def test_an_exception_inside_never_escapes(self):
        """Check that an exception inside never escapes."""
        bad = MagicMock(); bad.due.side_effect = RuntimeError("boom")
        self._hb(bad)._maybe_run_db_backup()
        self._hb(None)._maybe_run_db_backup()

    def test_the_tick_runs_backup_before_maintenance(self):
        """Check that the tick runs backup before maintenance."""
        import inspect
        from core import heartbeat
        src = inspect.getsource(heartbeat.HestiaHeartbeat)
        assert src.index("self._maybe_run_db_backup()") < src.index("self._maybe_run_db_maintenance()")


class TestConfig:
    """Tests for config."""
    def _hb(self, cfg):
        """Return the hb.

        Args:
            cfg: Configuration mapping.

        Returns:
            The hb.
        """
        import main
        return main.HestiaBuilder(cfg).build_heartbeat(MagicMock())

    def test_on_by_default(self):
        """Test on by default."""
        hb = self._hb({})
        assert isinstance(hb.backup, B.DBBackup) and hb.backup.keep == 7 and hb.backup.start_hour == 2

    def test_can_be_disabled_and_tuned(self, tmp_path):
        """Check that it can be disabled and tuned.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        assert self._hb({"backup": {"enabled": False}}).backup is None
        hb = self._hb({"backup": {"keep": 3, "start_hour": 4, "dir": str(tmp_path / "b")}})
        assert (hb.backup.keep, hb.backup.start_hour, hb.backup.backup_dir) == (3, 4, tmp_path / "b")

    def test_the_example_config_documents_it(self):
        """Check that the example config documents it."""
        text = open(os.path.join(os.path.dirname(__file__), "..", "config", "laptop_config.example.yaml"), encoding="utf-8").read()
        assert "\nbackup:\n  enabled: true" in text.replace("\r\n", "\n") and "db_backup selftest" in text
