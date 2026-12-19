# tests/test_db_backup_retention.py
"""core/db_backup.py: tiered retention (daily + weekly + monthly) and the second-disk mirror."""
from __future__ import annotations

import os
import sqlite3
import sys
from datetime import datetime, timedelta
from unittest.mock import patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core import db_backup as B

START = datetime(2026, 1, 1, 3, 0, 0)


def make_db(path, rows=10):
    """Build a db.

    Args:
        path: Filesystem path to work on.
        rows (int): Database rows. Defaults to ``10``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)")
    conn.executemany("INSERT INTO t DEFAULT VALUES", [()] * rows)
    conn.commit()
    conn.close()


@pytest.fixture
def root(tmp_path):
    """Provide root for the tests.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.

    Returns:
        The root.
    """
    make_db(tmp_path / "data" / "pluto.db")
    return tmp_path


class TestTieredRetention:
    """Tests for tiered retention."""
    def test_defaults_keep_only_the_newest(self, root):
        """Check that defaults keep only the newest.

        Args:
            root: Root directory to start from.
        """
        svc = B.DBBackup(root, keep=3)
        for d in range(20):
            svc.run(START + timedelta(days=d))
        assert len(svc.backups_for("pluto")) == 3

    def test_weekly_and_monthly_snapshots_survive(self, root):
        """Check that weekly and monthly snapshots survive.

        Args:
            root: Root directory to start from.
        """
        svc = B.DBBackup(root, keep=7, keep_weekly=4, keep_monthly=6)
        for d in range(200):                                   # ~6.5 months of daily runs
            svc.run(START + timedelta(days=d))
        names = [p.name for p in svc.backups_for("pluto")]
        stamps = sorted(datetime.strptime(B._NAME_RE.match(n).group("stamp"), B._STAMP) for n in names)
        assert stamps[-1] == START + timedelta(days=199)
        assert len({(s.year, s.month) for s in stamps}) >= 6        # one per month for the last 6 months
        assert len(names) <= 7 + 4 + 6                              # bounded
        assert stamps[0] < START + timedelta(days=199 - 120)       # something months old is still there

    def test_retention_is_stable_when_run_twice(self, root):
        """Check that retention is stable when run twice.

        Args:
            root: Root directory to start from.
        """
        svc = B.DBBackup(root, keep=3, keep_weekly=2, keep_monthly=2)
        for d in range(60):
            svc.run(START + timedelta(days=d))
        before = svc.backups_for("pluto")
        assert svc.prune_all() == [] and svc.backups_for("pluto") == before

    def test_keep_set_on_names(self, root, tmp_path):
        """Check that it keep set on names.

        Args:
            root: Root directory to start from.
            tmp_path: Pytest fixture giving a temporary directory.
        """
        svc = B.DBBackup(root, keep=1, keep_monthly=2)
        files = [tmp_path / f"pluto-{d}-030000.db.bak" for d in ("20260110", "20260120", "20260210", "20260301")]
        assert {p.name[6:14] for p in svc.keep_set(files)} == {"20260210", "20260301"}

    def test_cli_prune(self, root, capsys):
        """Test cli prune.

        Args:
            root: Root directory to start from.
            capsys: Pytest fixture capturing stdout and stderr.
        """
        svc = B.DBBackup(root, keep=10)
        for d in range(12):
            svc.run(START + timedelta(days=d))
        assert B.main(["--root", str(root), "--keep", "2", "--keep-weekly", "0", "--keep-monthly", "0", "prune"]) == 0
        assert "removed 8 " in capsys.readouterr().out and len(svc.backups_for("pluto")) == 2


class TestMirror:
    """Tests for mirror."""
    def test_each_snapshot_is_mirrored_and_verified(self, root, tmp_path_factory):
        """Check that each snapshot is mirrored and verified.

        Args:
            root: Root directory to start from.
            tmp_path_factory: Pytest fixture that creates temporary directories.
        """
        mirror = tmp_path_factory.mktemp("usb")
        svc = B.DBBackup(root, keep=2, mirror_dir=mirror)
        for d in range(4):
            rep = svc.run(START + timedelta(days=d))
            assert rep.ok and not rep.mirror_errors
        copies = svc.backups_for("pluto", mirror)
        assert len(copies) == 2 and all(B.integrity(p)[0] for p in copies)
        assert [p.name for p in copies] == [p.name for p in svc.backups_for("pluto")]

    def test_a_failing_mirror_does_not_fail_the_backup(self, root, tmp_path_factory):
        """Check that a failing mirror does not fail the backup.

        Args:
            root: Root directory to start from.
            tmp_path_factory: Pytest fixture that creates temporary directories.
        """
        mirror = tmp_path_factory.mktemp("usb")
        svc = B.DBBackup(root, mirror_dir=mirror)
        with patch("core.db_backup.shutil.copy2", side_effect=OSError("device gone")):
            rep = svc.run(START)
        assert rep.ok and rep.mirror_errors and "device gone" in rep.summary()
        assert svc.backups_for("pluto") and not list(mirror.rglob("*.partial"))
        assert svc.status(START)["last_mirror_errors"]

    def test_status_reports_the_mirror(self, root, tmp_path):
        """Check that status reports the mirror.

        Args:
            root: Root directory to start from.
            tmp_path: Pytest fixture giving a temporary directory.
        """
        svc = B.DBBackup(root, mirror_dir=tmp_path / "missing")
        assert svc.status(START)["mirror_ok"] is False
        assert B.DBBackup(root).status(START)["mirror_dir"] is None

    def test_heartbeat_speaks_mirror_failures(self, root, tmp_path_factory):
        """Test heartbeat speaks mirror failures.

        Args:
            root: Root directory to start from.
            tmp_path_factory: Pytest fixture that creates temporary directories.
        """
        from core.heartbeat import HestiaHeartbeat
        svc = B.DBBackup(root, mirror_dir=tmp_path_factory.mktemp("usb"))
        with patch("core.heartbeat.datetime") as dt, patch("core.heartbeat.bus.emit") as emit, \
                patch.object(B.DBBackup, "_mirror", return_value="device gone"):
            dt.now.return_value = START
            HestiaHeartbeat(backup=svc)._maybe_run_db_backup()
        assert emit.call_count == 1 and "Mirror copy failed" in emit.call_args[0][1]["text"]

    def test_status_check_warns_about_a_broken_mirror(self, root, tmp_path):
        """Check that status check warns about a broken mirror.

        Args:
            root: Root directory to start from.
            tmp_path: Pytest fixture giving a temporary directory.
        """
        from core import status as S
        B.DBBackup(root).run(START)
        c = S.check_backups(root, START + timedelta(hours=1), {"backup": {"mirror_dir": str(tmp_path / "nope")}})
        assert c.state == S.WARN and "mirror" in c.detail
