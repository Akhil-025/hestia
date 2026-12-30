# tests/test_status.py
"""core/status.py: the "hestia status" checks, the public view used by /health/status and system_health, and the CLI.
Real temporary folders and SQLite files; the Ollama probe is never made."""
from __future__ import annotations

import json
import os
import sqlite3
import sys
from collections import namedtuple
from datetime import date, datetime, timedelta
from unittest.mock import patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core import status as S
from core.db_backup import DBBackup
from core.metrics import METRICS

NOW = datetime(2026, 12, 15, 10, 0, 0)
Usage = namedtuple("Usage", "total used free")


def make_db(path, rows=5):
    """Build a db.

    Args:
        path: Filesystem path to work on.
        rows (int): Database rows. Defaults to ``5``.

    Returns:
        The db.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)")
    conn.executemany("INSERT INTO t DEFAULT VALUES", [()] * rows)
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
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "laptop_config.yaml").write_text("nlu:\n  prompt_mode: retrieval\n", encoding="utf-8")
    (tmp_path / "config" / "nlu_prompt.txt").write_text("x" * 1000, encoding="utf-8")
    make_db(tmp_path / "data" / "pluto" / "pluto.db")
    make_db(tmp_path / "data" / "secret_journal.db")
    return tmp_path


@pytest.fixture(autouse=True)
def clean_metrics():
    """Provide clean metrics for the tests.

    Yields:
        The prepared clean metrics.
    """
    METRICS.reset()
    yield
    METRICS.reset()


def by_name(checks):
    """Return the by name.

    Args:
        checks: The checks.

    Returns:
        The by name.
    """
    return {c.name: c for c in checks}


class TestChecks:
    """Tests for checks."""
    def test_config(self, root, tmp_path_factory):
        """Test config.

        Args:
            root: Root directory to start from.
            tmp_path_factory: Pytest fixture that creates temporary directories.
        """
        assert S.check_config(root).state == S.OK
        c = S.check_config(tmp_path_factory.mktemp("empty"))
        assert c.state == S.WARN and c.fix

    def test_databases_ok_and_broken(self, root):
        """Test databases ok and broken.

        Args:
            root: Root directory to start from.
        """
        assert S.check_databases(root)[0].state == S.OK
        (root / "data" / "junk.db").write_bytes(b"nope" * 50)
        c = S.check_databases(root)[0]
        assert c.state == S.ERROR and "junk.db" in c.detail and "1 FAILED" in c.detail

    def test_no_databases_is_informational(self, tmp_path):
        """Check behaviour with no databases is informational.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        assert S.check_databases(tmp_path)[0].state == S.INFO

    def test_deep_adds_an_integrity_row(self, root):
        """Check that deep adds an integrity row.

        Args:
            root: Root directory to start from.
        """
        rows = S.check_databases(root, deep=True)
        assert [r.name for r in rows] == ["databases", "database integrity"] and rows[1].state == S.OK

    def test_backups_lifecycle(self, root):
        """Test backups lifecycle.

        Args:
            root: Root directory to start from.
        """
        assert S.check_backups(root, NOW).state == S.WARN                         # never run
        DBBackup(root).run(NOW)
        assert S.check_backups(root, NOW + timedelta(hours=2)).state == S.OK
        assert S.check_backups(root, NOW + timedelta(days=3)).state == S.WARN     # stale
        assert S.check_backups(root, NOW, {"backup": {"enabled": False}}).state == S.WARN

    def test_backups_with_no_databases(self, tmp_path):
        """Check that backups with no databases.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        assert S.check_backups(tmp_path, NOW).state == S.INFO

    def test_libraries(self):
        """Test libraries."""
        all_there = lambda n: object()
        assert S.check_libraries(all_there)[0].state == S.OK
        no_chroma = lambda n: None if n == "chromadb" else object()
        c = S.check_libraries(no_chroma)[0]
        assert c.state == S.INFO and "chromadb" in c.detail
        no_yaml = lambda n: None if n == "yaml" else object()
        assert S.check_libraries(no_yaml)[0].state == S.WARN

    def test_ollama_not_probed(self):
        """Check that ollama not probed."""
        assert S.check_ollama({}, probe=False).state == S.INFO

    def test_ollama_down(self):
        """Test ollama down."""
        with patch("core.status.urllib.request.urlopen", side_effect=OSError("refused")):
            assert S.check_ollama({}, probe=True).state == S.WARN

    def test_ollama_missing_model(self):
        """Test ollama missing model."""
        class R:
            """R."""
            def __enter__(self): 
                """Enter the context.

                Returns:
                    The context object.
                """
                return self
            def __exit__(self, *a): 
                """Leave the context, cleaning up.

                Args:
                    *a: Extra positional arguments, passed through.

                Returns:
                    True to suppress the exception, otherwise False.
                """
                return False
            def read(self): 
                """Stand-in for ``read`` used by this test.

                Returns:
                    The requested value.
                """
                return json.dumps({"models": [{"name": "llama3:8b"}]}).encode()
        with patch("core.status.urllib.request.urlopen", return_value=R()):
            c = S.check_ollama({"ollama": {"model": "mistral"}})
        assert c.state == S.WARN and "ollama pull mistral" in c.fix

    def test_google_token(self, root):
        """Test google token.

        Args:
            root: Root directory to start from.
        """
        assert S.check_google_token(root).state == S.INFO
        p = root / "data" / "google_token.json"
        p.write_text(json.dumps({"refresh_token": "r"}), encoding="utf-8")
        assert S.check_google_token(root).state == S.OK
        p.write_text(json.dumps({"expiry": "2000-01-01T00:00:00Z"}), encoding="utf-8")
        assert S.check_google_token(root).state == S.WARN
        p.write_text("{broken", encoding="utf-8")
        assert S.check_google_token(root).state == S.WARN

    @pytest.mark.parametrize("free,state", [(50 * 1024 ** 3, S.OK), (1 * 1024 ** 3, S.WARN), (10 * 1024 ** 2, S.ERROR)])
    def test_disk(self, root, free, state):
        """Test disk.

        Args:
            root: Root directory to start from.
            free: The free.
            state: Current state.
        """
        assert S.check_disk(root, usage=lambda p: Usage(500 * 1024 ** 3, 0, free)).state == state

    def test_tax_rules(self):
        """Test tax rules."""
        assert S.check_tax_rules(date(2026, 12, 15)).state == S.OK
        assert S.check_tax_rules(date(2027, 3, 1)).state == S.INFO
        assert S.check_tax_rules(date(2027, 4, 1)).state == S.WARN

    def test_nlu_prompt(self, root):
        """Test nlu prompt.

        Args:
            root: Root directory to start from.
        """
        assert S.check_nlu_prompt(root, {"nlu": {"prompt_mode": "retrieval"}}).state == S.OK
        (root / "config" / "nlu_prompt.txt").write_text("x" * (S.LEGACY_PROMPT_WARN_CHARS + 1), encoding="utf-8")
        assert S.check_nlu_prompt(root, {"nlu": {"prompt_mode": "legacy"}}).state == S.WARN
        assert S.check_nlu_prompt(root, {}).state == S.OK
        assert S.check_nlu_prompt(root, {"nlu": {"prompt_mode": "retrieval"}}).state == S.OK

    def test_the_threshold_matches_core_nlu(self):
        """Check that the threshold matches core nlu."""
        try:
            from core.nlu import LEGACY_PROMPT_WARN_CHARS
        except Exception:
            pytest.skip("core.nlu cannot be imported here")
        assert LEGACY_PROMPT_WARN_CHARS == S.LEGACY_PROMPT_WARN_CHARS

    def test_performance(self):
        """Test performance."""
        assert S.check_performance().state == S.INFO
        for _ in range(20):
            METRICS.record("pluto", "x", True, 10)
        assert S.check_performance().state == S.OK


class TestCollect:
    """Tests for collect."""
    def test_every_check_is_present(self, root):
        """Check that every check is present.

        Args:
            root: Root directory to start from.
        """
        names = {c.name for c in S.collect(root, probe_network=False, now=NOW)}
        assert names >= {"config", "databases", "backups", "libraries", "ollama", "google token", "disk",
                         "tax figures", "nlu prompt", "performance", "python", "secrets", "dependencies", "data size"}

    def test_a_crashing_check_becomes_a_warning(self, root):
        """Check that a crashing check becomes a warning.

        Args:
            root: Root directory to start from.
        """
        with patch("core.status.check_disk", side_effect=RuntimeError("boom")):
            c = by_name(S.collect(root, probe_network=False, now=NOW))["disk"]
        assert c.state == S.WARN and "check itself failed" in c.detail

    def test_no_network_never_probes(self, root):
        """Check behaviour with no network never probes.

        Args:
            root: Root directory to start from.
        """
        with patch("core.status.urllib.request.urlopen") as op:
            S.collect(root, probe_network=False, now=NOW)
        op.assert_not_called()

    def test_overall(self):
        """Test overall."""
        assert S.overall([S.Check("a", S.OK, ""), S.Check("b", S.INFO, "")]) == "ok"
        assert S.overall([S.Check("a", S.OK, ""), S.Check("b", S.WARN, "")]) == "degraded"
        assert S.overall([S.Check("a", S.ERROR, ""), S.Check("b", S.WARN, "")]) == "error"
        assert S.overall([]) == "ok"


class TestPublicView:
    """Tests for public view."""
    def test_hides_database_names_paths_and_fixes(self, root):
        """Check that it hides database names paths and fixes.

        Args:
            root: Root directory to start from.
        """
        (root / "data" / "junk.db").write_bytes(b"nope" * 50)
        view = S.public_view(S.collect(root, probe_network=False, deep=True, now=NOW))
        text = json.dumps(view)
        assert "junk.db" not in text and "secret_journal" not in text and str(root) not in text
        assert all(set(c) == {"name", "state", "detail"} for c in view["checks"])
        assert view["status"] == "error"

    def test_spoken_summary(self, root):
        """Test spoken summary.

        Args:
            root: Root directory to start from.
        """
        healthy = [S.Check("a", S.OK, "fine"), S.Check("b", S.INFO, "note")]
        assert S.spoken_summary(healthy).startswith("Everything looks healthy")
        text = S.spoken_summary([S.Check("backups", S.WARN, "no backup has run yet"), S.Check("disk", S.OK, "x")])
        assert text.startswith("1 thing needs attention") and "backups: no backup has run yet" in text


class TestCli:
    """Tests for cli."""
    def test_text_and_json(self, root, capsys):
        """Test text and json.

        Args:
            root: Root directory to start from.
            capsys: Pytest fixture capturing stdout and stderr.
        """
        rc = S.main(["--root", str(root), "--no-network"])
        out = capsys.readouterr().out
        assert "Hestia status:" in out and "backups" in out and rc in (0, 1, 2)
        S.main(["--root", str(root), "--no-network", "--json"])
        data = json.loads(capsys.readouterr().out)
        assert {"status", "checks"} <= set(data) and all("fix" in c for c in data["checks"])


class TestMoreChecks:
    """Tests for more checks."""
    def test_python(self):
        """Test python."""
        assert S.check_python((3, 9, 7)).state == S.ERROR and S.check_python((3, 12, 1)).state == S.OK

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions")
    def test_secrets_permissions(self, root):
        """Test secrets permissions.

        Args:
            root: Root directory to start from.
        """
        assert S.check_secrets(root).state == S.INFO
        env = root / ".env"
        env.write_text("KEY=x", encoding="utf-8")
        os.chmod(env, 0o644)
        c = S.check_secrets(root)
        assert c.state == S.WARN and "chmod 600 .env" in c.fix and ".env" not in c.detail
        os.chmod(env, 0o600)
        assert S.check_secrets(root).state == S.OK

    def test_secrets_on_windows_are_not_judged(self, root):
        """Check that secrets on windows are not judged.

        Args:
            root: Root directory to start from.
        """
        (root / ".env").write_text("KEY=x", encoding="utf-8")
        assert S.check_secrets(root, posix=False).state == S.INFO

    def _scripts(self, root):
        """Scripts.

        Args:
            root: Root directory to start from.
        """
        import shutil
        (root / "scripts").mkdir(exist_ok=True)
        shutil.copy(os.path.join(os.path.dirname(__file__), "..", "scripts", "freeze_lock.py"), root / "scripts")
        (root / "requirements.txt").write_text("pytest\n", encoding="utf-8")

    def test_dependencies(self, root):
        """Test dependencies.

        Args:
            root: Root directory to start from.
        """
        self._scripts(root)
        assert S.check_dependencies(root).state == S.INFO                      # no lock yet
        from importlib import metadata
        (root / "requirements.lock").write_text(f"pytest=={metadata.version('pytest')}\n", encoding="utf-8")
        assert S.check_dependencies(root).state == S.OK
        (root / "requirements.lock").write_text("pytest==0.0.1\n", encoding="utf-8")
        assert S.check_dependencies(root).state == S.WARN

    def test_data_size(self, root):
        """Test data size.

        Args:
            root: Root directory to start from.
        """
        c = S.check_data_size(root)
        assert c.state == S.INFO and "data" in c.detail and "MB" in c.detail
