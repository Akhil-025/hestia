""": the secret scanner as a gate (exit code, baseline, path mode)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import audit_secrets as A  # noqa: E402

# Built from pieces so this file itself never looks like a committed key.
FAKE_AWS = "AK" + "IA" + "ABCDEFGHIJKLMNOP"


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """Provide repo for the tests.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
        monkeypatch: Pytest fixture for patching attributes and environment variables.

    Returns:
        The repo.
    """
    monkeypatch.chdir(tmp_path)
    (tmp_path / "core").mkdir()
    (tmp_path / "tests").mkdir()
    return tmp_path


def run(args, capsys):
    """Run.

    Args:
        args: Parsed command-line arguments.
        capsys: Pytest fixture capturing stdout and stderr.

    Returns:
        The result of run.
    """
    code = A.main(list(args) + ["--no-report"])
    return code, capsys.readouterr()


def test_default_mode_reports_but_exits_zero(repo, capsys):
    """Check that default mode reports but exits zero.

    Args:
        repo: The repo.
        capsys: Pytest fixture capturing stdout and stderr.
    """
    (repo / "core" / "a.py").write_text(f'KEY = "{FAKE_AWS}"\n', encoding="utf-8")
    code, out = run([], capsys)
    assert code == 0 and "AWS Access Key" in out.out


def test_fail_on_high_exits_one_and_lists_only_blocking(repo, capsys):
    """Check that it fail on high exits one and lists only blocking.

    Args:
        repo: The repo.
        capsys: Pytest fixture capturing stdout and stderr.
    """
    (repo / "core" / "a.py").write_text(f'KEY = "{FAKE_AWS}"\nuser_token = "abcdefgh"\n', encoding="utf-8")
    code, out = run(["--fail-on", "high"], capsys)
    assert code == 1
    assert "AWS Access Key" in out.out and "Hardcoded Secret" not in out.out
    assert "FAILED" in out.err


def test_clean_repo_passes_gate(repo, capsys):
    """Check that clean repo passes gate.

    Args:
        repo: The repo.
        capsys: Pytest fixture capturing stdout and stderr.
    """
    (repo / "core" / "a.py").write_text("x = 1\n", encoding="utf-8")
    code, out = run(["--fail-on", "low"], capsys)
    assert code == 0 and "No secrets found" in out.out


def test_medium_is_gated_only_when_asked(repo, capsys):
    """Check that medium is gated only when asked.

    Args:
        repo: The repo.
        capsys: Pytest fixture capturing stdout and stderr.
    """
    (repo / "core" / "a.py").write_text('db_password="hunter2hunter2"\n', encoding="utf-8")
    assert run(["--fail-on", "high"], capsys)[0] == 0
    assert run(["--fail-on", "medium"], capsys)[0] == 1


def test_inline_ignore_marker_skips_the_line(repo, capsys):
    """Check that inline ignore marker skips the line.

    Args:
        repo: The repo.
        capsys: Pytest fixture capturing stdout and stderr.
    """
    (repo / "core" / "a.py").write_text(f'KEY = "{FAKE_AWS}"  # audit: ignore\n', encoding="utf-8")
    assert run(["--fail-on", "high"], capsys)[0] == 0


def test_baseline_accepts_reviewed_findings_but_not_new_ones(repo, capsys):
    """Check that baseline accepts reviewed findings but not new ones.

    Args:
        repo: The repo.
        capsys: Pytest fixture capturing stdout and stderr.
    """
    f = repo / "core" / "a.py"
    f.write_text(f'KEY = "{FAKE_AWS}"\n', encoding="utf-8")
    assert run(["--write-baseline"], capsys)[0] == 0
    data = json.loads((repo / A.DEFAULT_BASELINE).read_text(encoding="utf-8"))
    assert len(data["accepted"]) == 1 and "preview" not in json.dumps(data)
    assert run(["--fail-on", "high"], capsys)[0] == 0
    # moving the line does not un-accept it (fingerprint ignores line numbers)
    f.write_text(f'# comment\n\nKEY = "{FAKE_AWS}"\n', encoding="utf-8")
    assert run(["--fail-on", "high"], capsys)[0] == 0
    # a different secret is new
    f.write_text(f'KEY = "{FAKE_AWS}"\nOTHER = "AK' + 'IA' + 'ZZZZZZZZZZZZZZZZ"\n', encoding="utf-8")
    assert run(["--fail-on", "high"], capsys)[0] == 1


def test_paths_mode_scans_only_given_files_in_scope(repo, capsys):
    """Check that paths mode scans only given files in scope.

    Args:
        repo: The repo.
        capsys: Pytest fixture capturing stdout and stderr.
    """
    (repo / "core" / "bad.py").write_text(f'KEY = "{FAKE_AWS}"\n', encoding="utf-8")
    (repo / "core" / "ok.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "tests" / "fake.py").write_text(f'KEY = "{FAKE_AWS}"\n', encoding="utf-8")
    assert run(["--fail-on", "high", "core/ok.py"], capsys)[0] == 0
    assert run(["--fail-on", "high", "core/bad.py"], capsys)[0] == 1
    # tests/ is outside the scan scope in both modes, so pre-commit and CI agree
    assert run(["--fail-on", "high", "tests/fake.py"], capsys)[0] == 0
    assert run(["--fail-on", "high"], capsys)[0] == 1  # core/bad.py found repo-wide


def test_corrupt_baseline_is_ignored_not_fatal(repo, capsys):
    """Check that corrupt baseline is ignored not fatal.

    Args:
        repo: The repo.
        capsys: Pytest fixture capturing stdout and stderr.
    """
    (repo / A.DEFAULT_BASELINE).write_text("{not json", encoding="utf-8")
    (repo / "core" / "a.py").write_text(f'KEY = "{FAKE_AWS}"\n', encoding="utf-8")
    assert run(["--fail-on", "high"], capsys)[0] == 1


def test_the_shipped_repo_passes_its_own_gate(monkeypatch, capsys):
    """Check that the shipped repo passes its own gate.

    Args:
        monkeypatch: Pytest fixture for patching attributes and environment variables.
        capsys: Pytest fixture capturing stdout and stderr.
    """
    monkeypatch.chdir(ROOT)
    assert A.main(["--fail-on", "high", "--no-report"]) == 0


def test_precommit_and_ci_run_the_gate():
    """Check that precommit and ci run the gate."""
    if not (ROOT / ".pre-commit-config.yaml").exists() or not (ROOT / ".github" / "workflows" / "ci.yml").exists():
        import pytest
        pytest.skip("pre-commit / CI config not present in this checkout (they are dot-files and may be left out of an archive)")
    pc = (ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "audit_secrets.py --fail-on high" in pc
    assert "audit_secrets.py --fail-on high" in ci
