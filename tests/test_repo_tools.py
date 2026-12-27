# tests/test_repo_tools.py
"""scripts/freeze_lock.py and scripts/setup_repo_hygiene.py: dependency lock and line-ending hygiene tools."""
from __future__ import annotations

import importlib.util
import os
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _load(name):
    """Load.

    Args:
        name: Name to use.

    Returns:
        The requested value.
    """
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


F = _load("freeze_lock")
H = _load("setup_repo_hygiene")


# ------------------------------------------------------------ freeze_lock

class TestParsing:
    """Tests for parsing."""
    def test_requirement_names(self):
        """Check that requirement names."""
        text = "# comment\nfastapi>=0.103\nuvicorn[standard]==0.30  # server\n\n-r other.txt\n--index-url http://x\nSome_Pkg~=1.0\ngit+https://github.com/x/y.git\nnumpy; python_version>'3'\n"
        assert F.parse_requirement_names(text) == ["fastapi", "numpy", "some-pkg", "uvicorn"]

    def test_names_are_normalised(self):
        """Check that it names are normalised."""
        assert F.norm("Foo_Bar.baz") == "foo-bar-baz"

    def test_dependency_name_ignores_extras_only_requirements(self):
        """Check that dependency name ignores extras only requirements."""
        assert F._dep_name("numpy>=1.2") == "numpy"
        assert F._dep_name("torch (>=2); python_version >= '3.9'") == "torch"
        assert F._dep_name("pytest; extra == 'test'") is None
        assert F._dep_name("") is None

    def test_real_requirements_file_parses(self):
        """Check that real requirements file parses."""
        names = F.parse_requirement_names(open(os.path.join(ROOT, "requirements.txt"), encoding="utf-8").read())
        assert len(names) > 30 and "fastapi" in names


class TestClosure:
    """Tests for closure."""
    VERS = {"a": "1.0", "b": "2.0", "c": "3.0", "d": "4.0"}
    REQ = {"a": ["b>=1", "c; python_version>'3'"], "b": ["d", "z; extra == 'speed'"], "c": [], "d": ["a"]}

    def test_walks_transitive_dependencies_and_cycles(self):
        """Check that walks transitive dependencies and cycles."""
        found, missing = F.closure(["a"], self.VERS.get, lambda n: self.REQ.get(n, []))
        assert found == {"a": "1.0", "b": "2.0", "c": "3.0", "d": "4.0"} and missing == []

    def test_extras_are_not_followed(self):
        """Check that extras are not followed."""
        found, _ = F.closure(["b"], lambda n: "9", lambda n: self.REQ.get(n, []))
        assert "z" not in found

    def test_missing_packages_are_reported_not_fatal(self):
        """Check behaviour with missing packages are reported not fatal."""
        found, missing = F.closure(["a", "ghost"], self.VERS.get, lambda n: [])
        assert found == {"a": "1.0"} and missing == ["ghost"]

    def test_render_and_parse_round_trip(self):
        """Check that it render and parse round trip."""
        text = F.render({"a": "1.0", "b": "2.0"}, ["ghost"])
        assert "ghost" in text.splitlines()[2] and F.parse_lock(text) == {"a": "1.0", "b": "2.0"}

    def test_drift(self):
        """Test drift."""
        d = F.drift({"a": "1", "b": "2", "c": "3"}, {"a": "1", "b": "9", "d": "4"})
        assert d == {"changed": ["b: 2 -> 9"], "missing": ["c"], "new": ["d"]}


class TestCommand:
    """Tests for command."""
    def _run(self, tmp_path, args, versions):
        """Run the ``TestCommand``.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
            args: Parsed command-line arguments.
            versions: The versions.

        Returns:
            The result of run.
        """
        req = tmp_path / "requirements.txt"
        if not req.exists():
            req.write_text("a\nb\n", encoding="utf-8")
        lock = tmp_path / "requirements.lock"
        return F.main(["--requirements", str(req), "--lock", str(lock), *args], versions.get, lambda n: []), lock

    def test_write_then_check_clean(self, tmp_path):
        """Check that it write then check clean.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        v = {"a": "1.0", "b": "2.0"}
        rc, lock = self._run(tmp_path, [], v)
        assert rc == 0 and F.parse_lock(lock.read_text(encoding="utf-8")) == v
        assert self._run(tmp_path, ["--check"], v)[0] == 0

    def test_check_detects_an_upgrade(self, tmp_path, capsys):
        """Check that check detects an upgrade.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
            capsys: Pytest fixture capturing stdout and stderr.
        """
        self._run(tmp_path, [], {"a": "1.0", "b": "2.0"})
        rc, _ = self._run(tmp_path, ["--check"], {"a": "1.0", "b": "3.0"})
        assert rc == 1 and "b: 2.0 -> 3.0" in capsys.readouterr().out

    def test_check_detects_a_missing_package(self, tmp_path):
        """Check that check detects a missing package.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        self._run(tmp_path, [], {"a": "1.0", "b": "2.0"})
        assert self._run(tmp_path, ["--check"], {"a": "1.0"})[0] == 1

    def test_a_new_package_alone_is_not_a_failure(self, tmp_path):
        """Check that a new package alone is not a failure.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        self._run(tmp_path, [], {"a": "1.0"})
        assert self._run(tmp_path, ["--check"], {"a": "1.0", "b": "2.0"})[0] == 0

    def test_check_without_a_lock_fails_helpfully(self, tmp_path, capsys):
        """Check that check without a lock fails helpfully.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
            capsys: Pytest fixture capturing stdout and stderr.
        """
        assert self._run(tmp_path, ["--check"], {"a": "1"})[0] == 1
        assert "does not exist" in capsys.readouterr().out

    def test_works_against_the_real_environment(self, tmp_path):
        """Check that it works against the real environment.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        (tmp_path / "requirements.txt").write_text("pytest\nPyYAML\n", encoding="utf-8")
        rc = F.main(["--requirements", str(tmp_path / "requirements.txt"), "--lock", str(tmp_path / "x.lock")])
        locked = F.parse_lock((tmp_path / "x.lock").read_text(encoding="utf-8"))
        assert rc == 0 and "pytest" in locked and "pyyaml" in locked and "pluggy" in locked


# ------------------------------------------------------------ setup_repo_hygiene

class TestHygiene:
    """Tests for hygiene."""
    def _tree(self, tmp_path):
        """Return the tree.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.

        Returns:
            The tree.
        """
        (tmp_path / "a.py").write_bytes(b"x = 1\r\ny = 2\r\nz = 3\n")                 # mostly CRLF
        (tmp_path / "b.py").write_bytes(b"x = 1\ny = 2\nz = 3\r\n")                   # mostly LF
        (tmp_path / "clean_crlf.py").write_bytes(b"x\r\ny\r\n")
        (tmp_path / "clean_lf.md").write_bytes(b"x\ny\n")
        (tmp_path / "img.png").write_bytes(b"\r\n\n\x00")                              # binary: ignored
        (tmp_path / "static").mkdir(); (tmp_path / "static" / "s.js").write_bytes(b"a\r\nb\n")     # skipped dir
        (tmp_path / "sub").mkdir(); (tmp_path / "sub" / "c.yaml").write_bytes(b"a: 1\r\nb: 2\r\nc: 3\nd: 4\r\n")
        return tmp_path

    def test_count(self):
        """Check that it count."""
        assert H.count_endings(b"a\r\nb\nc\r\n") == (2, 1) and H.count_endings(b"") == (0, 0)

    def test_finds_only_mixed_text_files(self, tmp_path):
        """Check that it finds only mixed text files.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        self._tree(tmp_path)
        found = {str(p.relative_to(tmp_path)) for p, _, _ in H.mixed_files(tmp_path)}
        assert found == {"a.py", "b.py", os.path.join("sub", "c.yaml")}

    def test_normalise_uses_the_majority_ending_and_keeps_content(self, tmp_path):
        """Check that normalise uses the majority ending and keeps content.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        self._tree(tmp_path)
        assert H.normalise(tmp_path / "a.py", 2, 1) == "crlf" and (tmp_path / "a.py").read_bytes() == b"x = 1\r\ny = 2\r\nz = 3\r\n"
        assert H.normalise(tmp_path / "b.py", 1, 2) == "lf" and (tmp_path / "b.py").read_bytes() == b"x = 1\ny = 2\nz = 3\n"

    def test_normalising_twice_changes_nothing(self, tmp_path):
        """Check that normalising twice changes nothing.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        self._tree(tmp_path)
        H.main(["--normalize", "--apply"], tmp_path)
        before = {p.name: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        H.main(["--normalize", "--apply"], tmp_path)
        assert before == {p.name: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        assert H.mixed_files(tmp_path) == []

    def test_dry_run_changes_nothing(self, tmp_path, capsys):
        """Check that dry run changes nothing.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
            capsys: Pytest fixture capturing stdout and stderr.
        """
        self._tree(tmp_path)
        before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        assert H.main(["--normalize"], tmp_path) == 0
        assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        assert "would rewrite a.py to crlf" in capsys.readouterr().out.replace("\\", "/")

    def test_gitattributes_is_created_but_never_overwritten(self, tmp_path, capsys):
        """Check that gitattributes is created but never overwritten.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
            capsys: Pytest fixture capturing stdout and stderr.
        """
        H.main(["--gitattributes"], tmp_path)
        assert "* text=auto" in (tmp_path / ".gitattributes").read_text(encoding="utf-8")
        (tmp_path / ".gitattributes").write_text("# mine\n", encoding="utf-8")
        H.main(["--gitattributes"], tmp_path)
        assert (tmp_path / ".gitattributes").read_text(encoding="utf-8") == "# mine\n"
        assert "already exists" in capsys.readouterr().out

    def test_tally_counts_whole_files_by_ending(self, tmp_path):
        """Check that tally counts whole files by ending.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        self._tree(tmp_path)
        assert H.tally(tmp_path) == {"crlf": 1, "lf": 1, "mixed": 3}           # clean_crlf.py, clean_lf.md, and the three mixed

    def test_report_mode(self, tmp_path, capsys):
        """Check that it report mode.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
            capsys: Pytest fixture capturing stdout and stderr.
        """
        self._tree(tmp_path)
        H.main([], tmp_path)
        out = capsys.readouterr().out
        assert "3 text file(s) mix CRLF and LF" in out and ".gitattributes: missing" in out
