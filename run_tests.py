"""
run_tests.py

Runs Hestia's full test suite (everything under tests/) — a drop-in
stand-in for `python -m pytest` that also guarantees the repo root is on
sys.path, so `import modules.x` / `import core.x` resolve correctly no
matter what directory you happen to invoke this from.

Usage:
    python run_tests.py                    # run everything
    python run_tests.py -v                 # verbose
    python run_tests.py -x                 # stop at first failure
    python run_tests.py tests/test_hermes.py         # just one file
    python run_tests.py -k "confirm or cancel"       # pytest -k expression
    python run_tests.py --lf                # only rerun last failures
    python run_tests.py --coverage          # also report line coverage and compare
                                            # with the last recorded run
    python run_tests.py --cov-fail-under 70 # ...and fail below 70%
    python run_tests.py --coverage --no-record   # report without logging this run
    python run_tests.py --no-log            # don't save the output to logs/

Every run's output is saved to logs/test_run_<timestamp>.log (and copied to
logs/latest_test_run.log).

Any arguments you pass are forwarded straight to pytest, so every normal
pytest flag/expression works exactly as it would with `pytest ...` — this
just removes the need to remember to `cd` into the repo root or use
`python -m` for imports to resolve. The three coverage flags above are the
exception: they're handled here and need `pip install coverage`.
Each --coverage run is appended to tests/coverage_history.csv; commit that file
to keep the trend. See scripts/coverage_history.py.
"""
import logging
import sys
from datetime import datetime
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent
_TESTS_DIR = _REPO_ROOT / "tests"
_LOGS_DIR = _REPO_ROOT / "logs"


def _run_logged() -> int:
    """Re-run this script as a child process and save its output to
    logs/test_run_<timestamp>.log (also copied to logs/latest_test_run.log).

    A child process is used because pytest writes below Python's sys.stdout
    (file-descriptor capture), so replacing sys.stdout in-process captures nothing.

    Returns:
        int: The exit code: 0 when all went well.
    """
    import os
    import subprocess

    _LOGS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = _LOGS_DIR / f"test_run_{stamp}.log"
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    cmd = [sys.executable, str(Path(__file__).resolve()), "--no-log", *sys.argv[1:]]
    code = 1
    with open(path, "w", encoding="utf-8", errors="replace") as fh:
        fh.write(f"# python run_tests.py {' '.join(sys.argv[1:])}\n"
                 f"# started {datetime.now().isoformat(timespec='seconds')}\n\n")
        fh.flush()
        proc = subprocess.Popen(cmd, cwd=str(_REPO_ROOT), env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT)
        try:
            for raw in iter(proc.stdout.readline, b""):
                line = raw.decode("utf-8", errors="replace").replace("\r\n", "\n")
                fh.write(line)
                fh.flush()
                try:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                except UnicodeEncodeError:
                    sys.stdout.write(line.encode("ascii", "replace").decode())
            code = proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
            code = proc.wait()
            fh.write("\n# interrupted\n")
        fh.write(f"\n# exit code {code}\n")
    try:
        (_LOGS_DIR / "latest_test_run.log").write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    except Exception:
        logging.getLogger(__name__).debug("ignored error in _run_logged", exc_info=True)
    print(f"\nTest log saved to {path}")
    return code


def main() -> int:
    """`python -m pytest` gets the repo root on sys.path for free (that's what `-m` does); running this
    file directly needs it done by hand, or `modules.pluto...`/`core.stt` imports inside the test
    files would fail depending on CWD.

    Returns:
        int: The exit code: 0 when all went well.
    """
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))

    try:
        import pytest
    except ImportError:
        print(
            "pytest isn't installed in this environment.\n"
            "Install the test dependencies first, e.g.:\n"
            "    pip install pytest\n"
            "(or whatever subset of requirements.txt your test run needs).",
            file=sys.stderr,
        )
        return 1

    if not _TESTS_DIR.is_dir():
        print(f"No tests/ directory found at {_TESTS_DIR}", file=sys.stderr)
        return 1

    from scripts.coverage_history import run_with_coverage, split_cov_args

    cov_opts, argv = split_cov_args(sys.argv[1:])

    # Any CLI args the user passed (file paths, -k, -v, -x, --lf, ...) take
    # over entirely; with none, default to running the whole tests/ dir.
    args = argv or [str(_TESTS_DIR), "--continue-on-collection-errors"]
    if not cov_opts["coverage"]:
        return pytest.main(args)

    try:
        import coverage
    except ImportError:
        print("--coverage needs the coverage package.\n    pip install coverage", file=sys.stderr)
        return 1
    return run_with_coverage(
        args,
        pytest_main=pytest.main,
        coverage_module=coverage,
        root=str(_REPO_ROOT),
        history_path=str(_TESTS_DIR / "coverage_history.csv"),
        record=cov_opts["record"],
        fail_under=cov_opts["fail_under"],
    )


if __name__ == "__main__":
    if "--no-log" in sys.argv:
        sys.argv.remove("--no-log")
        raise SystemExit(main())
    raise SystemExit(_run_logged())