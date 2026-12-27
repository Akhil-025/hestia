"""Voice libraries are optional: Hestia (and main.py) must import without them, and building a voice component
without them must fail with one clear message (build_io then falls back to typed input)."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BLOCK = "import sys\nfor m in ('sounddevice','webrtcvad','faster_whisper','pyttsx3','vosk','noisereduce'):\n    sys.modules[m] = None\n"


def _run(code: str) -> subprocess.CompletedProcess:
    """Run.

    Args:
        code (str): The code.

    Returns:
        subprocess.CompletedProcess: The result of run.
    """
    return subprocess.run([sys.executable, "-c", BLOCK + code], cwd=ROOT, capture_output=True, text=True, timeout=180, encoding="utf-8", errors="replace")


def test_voice_modules_import_and_explain_what_is_missing():
    """Check that voice modules import and explain what is missing."""
    r = _run(
        "from core import stt, tts, wake_word, barge_in, noise_filter\n"
        "for cls in (stt.HestiaSTT, tts.HestiaTTS, wake_word.WakeWordDetector):\n"
        "    try:\n"
        "        cls()\n"
        "    except RuntimeError as e:\n"
        "        assert 'optional voice libraries' in str(e), e\n"
        "    else:\n"
        "        raise AssertionError(cls)\n"
        "assert noise_filter.NoiseFilter().is_enabled is False\n"
        "print('ok')\n"
    )
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr[-2000:]


def test_main_imports_without_voice_libraries():
    """Check that main imports without voice libraries."""
    r = _run("sys.argv=['main.py']\nimport main\nprint('ok')\n")
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr[-2000:]
