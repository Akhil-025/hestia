"""Every module intent, answered by a model that puts plain strings, "about 3 days" or null in every JSON field the
prompt asks for, must reply without crashing. This found real crashes in Ares (strategic/contingency/competitive
plans), Dionysus (movie, music and surprise recommendations) and Metis (tone detection)."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_no_module_crashes_on_badly_shaped_llm_json():
    """Check behaviour with no module crashes on badly shaped llm json."""
    r = subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "tests" / "llm_fuzz_harness.py")], cwd=ROOT,
                       capture_output=True, text=True, timeout=900, env={**os.environ, "PYTHONPATH": str(ROOT)}, encoding="utf-8", errors="replace")
    lines = r.stdout.splitlines()
    # Network-only lookups are blocked in tests (conftest); they are reported by the harness but are not crashes.
    real = [l for l in lines if ("RAISED" in l or "LOGGED" in l)
            and not any(k in l for k in ("FreeAPIError", "ConnectionError", "real network access is blocked"))]
    assert lines and lines[-1].startswith("total failing intents"), r.stderr[-2000:]
    assert real == [], "\n".join(real)
