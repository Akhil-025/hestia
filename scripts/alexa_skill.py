#!/usr/bin/env python3
"""Write the file that describes Hestia's skill to Amazon.

    python scripts/alexa_skill.py

makes ``alexa_model.json``. In the Alexa developer console open *Interaction Model > JSON Editor*, drop the file there, save and build.
``docs/DEVICES.md``, Part 10, shows every step.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.alexa import model  # noqa: E402


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Write the model.

    Args:
        argv (Optional[Sequence[str]]): Command-line arguments; those of the program when left out.

    Returns:
        int: The exit code: 0 when all went well.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--name", default="my hestia", help='what you call Hestia towards Alexa, at least two words (default: "my hestia")')
    ap.add_argument("--out", default="alexa_model.json", help="the file to write")
    a = ap.parse_args(argv)
    try:
        data = model(a.name.lower().strip())
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    Path(a.out).write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f'Wrote {a.out} with {len(data["interactionModel"]["languageModel"]["intents"])} intents. You will say: "Alexa, open {a.name}".')
    return 0


if __name__ == "__main__":
    sys.exit(main())
