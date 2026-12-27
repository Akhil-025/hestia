#!/usr/bin/env python3
"""
scripts/devices.py

Connect or remove devices without the web page, for a computer without a screen.

    python scripts/devices.py add                  a code for a phone, tablet or computer
    python scripts/devices.py add --for companion  a code for the companion program
    python scripts/devices.py tv K7QP-3MXA         let the TV that shows this code join
    python scripts/devices.py list
    python scripts/devices.py remove "Old phone"
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv: list[str] | None = None) -> int:
    """The command line.

    Args:
        argv (list[str] | None): Arguments. Optional.

    Returns:
        int: The exit status.
    """
    import yaml

    from core.devices import DeviceHub, shown_code
    p = argparse.ArgumentParser(description="Connect or remove devices.")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    a.add_argument("--for", dest="scope", choices=["browser", "companion", "automation"], default="browser")
    t = sub.add_parser("tv")
    t.add_argument("code")
    t.add_argument("--name", default="TV")
    sub.add_parser("list")
    sub.add_parser("remove").add_argument("name")
    p.add_argument("--config", default=str(ROOT / "config/laptop_config.yaml"))
    x = p.parse_args(argv)
    try:
        cfg = (yaml.safe_load(Path(x.config).read_text(encoding="utf-8")) or {}).get("devices") or {}
    except OSError:
        cfg = {}
    folder = Path(str(cfg.get("data_dir") or "data/devices"))
    hub = DeviceHub(str(folder if folder.is_absolute() else ROOT / folder), cfg)
    if x.cmd == "add":
        code = shown_code(hub.new_code({"browser": "owner", "companion": "sync", "automation": "ask"}[x.scope]))
        print(f"{code}\nWorks once, for ten minutes. " + ("Type it on the new device at /join." if x.scope == "browser" else "On the other computer: python hestia_companion.py join ADDRESS " + code if x.scope == "companion" else "It may ask questions and hand in data."))
    elif x.cmd == "tv":
        if not hub.approve_screen(x.code, x.name):
            print("No TV is showing that code.", file=sys.stderr)
            return 1
        print("The TV is connected.")
    elif x.cmd == "list":
        for d in hub.devices():
            print(f"{d.name}  ({d.kind}, {d.scope})  last seen {time.strftime('%Y-%m-%d %H:%M', time.localtime(d.seen))}")
    else:
        hit = [d for d in hub.devices() if d.name.lower() == x.name.lower()]
        if not hit:
            print("No device has that name.", file=sys.stderr)
            return 1
        hub.remove(hit[0].id)
        print(f"{hit[0].name} is removed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
