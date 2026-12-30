"""Run from the reviewed repository root. Pass approved paths as arguments."""
import subprocess, sys, zipfile
from io import BytesIO
from pathlib import Path, PurePosixPath

if not sys.argv[1:]:
    raise SystemExit("Pass the reviewed paths to include")
data = subprocess.check_output(["git", "--literal-pathspecs", "archive", "--format=zip",
                                "HEAD", "--", *sys.argv[1:]])
with zipfile.ZipFile(BytesIO(data)) as archive:
    for name in archive.namelist():
        p = PurePosixPath(name.lower())
        if (p.suffix in {".jks", ".keystore", ".pem", ".p12", ".key", ".db", ".sqlite"}
                or p.name.startswith(".env") or p.name in {"laptop_config.yaml", "key.properties"}
                or {"logs", "data", ".git"} & set(p.parts)):
            raise SystemExit(f"Excluded path in archive: {name}")
with Path("reviewed-source.zip").open("xb") as out:
    out.write(data)
