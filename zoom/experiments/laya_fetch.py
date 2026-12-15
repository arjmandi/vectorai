"""Download verified public evaluation artifacts and mount only these pins in a local cache."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from src.clause_data import CACHE

DIR = CACHE / "laya-net"
PINS = json.loads(Path(__file__).with_name("laya_sources.json").read_bytes())


def prepare(download=False):
    for name, pin in PINS.items():
        dest = DIR / name
        if not dest.is_file() and download:
            dest.parent.mkdir(parents=True, exist_ok=True)
            out = dest.with_name(dest.name + ".partial")
            subprocess.run(
                ["curl", "-fLSs", "--retry", "3", pin["url"], "-o", str(out)], check=True
            )
            verify(out, pin)
            out.replace(dest)
        verify(dest, pin)
    hub = DIR / "hub"
    os.environ["HF_HUB_CACHE"] = str(hub)
    os.environ["HF_HUB_OFFLINE"] = "1"
    base = json.loads((DIR / "reader/evidence_config.json").read_bytes())
    version = base["base_revision"]
    cache = hub / ("models--" + base["base_model_id"].replace("/", "--")) / "snapshots" / version
    cache.parent.mkdir(parents=True, exist_ok=True)
    if not cache.exists():
        cache.symlink_to(DIR / "base", target_is_directory=True)
    if cache.resolve() != (DIR / "base").resolve():
        raise ValueError("Check local model revision")
    return DIR / "reader"


def verify(path, pin):
    with open(path, "rb") as f:
        if (
            path.stat().st_size != pin["bytes"]
            or hashlib.file_digest(f, "sha256").hexdigest() != pin["sha256"]
        ):
            raise ValueError(f"{path} differs from the published release")


if __name__ == "__main__":
    print(prepare("download" in sys.argv))
