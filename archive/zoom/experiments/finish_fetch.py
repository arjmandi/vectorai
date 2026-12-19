"""Fixed public LEAN checkpoint. No executable files are fetched or loaded."""

import hashlib
import json
from pathlib import Path

from .fetch import CACHE, download, sha

HOME = CACHE / "finish/lean-base"
META = json.loads(Path(__file__).with_name("finish_lean.json").read_bytes())


def fetch(online=False):
    for name, cfg in META["files"].items():
        path = HOME / name
        if online:
            url = f"https://huggingface.co/{META['id']}/resolve/{META['revision']}/{name}"
            download(url, path)
        assert path.stat().st_size == cfg["n"]
        if cfg["sha256"]:
            if sha(path) != cfg["sha256"]:
                raise ValueError(f"Hash failure for {name}")
        else:
            body = path.read_bytes()
            if hashlib.sha1(f"blob {len(body)}\0".encode() + body).hexdigest() != cfg["oid"]:
                raise ValueError(f"Git object mismatch for {name}")
        if online:
            print(name, path.stat().st_size, sha(path), flush=True)


if __name__ == "__main__":
    fetch(True)
