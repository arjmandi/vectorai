"""Download pinned public inputs without scripts. No network during experiments."""

import hashlib
import json
from pathlib import Path

from .fetch import CACHE, download, sha

HOME = CACHE / "argument"
MANIFEST = json.loads(Path(__file__).with_name("argument_sources.json").read_bytes())


def fetch(online=False):
    for group, repo in MANIFEST.items():
        for name, cfg in repo["files"].items():
            path = HOME / group / name
            if online:
                url = f"https://huggingface.co/{repo['path']}/resolve/{repo['revision']}/{name}"
                download(url, path)
            if path.stat().st_size != cfg["n"]:
                raise ValueError(f"Truncated {name}")
            if cfg["sha256"]:
                if sha(path) != cfg["sha256"]:
                    raise ValueError(f"Bad LFS file {name}")
            else:
                body = path.read_bytes()
                if hashlib.sha1(f"blob {len(body)}\0".encode() + body).hexdigest() != cfg["oid"]:
                    raise ValueError(f"Git object mismatch in {name}")
            if online:
                print(group, name, path.stat().st_size, sha(path), flush=True)


if __name__ == "__main__":
    fetch(True)
