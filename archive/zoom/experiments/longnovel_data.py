"""Checksum-pinned LongNovel data. Only document, candidate and language enter the reader."""

import json
import sys
from pathlib import Path

import orjson

from .fetch import CACHE, download, sha

HOME = CACHE / "longnovel"
VERSION = "f48b00b8ec8b326c44cf13c162fa2d0cc1e4681a"
BASE = "https://huggingface.co/datasets/SII-BDML/LongNovel/resolve/" + VERSION + "/"
FILES = json.loads(Path(__file__).with_name("longnovel_hashes.json").read_bytes())


def fetch(split):
    for name, value in FILES.items():
        if not name.startswith(split + "_"):
            continue
        p = download(BASE + name + "?download=true", HOME / name)
        assert sha(p) == value, name
        print(name, p.stat().st_size, flush=True)


def input_rows(split):
    for name in FILES:
        if not name.startswith(split + "_"):
            continue
        path = HOME / name
        assert sha(path) == FILES[name]
        for j, r in enumerate(orjson.loads(path.read_bytes())):
            language = r["language"].strip("_")
            assert language in ("zh", "en")
            yield name[:-5], j, language, r["article"], r["summary"]


def targets(split):
    for name in FILES:
        if name.startswith(split + "_"):
            for j, r in enumerate(orjson.loads((HOME / name).read_bytes())):
                raw = r["output"]
                z = json.loads(raw) if isinstance(raw, str) else raw
                yield name[:-5], j, z


if __name__ == "__main__":
    for key in sys.argv[1:]:
        fetch(key)
