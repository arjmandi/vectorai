"""Public benchmark and static model, at fixed upstream revisions, verified on download."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from src.data import CACHE

from .fetch import download, sha

HOME = CACHE / "transfer"
MANIFEST = Path(__file__).with_name("transfer_sources.json")
BENCH = (
    "datasets/sentence-transformers/NanoBEIR-en/resolve/beb106fbcfaa599c508c667041bf8c85fd78736b"
)
MODEL = "hotchpotch/bekko-static-embedding-v1/resolve/c18167b8f244c1bc6de21ce9b710bac8a29c4615"


def job(x):
    key, entry = x
    p = download(entry["url"], HOME / key)
    marker = dict(url=entry["url"], n=p.stat().st_size, sha256=sha(p))
    if "sha256" in entry and entry != marker:
        raise ValueError(f"Digest failed for {key}")
    if entry["n"] != marker["n"]:
        raise ValueError(f"Unexpected size of {key}")
    print(key, marker["n"], flush=True)
    return key, marker


def fetch():
    sources = json.loads(MANIFEST.read_bytes())
    with ThreadPoolExecutor(max_workers=4) as executor:
        values = dict(executor.map(job, sources.items()))
    if values != sources:
        if any("sha256" in v for v in sources.values()):
            raise ValueError("Check existing verified manifest")
        MANIFEST.write_text(json.dumps(values, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    fetch()
