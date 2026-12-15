"""Verify the disjoint forum benchmark. Only public text, IDs and relevance tables."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from src.data import CACHE

from .fetch import download, sha

HOME = CACHE / "forum"
META = Path(__file__).with_name("forum_sources.json")
NAMES = (
    "android",
    "english",
    "gaming",
    "gis",
    "mathematica",
    "physics",
    "programmers",
    "stats",
    "tex",
    "unix",
    "webmasters",
    "wordpress",
)


def job(pair):
    key, record = pair
    p = download(record["url"], HOME / key)
    marker = dict(url=record["url"], n=p.stat().st_size, sha256=sha(p))
    if marker["n"] != record["n"]:
        raise ValueError(f"Incorrect size for {key}")
    digest = record.get("sha256") or record.get("lfs")
    if digest and digest != marker["sha256"]:
        raise ValueError(f"Wrong checksum for {key}")
    print(key, marker["n"], flush=True)
    return key, marker


def run():
    initial = META if META.exists() else CACHE / "cqa_initial.json"
    sources = json.loads(initial.read_bytes())
    assert set(sources) == {
        t + "/" + p for t in NAMES for p in ("corpus.jsonl", "queries.jsonl", "qrels/test.tsv")
    }
    with ThreadPoolExecutor(max_workers=4) as pool:
        verified = dict(pool.map(job, sources.items()))
    if META.exists():
        assert verified == sources
    else:
        META.write_text(json.dumps(verified, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    run()
