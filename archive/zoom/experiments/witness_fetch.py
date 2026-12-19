"""Public held-out MRQA collections. Confirm the release hashes before loading text."""

import hashlib
import json
from pathlib import Path

from src.data import CACHE

from .common import write
from .fetch import download, sha

PRIMARY = ("DROP", "DuoRC.ParaphraseRC", "RACE", "RelationExtraction")
LARGE = ("TriviaQA-web", "SearchQA")
DEV = ("NewsQA", "NaturalQuestionsShort", "TextbookQA")
TASKS = (*PRIMARY, *LARGE)


def run():
    assets = json.loads(Path(__file__).with_name("witness_sources.json").read_bytes())
    assert set(TASKS) == set(assets)
    rows = []
    for job in TASKS:
        item = assets[job]
        p = download(item["url"], CACHE / (job + ".jsonl.gz"))
        with p.open("rb") as f:
            found = hashlib.file_digest(f, "md5").hexdigest()
        assert found == item["md5"], (job, found)
        rows.append(dict(task=job, n=p.stat().st_size, md5=found, sha256=sha(p)))
        print(job, p.stat().st_size, flush=True)
        write("witness_sources", rows)


if __name__ == "__main__":
    run()
