"""Version audit by paragraph identity before scoring. A mislabeled title is analyzed separately."""

import json
import sys
import time
from pathlib import Path

from src.data import key
from src.volumes import alignment, normalize

from .common import write
from .fetch import download, sha
from .hop_data import chapter, group, labels, titles
from .volume_data import path, read

HERE = Path(__file__).parent
ORIGINAL = json.loads((HERE / "volume_initial.json").read_bytes())
OTHERS = json.loads((HERE / "volume_alternates.json").read_bytes())


def fetch():
    for run in ORIGINAL + OTHERS:
        for item in run:
            p = path(item)
            if not p.exists():
                download(item["url"], p)
                time.sleep(2.1)
            assert sha(p) == item["sha256"]


def stats(j, versions):
    gold = chapter(j)["docs"]
    q = labels(j)["target"]
    for entry in versions:
        docs, _ = read(0, [entry])
        strict, m = alignment(docs, gold)
        yield dict(
            book=j,
            file=entry[0]["file"],
            paragraphs=len(docs),
            n=len(gold),
            exact=sum(map(bool, strict)),
            aligned=sum(map(bool, m)),
            questions=len(q),
            complete=sum(all(m[k] for k in row) for row in q),
        )


def select():
    assert len(ORIGINAL) == 44 and len(OTHERS) == 6
    result = ORIGINAL.copy()
    all_rows = []
    for j, versions in (
        (35, [ORIGINAL[35], *OTHERS[:2]]),
        (37, [ORIGINAL[37], ORIGINAL[35], *OTHERS[:2]]),
        (38, [ORIGINAL[38], *OTHERS[2:]]),
    ):
        rows = list(stats(j, versions))
        all_rows.extend(rows)
        best = max(range(len(rows)), key=lambda i: (rows[i]["aligned"], rows[i]["exact"]))
        result[j] = versions[best]
        print(j, rows[best])
    # Index 37 is an alternate-title SENSITIVITY ANALYSIS only. Its primary score is missing.
    write("volume_editions", all_rows)
    (HERE / "volume_sources.json").write_text(json.dumps(result, indent=2) + "\n")
    counts = []
    known = {}
    for j in titles("all"):
        words = [key(normalize(s)) for s in chapter(j)["docs"]]
        counts.append(
            dict(
                book=j,
                n=len(words),
                earlier=sum(w in known for w in words),
                other_split=sum(w in known and group(known[w]) != group(j) for w in words),
            )
        )
        for w in words:
            known[w] = j
    write("volume_overlap", counts)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        {"fetch": fetch, "select": select}[job]()
