"""Training-only audit of address feasibility in the authors' December and April releases."""

import io
import zipfile
from collections import Counter

from src.twowiki import HOME, rows, stream

from .common import write
from .fetch import download, sha

URL = "https://www.dropbox.com/s/7ep3h8unu2njfxv/data_ids.zip?dl=1"
DIGEST = "664013d34f169ed5223aedde0c8f013ac6be9568426966319240f722867c5b2d"


def original():
    path = download(URL, HOME / "dec.zip")
    if sha(path) != DIGEST:
        raise ValueError("Check December release")
    with (
        zipfile.ZipFile(path) as z,
        z.open("data_ids/train.json") as raw,
        io.TextIOWrapper(raw, "utf8") as f,
    ):
        yield from stream(f)


def lookup(row):
    d = {}
    for name, a in row["context"]:
        if name not in d or len(a) > len(d[name]):
            d[name] = a
    return d


def check():
    out = Counter()
    for before, after in zip(original(), rows("train"), strict=True):
        out["all"] += 1
        if before["question"] != after["question"]:
            out["question_changed"] += 1
            continue
        a, b = lookup(before), lookup(after)
        k = set(map(tuple, before["supporting_facts"]))
        ref = set(map(tuple, after["supporting_facts"]))
        out["labels_changed"] += k != ref
        out["old_invalid"] += any(j >= len(a.get(t, ())) or j < 0 for t, j in k)
        out["new_invalid"] += any(j >= len(b.get(t, ())) or j < 0 for t, j in ref)
        out["different_candidates"] += a.keys() != b.keys()
        out["any_different"] += a != b
        out["different_support"] += any(a.get(t) != b.get(t) for t, _ in k)
        for t, j in k:
            out["addresses"] += 1
            old, new = a.get(t, ()), b.get(t, ())
            out["sentence_count_changed"] += len(old) != len(new)
            if j < len(old) and j < len(new):
                out["sentence_text_changed"] += old[j].split() != new[j].split()
            if 0 <= j < len(old) and j >= len(new):
                out["past_end"] += 1
        if out["all"] % 40000 == 0:
            print(out["all"], flush=True)
    write("twowiki_versions", [dict(out)])
    print(dict(out))


if __name__ == "__main__":
    check()
