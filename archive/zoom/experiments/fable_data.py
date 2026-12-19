"""Seal the source, independently shuffled requests and answers in separate files."""

import csv
import hashlib
import io
import json
import re
import subprocess
import sys
import unicodedata
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby

from src.data import CACHE, RESULTS
from src.velocity_store import check_seals
from src.voice_encoder import digest

from .common import write

ROOT = CACHE / "fable"
RAW = ROOT / "sources"
PIN = "a24ddc17364666b7c13a425b9970c87368b03417"
URL = "https://codeload.github.com/uci-edu/FairytaleQAData/zip/" + PIN
HASH = "353ec962a911ea9b2a4fbba2fe9fdebe2a92c392ce4be36194f2062f0ac9a998"
COUNTS = {"train": (232, 8548), "val": (23, 1025), "test": (23, 1007)}
SOURCE = RAW / "fairytale.zip"


def check(ok, msg="Inconsistent story"):
    if not ok:
        raise ValueError(msg)


def fetch():
    RAW.mkdir(exist_ok=True, parents=True)
    if not SOURCE.exists():
        part = SOURCE.with_suffix(".part")
        subprocess.run(
            ["curl", "--max-time", "180", "--retry", "2", "-fsSL", URL, "-o", str(part)], check=True
        )
        check(digest(part) == HASH, "Check the upstream archive")
        part.replace(SOURCE)
    check(digest(SOURCE) == HASH)


def same(s):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", s).casefold()))


def key(s):
    return hashlib.sha256(s.encode()).hexdigest()


def files(archive):
    index = {x.casefold(): x for x in archive.namelist()}
    check(len(index) == len(archive.namelist()))

    def read(name):
        k = ("FairytaleQAData-" + PIN + "/" + name).casefold()
        data = archive.read(index[k]).decode("utf-8-sig")
        return list(csv.DictReader(io.StringIO(data, newline="")))

    return read


def sections(rows):
    parts = []
    for i, g in groupby(rows, lambda z: int(z["section"])):
        check(i == len(parts) + 1, "Nonconsecutive section")
        block = [r["text"] for r in g]
        check(all(t.strip() for t in block), "Empty section")
        parts.append("\n\n".join(block))
    check(len(parts) >= 2)
    return parts


def pair(rows, n, train):
    questions, labels = [], []
    for r in sorted(rows, key=lambda a: key(a["question"])):
        q = r["question"]
        refs = [r["answer1"]] if train else [r["answer1"], r["answer4"]]
        ids = sorted(int(j) - 1 for j in r["cor_section"].split(","))
        check(q.strip() and all(t.strip() for t in refs))
        check(
            ids and len(set(ids)) == len(ids) and 0 <= ids[0] <= ids[-1] < n, "Bad source address"
        )
        questions.append(q)
        labels.append(
            dict(
                evidence=ids,
                refs=refs,
                kind=r["attribute1"],
                explicit=r["ex-or-im1"],
                scope=r["local-or-sum"],
            )
        )
    return questions, labels


def seal(path, record):
    data = (
        json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()
    if path.exists():
        check(path.read_bytes() == data, "Conflicting saved edition")
    else:
        path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def splits(entry):
    match = defaultdict(set)
    for sp, story, content in entry:
        for text in content:
            match[key(same(text))].add((sp, story))
    return match


def prepare():
    check_seals("FABLE-PLAN")
    fetch()
    with zipfile.ZipFile(SOURCE) as f:
        read = files(f)
        meta = read("story_meta.csv")
        check(len({m["filename"] for m in meta}) == len(meta) == 278)
        rows = []
        data = [[], [], []]
        for j, m in enumerate(meta):
            sp = m["split"]
            check(sp in COUNTS)

            def table(directory, suffix, sp=sp, m=m):
                return read(
                    "data-by-train-split/"
                    + directory
                    + "/"
                    + sp
                    + "/"
                    + m["filename"]
                    + suffix
                    + ".csv"
                )

            seq = table("section-stories", "-story")
            text = sections(seq)
            q, ref = pair(table("questions", "-questions"), len(text), sp == "train")
            check(len(q) == int(m["questions"]) and len(seq) == int(m["sections"]))
            rec = seal(ROOT / f"{j}.input", dict(sections=text, queries=q))
            grade = seal(ROOT / f"{j}.answers", dict(origin=m["origin"], questions=ref))
            rows.append(
                dict(
                    split=sp,
                    story=j,
                    rows=len(seq),
                    sections=len(text),
                    words=sum(len(t.split()) for t in text),
                    questions=len(q),
                    reads=len(text) * len(q),
                    input=rec,
                    answers=grade,
                )
            )
            for group, items in zip(data, ([" ".join(text)], text, q), strict=True):
                group.append((sp, j, items))
        for sp, (n, nq) in COUNTS.items():
            subset = [r for r in rows if r["split"] == sp]
            check(len(subset) == n and sum(r["questions"] for r in subset) == nq)
        for prefix, entries in zip(("story", "section", "question"), data, strict=True):
            freq = splits(entries)
            for rec, (sp, _j, items) in zip(rows, entries, strict=True):
                keys = [key(same(t)) for t in items]
                rec["repeated_" + prefix] = len(keys) - len(set(keys))
                rec["other_" + prefix] = sum(len(freq[k]) > 1 for k in keys)
                rec["cross_" + prefix] = sum(any(a != sp for a, _ in freq[k]) for k in keys)
        write("fable_data", rows)
        for sp in COUNTS:
            subset = [r for r in rows if r["split"] == sp]
            print(
                sp,
                len(subset),
                {
                    k: sum(r[k] for r in subset)
                    for k in rows[0]
                    if k not in ("split", "story", "input", "answers")
                },
            )


def catalog(split):
    check(split in COUNTS)
    with (RESULTS / "fable_data.csv").open(newline="") as s:
        rows = [r for r in csv.DictReader(s) if r["split"] == split]
    check(len(rows) == COUNTS[split][0])
    return rows


@dataclass(frozen=True)
class RequestSet:
    sections: tuple
    queries: tuple


def sealed(row, kind):
    path = ROOT / f"{int(row['story'])}.{kind}"
    check(digest(path) == row[kind])
    return json.loads(path.read_bytes())


def inputs(row):
    x = sealed(row, "input")
    check(set(x) == {"sections", "queries"})
    check(len(x["sections"]) == int(row["sections"]) and len(x["queries"]) == int(row["questions"]))
    return RequestSet(tuple(x["sections"]), tuple(x["queries"]))


def fitting(row):
    check(row["split"] == "train", "Training only")
    return [t["evidence"] for t in sealed(row, "answers")["questions"]]


if __name__ == "__main__":
    check(len(sys.argv) == 1)
    prepare()
