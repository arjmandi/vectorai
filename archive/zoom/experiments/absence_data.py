"""Stream the original distribution into ten independent small training folds and one known-role panel."""

import hashlib
import io
import re
import sys
import tarfile
from collections import Counter, defaultdict

import zstandard as zstd

from src.absence import HOME, Example, bucket, clean
from src.fact_codec import RELATIONS

from .common import write

URL = "https://nlp.cs.washington.edu/zeroshot/relation_splits.tar.bz2"
FINGERPRINT = "e33d0e367b6e837370da17a2d09d217e0a92f8d180f7abb3fd543a2d1726b2b4"


def lines(path):
    with io.BufferedReader(zstd.open(path, "rb")) as source:
        yield from source


def first(fold, job):
    return HOME / f"open-{fold}-{job}.zst"


def fixed(job):
    return HOME / f"closed-{job}.zst"


def entries(mode, job):
    path = fixed(job) if mode == "closed" else first(int(mode), job)
    for row in lines(path):
        yield Example.parse(row)


def gather():
    archive = HOME / "relation_splits.tar.bz2"
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != FINGERPRINT:
            raise OSError("Unfamiliar public archive")
    report = []
    names = {}
    with tarfile.open(archive, mode="r|bz2") as tar:
        for member in tar:
            if not member.isfile() or not re.fullmatch(
                r"relation_splits/(?:train|dev|test)\.[0-9]", member.name
            ):
                continue
            base = member.name.rsplit("/", 1)[1]
            phase, num = base.split(".")
            idx = int(num)
            if (idx, phase) in names or not 0 <= idx <= 9 or phase not in ("train", "dev", "test"):
                raise OSError("Check archive members")
            g = tar.extractfile(member)
            counts = Counter()
            checks = {}
            files = {}
            groups = ("fit", "check") if phase == "train" else (phase,)
            for job in groups:
                checks[job] = hashlib.sha256()
                files[job] = zstd.open(first(idx, job), "wb")
            need = phase == "train" and idx in (1, 2, 3)
            extra = zstd.open(HOME / f"train.{idx}.zst", "wb") if need else None
            try:
                for raw in g:
                    if extra is not None:
                        extra.write(raw)
                    key = raw.partition(b"\t")[0]
                    counts[key] += 1
                    if phase == "train" and counts[key] > 512:
                        continue
                    target = phase if phase != "train" else "fit" if counts[key] <= 384 else "check"
                    checks[target].update(raw)
                    files[target].write(raw)
            finally:
                for stream in files.values():
                    stream.close()
                if extra is not None:
                    extra.close()
            roles = {"train": 84, "dev": 12, "test": 24}[phase]
            per = {"train": 10000, "dev": 50, "test": 500}[phase]
            if len(counts) != roles or set(counts.values()) != {per}:
                raise ValueError((base, len(counts), counts.most_common(3), min(counts.values())))
            names[idx, phase] = set(counts)
            for job in groups:
                size = {"fit": 384, "check": 128}.get(job, per)
                report.append(
                    dict(
                        fold=idx,
                        role=job,
                        total=roles * size,
                        relations=roles,
                        per_relation=size,
                        sha256=checks[job].hexdigest(),
                    )
                )
            print(idx, phase, len(counts), sum(counts.values()), flush=True)
    for i in range(10):
        if len(set.union(*(names[i, k] for k in ("train", "dev", "test")))) != 120:
            raise OSError("Overlapping roles in a fold")
    report.sort(key=lambda t: (t["fold"], t["role"]))
    write("absence_members", report)


def closed(out):
    # Keep one representative template for the separate question-answering control.
    held = {}
    titles = set()
    sentences = set()
    discrepancies = Counter()
    for i in range(10):
        for raw in lines(first(i, "test")):
            item = Example.parse(raw)
            titles.add(clean(item.title))
            sentences.add(clean(item.text))
            if item.relation not in RELATIONS:
                continue
            prior = held.setdefault(item.coordinate(), raw)
            discrepancies[item.relation] += int(Example.parse(prior).answers != item.answers)
    names = {q for t, s, q in held}
    if len(names) != 25:
        raise ValueError("Check relation mapping")
    chosen = {}
    counts = defaultdict(Counter)
    for source in (1, 2, 3):
        for raw in lines(HOME / f"train.{source}.zst"):
            label = raw.partition(b"\t")[0].decode()
            if label not in names or chosen.setdefault(label, source) != source:
                continue
            item = Example.parse(raw)
            if clean(item.title) in titles or clean(item.text) in sentences:
                counts[label]["excluded"] += 1
                continue
            out[bucket(item.title)].write(raw)
            counts[label][bucket(item.title)] += 1
    for (_, _, label), raw in held.items():
        out["test"].write(raw)
        counts[label]["test"] += 1
    records = [
        dict(
            relation=r,
            source=chosen[r],
            conflicts=discrepancies[r],
            **{k: counts[r][k] for k in ("excluded", "fit", "check", "select", "test")},
        )
        for r in sorted(names)
    ]
    write("absence_fixed", records)
    print(
        "known",
        len(held),
        sum(discrepancies.values()),
        sum(counts[r]["fit"] for r in names),
        flush=True,
    )


def collect(job):
    if job == "open":
        gather()
    elif job == "closed":
        out = {split: zstd.open(fixed(split), "wb") for split in ("fit", "check", "select", "test")}
        try:
            closed(out)
        finally:
            for stream in out.values():
                stream.close()
    else:
        raise ValueError(job)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        collect(job)
