"""Reopen the original five search results or one supplied passage with no labels."""

import json
import subprocess
import sys
import time

import numpy as np

from src.guten_audit import CHECKSUMS
from src.scope_pair import ROOT, check, lock, sha
from src.xp_data import (
    FILE,
    INPUT,
    LANG,
    PARTS,
    PINS,
    REV,
    SETTINGS,
    SIZES,
    SLUG,
    SOURCE,
    WHEEL,
    M,
    Request,
    check_asset,
    emit,
    fingerprint,
    key,
    read,
    write_local,
)

TEXT = INPUT / "sections.json"
SPLIT = INPUT / "spans.json"


def download(stage):
    check(stage in ("files", "all", "verify"))
    targets = [(INPUT / LANG, WHEEL, SOURCE + LANG)]
    for name, pin in PINS.items():
        if name != FILE or stage != "files":
            targets.append((M / name, pin, f"https://huggingface.co/{SLUG}/resolve/{REV}/{name}"))
    for dest, pin, url in targets:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            check(stage != "verify", dest)
            part = dest.with_suffix(dest.suffix + ".receiving")
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--silent",
                    "--show-error",
                    "--location",
                    "--proto",
                    "=https",
                    "--retry",
                    "3",
                    "--continue-at",
                    "-",
                    "--output",
                    str(part),
                    url,
                ],
                check=True,
            )
            check_asset(part, pin)
            part.replace(dest)
        check_asset(dest, pin)
        print(dest.name, pin[0], "verified", flush=True)


def books(split):
    from src.mimosa import path
    from src.sumac_data import table

    from .guten_data import catalog, inputs

    lock("GUTEN-DATA", "MIMOSA-INPUTS")
    hist = {r["book"]: r for r in table("mimosa_inputs")}
    ranked = ROOT / "output" / "guten_ranks.npz"
    check(sha(ranked) == CHECKSUMS["guten_ranks"])
    with np.load(ranked, allow_pickle=False) as z:
        check(z["methods"][-1] == "all")
        ranks = {str(b): rows for b, rows in zip(z["order"], z["ranks"][:, :, -1, :5], strict=True)}
    for meta in catalog(split):
        b = meta["book"]
        check(meta["input"] == hist[b]["identity"] and meta["split"] == hist[b]["split"])
        f = path(b)
        check(sha(f) == hist[b]["sha"])
        with np.load(f, allow_pickle=False) as z:
            check(np.array_equal(z["index"], ranks[b]))
        volume = inputs(meta)
        for q, p in zip(volume.questions, ranks[b], strict=True):
            ids = tuple(map(int, p))
            yield Request(q, tuple(volume.chunks[j] for j in ids), ids, int(b))


def items(part):
    check(part in PARTS)
    kind, split = part.split("_")
    if kind == "books":
        out = list(books("val" if split == "dev" else split))
    else:
        from .lilac_inputs import requests

        out = [Request(row.question, (row.passage,), (0,), -1) for row in requests(split)]
    check(len(out) == SIZES[part])
    return out


def reopen(part):
    rows = items(part)
    meta = next(r for r in read("source") if r["part"] == part)
    check(int(meta["rows"]) == len(rows) and fingerprint(rows) == meta["digest"])
    return rows


def segment_map():
    (meta,) = read("segments")
    check(sha(SPLIT) == meta["sha"])
    with SPLIT.open() as f:
        return json.load(f)


def capture(mode):
    lock(*SETTINGS, "XPROVENCE-INPUT-CODE")
    download("files")
    corpus = {}
    records = []
    for part in PARTS:
        rows = items(part)
        sentences = [s for q in rows for s in q.texts]
        for t in sentences:
            check(corpus.setdefault(key(t), t) == t)
        records.append(
            dict(
                part=part,
                rows=len(rows),
                passages=len(sentences),
                words=sum(len(t.split()) for t in sentences),
                distinct=len(set(sentences)),
                digest=fingerprint(rows),
            )
        )
        print(mode, part, records[-1]["words"], flush=True)
    write_local(TEXT, corpus, mode)
    emit("source", records, mode)
    emit("corpus", [dict(distinct=len(corpus), sha=sha(TEXT))], mode)


def segment(mode):
    lock(*SETTINGS, "XPROVENCE-INPUT-CODE", "XPROVENCE-SOURCE")
    (meta,) = read("corpus")
    check(meta["sha"] == sha(TEXT))
    py = INPUT / "env" / "bin" / "python"
    start = time.perf_counter()
    subprocess.run(
        [str(py), "-I", str(ROOT / "experiments" / "xp_segment.py"), str(INPUT), mode], check=True
    )
    elapsed = time.perf_counter() - start
    with TEXT.open() as f:
        corpus = json.load(f)
    with SPLIT.open() as f:
        spans = json.load(f)
    check(len(corpus) == int(meta["distinct"]) and set(corpus) == set(spans))
    total = 0
    for digest, s in corpus.items():
        check(key(s) == digest)
        last = 0
        for a, b in spans[digest]:
            check(last <= a < b <= len(s) and not s[last:a].strip())
            total += 1
            last = b
        check(not s[last:].strip())
    emit("segments", [dict(unique=len(corpus), units=total, sha=sha(SPLIT))], mode)
    emit("split_time_" + mode, [dict(seconds=elapsed)], "export")


if __name__ == "__main__":
    action, how = sys.argv[1:]
    {"capture": capture, "segment": segment, "download": download}[action](how)
