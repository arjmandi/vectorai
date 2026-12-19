"""Additional summary documents disjoint by three literal keys."""

import collections

import orjson
import pyarrow.parquet as pq

from src.data import CACHE, key

from .common import write
from .joint_data import titlekey
from .scidata import contains, load, norm, sentences, source


def build():
    ids = set()
    names = set()
    bodies = set()
    for name in ["learn", "tune", "audit", "reserve", "test", "augment"]:
        for r in load(name):
            ids.add(r["id"])
            names.add(titlekey(r["title"]))
            bodies.add(r["bodyhash"])
    ds = pq.ParquetFile(CACHE / "sci7.parquet")
    recs = []
    for b in ds.iter_batches(
        columns=[
            "id",
            "year",
            "title",
            "full_text",
            "abstract",
            "tldr",
            "contributions",
            "contrib_source",
        ],
        batch_size=32,
    ):
        recs.extend(
            r
            for r in b.to_pylist()
            if r["year"] == 2025
            and all(r[k] for k in ["abstract", "contributions", "tldr", "full_text"])
        )
    out = []
    counts = collections.Counter()
    first = [r["id"] for s in ["test", "reserve"] for r in load(s)]
    for r in sorted(recs, key=lambda x: key(x["id"])):
        if len(out) == 512:
            break
        body = source(r["full_text"])
        if contains(body, norm(r["abstract"])):
            continue
        s = sentences(body)
        if len(s) < 12:
            continue
        if counts["known"] < 512:
            assert first[counts["known"]] == r["id"]
            counts["known"] += 1
            continue
        name = titlekey(r["title"])
        h = key(body)
        if name in names or h in bodies or r["id"] in ids:
            counts["duplicate"] += 1
            continue
        names.add(name)
        ids.add(r["id"])
        bodies.add(h)
        out.append(
            dict(
                id=r["id"],
                title=r["title"],
                source=r["contrib_source"] or "unspecified",
                sentences=[v[0] for v in s],
                offsets=[v[1] for v in s],
                targets=[norm(r["tldr"]), norm(" ".join(r["contributions"])), norm(r["abstract"])],
                bodyhash=h,
                words=len(body.split()),
            )
        )
    assert len(out) == 512
    print("admission panel", len(out), dict(counts))
    (CACHE / "sci-path.json").write_bytes(orjson.dumps(out))
    write(
        "path_inventory",
        [
            dict(
                year=2025,
                id=r["id"],
                source=r["source"],
                bodyhash=r["bodyhash"],
                words=r["words"],
                sentences=len(r["sentences"]),
            )
            for r in out
        ],
    )
    write(
        "path_counts",
        [dict(known=counts["known"], duplicates=counts["duplicate"], selected=len(out))],
    )


if __name__ == "__main__":
    build()
