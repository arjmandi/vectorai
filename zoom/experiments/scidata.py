"""Public multi-granularity benchmark. The writer never receives its targets."""

import collections
import re
import unicodedata

import orjson
import pyarrow.parquet as pq

from src.data import CACHE, key
from src.segmentation import sentences

from .common import write

W = re.compile(r"[a-z0-9]+")


def norm(text):
    return " ".join(unicodedata.normalize("NFKC", text).split())


def ngrams(xs, n):
    return zip(*(xs[k:] for k in range(n)), strict=False)


def contains(body, ref, n=32):
    b = W.findall(body.lower())
    r = W.findall(ref.lower())
    if len(r) < n:
        return False
    # Compare windows by rolling over candidate first words only.
    starts = collections.defaultdict(list)
    for i in range(len(r) - n + 1):
        starts[r[i]].append(i)
    for j, w in enumerate(b):
        if w in starts and any(b[j : j + n] == r[i : i + n] for i in starts[w]):
            return True
    return False


def source(x):
    s = unicodedata.normalize("NFKC", x)
    s = re.sub(r"([a-z])-\s*\n\s*([a-z])", r"\1\2", s)
    intro = re.search(r"(?im)^\s*(?:1\s*\.?\s*)?introduction\s*$", s[:4600])
    if intro:
        s = s[intro.end() :]
    else:
        s = "\n".join(s.splitlines()[3:])
    ref = re.search(
        r"(?im)^(?:\s*\d+[\s.]+)?(?:references|bibliography|acknowledg[e]?ments|impact statement)\s*$",
        s,
    )
    if ref and ref.start() > 2500:
        s = s[: ref.start()]
    return norm(s)


def load(split):
    return orjson.loads((CACHE / f"sci-{split}.json").read_bytes())


def build():
    meta, inventory = [], []
    for idx, year in [(0, 2021), (7, 2025)]:
        path = CACHE / f"sci{idx}.parquet"
        f = pq.ParquetFile(path)
        fields = [
            "id",
            "year",
            "title",
            "tldr",
            "abstract",
            "contributions",
            "contrib_source",
            "full_text",
            "venue",
        ]
        cnt = collections.Counter()
        got = []
        for batch in f.iter_batches(columns=fields, batch_size=32):
            for r in batch.to_pylist():
                if r["year"] != year:
                    continue
                cnt["year_total"] += 1
                if not all(r[k] for k in ["abstract", "contributions", "tldr", "full_text"]):
                    continue
                cnt["all_targets"] += 1
                body = source(r["full_text"])
                if contains(body, norm(r["abstract"])):
                    cnt["copy32"] += 1
                    continue
                s = sentences(body)
                if len(s) < 12:
                    cnt["few"] += 1
                    continue
                got.append(
                    dict(
                        id=r["id"],
                        title=r["title"],
                        source=r["contrib_source"],
                        sentences=[v[0] for v in s],
                        offsets=[v[1] for v in s],
                        targets=[
                            norm(r["tldr"]),
                            norm(" ".join(r["contributions"])),
                            norm(r["abstract"]),
                        ],
                        bodyhash=key(body),
                        words=len(body.split()),
                    )
                )
        got.sort(key=lambda x: key(x["id"]))
        print(year, len(got), cnt, flush=True)
        inventory.append(
            dict(
                year=year,
                eligible=len(got),
                **{s: cnt[s] for s in ["year_total", "all_targets", "copy32", "few"]},
            )
        )
        ranges = (
            [("learn", 0, 330), ("tune", 330, 406), ("audit", 406, 500)]
            if idx == 0
            else [("test", 0, 256), ("reserve", 256, 512)]
        )
        for split, lo, hi in ranges:
            rows = got[lo:hi]
            (CACHE / f"sci-{split}.json").write_bytes(orjson.dumps(rows))
            for r in rows:
                meta.append(
                    dict(
                        split=split,
                        year=year,
                        id=r["id"],
                        source=r["source"],
                        bodyhash=r["bodyhash"],
                        words=r["words"],
                        sentences=len(r["sentences"]),
                    )
                )
    assert len({x["id"] for x in meta}) == len(meta)
    write("sci_inventory", inventory)
    write("sci_ids", meta)


if __name__ == "__main__":
    build()
