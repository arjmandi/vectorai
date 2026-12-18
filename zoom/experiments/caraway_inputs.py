"""Acquire public data one verified shard at a time. Never use answers for splitting."""

import gzip
import hashlib
import sys
import tempfile
from collections import Counter
from pathlib import Path

import orjson

from src.caraway import (
    BASE,
    OLD,
    PREFIX,
    TEST,
    TRAIN,
    encode,
    inputs,
    normalized,
    pack,
    path,
    read,
    records,
    title_group,
)
from src.data import CACHE, RESULTS
from src.guten import check
from src.velocity_store import check_seals

from .common import write
from .fetch import URLS, download, sha

SRC = Path(__file__).with_name("caraway_sources.json")
COLUMNS = [
    "id",
    "document.title",
    "document.tokens.token",
    "document.tokens.is_html",
    "question.text",
    "long_answer_candidates",
    "annotations",
]
OLD_FILE = "NaturalQuestionsShort.jsonl.gz"


def old():
    f = download(URLS[OLD_FILE], CACHE / OLD_FILE)
    check(sha(f) == OLD)
    result = set()
    with gzip.open(f, "rb") as s:
        for line in s:
            for z in orjson.loads(line).get("qas", []):
                result.add(normalized(z["question"]))
    check(len(result) > 0)
    return result


def capture(src, count, digest, folder):
    import pyarrow.parquet as pq

    name = Path(src).name
    shard = name.split("-of-")[0]
    split = shard.split("-")[0]
    local = BASE / name
    f = local if local.exists() else download(PREFIX + src, folder / name)
    check(f.stat().st_size == count and sha(f) == digest)
    reader = pq.ParquetFile(f)
    meta = orjson.loads(reader.schema_arrow.metadata[b"huggingface"])
    check(
        meta["info"]["features"]["annotations"]["feature"]["yes_no_answer"]["names"]
        == ["NO", "YES"]
    )
    x = hashlib.sha256()
    y = hashlib.sha256()
    fields = folder / "source.bin"
    marks = folder / "gold.bin"
    n = tokens = candidates = visible = split_words = blank = 0
    with fields.open("xb") as a, marks.open("xb") as b:
        for batch in reader.iter_batches(batch_size=8, columns=COLUMNS, use_threads=False):
            for raw in batch.to_pylist():
                s, g = pack(raw)
                n += 1
                tokens += len(s["tokens"])
                candidates += len(s["candidates"])
                for word in s["tokens"]:
                    if word is None:
                        continue
                    r = len(word.split())
                    visible += r
                    split_words += int(r > 1)
                    blank += int(r == 0)
                x.update(encode(a, s))
                y.update(encode(b, g))
    check(n == reader.metadata.num_rows)
    for k, new, expected in (("source", fields, x.hexdigest()), ("gold", marks, y.hexdigest())):
        dest = path(shard, k)
        if not dest.exists():
            new.replace(dest)
        check(sum(1 for _ in read(dest, expected)) == n)
    return dict(
        shard=shard,
        split=split,
        n=n,
        tokens=tokens,
        candidates=candidates,
        visible=visible,
        split_tokens=split_words,
        blank=blank,
        bytes=count,
        sha=digest,
        source=x.hexdigest(),
        gold=y.hexdigest(),
    )


def panel(rows):
    past = old()
    columns = {}
    duplicate = Counter()
    for r in rows:
        subjects = []
        for v in inputs(r):
            check(set(v) == {"id", "title", "question", "tokens", "candidates"})
            title = normalized(v["title"])
            q = normalized(v["question"])
            subjects.append((v["id"], title, q, title_group(v["title"])))
            duplicate[v["id"]] += 1
        check(len(subjects) == int(r["n"]))
        columns[r["shard"]] = subjects
    check(max(duplicate.values()) == 1)
    evalrows = [s for r in rows if r["split"] == TEST for s in columns[r["shard"]]]
    check(len(evalrows) == 7830)
    titles = {v[1] for v in evalrows}
    questions = {v[2] for v in evalrows}
    log = Counter()
    data = []
    for r in rows:
        if r["split"] == TEST:
            split = ["eval"] * int(r["n"])
        else:
            check(r["split"] == TRAIN)
            split = [
                "excluded" if t in titles or q in questions else "val" if j == 3 else "fit"
                for _, t, q, j in columns[r["shard"]]
            ]
        test = [z[2] in past for z in columns[r["shard"]]]
        identity = hashlib.sha256(
            orjson.dumps(
                [[z[0], k, b] for z, k, b in zip(columns[r["shard"]], split, test, strict=True)]
            )
        ).hexdigest()
        f = BASE / (r["shard"] + "-selection.json")
        raw = orjson.dumps({"mode": split, "seen": test})
        if not f.exists():
            with f.open("xb") as out:
                out.write(raw)
        check(f.read_bytes() == raw)
        t = Counter(split)
        log.update(t)
        data.append(
            dict(
                shard=r["shard"],
                rows=len(split),
                fit=t["fit"],
                val=t["val"],
                eval=t["eval"],
                excluded=t["excluded"],
                previous=sum(test),
                reference=len(past),
                sha=identity,
            )
        )
    check(log["fit"] > 0 and log["val"] > 0)
    return data, dict(
        n=len(evalrows),
        titles=len(titles),
        questions=len(questions),
        seen=sum(v[2] in past for v in evalrows),
        familiar=len(past),
        fit=log["fit"],
        val=log["val"],
        excluded=log["excluded"],
    )


def run(action):
    check(action in ("export", "verify", "replay"))
    check_seals("CARAWAY-PLAN", "CARAWAY-SOURCE-CODE")
    manifest = orjson.loads(SRC.read_bytes())
    check(len(manifest) == 11)
    if action == "replay":
        check_seals("CARAWAY-SOURCES")
        rows = records("source")
        split = records("split")
        totals = records("panel")[0]
        check(len(rows) == len(split) == len(manifest))
        for r, v, (name, (n, digest)) in zip(rows, split, manifest.items(), strict=True):
            check(str(n) == r["bytes"] and digest == r["sha"])
            check(r["shard"] == v["shard"] == Path(name).name.split("-of-")[0])
            check(int(r["n"]) == sum(int(v[k]) for k in ("fit", "val", "excluded", "eval")))
        check(sum(int(v["eval"]) for v in split) == int(totals["n"]) == 7830)
        check(
            int(totals["seen"])
            == sum(int(v["previous"]) for v in split if v["shard"].startswith(TEST))
        )
        for k in ("fit", "val", "excluded"):
            check(int(totals[k]) == sum(int(t[k]) for t in split))
        print("verified", action, totals)
        return
    BASE.mkdir(exist_ok=True)
    rows = []
    for name, (n, digest) in manifest.items():
        with tempfile.TemporaryDirectory(dir=BASE) as folder:
            r = capture(name, n, digest, Path(folder))
        rows.append(r)
        print(r["shard"], r["n"], r["visible"], flush=True)
    split, totals = panel(rows)
    for tag, a in (("source", rows), ("split", split), ("panel", [totals])):
        if action == "export":
            check(not (RESULTS / ("caraway_" + tag + ".csv")).exists())
            write("caraway_" + tag, a)
        else:
            for r, t in zip(a, records(tag), strict=True):
                check(all(str(v) == t[k] for k, v in r.items()))
    print("verified", action, totals)


if __name__ == "__main__":
    run(sys.argv[1])
