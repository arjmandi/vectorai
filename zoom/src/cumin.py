"""Additional supervised training examples. Never make evaluation inputs here."""

import gzip
import hashlib
import re
from collections import Counter, defaultdict

import numpy as np
import orjson

from .caraway import inputs, normalized, records
from .caraway_reader import MAXQ, SIZE
from .chervil import COST
from .data import CACHE
from .guten import check
from .native import extension
from .tulip import digest

HOME = CACHE / "cumin"
MRQA = HOME / "train.jsonl.gz"
KILT = HOME / "kilt-train.parquet"
FILES = {
    MRQA: (
        "https://s3.us-east-2.amazonaws.com/mrqa/release/v2/train/NaturalQuestionsShort.jsonl.gz",
        116612493,
        "6cdac324664b94b60be3203a077bf361d0bfa68a17af9b71def1186a6958a68c",
    ),
    KILT: (
        "https://huggingface.co/datasets/facebook/kilt_tasks/resolve/0f7881c6bf693742af91a31b4d8f827db2f41233/nq/train-00000-of-00001.parquet",
        13953981,
        "426d8a518a36d425f214cb5ccff2f4036724fd4582391406b7bb6db0070fcd04",
    ),
}
TABLE = HOME / "prepared.npz"
MARKUP = re.compile(r"</?[A-Za-z][^<>]{0,80}>")
WORD = re.compile(r"\S+")


def provenance():
    import pyarrow.parquet as pq

    title = defaultdict(set)
    total = 0
    for part in pq.ParquetFile(KILT).iter_batches(
        batch_size=1024, columns=["input", "output"], use_threads=False
    ):
        for v in part.to_pylist():
            total += 1
            q = normalized(v["input"])
            for item in v["output"]:
                for hit in item["provenance"]:
                    if hit["title"]:
                        title[q].add(normalized(hit["title"]))
    check(total == 87372)
    return {q: next(iter(t)) for q, t in title.items() if len(t) == 1 and q and "" not in t}


def fold(title):
    return int.from_bytes(hashlib.sha256(("cumin#" + title).encode()).digest()[:4], "little") % 32


def contexts():
    with gzip.open(MRQA) as f:
        header = orjson.loads(next(f))["header"]
        check(header == {"dataset": "NaturalQuestionsShort", "split": "train"})
        for line in f:
            raw = orjson.loads(line)
            for item in raw["qas"]:
                yield raw["context"], item


def clean(text):
    return [
        (v.group(), v.start(), v.end())
        for v in WORD.finditer(text)
        if not MARKUP.fullmatch(v.group())
    ]


def training_keys():
    for r in records("source"):
        for s in inputs(r):
            yield normalized(s["title"]), normalized(s["question"])


def select():
    check(all(f.stat().st_size == size and digest(f) == sha for f, (_, size, sha) in FILES.items()))
    titles, questions = map(set, zip(*training_keys(), strict=True))
    coverage = Counter()
    unique = provenance()
    print("mapped", len(titles), len(questions), len(unique), flush=True)
    observed = set()
    ids = []
    for j, (text, item) in enumerate(contexts()):
        q = normalized(item["question"])
        if q in observed:
            coverage["duplicate"] += 1
            continue
        observed.add(q)
        if q in questions:
            coverage["question_overlap"] += 1
            continue
        if q not in unique:
            coverage["no_unique_title"] += 1
            continue
        title = unique[q]
        if title in titles:
            coverage["title_overlap"] += 1
            continue
        terms = clean(text)
        pre = normalized(" ".join(t[0] for t in terms)).encode()[:80]
        if len(pre) < 80:
            coverage["too_short"] += 1
            continue
        ids.append((j, title, pre))
    print("checking", len(ids), flush=True)
    match = extension("cumin").Prefixes([p for j, title, p in ids])
    for r in records("source"):
        for s in inputs(r):
            page = normalized(" ".join(w for w in s["tokens"] if w is not None)).encode()
            match.compare(page)
        print(r["shard"], flush=True)
    chosen = {}
    for (j, t, _p), ok in zip(ids, match.keep(), strict=True):
        if not ok:
            coverage["found_in_article"] += 1
        else:
            chosen[j] = t
    check(coverage.total() + len(chosen) == 104071)
    check(not titles.intersection(chosen.values()))
    return dict(coverage), chosen


def address(text, item, w):
    left = {a: j for j, (_, a, b) in enumerate(w)}
    right = {b: j + 1 for j, (_, a, b) in enumerate(w)}
    possible = []
    for ans in item["detected_answers"]:
        for a, b in ans["char_spans"]:
            if (
                a in left
                and b + 1 in right
                and left[a] < right[b + 1]
                and text[a : b + 1] == ans["text"]
            ):
                possible.append((left[a], right[b + 1]))
    return min(possible, key=lambda v: (v[1] - v[0], v[0]), default=None)


def integrate(text, item, z):
    w = clean(text)
    label = address(text, item, w)
    if label is None:
        return "unaligned", None
    i, j = label
    q = z.t.encode(item["question"], add_special_tokens=False).ids
    prompt = [101, *q[:MAXQ], 102]
    pieces = [z.pieces(t[0]) for t in w]
    size = np.asarray([len(t) for t in pieces], "i")
    if size[i] == 0 or size[j - 1] == 0:
        return "empty", None
    ptr = np.cumsum(np.r_[0, size])
    if ptr[j] - ptr[i] > COST:
        return "long_answer", None
    budget = SIZE - 1 - len(prompt)
    lower = 0
    if ptr[-1] > budget:
        # Keep the complete supervised answer. Balance left and right WordPieces.
        lower = int(ptr.searchsorted(max(0, (int(ptr[i] + ptr[j]) - budget) // 2)))
        if ptr[lower] + budget > ptr[-1]:
            lower = int(ptr.searchsorted(ptr[-1] - budget))
    upper = int(ptr.searchsorted(ptr[lower] + budget, side="right") - 1)
    check(0 <= lower <= i < j <= upper <= len(w))
    tokens = prompt + [v for t in pieces[lower:upper] for v in t] + [102]
    a = len(prompt) + ptr[i] - ptr[lower]
    b = len(prompt) + ptr[j] - ptr[lower] - 1
    check(
        0 < len(tokens) <= SIZE and len(prompt) <= a <= b < len(tokens) - 1 and max(tokens) < 65536
    )
    return "used", (
        tokens,
        [len(prompt), int(a), int(b), int(lower > 0 or upper < len(w)), int(len(q) > MAXQ)],
    )


def prepare(z):
    counts, chosen = select()
    summary = Counter(counts)
    views = []
    tags = []
    titles = [set(), set()]
    n = 0
    for j, (text, item) in enumerate(contexts()):
        if j not in chosen:
            continue
        n += 1
        title = chosen[j]
        kind, read = integrate(text, item, z)
        if read:
            words, t = read
            k = int(fold(title) == 0)
            titles[k].add(title)
            tags.append([*t, k])
            views.append(np.asarray(words, "u2"))
        summary[kind] += 1
    check(n == len(chosen) and summary.total() == 104071 and not titles[0].intersection(titles[1]))
    body = dict(
        ids=np.concatenate(views),
        ptr=np.cumsum([0, *map(len, views)], dtype="i"),
        desc=np.array(tags, "i"),
    )
    return body, summary, [len(t) for t in titles]
