"""Question and source isolation for full-page rejection training. No held-out targets."""

import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
import orjson

from .caraway import inputs, normalized, records
from .caraway_reader import MAXQ
from .cumin import FILES, KILT, fold, provenance
from .cumin_train import arrays
from .data import CACHE
from .guten import check
from .tulip import digest

HOME = CACHE / "almond"
SOURCES = Path(__file__).parents[1] / "experiments" / "almond_sources.json"
SKIP = ("blank", "title", "question", "prefix", "mrqa", "reserved", "duplicate", "admitted")
SETS = ("title", "question", "prefix", "mrqa", "reserved", "prompt", "held")
LINK = HOME / "exclusions.json"


def key(value):
    return hashlib.sha256(value.encode() if isinstance(value, str) else value).hexdigest()


def prefix(s):
    # Token boundaries are all separated by non-word characters.
    raw = []
    n = 0
    for word in s["tokens"]:
        if word:
            w = normalized(word)
            raw.append(w)
            n += len(w)
            if n >= 160:
                break
    return "".join(raw)[:160]


def prompts():
    f = arrays()
    p = (set(), set())
    for i, rec in enumerate(f["desc"]):
        a = f["ptr"][i]
        p[rec[5]].add(key(f["ids"][a : a + rec[0]].astype("<u2").tobytes()))
    return p


def prior(mrqa):
    check(KILT.stat().st_size == FILES[KILT][1] and digest(KILT) == FILES[KILT][2])
    reserved = {key(q) for q, t in provenance().items() if fold(t) == 0}
    p, h = prompts()
    before = dict(
        title=set(),
        question=set(),
        prefix=set(),
        mrqa=set(map(key, mrqa)),
        reserved=reserved,
        prompt=p,
        held=h,
    )
    for r in records("source"):
        for s in inputs(r):
            before["title"].add(key(normalized(s["title"])))
            before["question"].add(key(normalized(s["question"])))
            before["prefix"].add(key(prefix(s)))
        print("exclude", r["shard"], flush=True)
    return before


def prompt(s, z):
    return key(
        np.array(
            [101, *z.t.encode(s["question"], add_special_tokens=False).ids[:MAXQ], 102], "<u2"
        ).tobytes()
    )


def admit(s, z, before, seen):
    q, t = normalized(s["question"]), normalized(s["title"])
    p = prefix(s)
    if not q or not t or not p:
        return "blank", None
    a, b = key(q), key(t)
    for field, x in (("title", b), ("question", a), ("prefix", key(p)), ("mrqa", a)):
        if x in before[field]:
            return field, None
    k = prompt(s, z)
    if fold(t) == 0 or a in before["reserved"] or k in before["held"]:
        return "reserved", None
    if a in seen:
        return "duplicate", None
    seen.add(a)
    return "admitted", (a, b, int(key("almond-" + t)[:8], 16) % 8 == 0, k in before["prompt"])


def sources():
    d = orjson.loads(SOURCES.read_bytes())
    check(list(d) == [f"default/train-{j:05d}-of-00287.parquet" for j in range(4, 20)])
    return d


def exclusions():
    d = orjson.loads(LINK.read_bytes())
    check(set(d) == set(SETS) and all(v == sorted(set(v)) for v in d.values()))
    return {k: set(v) for k, v in d.items()}


def reasons(counts):
    check(set(counts) <= set(SKIP))
    return dict(raw=Counter(counts).total(), **{k: counts.get(k, 0) for k in SKIP})
