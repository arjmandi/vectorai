"""Convert every proposal into address-only scores. No marks or supervision."""

import csv
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .caraway import BASE, TEST, TRAIN, records
from .caraway_features import addr, pages
from .caraway_scope import restore
from .chervil import FAMILIES, KEEP, LONG, SHORT, original_spans
from .data import RESULTS
from .guten import check
from .tulip import digest


def public(name):
    with (RESULTS / ("chervil_" + name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def path(which, shard):
    check(which in ("val", "eval"))
    return BASE / f"chervil-{which}-{shard}.npz"


def models():
    import lightgbm as lgb

    table = {(r["family"], r["task"]): r for r in public("fit")}
    out = {}
    for family in FAMILIES:
        for name in LONG + SHORT:
            f = BASE / f"chervil-{family}-{name}.txt"
            r = table[family, name]
            check(digest(f) == r["sha"])
            m = lgb.Booster(model_file=str(f), params={"num_threads": 1, "verbosity": -1})
            check(m.num_feature() == int(r["variables"]))
            out[family, name] = m
    check(set(out) == set(table))
    return out


def predict(table, keys, features, cut):
    scores = np.empty((len(features), len(FAMILIES), len(keys)), dtype="f")
    if len(features):
        for j, g in enumerate(FAMILIES):
            width = cut if g == "direct" else features.shape[1]
            x = np.ascontiguousarray(features[:, :width])
            for i, name in enumerate(keys):
                m = table[g, name]
                check(m.num_feature() == width)
                scores[:, j, i] = m.predict(x, num_threads=1)
    check(np.isfinite(scores).all() and (scores >= 0).all() and (scores <= 1).all())
    return scores


@dataclass
class SourceRows:
    j: int
    chosen: np.ndarray
    a: np.ndarray
    b: np.ndarray
    info: dict
    loc: np.ndarray

    @classmethod
    def from_page(cls, p):
        return cls(p.j, p.chosen, p.a, p.b, dict(data=p.info["data"].copy()), p.loc)


def capture(table, block):
    a = []
    b = []
    candidate_features = []
    s = []
    q = []
    row = []
    for page, v in block:
        row.append(page.j)
        n = len(page.chosen)
        if not n:
            check(v is None)
            a.append(0)
            b.append(0)
            continue
        a.append(n)
        b.append(len(v.guesses))
        candidate_features.append(v.longs)
        q.extend(
            [
                int(j),
                int(page.a[j]),
                int(page.b[j]),
                int(page.info["data"][i, 0]),
                int(page.info["data"][i, 1]),
                *page.loc[i],
            ]
            for i, j in enumerate(page.chosen)
        )
        if v.guesses:
            s.append(v.tokens)
    cuts = next((v.ends for p, v in block if v and len(v.guesses)), (0, 0))
    check(
        all(v.ends[0] == cuts[0] and (not v.guesses or v.ends[1] == cuts[1]) for p, v in block if v)
    )
    long_score = predict(
        table,
        LONG,
        np.concatenate(candidate_features) if candidate_features else np.empty((0, 0)),
        cuts[0],
    )
    short_score = predict(table, SHORT, np.concatenate(s) if s else np.empty((0, 0)), cuts[1])
    guesses = [u for page, v in block if v for u in v.guesses]
    units = np.full((len(guesses), 6, 2), -1, "i")
    for j, g in enumerate(guesses):
        units[j, : len(g.part)] = g.part
    phys = np.asarray(q, "d").reshape(-1, 8)
    return dict(
        rows=np.asarray(row, "i"),
        parents=np.cumsum([0, *a], dtype="i"),
        answers=np.cumsum([0, *b], dtype="i"),
        sources=phys[:, :5].astype("i"),
        locations=phys[:, 5:].astype("f"),
        origin=np.array([v.index for v in guesses], "i"),
        unit=units,
        primary=np.array([v.feature[1] == 0 for v in guesses], bool),
        evidence=np.array([[g.raw, g.margin] for g in guesses], "d").reshape(-1, 2),
        pc=long_score,
        ps=short_score,
    )


@dataclass
class Entry:
    shard: str
    j: int
    question: str
    title: str
    w: list
    ids: np.ndarray
    cs: np.ndarray
    bits: np.ndarray
    src: np.ndarray
    prob: np.ndarray
    father: np.ndarray
    unit: tuple
    primary: np.ndarray
    raw: np.ndarray
    pc: np.ndarray
    ps: np.ndarray

    @classmethod
    def load(cls, shard, j, s, bits, d, k):
        w, ids, cs, a, b = addr(s)
        p = slice(*d["parents"][k : k + 2])
        t = slice(*d["answers"][k : k + 2])
        unit = tuple(tuple((int(x), int(y)) for x, y in u if x >= 0) for u in d["unit"][t])
        e = cls(
            shard,
            j,
            s["question"],
            s["title"],
            w,
            ids,
            cs,
            bits,
            d["sources"][p],
            d["locations"][p],
            d["origin"][t],
            unit,
            d["primary"][t],
            d["evidence"][t],
            d["pc"][p],
            d["ps"][t],
        )
        check(d["rows"][k] == j and len(w) == len(bits))
        ix = e.src[:, 0]
        check(np.array_equal(a[ix], e.src[:, 1]) and np.array_equal(b[ix], e.src[:, 2]))
        check(
            len(e.unit) == len(e.father) == len(e.ps) == len(e.raw)
            and len(e.pc) == len(e.src) == len(e.prob)
        )
        check((e.father >= 0).all() and (e.father < len(e.src)).all())
        if len(e.father):
            lo = e.src[e.father, 3]
            hi = e.src[e.father, 4]
            for i, u in enumerate(e.unit):
                check(
                    0 < len(u) <= 6
                    and lo[i] <= u[0][0] < u[-1][1] <= hi[i]
                    and original_spans(ids, u)
                )
            check(len(e.unit) <= (KEEP + 3) * len(e.src))
        return e


def requests(which):
    check(which in ("val", "eval"))
    split = TEST if which == "eval" else TRAIN
    by_name = defaultdict(list)
    for r in public(which + "_scores"):
        by_name[r["shard"]].append(r)
    for original, scope in zip(records("source"), records("scope"), strict=True):
        if original["split"] != split:
            continue
        name = original["shard"]
        check(name == scope["shard"] and len(by_name[name]) == 1)
        f = path(which, name)
        check(digest(f) == by_name[name][0]["sha"])
        with np.load(f) as z:
            d = dict(z)
        seq = restore(scope)
        k = 0
        for j, (s, mode, _) in enumerate(pages(original)):
            if mode != which:
                continue
            yield Entry.load(name, j, s, seq[j], d, k)
            k += 1
        check(k == len(d["rows"]))
