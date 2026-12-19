"""Reference-free numerical views of four frozen readers at identical physical source words."""

from dataclasses import dataclass

import numpy as np

from .almond_read import MODES, checked, key, reopen, restored
from .caraway import TEST, TRAIN
from .caraway_features import TERM
from .caraway_reader import BOUNDARY, captured
from .chervil import BOOL, stream
from .cumin_read import enroll
from .guten import check
from .lupine import Layout, Space
from .mulberry import SIZE, Page
from .velocity_store import check_seals

NAMES = (
    "origin",
    "local",
    "shared",
    "address",
    "pooled",
    "other",
    "reader_spread",
    "crop_max",
    "relative",
    "location",
    "retrieval",
    "copies",
    "subwords",
    "capital",
    "numeric",
    "question",
    "outside",
    "increment",
    "combine",
    "competition",
)
LOCAL = NAMES.index("outside")
COUNT = (
    "intercept",
    "plural",
    "number",
    "and",
    "bool",
    "peak",
    "near",
    "density",
    "strength",
    "ambiguity",
)
COUNT_LOCAL = COUNT.index("strength")
START = np.r_[0.0, -3.0 * np.arange(SIZE)]
assert tuple(NAMES[:4]) == MODES and len(NAMES) == 20 and len(COUNT) == 10


def lock(part):
    check(part in ("fit", "val", "eval"))
    word = "VALIDATION" if part == "eval" else "TRAIN"
    check_seals(
        "LUPINE-PLAN",
        "LUPINE-FIT-PLAN",
        "LUPINE-CORE",
        "LUPINE-INPUTS",
        "MULBERRY-CORE",
        "CARAWAY-READ-" + word,
        "CARAWAY-SCOPES",
        "CARAWAY-SOURCES",
        "CARAWAY-RANKINGS",
        "ALMOND-READ-PLAN",
        "ALMOND-READ-CORE",
        "ALMOND-READ-CODE",
        *["ALMOND-" + mode.upper() + "-READ-" + word for mode in MODES],
    )


def observed(part):
    split = TEST if part == "eval" else TRAIN
    lookup = [{key(a): (a, c) for a, c in checked(split, m)} for m in MODES]
    current = None
    for p in stream(part):
        k = (p.shard, p.j // BOUNDARY)
        if current != k:
            source = captured(lookup[0][k][0])
            readers = []
            for m, bank in zip(MODES, lookup, strict=True):
                a, c = bank[k]
                check(a == lookup[0][k][0])
                readers.append(restored(source, reopen(c, m)))
            current = k
        yield p, [enroll(p, x).info for x in readers]


def bounded(x):
    check(np.isfinite(x).all())
    return np.rint(127 * np.clip(x, -1, 1)).astype("i1")


def projected(p, readers, a):
    # All four views are aligned, including empty slots and zero-length words.
    x = p.info
    valid = x["sizes"] > 0
    repeats = np.diff(x["ptr"])
    slot = np.repeat(np.arange(len(repeats)), repeats)[valid]
    raw = np.arange(len(valid))[valid] - x["ptr"][slot] + x["data"][slot, 0]
    idx = np.argsort(raw, kind="stable")
    pos = raw[idx]
    orig, offset, copies = np.unique(pos, return_index=True, return_counts=True)
    check(np.array_equal(orig, a.position))
    u = np.stack(
        [r["score"][valid].astype(float) - r["null"][slot].astype(float) for r in readers], axis=1
    )
    pool = np.logaddexp.reduceat(u[idx], offset, axis=0) - np.log(copies[:, None, None])
    base = np.clip(pool[:, 1:].mean(1), -14.0, 6.0)
    # Candidate location measurements are out of fold on fitting rows.
    loc = np.clip(p.loc[:, 1], 1e-6, 1 - 1e-6)
    placement = np.maximum.reduceat(loc[slot[idx]], offset)
    retrieval = np.minimum.reduceat(slot[idx], offset)
    maxima = np.full((len(repeats), 2), -20.0)
    np.maximum.at(maxima, slot, u[:, 1:].mean(1))
    top = np.maximum.reduceat(maxima[slot[idx]], offset, axis=0)
    return pool, base, copies, placement, retrieval, top


def cavity(space, base):
    # Divide a marginal by its own signal. Keep one-interval and all-order messages separate.
    prior = space.solve(base, START[None])
    restricted = space.solve(base, START[None], single=True)
    for result in (prior, restricted):
        space.verify(result)
    full = np.log(np.maximum(prior.marginals, 1e-40))
    solo = np.log(np.maximum(restricted.marginals, 1e-40))
    before = solo + restricted.logz[0] - base
    increase = full - solo + prior.logz[0] - restricted.logz[0]
    return full, before, increase, prior


@dataclass
class Sample:
    layout: Layout
    prior: np.ndarray
    x: np.ndarray
    h: np.ndarray

    @classmethod
    def make(cls, p, readers, page):
        a = Layout.make(page)
        n = len(a.position)
        if not n:
            return cls(
                a,
                np.zeros((0, 2)),
                np.empty((0, 2, len(NAMES)), "i1"),
                bounded(np.r_[1.0, np.zeros(len(COUNT) - 1)]),
            )
        pool, base, count, place, rank, top = projected(p, readers, a)
        est = np.where(a.mask, base, -np.inf)
        maximum = np.maximum(-14, est.max(0))
        near = np.maximum(np.exp(est - maximum).sum(0), 1.0)
        words = [p.w[i] for i in a.position]
        q = [w.lower() for w in TERM.findall(p.s["question"])]
        rule = set(q)
        text = np.array(
            [
                (int(w[:1].isupper()), int(any(c.isdigit() for c in w)), int(w.lower() in rule))
                for w in words
            ],
            float,
        )
        full, before, inc, initial = cavity(Space.make([a]), base)
        combine = full[:, ::-1]
        scores = [
            *[pool[:, i] / 8.0 for i in range(len(MODES))],
            base / 6.0,
            base[:, ::-1] / 6.0,
            pool[:, 1:].std(1) / 2.0,
            top / 6.0,
            (base - top) / 8.0,
            (np.log(place) - np.log1p(-place)) / 6.0,
            np.log1p(rank) / 3.0,
            np.log(count) / 2.0,
            np.log(a.costs) / 2.0,
            *text.T,
            before / 8.0,
            inc / 6.0,
            combine / 10.0,
            full / 10.0,
        ]
        x = np.stack(
            [z if z.ndim == 2 else np.broadcast_to(z[:, None], (n, 2)) for z in scores], axis=2
        )
        q_many = bool(
            {"are", "were", "have", "list", "names", "all", "both", "three", "two", "four"} & rule
        )
        q_num = bool({"many", "number", "much", "long", "far", "old", "year", "when"} & rule)
        q_join = bool({"and", "or", "between", "besides", "also"} & rule)
        q_bool = bool(q and q[0] in BOOL)
        h = np.array(
            [
                1.0,
                q_many,
                q_num,
                q_join,
                q_bool,
                maximum.mean() / 6.0,
                np.log(near).mean() / 4.0,
                np.log1p(n) / 8.0,
                initial.logz[0] / 8.0,
                initial.probabilities[0, 2:].sum(),
            ]
        )
        check(x.shape == (n, 2, len(NAMES)) and h.shape == (len(COUNT),))
        return cls(a, base, bounded(x), bounded(h))


def samples(part):
    lock(part)
    for p, readers in observed(part):
        page = Page.from_reader(p)
        yield p, page, Sample.make(p, readers, page)
