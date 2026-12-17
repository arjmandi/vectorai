"""Reproduce the scores, treatment choice and paired uncertainty from anonymous views."""

import json
import sys
from dataclasses import dataclass

import numpy as np

from src.data import RESULTS
from src.guten import WIDTHS, check, nested
from src.guten_display import DIRECT, FINAL, FORECASTS, MEASURES, QUANTUM, RATES, SIMPLE, TRIALS
from src.guten_subject import lost
from src.velocity_store import check_seals

from .common import write
from .guten_data import COUNTS, catalog
from .guten_show import CHOICE, read
from .reader_replay import compare, records

BASE = ("outcomes", "availability", "changes")
EXTRA = ("contrast", "criteria", "levels", "books")
SEED = 201217
REPS = 10000


@dataclass(frozen=True)
class Evidence:
    methods: tuple
    x: np.ndarray
    gain: np.ndarray
    hits: np.ndarray
    origin: np.ndarray
    needed: np.ndarray
    repeats: np.ndarray
    possible: np.ndarray


def extract(split):
    check(split in ("val", "test"))
    check_seals("GUTEN-GRADE-CODE", "GUTEN-" + split.upper() + "-GRADES", "GUTEN-REPORT-CODE")
    views = read(split)
    paths = catalog(split)
    active = TRIALS if split == "val" else FINAL
    check(len(paths) == len(views) == COUNTS[split])
    x = np.stack([r.starts for r in views.values()])
    gain = np.stack([r.gain for r in views.values()])
    with np.load(CHOICE.parent / f"guten-{split}-hits.npz") as f:
        check(set(f.files) == {"length", "found", "origin", "hits"})
        h = f["hits"]
        origin = f["origin"]
        size = f["length"]
        count = f["found"]
    check(h.shape == x.shape == origin.shape == (len(views), 30, len(active), 3))
    check(h.dtype == origin.dtype == bool and size.shape == count.shape == x.shape[:2])
    check(size.dtype.kind == count.dtype.kind == "i" and (size != 0).all() and (count >= 0).all())
    check(np.array_equal(size == -1, count == 0))
    possible = (size[..., None] > 0) & (size[..., None] <= WIDTHS)
    check((h <= possible[:, :, None, :]).all())
    follow = np.array([not k.startswith("independent_") for k in active])
    for j, (m, v) in enumerate(zip(paths, records("guten_" + split + "_screens"), strict=True)):
        check(
            m["book"] == v["book"]
            and tuple(int(v[k]) for k in ("short", "mid", "long")) == tuple(possible[j].sum(0))
        )
        check(
            int(v["missing"]) == (size[j] < 0).sum() and int(v["multiple"]) == (count[j] > 1).sum()
        )
        check(int(v["widths"]) == h[j].size and int(v["questions"]) == h.shape[1])
        consistent = nested(x[j], int(m["words"]))
        check(consistent[:, follow].all())
        check((np.diff(h[j][consistent].astype(int), axis=-1) >= 0).all())
        check((np.diff(origin[j][consistent].astype(int), axis=-1) >= 0).all())
    return Evidence(active, x, gain, h, origin, size, count, possible)


def selection(methods, hits):
    counts = hits.sum((0, 1, 3))

    def pick(group):
        return max(group, key=lambda k: int(counts[methods.index(k)]))

    return dict(plan=pick(FORECASTS), direct=pick(DIRECT))


def consistent(name):
    return not name.startswith("independent_")


def outcomes(e, pair):
    count = lost(e.x)
    n = e.hits.shape[0] * e.hits.shape[1]
    expected = e.gain.mean((0, 1, 3)) / QUANTUM
    all_credit = e.hits.sum((0, 1))
    by_origin = e.origin.mean((0, 1))
    rows = []
    for i, k in enumerate(e.methods):
        q = all_credit[i]
        g = by_origin[i]
        missing = count[:, :, i]
        rows.append(
            dict(
                method=k,
                n=n,
                primary=int(k == pair["plan"]),
                competitor=int(k == pair["direct"]),
                nested=int(consistent(k)),
                short=q[0],
                mid=q[1],
                long=q[2],
                hits=q.sum(),
                at48=q[0] / n,
                at112=q[1] / n,
                at224=q[2] / n,
                average=q.sum() / (3 * n),
                paper48=g[0],
                paper112=g[1],
                paper224=g[2],
                lost12=int(missing[:, :, 0].sum()),
                lost23=int(missing[:, :, 1].sum()),
                lost_cases=int((missing.sum(2) > 0).sum()),
                credit=-1.0 if k in SIMPLE else expected[i],
            )
        )
    return rows


def availability(e, split):
    items = records("guten_" + split + "_screens")
    n = e.needed.size
    rows = []
    for i, w in enumerate(WIDTHS):
        available = e.possible[:, :, i].sum()
        rows.append(
            dict(
                words=w,
                questions=n,
                missing=int((e.needed < 0).sum()),
                multiple=int((e.repeats > 1).sum()),
                absent=sum(int(t["absent"]) for t in items),
                empty=sum(int(t["empty"]) for t in items),
                annotated=sum(int(t["source"]) for t in items),
                spaces=sum(int(t["normalized"]) for t in items),
                too_long=int((e.needed > w).sum()),
                fits=available,
                ceiling=available / n,
            )
        )
    return rows


def changes(e, pair):
    i = e.methods.index(pair["plan"])
    base = e.hits[:, :, i].astype("i1")
    out = []
    stem = pair["plan"].removeprefix("plan_")
    same = {k + "_" + stem for k in MEASURES} | {"grid4", "grid16"}
    for j, name in enumerate(e.methods):
        other = e.hits[:, :, j].astype("i1")
        delta = base - other
        different = e.x[:, :, i] != e.x[:, :, j]
        disputed = (
            (e.gain[:, :, i].sum(2) - e.gain[:, :, j].sum(2))
            if name in same
            else np.zeros(base.shape[:2])
        )
        out.append(
            dict(
                against=name,
                changed=int(different.any(-1).sum()),
                short=int(different[:, :, 0].sum()),
                mid=int(different[:, :, 1].sum()),
                long=int(different[:, :, 2].sum()),
                wins=int((delta > 0).sum()),
                losses=int((delta < 0).sum()),
                gain=int(delta.sum()),
                case_better=int((delta.sum(2) > 0).sum()),
                case_worse=int((delta.sum(2) < 0).sum()),
                case_ties=int((delta.sum(2) == 0).sum()),
                books_better=int((delta.sum((1, 2)) > 0).sum()),
                books_worse=int((delta.sum((1, 2)) < 0).sum()),
                same_measure=int(name in same),
                numerical_better=int((disputed > 0).sum()) if name in same else -1,
                numerical_worse=int((disputed < 0).sum()) if name in same else -1,
                numerical_gain=disputed.mean() / (QUANTUM * 3) if name in same else -1.0,
            )
        )
    return out


def draw(books):
    return np.random.default_rng(SEED).multinomial(books, np.full(books, 1 / books), REPS)


def contrast(e, pair):
    j = e.methods.index(pair["plan"])
    by_book = e.hits.sum(1)
    delta = by_book[:, j : j + 1] - by_book
    n, m, d = delta.shape
    weights = draw(n)
    bills = np.c_[delta.reshape(n, -1), delta.sum(-1)]
    # Only small integer products. Round after summing and before normalization.
    observed = bills.sum(0)
    scores = weights.astype(float) @ bills.astype(float)
    check(np.array_equal(np.rint(scores), scores))
    lo, hi = np.quantile(scores, [0.025, 0.975], axis=0)
    q = e.hits.shape[1]
    for i, k in enumerate(e.methods):
        r = dict(method=pair["plan"], against=k)
        for t, w in enumerate((*WIDTHS, "mean")):
            p = d * i + t if t < d else d * m + i
            scale = n * q * (1 if t < d else d)
            r.update(
                {
                    "delta" + str(w): observed[p] / scale,
                    "lo" + str(w): lo[p] / scale,
                    "hi" + str(w): hi[p] / scale,
                }
            )
        yield r


def criteria(e, pair, table, trials):
    stats = {r["against"]: r for r in trials}
    base = stats[pair["direct"]]
    ordered = selection(e.methods, e.hits)
    match = "common_" + pair["plan"][len("plan_") :]
    strongest = max(
        (v for v in table if v["method"] != pair["plan"] and v["nested"]), key=lambda x: x["hits"]
    )
    win = all(base["delta" + str(w)] > 0 for w in WIDTHS)
    positive = base["lomean"] > 0
    legal = not lost(e.x[:, :, e.methods.index(pair["plan"])]).any()
    return [
        dict(
            **pair,
            cases=e.needed.size,
            books=len(e.needed),
            draws=REPS,
            seed=SEED,
            equal_focus=match,
            equal_gain=stats[match]["deltamean"],
            best_plan=ordered["plan"],
            best_direct=ordered["direct"],
            best_other=strongest["method"],
            best_other_gap=stats[strongest["method"]]["deltamean"],
            short=base["delta48"],
            mid=base["delta112"],
            long=base["delta224"],
            average=base["deltamean"],
            low=base["lomean"],
            high=base["himean"],
            wins=int(win),
            positive=int(positive),
            retained=int(legal),
            passed=int(win and positive and legal),
        )
    ]


def levels(e, pair):
    base = pair["plan"]
    for first, last in (
        ("grid16", "grid4"),
        ("grid4", base),
        ("grid16", base),
        ("quantile4", "quantile16"),
        ("quantile16", "quantile64"),
        ("quantile64", "quantile256"),
        ("quantile256", "plan_blend_empirical"),
    ):
        i, j = (e.methods.index(k) for k in (first, last))
        delta = e.hits[:, :, j].astype("i1") - e.hits[:, :, i]
        diff = e.x[:, :, i] != e.x[:, :, j]
        numerical = (e.gain[:, :, j] - e.gain[:, :, i]).sum(2)
        if first.startswith("grid"):
            check((numerical >= 0).all())
        yield dict(
            previous=first,
            next=last,
            changed=int(diff.any(2).sum()),
            positions=int(diff.sum()),
            fixed=int((delta > 0).sum()),
            spoiled=int((delta < 0).sum()),
            total=int(delta.sum()),
            average=delta.mean(),
            decrease=int((numerical < 0).sum()),
            increase=int((numerical > 0).sum()),
            same_measure=int(first.startswith("grid")),
            predicted=numerical.mean() / (3 * QUANTUM),
        )


def books(e, pair):
    stem = pair["plan"][len("plan_") :]
    featured = list(
        dict.fromkeys([pair["plan"], pair["direct"], *[k + "_" + stem for k in MEASURES], *RATES])
    )
    for j, m in enumerate(catalog("test")):
        for k in featured:
            i = e.methods.index(k)
            h = e.hits[j, :, i].sum(0)
            yield dict(
                book=m["book"],
                method=k,
                n=len(e.hits[j]),
                words=m["words"],
                short=h[0],
                mid=h[1],
                long=h[2],
                total=int(h.sum()),
                miss=int((e.needed[j] < 0).sum()),
                possible=int(e.possible[j].sum()),
                lost=int(lost(e.x[j, :, i]).sum()),
            )


def report(split, export=False):
    e = extract(split)
    if split == "val":
        pair = selection(e.methods, e.hits)
        if export:
            check(not CHOICE.exists())
            CHOICE.write_text(json.dumps(pair, indent=2) + "\n")
        check(pair == json.loads(CHOICE.read_bytes()))
    else:
        pair = json.loads(CHOICE.read_bytes())
    print(split, pair)
    table = outcomes(e, pair)
    tables = [table, availability(e, split), changes(e, pair)]
    names = BASE
    if split == "test":
        paired = list(contrast(e, pair))
        trial = criteria(e, pair, table, paired)
        print(trial)
        tables.extend((paired, trial, list(levels(e, pair)), list(books(e, pair))))
        names += EXTRA
    for name, t in zip(names, tables, strict=True):
        tag = "guten_" + split + "_" + name
        if export:
            check(not (RESULTS / (tag + ".csv")).exists())
            write(tag, t)
        print(tag, compare(records(tag), t))


if __name__ == "__main__":
    check(len(sys.argv) == 3 and sys.argv[2] in ("verify", "export"))
    report(sys.argv[1], sys.argv[2] == "export")
