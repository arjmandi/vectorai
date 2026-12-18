"""Fidelity to the extra message, legal answer endpoints and first-panel selection."""

from functools import lru_cache

import numpy as np

from .hornbeam import DEPTHS, DIRECT, EARLY, LATE, MENU, PRIMARY, RATES, WIDTH, key
from .hornbeam_record import BEFORE, FULL, controls, geometry
from .pine_score import choose, indicators
from .rowan import check

GROUPS = (("early", EARLY), ("late", LATE))
FAMILIES = (("harmonic", PRIMARY), ("direct", DIRECT))
EXTRA = (
    "winner_change",
    "address_change",
    "teacher_source",
    "teacher_reply",
    "new_hit",
    "lost_hit",
)


def fit(rows):
    by_name = {r["arm"]: r for r in rows}
    check(len(by_name) == len(rows) == len(MENU))
    check(all(r["stage"] == "tune" for r in rows))
    out = []
    for rate in RATES:
        for period, steps in GROUPS:
            for family, options in FAMILIES:
                allowed = [(d, rate, m) for d in steps for m in options]

                def order(k, family=family, options=options):
                    r = by_name[key(*k)]
                    check((int(r["depth"]), float(r["rate"]), r["method"]) == k)
                    name = ("half", "harmonic") if family == "harmonic" else options
                    return (-float(r["f1"]), -float(r["source"]), k[0], name.index(k[2]))

                picked = min(allowed, key=order)
                r = by_name[key(*picked)]
                out.append(
                    dict(
                        period=period,
                        rate=rate,
                        family=family,
                        depth=picked[0],
                        method=picked[2],
                        arm=r["arm"],
                        n=len(allowed),
                        f1=float(r["f1"]),
                        source=float(r["source"]),
                    )
                )
    return out


def changes(a, v, doc, teacher):
    chosen = choose(a, doc)
    source = choose(v, doc)
    full = choose(teacher, doc)
    changed = chosen != source
    correct = chosen % 2 == 0
    before = source % 2 == 0
    check((changed == (correct != before)).all())
    moved = (a[chosen, 1:3] != v[source, 1:3]).any(1)
    match = (a[chosen, 1:3] == teacher[full, 1:3]).all(1)
    return dict(
        winner_change=changed,
        address_change=changed | moved,
        teacher_source=chosen == full,
        teacher_reply=(chosen == full) & match,
        new_hit=correct & ~before,
        lost_hit=~correct & before,
    )


def fidelity(r, store):
    def get(k):
        return float(r[k])

    n = get("skipped")
    live = get("receivers")
    check(n > 0 and live > 0 and int(store["depth"]) == int(r["depth"]))
    check(int(store["bytes"]) == 768 * int(store["positions"]))
    m = r["method"]
    # A pure mask can be implemented with zero stored data. It is still computed
    # and charged in the physical capture. All corrected interventions need it.
    needs = m not in ("masked", "fresh")
    result = dict(
        state_rms=(get("state_error") / (WIDTH * n)) ** 0.5,
        context_rms=(get("context_error") / (WIDTH * live)) ** 0.5,
        skipped=int(n),
        receivers=int(live),
        trimmed=int(r["trimmed"]),
        data_bytes=int(store["bytes"]) * needs,
    )
    for s in ("", "padded_"):
        total = int(r[s + "mac"])
        full = int(r[s + "full"])
        building = int(store[s + "mac"]) * needs
        result.update(
            {
                s + "mac": total,
                s + "full": full,
                s + "build": building,
                s + "reader_ratio": total / full,
                s + "with_build": (total + building) / full,
            }
        )
    return result


def summarize(stage, book, prior, z, work, stores, source, score):
    check(len(work) == len(MENU) and [int(r["depth"]) for r in stores] == list(DEPTHS))
    n = len(z["ask"])
    check(n == 2048 and z["answer"].shape == (len(MENU), n, 6))
    ask = z["ask"]
    doc = z["addr"]
    check(np.array_equal(ask[::2], ask[1::2]))
    check(np.array_equal(doc[::2], source.labels[ask[::2]]) and (doc[1::2] != doc[::2]).all())
    teacher = prior["answer"][BEFORE.index(FULL), 1]
    articles, g = np.unique(book.data.title[:n:2], return_inverse=True)
    check(len(articles) == 48)
    count = np.bincount(g)
    available = {rate: np.zeros(n, bool) for rate in RATES}
    for ix, p, _, routes in geometry(stage, book, prior, DEPTHS[0]):
        for rate, path, _ in routes:
            available[rate][ix] = p.surviving(path.keep, teacher[ix])

    @lru_cache(maxsize=131072)
    def assess(i, a, b):
        words = book.data.passage
        off = words.ptr[doc[i]]
        u, v = words.slots[off + a, 0], words.slots[off + b - 1, 1]
        text = source.docs[doc[i]]
        check(0 <= u < v <= len(text))
        chosen = text[u:v].strip()
        check(chosen)
        return score(chosen, source.refs[ask[i]])

    logs, groups = [], []
    for j, (depth, rate, m) in enumerate(MENU):
        a = z["answer"][j]
        grades = np.array([assess(i, int(t[1]), int(t[2])) for i, t in enumerate(a)])
        marks = indicators(a, teacher, available[rate], doc, grades)
        extra = changes(a, controls(prior, rate), doc, teacher)
        check(tuple(extra) == EXTRA)
        marks.update(extra)
        values = np.stack([np.bincount(g, weights=v) for v in marks.values()], axis=1)
        check((values >= 0).all() and (values <= count[:, None] + 1.0e-9).all())
        arm = key(depth, rate, m)
        check(work[j]["stage"] == stage and work[j]["arm"] == arm)
        costs = fidelity(work[j], stores[DEPTHS.index(depth)])
        head = dict(stage=stage, arm=arm, depth=depth, rate=rate, method=m)
        for k, r in enumerate(values):
            groups.append(
                dict(**head, article=k, n=int(count[k]), **dict(zip(marks, r, strict=True)))
            )
        avg = values.sum(0) / count.sum()
        logs.append(dict(**head, n=int(count.sum()), **dict(zip(marks, avg, strict=True)), **costs))
    return logs, groups
