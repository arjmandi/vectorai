"""Replay and independently enforce observation access for the chosen plans."""

import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd

from src.data import RESULTS
from src.radius_buy import LAWS
from src.radius_service import serve

from .common import write
from .radius_prices import Data, Queue, keys
from .radius_select import selected

AUDIT = (
    "admit_core_admission",
    "credit_core_credit",
    "fixed_admission",
    "admit_full_admission",
    "buy_protected",
    "buy_admit_protected",
    "buy_ordinary",
    "full_protected",
    "buy_protected_160",
    "buy_protected_128",
)
EFFECTS = (
    "em",
    "f1",
    "hit",
    "supported",
    "match",
    "eligible",
    "oracle",
    "recoverable",
    "lost_credit",
    "late",
    "hard",
)


def access(book, queue, p, output):
    pick, width, buy, old, _, _, _ = output
    ledger = np.zeros_like(book.c.costs)
    for group in book.groups:
        a = {k: x[group] for k, x in book.calls.a.items()}

        def pay(i, j, w, group=group):
            ix = group[i]
            np.add.at(ledger, (ix, j, w - 1), 1)
            y = book.calls.raw[ix, j, w - 1]
            return y[:, :5], y[:, 6].astype("i")

        y = serve(a, p, book.models, pay)
        np.testing.assert_array_equal(y.second, buy[group])
        np.testing.assert_array_equal(y.incumbent, old[group, 0])
        np.testing.assert_array_equal(y.answer.rank, pick[group, 0])
        np.testing.assert_array_equal(y.answer.paid, width[group, 0])
        np.testing.assert_array_equal(y.opening, queue.offer.w[group])
        fees = ledger[group] * book.c.costs[group]
        np.testing.assert_array_equal(y.answer.tokens, fees.sum((1, 2)))
        assert fees.sum() <= len(group) * p.cap
    assert ledger.max() <= 1
    return dict(name=p.name, n=book.c.n, reads=ledger.sum(), tokens=(ledger * book.c.costs).sum())


def resample(t):
    _, index = np.unique(t.cluster, return_inverse=True)
    m = index.max() + 1
    w = np.vstack([np.ones(m), np.random.default_rng(8149).multinomial(m, np.full(m, 1 / m), 5000)])
    reduce = np.zeros((m, 3))
    np.add.at(reduce, index, np.column_stack([np.ones(len(index)), t.late, t.hard]))
    sizes = (w @ reduce)[:, [0] * (len(EFFECTS) - 2) + [1, 2]]

    def evaluate(a, best_tuple, best_credit):
        z = np.column_stack(
            [
                a,
                best_tuple,
                best_credit,
                best_tuple - a[:, 4],
                best_credit - (a[:, 3] + 0.25 * a[:, 2]) / 1.25,
                a[:, 1] * t.late,
                a[:, 1] * t.hard,
            ]
        )
        aggregate = np.zeros((m, z.shape[1]))
        np.add.at(aggregate, index, z)
        return np.divide(w @ aggregate, sizes, out=np.full_like(sizes, np.nan), where=sizes > 0)

    return evaluate


def pairs(roles, draw):
    all_refs = {
        "admit_core_admission": [
            "fixed_admission",
            "admit_full_admission",
            "w64_admission",
            "w96_admission",
            "w128_admission",
            *[k + "_core_admission" for k in LAWS],
        ],
        "credit_core_credit": ["credit_full_credit", *[k + "_core_credit" for k in LAWS]],
        "buy_protected": [
            "full_protected",
            "buy_ordinary",
            "buy_admit_protected",
            *["buy_" + k + "_protected" for k in LAWS],
        ],
        "buy_admit_protected": ["full_admit_protected", "buy_admit_ordinary"],
        "buy_ordinary": ["full_ordinary"],
        "buy_protected_128": ["full_protected_128"],
        "buy_protected_160": ["full_protected_160"],
    }
    for key, base in all_refs.items():
        others = base + ["eight", "recovery"] + [k for k in roles if k.startswith(key + "_")]
        for alt in dict.fromkeys(others):
            if key == alt:
                continue
            x = draw[roles[key]]
            y = draw[roles.get(alt, alt)]
            diff = x - y
            low, high = np.nanquantile(diff[1:], [0.025, 0.975], axis=0)
            for i, metric in enumerate(EFFECTS):
                yield dict(
                    method=key,
                    reference=alt,
                    metric=metric,
                    estimate=x[0, i],
                    base=y[0, i],
                    change=diff[0, i],
                    low=low[i],
                    high=high[i],
                    valid=np.isfinite(diff[1:, i]).sum(),
                )


def previous(book, split):
    """Previous eligible tuples and oracle credits at their own costs."""
    from .recovery_select import selected as previous_selection

    prior = previous_selection()[0]["need_core_protected"]
    with np.load(RESULTS / f"recovery_choices_{split}.npz") as f:
        p, w, u, mask = f[prior].T
    c = book.c
    q = book.outcomes(c.first[:, None], u[:, None])[:, 0]
    common = q[:, 4].astype(bool)
    credit = (q[:, 3] + 0.25 * q[:, 2]) / 1.25
    buy = np.unpackbits(mask[:, None], axis=1, count=8).astype(bool)
    i, j = np.nonzero(buy)
    common[i[j == book.ref[i]]] = True
    value = book.calls.gold[i, j] * (book.calls.answers[i, j, 4, 1].astype(float) + 0.25) / 1.25
    np.maximum.at(credit, i, value)
    return book.outcomes(p[:, None], w[:, None])[:, 0], common, credit


def evaluate(split):
    book = Data(split)
    roles, chosen = selected()
    opening = keys(book, chosen.values())
    evaluate_draws = resample(book.calls)
    eight = book.base[:, 0]
    draw = {
        "eight": evaluate_draws(
            eight, np.ones(book.c.n), (eight[:, 3] + 0.25 * eight[:, 2]) / 1.25
        ),
        "recovery": evaluate_draws(*previous(book, split)),
    }
    rows = []
    monitor = []
    duplicate = defaultdict(list)
    for label, q in roles.items():
        duplicate[q].append(label)
    compare = {roles[name] for name in AUDIT}
    calls = {}
    drift = []
    start = time.perf_counter()
    for i, (tag, plans) in enumerate(opening.items()):
        queue = Queue(book, np.frombuffer(tag, "i"))
        for p in plans:
            record, observed = queue.compare(p, (p.score,))
            if p.name in compare:
                item = access(book, queue, p, observed)
                if item["reads"] != round(record[0]["calls"] * book.c.n) or item["tokens"] != round(
                    record[0]["tokens"] * book.c.n
                ):
                    raise ValueError("Access accounting")
                monitor.append(item)
            pos, width, buy, old, response, eligible, oracle = observed
            a = response[:, 0, :]
            np.testing.assert_allclose(record[0]["match"], np.mean(a[:, 4]))
            register = evaluate_draws(a, eligible, oracle)
            draw[p.name] = register
            calls[p.name] = np.column_stack([pos, width, queue.offer.w, old, buy]).astype("u1")
            for name in duplicate[p.name]:
                rows.append(
                    dict(
                        role=name,
                        **record[0],
                        n=book.c.n,
                        hard_n=book.calls.hard.sum(),
                        late_n=book.calls.late.sum(),
                        acquired=eligible.sum(),
                        delivered=int(a[:, 4].sum()),
                        gained=(a[:, 1] > eight[:, 1]).sum(),
                        hurt=(a[:, 1] < eight[:, 1]).sum(),
                        lost_credit=register[0, 8],
                    )
                )
        for law, score in queue.prob.items():
            from src.radius_buy import dominance

            drift.append(
                dict(
                    sequence=i,
                    opening=plans[0].opening,
                    cap=plans[0].cap,
                    law=law,
                    **dominance(queue.offer, score),
                )
            )
        print(
            split, i + 1, len(opening), len(rows), round(time.perf_counter() - start, 1), flush=True
        )
    if split == "check":
        raw = pd.read_csv(RESULTS / "radius_screen.csv").set_index("name")
        for r in rows:
            if r["name"] in raw.index:
                z = raw.loc[r["name"]]
                for field in (
                    "match",
                    "oracle",
                    "eligible",
                    "calls",
                    "tokens",
                    "f1",
                    "hit",
                    "late",
                    "hard",
                ):
                    if abs(z[field] - r[field]) > 1.0e-7:
                        raise ValueError("Screen changed")
    if len(rows) != len(roles):
        raise ValueError("Missing comparisons")
    write("radius_" + split, rows)
    write("radius_paired_" + split, list(pairs(roles, draw)))
    write("radius_access_" + split, monitor)
    write("radius_shape_" + split, drift)
    np.savez_compressed(RESULTS / f"radius_choices_{split}.npz", **calls)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job not in ("check", "test", "adv"):
            raise ValueError(job)
        evaluate(job)
