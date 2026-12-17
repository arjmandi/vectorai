"""Independent word and price checks plus book-paired resampling. No source text."""

import sys
from itertools import product

import numpy as np

from src.bind import check, earned, merged
from src.bind_views import BUDGETS, CONTROL, FEES, MAIN, POLICIES, lost
from src.data import OUT
from src.guten_windows import QUANTUM
from src.velocity_store import check_seals

from .bind_views import SHAPE, inputs, records, save

SEED = 88144
DRAWS = 10000


def ledger():
    check_seals("BIND-GRADES", "BIND-REPORT-CODE", "GUTEN-TEST-VIEWS", "GUTEN-TEST-GRADES")
    books, idx, v = inputs()
    d = records()
    check(np.array_equal(books, d["books"]))
    with np.load(OUT / "bind-grades.npz") as f:
        hits = f["hits"]
    check(hits.dtype == bool and hits.shape == SHAPE)
    with np.load(OUT / "guten-test-views.npz") as f:
        j = f["methods"].tolist().index("plan_mix_wide")
        starts = f["starts"][:, :, j]
        check(np.array_equal(books[:, 0], f["books"]))
        check(np.array_equal(d["gain"][:, :, 0, 0], f["gain"][:, :, j]))
    with np.load(OUT / "guten-test-hits.npz") as f:
        check(np.array_equal(f["hits"][:, :, j], hits[:, :, 0, 0]))
    best = d["gain"][:, :, :, POLICIES.index("independent")]
    check((d["gain"] <= best[:, :, :, None]).all() and (best <= d["ceiling"]).all())
    p = 0
    data = d["coords"].tolist()
    words = np.zeros_like(d["gain"])
    removed = np.zeros_like(words)
    for i, (_, n) in enumerate(books.tolist()):
        for q in range(30):
            k = i * 30 + q
            z = v[idx[k] : idx[k + 1]].astype("i8")
            for a, h in enumerate(FEES):
                for b, name in enumerate(POLICIES):
                    prior = []
                    for c, budget in enumerate(BUDGETS):
                        key = i, q, a, b, c
                        count = int(d["pieces"][key])
                        rows = [(lft, rgt) for lft, rgt in data[p : p + count]]
                        p += count
                        check(
                            merged(rows) == rows and all(0 <= lft < rgt <= n for lft, rgt in rows)
                        )
                        total = sum(stop - start for start, stop in rows)
                        check(total + h * count <= budget)
                        check(earned(rows, z[:, :2], z[:, 2]) == d["gain"][key])
                        if name == CONTROL and h == 0:
                            start = int(starts[i, q, c])
                            check(rows == [(start, start + budget)])
                        words[key] = total
                        removed[key] = lost(prior, rows)
                        if name != "independent":
                            check(
                                removed[key] == 0
                                and (not hits[key[:-1] + (max(c - 1, 0),)] or hits[key])
                            )
                        prior = rows
    check(p == len(data))
    return dict(**d, hits=hits, words=words, removed=removed)


def slices(d, h, k):
    where = np.s_[:, :, FEES.index(h), POLICIES.index(k)]

    def take(name):
        return d[name][where]

    runs = take("pieces").astype("i8")
    words = take("words")
    gain = take("gain")
    maxim = d["gain"][:, :, FEES.index(h), POLICIES.index("independent")]
    bound = d["ceiling"][:, :, FEES.index(h)]
    return dict(
        hits=take("hits"),
        words=words,
        runs=runs,
        cost=words + h * runs,
        loss=take("removed"),
        empty=(runs == 0),
        multi=(runs > 1),
        credit=gain,
        max_credit=maxim,
        ceiling=bound,
        optimal=(gain == maxim),
        certified=(gain == bound),
    )


def aggregate(data):
    x = data["hits"]
    rows = []
    for i, limit in enumerate((*BUDGETS, 0)):
        v = {k: (r[:, :, i] if limit else r) for k, r in data.items()}
        count = v["hits"].size
        n = len(x) * x.shape[1]
        scale = count * QUANTUM
        spent = int(v["cost"].sum())
        rows.append(
            dict(
                width=limit,
                displays=count,
                success=int(v["hits"].sum()),
                mean=v["hits"].mean(),
                words=int(v["words"].sum()),
                paid=spent,
                slack=(limit or sum(BUDGETS)) * n - spent,
                runs=int(v["runs"].sum()),
                max_runs=int(v["runs"].max()),
                multi=int(v["multi"].sum()),
                empty=int(v["empty"].sum()),
                lost=int(v["loss"].sum()),
                drop=int((v["loss"] > 0).sum()),
                predicted=v["credit"].sum() / scale,
                best=v["max_credit"].sum() / scale,
                upper=v["ceiling"].sum() / scale,
                optimal=int(v["optimal"].sum()),
                certified=int(v["certified"].sum()),
            )
        )
    return rows


def intervals(x, y, boot):
    z = x.astype("i8") - y
    by_book = z.sum((1, 2))
    yield_names = {}
    for i, k in enumerate((*BUDGETS, "all")):
        v = z[:, :, i] if i < len(BUDGETS) else z
        sample = boot @ v.reshape(len(z), -1).sum(1) / v.size
        low, high = np.quantile(sample, [0.025, 0.975])
        yield_names.update({f"delta{k}": v.mean(), f"lo{k}": low, f"hi{k}": high})
    return dict(
        wins=int((z == 1).sum()),
        losses=int((z == -1).sum()),
        helped=int((z.sum(2) > 0).sum()),
        hurt=int((z.sum(2) < 0).sum()),
        better_books=int((by_book > 0).sum()),
        worse_books=int((by_book < 0).sum()),
        **yield_names,
    )


def report(d):
    seed = np.random.default_rng(SEED)
    boot = seed.multinomial(60, np.full(60, 1 / 60), size=DRAWS)
    totals, changes, by_book = [], [], []
    for h, k in product(FEES, POLICIES):
        data = slices(d, h, k)
        totals.extend([dict(fee=h, method=k, **r) for r in aggregate(data)])
        for j, (book, _) in enumerate(d["books"].tolist()):
            by_book.append(
                dict(
                    fee=h,
                    method=k,
                    book=book,
                    **{
                        f"at{b}": int(v)
                        for b, v in zip(BUDGETS, data["hits"][j].sum(0), strict=True)
                    },
                    **{key: int(value[j].sum()) for key, value in data.items()},
                )
            )
        for ref in (0, 4, 16):
            if ref != h and (h != 4 or ref != 0 or k != MAIN):
                continue
            for other in POLICIES:
                if ref != h and other != CONTROL:
                    continue
                x = data["hits"]
                y = slices(d, ref, other)["hits"]
                changes.append(
                    dict(fee=h, method=k, reference=ref, against=other, **intervals(x, y, boot))
                )
    pair = next(
        r
        for r in changes
        if (r["fee"], r["method"], r["reference"], r["against"]) == (4, MAIN, 4, CONTROL)
    )
    score = next(r for r in totals if r["fee"] == 4 and r["method"] == MAIN and r["width"] == 0)
    others = [
        r
        for r in totals
        if r["fee"] == 4 and r["width"] == 0 and r["method"] not in (MAIN, "independent")
    ]
    best = max(others, key=lambda x: x["success"])
    gates = [
        dict(
            **pair,
            seed=SEED,
            draws=DRAWS,
            success=score["success"],
            lost=score["lost"],
            strongest=best["method"],
            other_hits=best["success"],
            gap=score["mean"] - best["mean"],
            passed=int(pair["loall"] > 0 and score["lost"] == 0),
        )
    ]
    return dict(summary=totals, comparisons=changes, books=by_book, decision=gates)


if __name__ == "__main__":
    check(sys.argv[1:] in (["export"], ["verify"]))
    for label, rows in report(ledger()).items():
        save(label, rows, sys.argv[1] == "verify")
        print(label, len(rows), flush=True)
