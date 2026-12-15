"""Pair cold time, paid work, screens and language after every request has been served."""

import argparse
import json
from itertools import permutations

import numpy as np
import pandas as pd

from src.data import RESULTS
from src.edition_review import priority

from .allot_hull import count, group
from .common import write
from .dictionary_choice import receipt
from .dictionary_data import read
from .dictionary_fit import score
from .edition_budget import model, prepare
from .edition_live import FEES, FIELDS, LEGACY, OPT, STATIC, TRACE
from .edition_select import DIM
from .hop_data import titles

SPEED = ("total", "first", "write", "ask", "rest", "preparation", "ongoing", "bytes")
TARGETS = (*DIM, "three", "fraction8")


def compare(j, part):
    # Saved earlier rankings, only for auditing drift after service, never for billing.
    from src.dictionary_index import take
    from src.edition_service import plan
    from src.edition_spend import Direct

    from .build_live import reference

    p, s, z, d = prepare(j)
    from .edition_fit import restore

    d = restore(-1)
    direct = Direct.load(model())
    config = json.loads(OPT.read_bytes())
    rows = []
    with np.load(TRACE / f"{part}-{j}.npz") as f:
        names = f["names"].tolist()
        u, v = f["a"], f["b"]
    for ix, key in enumerate(names):
        role = "same"
        if key in LEGACY:
            a, b = reference(j, key, p.ev)
            if key in ("thin", "local", "uniform"):
                role = "unrestricted_late"
        elif key in STATIC:
            ids = read(j, blocks=()).ids
            assert np.array_equal(ids, p.ids)
            x = np.load(score(key, j)).astype("d")
            a, b = receipt(ids, x, priority(x, s.words, config["static"][key]))
        else:
            arm = config["policies"][key]
            paid = []
            for lo in range(0, len(z), 32):
                sl = slice(lo, lo + 32)
                t = s.subset(sl)
                order, bill, mask, cap = plan(t, arm, d, direct)
                assert (mask * t.tokens).sum() <= cap
                fresh = type(t)(t.prior, t.words, take(t.positions, order), take(t.tokens, order))
                actual = take(np.where(mask, z[sl], np.nan), order)
                y = d.adjust(fresh, actual, bill, arm["after"]["rule"])
                paid.append(y)
            x = np.vstack(paid)
            a, b = receipt(p.ids, x, priority(x, s.words, arm["after"]["price"]))
        ra, rb = u[ix], v[ix]
        true = p.ev.evaluate(a, b)
        actual = p.ev.evaluate(ra, rb)
        aligned = (ra == a).all(1) & (rb == b).all(1)
        rows.append(
            dict(
                book=j,
                method=key,
                source=role,
                n=p.n,
                identical=int(aligned.sum()),
                overlap8=np.mean(
                    [len(set(x) & set(y)) / 8 for x, y in zip(a[:, :8], ra[:, :8], strict=True)]
                ),
                overlap32=np.mean([len(set(x) & set(y)) / 32 for x, y in zip(a, ra, strict=True)]),
                overlap_price=np.mean(
                    [len(set(x) & set(y)) / 32 for x, y in zip(b, rb, strict=True)]
                ),
                **{"original_" + k: true[k] for k in DIM},
                **{k: actual[k] for k in DIM},
            )
        )
    return rows


def annotate(frame):
    a = frame.copy()
    a["group"] = a.book.map(group)
    a["three"] = a[list(DIM)].mean(1)
    a["preparation"] = a.write + a.addition
    a["ongoing"] = a.ask - a.addition
    return a


def differences(a):
    rows = []
    cols = list(TARGETS)
    keys = sorted(a.method.unique())
    quality = a[a.eligible > 0].pivot(index="book", columns="method", values=cols)
    totals = a.groupby(["group", "method"])[list(SPEED)].sum().unstack()
    assert quality.index.equals(totals.index) and not quality.isna().any().any()
    n = len(quality)
    w = count(n, 5000)
    if n == 1:
        w = w[:1]
    for key, ref in permutations(keys, 2):
        for metric in (*SPEED, *TARGETS):
            if metric in SPEED:
                x, y = totals[metric][key].to_numpy(), totals[metric][ref].to_numpy()
                if min(x.sum(), y.sum()) <= 0:
                    continue
                z = (w @ y) / (w @ x)
            else:
                x, y = quality[metric][key].to_numpy(), quality[metric][ref].to_numpy()
                z = (w @ (x - y)) / w.sum(1)
            lo, hi = np.quantile(z[1 + n :] if n > 1 else z, [0.025, 0.975])
            leave = z[1 : 1 + n] if n > 1 else z
            rows.append(
                dict(
                    method=key,
                    base=ref,
                    metric=metric,
                    kind="speed" if metric in SPEED else "delta",
                    value=z[0],
                    low=lo,
                    high=hi,
                    removed_low=leave.min(),
                    removed_high=leave.max(),
                )
            )
    return rows


def report(part):
    stem = "edition_live_" + part
    a = annotate(pd.read_csv(RESULTS / (stem + "_books.csv")))
    b = pd.read_csv(RESULTS / (stem + "_events.csv"))
    assert not a.duplicated(["method", "book"]).any()
    assert not b.duplicated(["method", "book", "start"]).any()
    target = 1953 if part == "test" else 65
    assert (a.groupby("method").n.sum() == target).all()
    assert (b.groupby("method").n.sum() == target).all()
    assert (b.spent <= b.budget).all()
    if part == "test":
        assert (a.groupby("method").eligible.sum() == 1861).all()
    np.testing.assert_allclose(a.total, a.write + a.ask)
    np.testing.assert_allclose(a.ask, a[list(FEES)].sum(1))
    trace = []
    for j in titles("test") if part == "test" else [16]:
        trace.extend(compare(j, part))
    q = pd.DataFrame(trace)
    write(stem + "_overlap", trace)
    m = q.set_index(["book", "method"]).sort_index()
    np.testing.assert_allclose(
        m[list(DIM)], a.set_index(["book", "method"]).sort_index()[list(DIM)], equal_nan=True
    )
    total = ["n", "eligible", *SPEED, "addition", *FEES, *FIELDS]
    w = a.groupby("method")[total].sum()
    pts = a[a.eligible > 0].groupby("method")[list(TARGETS)].mean()
    out = pd.concat([w, pts], axis=1)
    out["reads"] = out.pairs / out.n
    out["tokens"] = out.spent / out.n
    out["warm_ms"] = 1000 * out.ongoing / out.n
    out["matched"] = q.groupby("method").identical.sum() / out.n
    out["p95_group"] = b.groupby("method").seconds.quantile(0.95)
    out["margin"] = (pts[list(DIM)] - pts.loc["guided", list(DIM)]).min(axis=1)
    out["tolerated"] = out.margin >= -0.01
    out["eligible_strict"] = out.margin >= 0.0
    out["gain"] = out.loc["guided", "total"] / out.total
    out["against_late"] = out.loc["late", "total"] / out.total
    out = out.sort_values("total")
    write(stem, out.reset_index().to_dict("records"))
    write(stem + "_diff", differences(a))
    print(
        out[["total", "ask", "reads", *DIM, "three", "margin", "tolerated", "gain"]]
        .round(5)
        .to_string()
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("pilot", "test"))
    report(p.parse_args().part)
