"""Allocate checks on development data and freeze the policies for evaluation."""

import json
from time import perf_counter as clock

import numpy as np
import pandas as pd

from src.data import RESULTS
from src.edition_review import BINS, DEPTHS, priority
from src.edition_spend import NAMES, Direct, descriptors, predictions, purchases

from .common import write
from .dictionary_choice import Evaluation, receipt
from .edition_fit import HOME, load, restore
from .edition_select import ANCHORS, DECISION, DIM
from .hop_data import titles

GATE = HOME / "prices.json"


def model(fold=-1):
    return HOME / f"direct_{fold}.npz"


def prepare(j):
    s, z, ids = load(j)
    p = Evaluation(j)
    p.assign(ids)
    assert np.array_equal(s.words, p.cost)
    return p, s, z, restore(j % 4 if j in titles("val") else -1)


def observed(p, s, z, d, bill, op):
    raw = d.adjust(s, z, bill, op["rule"])
    pr = priority(raw, s.words, op["price"])
    return p.ev.metrics(*receipt(p.ids, raw, pr))


def show(p, s, z, d, bill, op):
    measures = observed(p, s, z, d, bill, op)
    info = {k: x[p.ev.use].mean() if p.ev.use.any() else np.nan for k, x in measures.items()}
    info["three"] = np.mean([info[key] for key in DIM])
    info["billed"] = (s.tokens * (np.arange(64) < bill[:, None])).sum()
    info["eligible"] = int(p.ev.use.sum())
    info["requests"] = len(z)
    info["checks"] = bill.sum()
    info["empty"] = (bill == 0).sum()
    return info


def fit(op):
    data = {}
    for j in titles("val"):
        p, s, z, d = prepare(j)
        x = descriptors(s)
        a = []
        for k in DEPTHS:
            frame = observed(p, s, z, d, np.full(len(z), k, "i"), op)
            a.append(np.mean([frame[b] for b in DIM], axis=0))
        true = np.asarray(a).T[p.ev.use]
        data[j] = (x[p.ev.use], true - true[:, :1])
    for fold in (-1, 0, 1, 2, 3):
        v = [t for j, t in data.items() if j % 4 != fold]
        x, g = (np.concatenate(y) for y in zip(*v, strict=True))
        m = Direct.fit(x, g)
        m.dump(model(fold))
        np.testing.assert_array_equal(m.estimate(x), Direct.load(model(fold)).estimate(x))


def audit(s, z, d):
    vals = []
    last = None
    for b in BINS:
        begin = clock()
        a = d.law.gain(s, b)
        dt = clock() - begin
        improvement = np.min(a - last) if last is not None else 0.0
        assert improvement >= -1.0e-9
        last = a
        for i, k in enumerate(DEPTHS):
            p8, p32, discount = a[:, i].mean(0)
            vals.append(
                dict(
                    bins=b,
                    depth=k,
                    n=len(z),
                    p8=p8,
                    p32=p32,
                    discount=discount,
                    change=a[:, i].mean() - a[:, 0].mean(),
                    least=improvement,
                    seconds=dt if i == 0 else 0.0,
                )
            )
    return vals


def run():
    config = json.loads(DECISION.read_bytes())["three"]["pooled"]
    fit(config)
    rows = []
    check = []
    for j in titles("val"):
        p, s, z, d = prepare(j)
        check.extend(dict(book=j, **r) for r in audit(s, z, d))
        gains = predictions(s, d.law, Direct.load(model(j % 4)))
        for k in ANCHORS:
            for name in ("fixed", *NAMES):
                bill = (
                    np.full(len(z), k, "i") if name == "fixed" else purchases(s, gains[name], k)[0]
                )
                values = show(p, s, z, d, bill, config)
                rows.append(dict(book=j, method=name, anchor=k, **values))
        print(j, len(rows), flush=True)
    write("edition_mesh_val", check)
    write("edition_budget_val_books", rows)
    panel = pd.DataFrame(rows)
    a = panel.drop(columns="book").groupby(["anchor", "method"], as_index=False).mean()
    a["reads"] = a.checks / a.requests
    a["tokens"] = a.billed / a.requests
    write("edition_budget_val", a.to_dict("records"))
    rank = (
        a.groupby("method", as_index=False)
        .mean()
        .sort_values(["three", "method"], ascending=[False, True])
    )
    mask = rank.method.str.startswith("law") | rank.method.isin(("count", "patience"))
    picked = {
        "law": rank[mask].method.iloc[0],
        "best": rank[rank.method != "fixed"].method.iloc[0],
        "simple": rank[rank.method.isin(("uncertain", "shared", "direct"))].method.iloc[0],
    }
    ref = pd.read_csv(RESULTS / "guide_val.csv")
    v = ref[(ref.subset == "primary") & (ref.method == "full")].iloc[0]
    for name in ("law", "best", "simple"):
        r = a[a.method == picked[name]].sort_values("anchor")
        u = r[(r[list(DIM)] >= v[list(DIM)].astype(float) - 0.01).all(axis=1)]
        picked[name + "_screen"] = int(u.anchor.iloc[0]) if len(u) else None
        picked[name + "_peak"] = int(r.sort_values("three", ascending=False).anchor.iloc[0])
    GATE.write_text(json.dumps(picked, indent=2, sort_keys=True) + "\n")
    print(picked, flush=True)
    print(
        rank[["method", "three", *DIM, "tokens", "reads"]].round(5).to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    run()
