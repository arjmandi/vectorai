"""Decompose the ordering loss with the original purchases and measured candidate scores."""

import sys

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.isotonic import IsotonicRegression

from src.nano_order import NAMES
from src.peer_spend import paths, serve
from src.review_discount import bins

from .common import write
from .nano_data import DOMAINS
from .nano_purchase import Panel, cache
from .peer_choose import address, chosen


def orders(b, w, p, off, on):
    paid = np.arange(32)[None] < w[:, None]
    raw = np.where(paid, b.z, 0.0)
    digit = bins(raw, 16)
    odds = on / off
    iso = IsotonicRegression(increasing=True).fit_transform(np.arange(16), odds, sample_weight=off)
    rank = np.log(p[:, :-1])
    rel = np.zeros_like(raw)
    rel[paid] = ndtri((rankdata(raw[paid], method="average") - 0.5) / max(paid.sum(), 1))
    mean = raw.sum(1) / w.clip(min=1)
    local = raw - mean[:, None]
    sd = np.sqrt(((local**2) * paid).sum(1) / w.clip(min=1))
    local /= np.maximum(sd[:, None], 0.5)
    heard = odds[digit]
    clean = iso[digit]

    def order(v, ties=False):
        # The rightmost key is primary.
        return np.lexsort((b.ids, -raw, -v) if ties else (b.ids, -v), axis=1)

    def prefix(v, ties=False):
        x = order(np.where(paid, v, -np.inf), ties)
        return np.where(paid, x, np.arange(32))

    yield "raw", prefix(raw)
    yield "bin", prefix(digit)
    yield "bin_raw", prefix(digit, True)
    yield "odds", prefix(heard)
    yield "odds_raw", prefix(heard, True)
    yield "iso", prefix(clean)
    yield "iso_raw", prefix(clean, True)
    yield "prior", order(rank)
    for k, f in (("posterior", heard), ("isotonic", clean)):
        v = rank + np.log(f)
        yield k + "_inside", prefix(v)
        yield k, order(rank + np.where(paid, np.log(f), 0.0))
    for k, v in (("absolute", raw), ("relative", rel), ("within", local)):
        for t in (0.125, 0.25, 0.5, 1.0):
            yield k + "_" + str(t), prefix(v + t * rank, True)


def record(out, b, key, method, perm, counts, large=None):
    val = b.evaluate(perm[:, None, :])[:, 0]
    row = dict(
        task=b.name,
        plan=key,
        method=method,
        n=len(val),
        calls=counts.mean(),
        **dict(zip(NAMES, val.mean(0), strict=True)),
    )
    if large is not None:
        row.update(large)
    out.append(row)
    return val


def run(model):
    out = []
    for name in DOMAINS:
        b = Panel.read(name, model)
        with np.load(cache(name, model)) as f:
            p = f["prior"]
            paid = f["width"][:, f["names"].tolist().index("post_law4_8")]
            for k in (0, 4, 8, 16, 24, 32, "plan"):
                w = paid if k == "plan" else np.full(len(p), k)
                values = dict(orders(b, w, p, f["off"], f["on"]))
                np.testing.assert_array_equal(values["bin_raw"], values["raw"])
                np.testing.assert_array_equal(values["iso_raw"], values["raw"])
                np.testing.assert_array_equal(
                    values["posterior"], f["all_order"][np.arange(len(w)), w]
                )
                for method, order in values.items():
                    v = record(out, b, k, method, order, w)
                    if method == "raw":
                        np.testing.assert_allclose(
                            v, b.raw[np.arange(len(w)), w], rtol=0.0, atol=2.0e-15
                        )
    t = pd.DataFrame(out)
    macro = t.groupby(["plan", "method"], as_index=False)[["calls", *NAMES]].mean()
    write("nano_order_" + model, out)
    write("nano_order_" + model + "_macro", macro.to_dict("records"))
    print(model, len(out), flush=True)


def both():
    out = []
    for task in DOMAINS:
        s = Panel.read(task, "static")
        b = Panel.read(task, "large")
        np.testing.assert_array_equal(s.ids, b.ids)
        np.testing.assert_array_equal(s.length, b.length)
        n = len(b.ids)
        base = np.arange(32)[None]
        for depth in (4, 8, 16, 32):
            seq = np.lexsort((s.ids, -np.where(base < depth, s.z, -np.inf)), axis=1)
            seq = np.where(base < depth, seq, base)
            ids = np.take_along_axis(s.ids, seq, 1)
            z = np.take_along_axis(b.z, seq, 1)
            charge = np.take_along_axis(b.length, seq, 1)

            def grade(key, w, sz=depth, raw=seq, doc=ids, large=z, work=charge, panel=s, base=base):
                mask = base < w[:, None]
                reorder = np.lexsort((doc, -np.where(mask, large, -np.inf)), axis=1)
                result = np.take_along_axis(raw, np.where(mask, reorder, base), 1)
                extra = dict(
                    small=sz,
                    large=w.mean(),
                    cheap_tokens=panel.length[:, :sz].sum() / len(w),
                    large_tokens=work[mask].sum() / len(w),
                )
                return record(out, panel, sz, key, result, w + sz, extra)

            for k in (0, 2, 4, 8, 16, 32):
                if k <= depth:
                    val = grade("fixed" + str(k), np.full(n, k))
                    if k == 0:
                        np.testing.assert_allclose(val, s.raw[:, depth], rtol=0.0, atol=2.0e-15)
                    if k == 32:
                        np.testing.assert_allclose(val, b.raw[:, 32], rtol=0.0, atol=2.0e-15)
            if depth == 32:
                for key in ("adaptive", "one", "original", "withheld"):
                    rule = chosen()[key]
                    for cap in (8, 12, 16):
                        w, _, _ = serve(n, 32, cap, rule, lambda i, j, src=z: src[i, j])
                        np.testing.assert_array_equal(w, address(z, rule, paths(z, rule), cap))
                        grade(f"{key}{cap}", w)
    t = pd.DataFrame(out)
    macro = t.groupby(["plan", "method"], as_index=False)[
        ["calls", "small", "large", "cheap_tokens", "large_tokens", *NAMES]
    ].mean()
    write("nano_cascade", out)
    write("nano_cascade_macro", macro.to_dict("records"))


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "cascade":
            both()
        else:
            run(job)
