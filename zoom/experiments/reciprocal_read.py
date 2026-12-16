"""Observe both directions on every eligible edge before evaluating any new scores."""

import sys
from time import perf_counter

import numpy as np
from catboost import CatBoost

from src.edge_data import digest
from src.reciprocal_data import DIR, KINDS, D, Edition, K
from src.vertex_data import TOTAL
from src.vertex_study import verify

from .common import write
from .reciprocal_train import model_file, verify_inputs
from .rooted_data import files, load, tab


def check():
    verify_inputs()
    for tag in ("FIT-CODE", "EXAMPLES", "TRAINED", "READ"):
        verify(f"RECIPROCAL-{tag}.sha256")


def models():
    check()
    out = {}
    for kind, r in zip(KINDS, tab("reciprocal_fits"), strict=True):
        f = model_file(kind)
        if r["kind"] != kind or r["sha256"] != digest(f):
            raise ValueError("Check fitted model")
        out[kind] = CatBoost().load_model(str(f))
    return out


def predict(model, x):
    s = np.require(x, dtype="f", requirements=["C"])
    return model.predict(s, prediction_type="RawFormulaVal", thread_count=1).astype("f")


def stored(b):
    return DIR / f"predictions-{b}.npz"


def observe(x, fitted, pilot=False):
    begin = perf_counter()
    book = Edition.load(x)
    n = len(book.eligible)
    if n < 512:
        raise ValueError("Missing complete comparison")
    m = K * (2 * n - K - 1)
    ns = min(len(x.qs), 4) if pilot else len(x.qs)
    values = {k: np.empty((ns, n if k == "marginal" else m), "f") for k in KINDS}
    ids = np.empty((ns, n), "i")
    columns = np.empty(ns, "i")
    wrote = perf_counter()
    setup = single = pairs = separate = linked = 0.0
    for j in range(ns):
        t = perf_counter()
        q = book.prepare(j)
        ids[j] = q.ids
        columns[j] = q.count
        features = q.marginal(slice(None))
        a = perf_counter()
        values["marginal"][j] = predict(fitted["marginal"], features)
        b = perf_counter()
        panel = q.graph()
        d = perf_counter()
        values["separate"][j] = predict(fitted["separate"], panel[:, :-D])
        e = perf_counter()
        values["linked"][j] = predict(fitted["linked"], panel)
        f = perf_counter()
        if j == 0:
            # Independent pointwise feature construction and a check of direction order.
            first, last = np.triu_indices(K, k=1, m=n)
            u, v = np.r_[first, last], np.r_[last, first]
            ix = np.linspace(0, len(u) - 1, num=48, dtype=int)
            recompute = q.pairs(u[ix], v[ix])
            np.testing.assert_allclose(recompute, panel[ix], atol=1e-4, rtol=2e-6)
            for name in KINDS[1:]:
                # In the reversed direction the fixed feature order of a pair is canonical.
                sub = panel[ix, :-D] if name == "separate" else panel[ix]
                np.testing.assert_array_equal(values[name][j, ix], predict(fitted[name], sub))
        del panel
        setup += a - t
        single += b - a
        pairs += d - b
        separate += e - d
        linked += f - e
    stop = perf_counter()
    if any(not np.isfinite(v).all() for v in values.values()):
        raise ArithmeticError("Unscored site")
    checksum = "pilot"
    if not pilot:
        target = stored(x.book)
        p = target.with_suffix(".stage.npz")
        np.savez(p, **values, ids=ids, count=columns)
        p.replace(target)
        checksum = digest(target)
    return dict(
        book=x.book,
        n=ns,
        eligible=n,
        min_proposed=columns.min(),
        max_proposed=columns.max(),
        nodes=ns * n,
        pairs=ns * m,
        edge_check=48,
        score_check=96,
        marginal_min=values["marginal"].min(),
        marginal_max=values["marginal"].max(),
        related_min=values["linked"].min(),
        related_max=values["linked"].max(),
        prepare=wrote - begin,
        setup=setup,
        single=single,
        graph=pairs,
        separate=separate,
        linked=linked,
        total=stop - begin,
        sha256=checksum,
    )


def main(split):
    if split not in ("val", "test", "pilot"):
        raise ValueError("Unknown group")
    source = files("val" if split == "pilot" else split)
    fitted = models()
    stats = []
    for b, t in source.items():
        row = observe(load(b, t), fitted, split == "pilot")
        stats.append(row)
        print(
            "reading", b, row["n"], row["nodes"], row["pairs"], round(row["total"], 3), flush=True
        )
        if split == "pilot" and b == 18:
            return
    if sum(r["n"] for r in stats) != TOTAL[split][0]:
        raise ArithmeticError("Wrong question population")
    write(f"reciprocal_{split}_read", stats)


if __name__ == "__main__":
    main(sys.argv[1])
