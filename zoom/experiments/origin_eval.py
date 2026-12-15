"""Same complete, partial, unconstrained and word-constrained measures as the pivot study."""

import json
import sys
from dataclasses import replace

import numpy as np
import pandas as pd

from src.data import RESULTS
from src.origin_law import Recipe, evaluate, event_model

from .common import write
from .origin_choice import DEPTHS, PLAN
from .origin_fit import path
from .pivot_eval import COLUMNS, WIDTHS, counts, get_book, order, records, words
from .pivot_fit import path as pivot_path
from .race_panel import CAPS
from .volume_data import titles


def methods():
    cfg = json.loads(PLAN.read_text())
    main = Recipe.load(cfg["choice"])
    assert main.model == "link" and main.depth > 0
    rivals = {k: Recipe.load(r) for k, r in cfg["controls"].items()}
    cases = dict(policy=main, direct=rivals.pop("by_prior"), **rivals)
    for k in ("uniform", "first", "prior", "independent", "hazard"):
        cases["matched_" + k] = replace(main, law=k)
    cases["matched_given"] = replace(main, model="given")
    cases["matched_pooled"] = replace(main, model="pooled", depth=0)
    cases["unclipped"] = replace(main, limit=0.0)
    cases["unmixed"] = replace(main, alpha=1.0)
    for k in DEPTHS:
        cases[f"matched_{k}"] = replace(main, depth=k)
    return cases


def summarize(rows, part):
    name = f"origin_{part}"
    write(name + "_books", rows)
    df = pd.DataFrame(rows)
    means = []
    diff = []
    rng = np.random.default_rng(358352)
    for (mode, sub, b), s in df.groupby(["mode", "subset", "cap"]):
        keys = dict(mode=mode, subset=sub, cap=b)
        if s.duplicated(["method", "book"]).any():
            raise ValueError("Duplicate method")
        ids = sorted(s.book.unique())
        m = sorted(s.method.unique())
        n = len(ids)
        a = s.set_index(["method", "book"]).reindex(pd.MultiIndex.from_product([m, ids]))
        count = a.n.to_numpy().reshape(len(m), n)
        assert np.all(count[0] == count) and np.all(count > 0)
        data = a[COLUMNS].to_numpy().reshape(len(m), n, len(COLUMNS))
        assert np.all(np.isfinite(data))
        mean = np.average(data, axis=1, weights=count[0])
        macro = data.mean(1)
        for i, k in enumerate(m):
            means.append(
                dict(
                    **keys,
                    method=k,
                    n=count[0].sum(),
                    titles=n,
                    **dict(zip(COLUMNS, mean[i], strict=True)),
                    **{"macro_" + c: t for c, t in zip(COLUMNS, macro[i], strict=True)},
                )
            )
        if sub not in (
            "primary",
            "distant",
            "hop4",
            "hop1",
            "corrected",
            "denominator",
            "four_visible",
            "strict",
        ) or (mode == "count" and b > 32):
            continue
        u = rng.multinomial(n, np.full(n, 1 / n), 5000) / n
        wi = u * count[0]
        weights = wi / wi.sum(1, keepdims=True)
        for tag in ("policy", "direct"):
            i = m.index(tag)
            ix = [j for j in range(len(m)) if j != i and (tag == "policy" or m[j] != "policy")]
            delta = data[i, None, :, :2] - data[ix, :, :2]
            if tag == "direct":
                delta = -delta
            v = delta.transpose(1, 0, 2).reshape(n, -1)
            lo, hi = np.quantile(weights @ v, [0.025, 0.975], axis=0).reshape(2, len(ix), 2)
            ml, mh = np.quantile(u @ v, [0.025, 0.975], axis=0).reshape(2, len(ix), 2)
            for pos, j in enumerate(ix):
                owner, ref = (i, j) if tag == "policy" else (j, i)
                for k, metric in enumerate(COLUMNS[:2]):
                    diff.append(
                        dict(
                            **keys,
                            method=m[owner],
                            base=m[ref],
                            metric=metric,
                            n=count[0].sum(),
                            titles=n,
                            value=mean[owner, k] - mean[ref, k],
                            lo=lo[pos, k],
                            hi=hi[pos, k],
                            macro=macro[owner, k] - macro[ref, k],
                            macro_lo=ml[pos, k],
                            macro_hi=mh[pos, k],
                        )
                    )
    write(name, means)
    write(name + "_diff", diff)


def grid_report(x, spec, meta, idx):
    first = event_model(x, spec.law)
    exact = evaluate(x, spec)
    target = counts(idx, meta["hit"], meta["cost"], meta["needed"])
    true = meta["groups"].get("primary", np.zeros(len(idx), bool))
    for k in (1, 2, 4, 8, 16, 64, 256, 1024, 4096, 1048576, 0):
        val = evaluate(x, spec, k)
        h = event_model(x, spec.law, k)
        score = order(val)
        metrics = counts(score, meta["hit"], meta["cost"], meta["needed"])
        for j, b in enumerate(WIDTHS[:3]):
            change = np.any(np.sort(idx[:, :b], axis=1) != np.sort(score[:, :b], axis=1), axis=1)
            hit = metrics["complete"][:, j]
            correct = target["complete"][:, j]
            yield dict(
                book=meta["book"],
                n=len(idx),
                eligible=true.sum(),
                cap=b,
                steps=k,
                event_max=np.abs(h - first).max(),
                score_max=np.abs(val - exact).max(),
                changed=change.sum(),
                won=(true & hit & ~correct).sum(),
                lost=(true & ~hit & correct).sum(),
                found=(true & hit).sum(),
            )


def safe_load(j):
    with np.load(path(j)) as v:
        x = {k: v[k] for k in v}
    with np.load(pivot_path(j)) as v:
        np.testing.assert_array_equal(x["ids"], v["ids"])
    for k in ("prior", "later", "independent", "hazard"):
        x[k] = x[k].astype("d")
    return x


def run(part):
    cases = methods()
    rows = []
    mesh = []
    for j in titles(part):
        x = safe_load(j)
        meta = get_book(j, x["ids"])
        args = (meta["hit"], meta["cost"], meta["needed"])
        cached = {}
        for name, spec in cases.items():
            if spec not in cached:
                cached[spec] = order(evaluate(x, spec))
            idx = cached[spec]
            if name == "policy":
                mesh.extend(grid_report(x, spec, meta, idx))
            rows.extend(records(meta, name, counts(idx, *args), "count", WIDTHS))
            for mode in ("single", "nested"):
                rows.extend(records(meta, name, words(idx, *args, mode), mode, CAPS[mode][0]))
        print(part, j, len(cached), flush=True)
    ref = pd.read_csv(RESULTS / f"pivot_{part}_books.csv")
    direct = ref.loc[ref.method == "direct"].sort_values(["book", "subset", "mode", "cap"])
    ranked = pd.DataFrame(rows)
    own = ranked.loc[ranked.method == "direct"].sort_values(["book", "subset", "mode", "cap"])
    np.testing.assert_allclose(direct[COLUMNS], own[COLUMNS], atol=1.0e-12)
    rows.extend(ref.loc[ref.method == "policy"].assign(method="pivot").to_dict("records"))
    write(f"origin_grid_{part}", mesh)
    summarize(rows, part)


if __name__ == "__main__":
    for part in sys.argv[1:]:
        assert part in ("val", "test")
        run(part)
