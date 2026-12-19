"""Document-level resampling, with a simultaneous primary family and separate diagnostics."""

import sys

import numpy as np
import pandas as pd

from src.data import RESULTS

from .common import write
from .ladder_data import MAIN
from .ladder_views import LEVELS

SCORES = ("macro", *LEVELS)
THREE = ("direct", "projection", "control")
MATCHED = (
    ("paths.balanced", "whole.balanced"),
    ("paths.balanced", "paths.pooled"),
    ("paths.balanced", "paths.directional"),
    ("paths.pooled", "whole.pooled"),
    ("subview", "subview_free"),
    ("oracle", "oracle_free"),
    ("oracle", "subview"),
)
SYMS = ("mae", "bias", "mse", "full_mae", "full_mse")


def ballots(n):
    return np.random.default_rng(703).multinomial(n, [1 / n] * n, size=5000).astype(float)


def diff(delta, draws, first, other, metrics, panel, primary=False):
    a = 1 / len(delta)
    matrix = draws @ delta * a
    q = np.quantile(matrix, [0.025, 0.975, 0.025 / 3, 1 - 0.025 / 3], axis=0)
    for j, k in enumerate(metrics):
        y = delta[:, j]
        flag = primary and k == "macro"
        lo, hi = q[2:, j] if flag else q[:2, j]
        yield dict(
            panel=panel,
            method=first,
            prior=other,
            metric=k,
            n=len(delta),
            delta=y.mean(),
            up=(y > 1e-10).sum(),
            down=(y < -1e-10).sum(),
            sd=y.std(),
            lo=lo,
            hi=hi,
            level=1 - 0.05 / (3 if flag else 1),
            nominal_lo=q[0, j],
            nominal_hi=q[1, j],
            primary=int(flag),
            draws=len(draws),
        )


def read(group, which):
    d = pd.read_csv(
        RESULTS / f"subview_{which}_{group}.csv",
        dtype={"id": str},
        keep_default_na=False,
        na_values=["nan"],
    )
    if group == "remaining":
        codes = pd.read_csv(
            RESULTS / "subview_inventory.csv", dtype={"id": str}, keep_default_na=False
        )
        d = d.merge(codes[["id", "venue", "year"]], on="id", validate="many_to_one", how="left")
        if d["year"].isna().any():
            raise ValueError("Check identifiers")
    return d


def subsets(d, group):
    if group == "remaining":
        yield "remaining", d, True
        for key in ("venue", "year", "source"):
            if key in d.columns:
                for kind, t in d.groupby(key):
                    yield key + "=" + str(kind), t, False
    else:
        yield "earlier", d[d.part.isin(MAIN)], True
        yield "transfer", d[~d.part.isin(MAIN)], True


def tables(group, cosine=False):
    key = "cosine" if cosine else "cases"
    data = read(group, key)
    stats = []
    contrasts = []
    for panel, d, full in subsets(data, group):
        metric = list(SCORES)
        if not cosine:
            metric += [
                "r1",
                "r2",
                "unique",
                "lost_words",
                "transitions",
                "words_0",
                "words_1",
                "words_2",
                "partial",
                "runs",
                "extended_outside_fragment",
            ]
        ids = d.id.unique()
        a = len(ids)
        array = {}
        for name, x in d.groupby("method", sort=False):
            if len(x) != a or x.id.nunique() != a:
                raise ValueError("Mismatched identities")
            h = x.set_index("id").loc[ids, metric]
            stats.append(dict(panel=panel, method=name, n=a, **h.mean().to_dict()))
            array[name] = h[list(SCORES)].to_numpy(float)
        if not full and a < 5:
            continue
        draw = ballots(a)
        pairs = [("subview", r) for r in THREE]
        if full:
            pairs += list(MATCHED)
            pairs += [
                (k + ".balanced." + str(seed), k + ".pooled." + str(seed))
                for k in ("whole", "paths")
                for seed in (1573, 2081)
            ]
        for x, y in pairs:
            if x not in array or y not in array:
                continue
            primary = not cosine and panel == "remaining" and x == "subview" and y in THREE
            contrasts.extend(diff(array[x] - array[y], draw, x, y, SCORES, panel, primary))
    tag = "subview_" + ("semantic_" if cosine else "")
    write(tag + "summary_" + group, stats)
    write(tag + "diff_" + group, contrasts)
    for r in stats:
        if r["panel"] in ("earlier", "remaining", "transfer") and r["method"] in (
            "subview",
            *THREE,
            "oracle",
            "paths.balanced",
        ):
            print(r["panel"], r["method"], r["n"], [round(r[k] * 100, 3) for k in SCORES])
    for r in contrasts:
        if r["primary"]:
            print(r["prior"], *[round(100 * r[k], 4) for k in ("delta", "lo", "hi")])


def detail(group):
    cases = read(group, "intervals")
    stats = []
    contrasts = []
    for panel, d, full in subsets(cases, group):
        if not full:
            continue
        for level in LEVELS:
            frame = d[d.level == level]
            for oracle in (0, 1):
                u = frame[frame.oracle == oracle]
                good = u[u.used > 0].id.unique()
                table = {}
                for (fit, method), v in u.groupby(["fit", "method"]):
                    some = v.set_index("id").loc[good, list(SYMS)]
                    if not np.isfinite(some.to_numpy()).all():
                        raise ArithmeticError("Nonfinite error")
                    if len(some) != len(good) or len(v) != frame.id.nunique():
                        raise ValueError("Missing interval")
                    name = fit + "." + method
                    stats.append(
                        dict(
                            panel=panel,
                            level=level,
                            oracle=oracle,
                            name=name,
                            n=len(good),
                            docs=len(v),
                            vertices=v.n.sum(),
                            eligible=v.used.sum(),
                            intervals=v.intervals.sum(),
                            **some.mean().to_dict(),
                        )
                    )
                    table[name] = some.to_numpy(float)
                draw = ballots(len(good))
                for fit in ("whole", "paths"):
                    method = fit + ".balanced"
                    priors = [fit + "." + k for k in ("uniform", "singleton", "endpoint")]
                    if fit == "paths":
                        priors += ["whole.balanced"]
                    for control in priors:
                        for item in diff(
                            table[method] - table[control], draw, method, control, SYMS, panel
                        ):
                            contrasts.append(dict(resolution=level, oracle=oracle, **item))
    write("subview_error_" + group, stats)
    write("subview_error_diff_" + group, contrasts)
    for z in stats:
        if z["name"] == "paths.balanced" and not z["oracle"]:
            print(z["panel"], z["level"], z["intervals"], round(z["mae"], 6), flush=True)


if __name__ == "__main__":
    if "cosine" in sys.argv:
        tables(sys.argv[1], True)
    else:
        tables(sys.argv[1])
        detail(sys.argv[1])
