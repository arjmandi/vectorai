"""Repeat all paired account comparisons. Use the same full cases and resampling stream."""

import numpy as np

from .accounts_data import CAPS, HOME
from .accounts_eval import MEASURES
from .triangle_cases import write
from .triangle_grade import VIEWS, accounts, close, selected, table

LEVELS = ("tiny", "short", "paired", "all")


def compare(data, prior, n=96):
    x = accounts([t for t in selected("all") if t[0] == "accounts"])
    scores = {g: np.zeros((n, 2, 3, len(MEASURES) + 1)) for g in ("qwen", "clipped")}
    count = {g: [0, 0] for g in scores}
    exceed = np.zeros((2, 3), int)
    lengths = np.zeros((2, 3), int)
    for (_, g, k), e in x:
        i = count[g][k]
        count[g][k] += 1
        for j in range(3):
            m = len(e.trial.text[j].split())
            if g == "qwen":
                exceed[k, j] += int(m > CAPS[k])
                lengths[k, j] += e.trial.tokens[j]
            scores[g][i, k, j] = [
                *[e.values[j][metric] for metric in MEASURES],
                m if g == "qwen" else min(m, CAPS[k]),
            ]
    for g, v in scores.items():
        if count[g] != [n, n] or not np.allclose(
            v[:, :, 0, :], data[g][:, :, : len(MEASURES) + 1], rtol=0, atol=1e-12
        ):
            raise ArithmeticError("Unmatched cases")
    names = MEASURES + ["words"]
    rr = []
    stats = []
    rng = np.random.default_rng(9071)
    for view_id, view in enumerate(VIEWS):
        for g, v in scores.items():
            for i, lev in enumerate(LEVELS[:2]):
                avg = v[:, i, view_id].mean(0)
                stats.append(
                    dict(
                        path=view,
                        method=g,
                        level=lev,
                        n=n,
                        over=int(exceed[i, view_id]),
                        emitted=int(lengths[i, view_id]),
                        **dict(zip(names, avg, strict=True)),
                    )
                )
    for k, lev in enumerate(LEVELS):
        w = rng.multinomial(n, np.full(n, 1 / n), size=3000).astype(float)
        for g, v in scores.items():
            for b, other in data.items():
                if g == b:
                    continue
                for metric in ["rougeL", "stemL"] + ([] if lev == "all" else ["words"]):
                    u = names.index(metric)
                    a = v[:, :, :, u]
                    ref = other[:, :, u, None] if b not in scores else scores[b][:, :, :, u]
                    diffs = a - ref
                    effective = diffs[:, k, :] if k < 2 else diffs.mean(1)
                    if not np.isfinite(effective).all():
                        raise ArithmeticError("Missing complete reference")
                    out = w @ effective / n
                    lo, hi = np.quantile(out, [0.025, 0.975], axis=0)
                    for j, view in enumerate(VIEWS):
                        row = dict(
                            method=g,
                            baseline=b,
                            level=lev,
                            metric=metric,
                            path=view,
                            delta=effective[:, j].mean(),
                            lo=lo[j],
                            hi=hi[j],
                        )
                        if j == 0:
                            old = prior.pop((g, b, lev, metric))
                            close({s: row[s] for s in ("delta", "lo", "hi")}, old)
                        rr.append(row)
    if prior:
        raise ArithmeticError("Unverified legacy comparison")
    return stats, rr


def run():
    old = {
        (r["method"], r["baseline"], r["level"], r["metric"]): r
        for r in table("accounts_generation_diff")
    }
    with np.load(HOME / "accounts_generation.npz") as f:
        summary, paired = compare(dict(f), old)
    print("Paired comparisons", len(paired), flush=True)
    write("accounts", summary)
    write("account_pairs", paired)


if __name__ == "__main__":
    run()
