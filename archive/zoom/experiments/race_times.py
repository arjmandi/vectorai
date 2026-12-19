"""Reconcile deployment costs, check every purchase and compare the measured fixed frontiers."""

import sys

import numpy as np
import pandas as pd

from src.data import RESULTS
from src.frontier import upper
from src.review_spend import DEPTH

from .common import write


def read(name):
    return pd.read_csv(RESULTS / (name + ".csv"))


def audit(part):
    if part not in ("pilot", "test"):
        raise ValueError(part)
    tag = "race_live_" + part
    plan = read(tag + "_plan").set_index("role").method
    scores, blocks, cases = (read(tag + "_" + what) for what in ("books", "blocks", "cases"))
    front = read("words_front_" + part).set_index("book").sort_index()
    base = read("words_front_" + part + "_blocks").set_index(["book", "start"]).sort_index()
    assert len(front) == (20 if part == "test" else 1)
    assert int(front.n.sum()) == (1953 if part == "test" else 65)
    assert set(plan) == set(scores.method) == set(blocks.method) == set(cases.method)
    for table, key in [(scores, "mode subset"), (blocks, "start"), (cases, "index")]:
        assert not table.duplicated(["book", "method", *key.split()]).any()
    assert not blocks.duplicated(["book", "start", "slot"]).any()
    assert (cases.width >= cases["first"]).all() and cases.width.isin(DEPTH).all()
    assert (cases["first"].isin(DEPTH)).all()
    assert ((cases.width == cases["first"]) | (cases["first"] == 8)).all()
    assert (blocks.tokens <= blocks.padded).all() and (blocks.tokens <= blocks.available).all()
    assert (blocks.rounds <= 2).all() and (
        blocks.quota[blocks.quota >= 0] >= blocks.tokens[blocks.quota >= 0]
    ).all()
    np.testing.assert_allclose(blocks.seconds, blocks.verify + blocks.other + blocks.planning)
    cases["start"] = (cases["index"] // 32) * 32
    cases["skips"] = cases.width == 0
    cases["initial"] = cases["first"]
    tally = cases.groupby(["method", "book", "start"]).agg(
        n=("index", "size"),
        reads=("width", "sum"),
        skips=("skips", "sum"),
        initial=("initial", "sum"),
    )
    measured = blocks.set_index(["method", "book", "start"]).sort_index()
    assert measured.index.equals(tally.index)
    np.testing.assert_array_equal(measured[tally.columns], tally)
    full = measured.loc[plan["fixed96"]]
    groups = np.where(front.index == 37, 35, front.index)
    tables = {}
    stats = []
    fields = [
        "n",
        "seconds",
        "verify",
        "initial",
        "skips",
        "planning",
        "other",
        "reads",
        "tokens",
        "padded",
        "response",
    ]
    for role, name in plan.items():
        p = measured.loc[name]
        assert p.index.equals(base.index)
        np.testing.assert_array_equal(base.n, p.n)
        if name.startswith("buy"):
            div = int(name[3 : name.index("/")])
            np.testing.assert_array_equal(p.available, full.available)
            np.testing.assert_array_equal(p.quota, p.available // div)
        else:
            width = (
                32
                if role in ("small", "large")
                else (int(role[5:]) if role.startswith("fixed") else 0)
            )
            np.testing.assert_array_equal(p.reads, width * p.n)
        if role == "fixed96":
            np.testing.assert_array_equal(p.tokens, p.available)
        counts = p.groupby("book")[fields].sum()
        assert counts.index.equals(front.index)
        rows = scores[scores.method == name]
        for (mode, subset), group in rows.groupby(["mode", "subset"]):
            s = group.set_index("book").sort_index()
            assert s.index.equals(front.index)
            assert s.complete.isna().equals(s["count"] == 0)
            assert (s.fraction.dropna() + 1.0e-10 >= s.complete.dropna()).all()
            assert (s.words.dropna() <= 1024 + 1.0e-8).all()
            if part == "test" and subset in ("primary", "four"):
                assert s["count"].sum() == (1861 if subset == "primary" else 480)
            np.testing.assert_allclose(s[fields], counts)
            np.testing.assert_allclose(s.build, front.build + s.cache)
            np.testing.assert_allclose(s.request, front.request)
            np.testing.assert_allclose(s.warm, s.request + s["load"] + s.seconds)
            np.testing.assert_allclose(s.total, s.warm + s.build)
            s["review"] = s["load"] + s.seconds
            s["reward"] = s.complete + 0.5 * s.fraction
            tables[role, mode, subset] = s
            charge = s[
                [
                    "build",
                    "cache",
                    "load",
                    "bytes",
                    "request",
                    "planning",
                    "verify",
                    "other",
                    "seconds",
                    "review",
                    "warm",
                    "total",
                    "response",
                ]
            ].sum()
            total = s.n.sum()
            stats.append(
                dict(
                    role=role,
                    method=name,
                    mode=mode,
                    subset=subset,
                    n=total,
                    graded=s["count"].sum(),
                    books=s.complete.count(),
                    blocks=len(p),
                    waves=int((p.rounds > 1).sum()),
                    **charge.to_dict(),
                    warm_ms=1000 * s.warm.sum() / total,
                    p95=np.quantile(p["load"] + p.seconds + base.total, 0.95),
                    reads=s.reads.sum() / total,
                    initial=s.initial.sum() / total,
                    skipped=s.skips.sum() / total,
                    tokens=s.tokens.sum() / total,
                    padded=s.padded.sum() / total,
                    token_share=p.tokens.sum() / full.tokens.sum(),
                    padded_share=p.padded.sum() / full.padded.sum(),
                    complete=s.complete.mean(),
                    fraction=s.fraction.mean(),
                    reward=s.reward.mean(),
                    words=s.words.mean(),
                )
            )
    return tag, list(plan.index), tables, np.asarray(groups), stats


def report(roles, tables, groups):
    ids, inv = np.unique(groups, return_inverse=True)
    take = np.random.default_rng(744265).integers(len(ids), size=(10000, len(ids)))
    weights = np.zeros((10001, len(ids)), "d")
    weights[0, :] = 1.0
    np.add.at(weights, (1 + np.arange(len(take))[:, None], take), 1.0)
    weights = weights[:, inv]

    def data(metric, mode="single", subset="primary", mean=False):
        a = np.array([tables[role, mode, subset][metric] for role in roles]).T
        assert np.all(np.isnan(a) == np.isnan(a[:, :1]))
        mask = ~np.isnan(a[:, 0])
        x = weights[:, mask] @ a[mask]
        if mean:
            n = weights[:, mask].sum(1, keepdims=True)
            return np.divide(x, n, out=np.full_like(x, np.nan), where=n > 0)
        return x

    def stats(x):
        if not np.isfinite(x[0]):
            return dict(value=np.nan, lo=np.nan, hi=np.nan)
        lo, hi = np.nanquantile(x[1:], [0.025, 0.975])
        return dict(value=x[0], lo=lo, hi=hi)

    diffs = []
    front = []
    accounts = {k: data(k) for k in ("review", "warm", "total", "build", "tokens")}
    for count in (5, 25, 100):
        accounts[f"rounds_{count}"] = accounts["build"] + count * accounts["warm"]
    fixed = [
        i
        for i, r in enumerate(roles)
        if r in ("zero", "free", "small", "large") or r.startswith("fixed")
    ]
    for i, role in enumerate(roles):
        for j, ref in enumerate(roles):
            if i == j:
                continue
            for key, bank in accounts.items():
                if key in ("build", "tokens"):
                    continue
                diffs.append(
                    dict(
                        role=role,
                        ref=ref,
                        mode="both",
                        subset="billed",
                        metric=key,
                        unit="factor",
                        **stats(bank[:, j] / bank[:, i]),
                    )
                )
    for mode in ("single", "nested"):
        for subset in ("primary", "four", "one", "corrected", "denominator"):
            for key in ("complete", "fraction", "reward", "words"):
                vals = data(key, mode, subset, True)
                for i, role in enumerate(roles):
                    if subset != "primary" and role not in ("cap4", "fixed96", "large"):
                        continue
                    for j, ref in enumerate(roles):
                        if i == j:
                            continue
                        diffs.append(
                            dict(
                                role=role,
                                ref=ref,
                                mode=mode,
                                subset=subset,
                                metric=key,
                                unit="difference",
                                **stats(vals[:, i] - vals[:, j]),
                            )
                        )
                    if subset != "primary" or key == "words" or i in fixed:
                        continue
                    for unit in ("tokens", "warm", "total"):
                        costs = accounts[unit]
                        choices = np.ascontiguousarray(costs[:, fixed])
                        ask = np.ascontiguousarray(costs[:, i])
                        if np.any(ask < choices.min(axis=1) - 1.0e-9):
                            raise ValueError("An adaptive price is below every fixed policy")
                        mix = upper(choices, np.ascontiguousarray(vals[:, fixed]), ask[:, None])
                        left, right = roles[fixed[mix.left[0, 0]]], roles[fixed[mix.right[0, 0]]]
                        front.append(
                            dict(
                                role=role,
                                mode=mode,
                                metric=key,
                                unit=unit,
                                first=left,
                                second=right,
                                right_weight=mix.weight[0, 0],
                                score=vals[0, i],
                                baseline=mix.value[0, 0],
                                **stats(vals[:, i] - mix.value[:, 0]),
                            )
                        )
    return diffs, front


def run(part):
    tag, roles, tables, groups, rows = audit(part)
    results, front = report(roles, tables, groups)
    write(tag, rows)
    write(tag + "_diff", results)
    write(tag + "_frontier", front)
    a = pd.DataFrame(rows)
    print(
        a[(a["mode"] == "single") & (a.subset == "primary")][
            ["role", "complete", "fraction", "warm", "total", "padded_share", "reads"]
        ]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run(sys.argv[1])
