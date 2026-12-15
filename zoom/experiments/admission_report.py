"""Separate memberships, verification work, informed optima and paired uncertainty."""

import argparse
import json

import numpy as np
import pandas as pd

from src.data import RESULTS

from .admission_select import CASES, POLICY
from .common import bootstrap, write
from .reread_times import interval

MEASURES = ("complete", "fraction", "reward", "words", "shown", "lost", "empty")


def score(a, choices, part):
    by = ["mode", "subset", "cap", "method"]
    table = a.groupby(by, as_index=False).agg(
        {**{k: "mean" for k in MEASURES}, "book": "count", "n": "sum"}
    )
    write(f"admission_{part}", table.to_dict("records"))
    contrasts = []
    for (mode, sub, cap), panel in a.groupby(["mode", "subset", "cap"]):
        if sub not in ("primary", "hop4", "corrected", "denominator"):
            continue
        key = choices["nested" if mode == "independent" else mode]
        other = (
            a[(a["mode"] == "independent") & (a.subset == sub) & (a.cap == cap)]
            if mode == "nested"
            else None
        )
        candidates = {
            k: v.sort_values("book").set_index("book") for k, v in panel.groupby("method")
        }
        if other is not None:
            for k, v in other.groupby("method"):
                candidates["fresh/" + k] = v.sort_values("book").set_index("book")
        for role in ("primary", "one", "two", "best"):
            method = key[role]["method"]
            x = candidates[method]
            for label, y in candidates.items():
                if method == label:
                    continue
                if label.startswith("fresh/") and label != "fresh/" + method:
                    continue
                if role != "primary" and label not in (
                    "full",
                    "full_large",
                    "quarter_blend",
                    "full_blend",
                    key["primary"]["method"],
                ):
                    continue
                if (cap not in (0, 1024) or sub != "primary") and (
                    role != "primary"
                    or label
                    not in (
                        "full",
                        "full_large",
                        "quarter_blend",
                        "full_blend",
                        "fresh/" + method,
                        key["best"]["method"],
                    )
                ):
                    continue
                assert x.index.equals(y.index) and (x.n == y.n).all()
                groups = np.where(x.index == 37, 35, x.index)
                for k in ("complete", "fraction", "reward"):
                    diff = x[k].values - y[k].values
                    mu, lo, hi = bootstrap(diff, groups, 5000)
                    contrasts.append(
                        dict(
                            mode=mode,
                            subset=sub,
                            cap=cap,
                            role=role,
                            method=method,
                            control=label,
                            measure=k,
                            n=x.n.sum(),
                            books=len(x),
                            estimate=x[k].mean(),
                            other=y[k].mean(),
                            gain=mu,
                            lo=lo,
                            hi=hi,
                            improved=int((diff > 0).sum()),
                            worse=int((diff < 0).sum()),
                        )
                    )
    write(f"admission_{part}_diff", contrasts)


def effort(a, proofs, part):
    rows = []
    pairs = []
    for (mode, method, policy), frame in a.groupby(["mode", "method", "policy"]):
        p = frame.set_index("book").sort_index()
        assert p.index.is_unique and not p.unresolved.any()
        n = p.n.sum()
        assert (p.tokens >= p.minimum).all() and (p["minimum"] >= p.forced_tokens).all()
        group = np.where(p.index == 37, 35, p.index)
        x = int(p.primary.max())
        assert (p.primary == x).all()
        if x:
            f = proofs[(proofs["mode"] == mode) & (proofs.policy == policy)]
            assert len(f) == n and (f.tokens >= f.best).all() and (f.reads >= f.fewest).all()
            assert f.tokens.sum() == p.tokens.sum() and f.reads.sum() == p.reads.sum()
        values = dict(
            mode=mode,
            method=method,
            policy=policy,
            primary=x,
            n=n,
            books=len(p),
            paid=p.tokens.sum(),
            minimum=p.minimum.sum(),
            full=p.full.sum(),
            forced=p.forced_tokens.sum(),
            share=p.tokens.sum() / p.full.sum(),
            floor=p.minimum.sum() / p.full.sum(),
            extra=p.tokens.sum() / max(1, p.minimum.sum()),
            reads=p.reads.sum() / n,
            fewest=p.minimum_reads.sum() / n,
            skipped=p.skips.sum() / n,
            matched=p.matched.sum() / n,
            mean_rounds=p.rounds.sum() / n,
            p95=np.percentile(f.rounds, 95) if x else np.nan,
            worst=f.rounds.max() if x else np.nan,
            p95cost=np.percentile(f.tokens / f.full, 95) if x else np.nan,
            mean_nodes=p.nodes.sum() / n,
            max_nodes=p.largest.max(),
            seconds=p.seconds.sum(),
            oracle=p.proof_time.sum(),
        )
        rows.append(values)
        if not x:
            continue
        others = {k: p[k] for k in ["full", "minimum", "forced_tokens"]}
        same = a[(a["mode"] == mode) & (a.primary == 1)]
        for k in ("minimum", "priority", "greedy", "upper", "batch4"):
            other = same[same.policy == k].set_index("book").loc[p.index]
            others["policy_" + k] = other.tokens
        for label, y in others.items():
            ratio, lo, hi = interval(p.tokens, y, group, "factor")
            pairs.append(
                dict(mode=mode, policy=policy, control=label, ratio=ratio, low=lo, high=hi)
            )
    write(f"admission_{part}_effort", rows)
    write(f"admission_{part}_ratios", pairs)


def main(part):
    def file(suffix):
        return pd.read_csv(RESULTS / f"admission_{part}_{suffix}.csv")

    choices = json.loads(POLICY.read_bytes())
    # Guard the two shared primary laws in this exact frozen experiment.
    assert choices["nested"]["primary"] == choices["single"]["primary"]
    a = file("books")
    assert set(a["mode"]) == set(CASES)
    score(a, choices, part)
    effort(file("work"), file("proofs"), part)
    b = a[(a.subset == "primary") & (a.cap == 1024) & (a["mode"] == "single")]
    for compare, names in [
        (
            "conditional",
            {
                "full_blend": "blend/base_every_32",
                "quarter_blend": "blend/count_two_4",
                "quarter_local": "local/whole_one_4",
            },
        ),
        ("completion_words", {"full": "full/fill_1", "full_large": "full_large/fill_1"}),
    ]:
        old = pd.read_csv(RESULTS / f"{compare}_{part}.csv")
        if "cap" in old:
            old = old[old.cap == 1024].rename(columns={"full": "complete"})
        old = old[old.subset == "primary"].set_index("method")
        for key, label in names.items():
            for k in ("complete", "fraction", "words"):
                np.testing.assert_allclose(
                    b[b.method == key][k].mean(), old.loc[label, k], atol=1.0e-10, rtol=0.0
                )
    print(part, len(a), len(file("independent")), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=["val", "test"])
    main(p.parse_args().part)
