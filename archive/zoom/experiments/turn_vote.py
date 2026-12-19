"""Replay a causal retention vote and compare semantic scores over entire titles."""

from math import fsum
from time import perf_counter as clock

import numpy as np
import pandas as pd

from src.data import RESULTS
from src.turns import COSTS

from .common import score, write
from .turn_meaning import AXES, strings
from .turn_score import unknown

FIELDS = ("f1", "em", "cosine", *AXES, "abstain", "length", "limited")
COST = [f"step{c}" for c in COSTS]
BUYERS = ["consensus", "last", "first", "shortest", "longest"]


def choices(strings):
    """Use only the already supplied responses. Prefer earlier answers in a tie."""
    if not len(strings):
        raise ValueError("No views issued")
    ok = [i for i, t in enumerate(strings) if not unknown(t)]
    if not ok:
        return dict.fromkeys(BUYERS, 0)

    def mass(i):
        return fsum(score(strings[j], [strings[i]])[1] for j in ok if j != i)

    return dict(
        consensus=max(ok, key=mass),
        last=ok[-1],
        first=ok[0],
        shortest=min(ok, key=lambda i: len(strings[i].split())),
        longest=max(ok, key=lambda i: len(strings[i].split())),
    )


def views(data, texts):
    idx = data.set_index(["item", "method"])
    chosen = []
    cost = []
    for item in sorted(set(data["item"])):
        answers = [texts[item, c] for c in COST]
        for j in range(len(COST)):
            observed = answers[: j + 1]
            t = clock()
            output = choices(observed)
            elapsed = clock() - t
            cost.append(dict(item=item, level=j, n=len(observed), seconds=elapsed))
            # Reference scores are consulted only for grading and the upper bound.
            output["best"] = max(range(j + 1), key=lambda i: idx.loc[(item, COST[i]), "f1"])
            for name, lvl in output.items():
                source = idx.loc[item, COST[lvl]]
                chosen.append(
                    dict(
                        item=item,
                        method=f"{name}{COSTS[j]}",
                        picked=COSTS[lvl],
                        retained=lvl != j,
                        **source.to_dict(),
                    )
                )
    return pd.concat([data, pd.DataFrame(chosen)], ignore_index=True), cost


def groups(x):
    p = x[x.method == COST[0]].set_index("item")
    q = x[x.method == COST[-1]].set_index("item").loc[p.index]
    assert p.index.is_unique and (q.complete >= p.complete).all()
    return dict(
        all=p.index,
        primary=p.index[p.wave == 1],
        gained=p.index[q.complete > p.complete],
        always=p.index[p.complete == 1],
        never=p.index[q.complete == 0],
        both=p.index[(p.abstain == 0) & (q.abstain == 0)],
        **{f"hop{j}": p.index[p.hop == j] for j in range(1, 5)},
    )


def report(df):
    data = []
    records = []
    titles = np.sort(df.book.unique())
    assert len(titles) == 19
    draws = np.random.default_rng(4617).multinomial(19, np.full(19, 1 / 19), 5000)
    comparisons = [
        ("step1536", "step256"),
        ("gold", "step1536"),
        ("step1536", "memory"),
        ("gold", "memory"),
        ("step1024", "step256"),
        ("cap4", "free"),
    ]
    comparisons.extend((f"{k}{c}", f"step{c}") for k in (*BUYERS, "best") for c in COSTS[1:])
    comparisons.extend(("consensus1536", v) for v in ("step256", "last1536", "first1536"))
    for name, ids in groups(df).items():
        sub = df[df["item"].isin(ids)]
        sums = sub.groupby("method")[list(FIELDS)].mean()
        counts = sub.groupby("method").size()
        assert (counts == len(ids)).all()
        retained = sub.groupby("method").retained.mean()
        book = sub.drop_duplicates("item").set_index("item").loc[ids].book.to_numpy()
        weights = draws[:, np.searchsorted(titles, book)]
        valid = weights.sum(1) > 0
        weights = weights[valid]
        width = weights.sum(1, keepdims=True)
        for k, r in sums.iterrows():
            data.append(
                dict(
                    group=name,
                    method=k,
                    n=len(ids),
                    titles=len(set(book)),
                    **r.to_dict(),
                    retained=retained[k],
                )
            )
        # Stack all contrasts into one weighted matrix multiplication.
        f = sub.set_index(["method", "item"])[list(FIELDS)]
        used = {
            k: f.loc[k].loc[ids].to_numpy() for k in set(sum(([k, b] for k, b in comparisons), []))
        }
        delta = np.column_stack([used[k] - used[b] for k, b in comparisons])
        assert np.isfinite(delta).all()
        intervals = np.quantile((weights @ delta) / width, [0.025, 0.975], axis=0)
        for i, (k, b) in enumerate(comparisons):
            for j, metric in enumerate(FIELDS):
                slot = i * len(FIELDS) + j
                d = delta[:, slot]
                records.append(
                    dict(
                        group=name,
                        method=k,
                        base=b,
                        n=len(ids),
                        metric=metric,
                        value=sums.loc[k, metric],
                        control=sums.loc[b, metric],
                        diff=d.mean(),
                        lo=intervals[0, slot],
                        hi=intervals[1, slot],
                        higher=(d > 1.0e-8).sum(),
                        lower=(d < -1.0e-8).sum(),
                        draws=len(weights),
                    )
                )
    write("turn_vote", data)
    write("turn_vote_diff", records)


def run():
    data, texts, _ = strings()
    reference = pd.read_csv(RESULTS / "turn_meaning_test_items.csv")
    assert len(reference) == 2736 and not reference.duplicated(["item", "method"]).any()
    assert set(zip(data["item"], data.method, data.answer, strict=True)).issubset(
        set(zip(reference["item"], reference.method, reference.answer, strict=True))
    )
    z, prices = views(reference, texts)
    write("turn_vote_cost", prices)
    z.to_csv(RESULTS / "turn_vote_items.csv", index=False)
    report(z)
    print(z.method.nunique(), len(z), round(sum(v["seconds"] for v in prices), 5), flush=True)


if __name__ == "__main__":
    run()
