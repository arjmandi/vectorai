"""Verify live identities and pair quality on the same articles, with no speed interpolation."""

import itertools
import sys

import numpy as np
import pandas as pd

from src.data import RESULTS, squad

from .common import write


def compare(phase):
    task = "test" if phase == "test" else "check"
    if phase not in ("pilot", "test"):
        raise ValueError("Check phase")
    name = "survey_live_" + phase
    summary = pd.read_csv(RESULTS / (name + ".csv")).set_index("method")
    with np.load(RESULTS / (name + ".npz")) as f:
        data = dict(f)
    labels = squad(task).cluster
    rows = data["full_score"][:, 0].astype(int)
    n = len(rows)
    ids = np.asarray(labels)[rows]
    groups, idx = np.unique(ids, return_inverse=True)
    count = np.bincount(idx)
    rng = np.random.default_rng(85531)
    weights = rng.multinomial(len(count), np.full(len(count), 1 / len(count)), 5000)
    den = weights @ count
    results = []
    for arm, q in summary.iterrows():
        a = data[arm + "_score"]
        mask = data[arm + "_mask"]
        shown = data[arm + "_offer"]
        np.testing.assert_array_equal(rows, a[:, 0])
        np.testing.assert_array_equal(a[:, 8], mask.sum(1))
        assert np.all(shown <= mask)
        assert np.all(shown[np.arange(n), a[:, -1].astype(int)])
        assert np.all(shown.any(1))
        assert abs(a[:, 5].mean() - q.f1) < 1e-10
        assert mask.sum() == q.visits and a[:, 9].sum() == q.tokens
        assert np.isclose(q.total, q.write + q.reload + q.warm) and q.padded >= q.tokens
        assert q.slots >= q.visits
        if arm != "flex":
            assert q.slots == q.batches * 32
        if q.conditional_contract:
            assert q.numerical_pass and q.protection
            assert np.all(q.different_calls == 0)
            assert (
                q.miss
                == np.any(
                    ~mask & data[("full_arc" if q.goal == "arc" else "full") + "_offer"], axis=1
                ).sum()
            )
    assert len(set(rows)) == n
    for goal in ("point", "arc"):
        active = summary[summary.goal == goal]
        for a, b in itertools.permutations(active.index, 2):
            u, v = active.loc[a], active.loc[b]
            x, y = data[a + "_score"], data[b + "_score"]
            same = (x[:, 1:4] == y[:, 1:4]).all(1)
            np.testing.assert_array_equal(x[same, 4:8], y[same, 4:8])
            rec = dict(
                method=a,
                reference=b,
                goal=goal,
                n=n,
                groups=len(groups),
                boot=len(den),
                speed=v.total / u.total,
                warm=v.warm / u.warm,
                calls=v.visits / u.visits,
                tokens=v.tokens / u.tokens,
                padding=v.padded / u.padded,
                changed=(~same).sum(),
                cost_delta=u.total - v.total,
                extra_speed_per_question=(v.warm - 2 * u.warm) / n,
                extra_write=2 * (u.write + u.reload) - v.write - v.reload,
                benefit=(x[:, 5] > y[:, 5]).sum(),
                loss=(x[:, 5] < y[:, 5]).sum(),
            )
            delta = x[:, 4:8] - y[:, 4:8]
            grouped = np.column_stack([np.bincount(idx, weights=d) for d in delta.T])
            draws = weights @ grouped / den[:, None]
            for j, k in enumerate(("em", "f1", "source", "supported")):
                rec[k] = delta[:, j].mean()
                rec[k + "_lo"], rec[k + "_hi"] = np.quantile(draws[:, j], [0.025, 0.975])
            results.append(rec)
    write(name + "_diff", results)
    print(
        phase,
        n,
        len(results),
        summary[["total", "visits", "miss", "changed", "f1", "source"]].to_string(),
        flush=True,
    )


if __name__ == "__main__":
    for phase in sys.argv[1:]:
        compare(phase)
