from itertools import product

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("tokenizers")

from experiments import forum_invoice as bill
from experiments.forum_cases import Grade, Input, blocks
from experiments.forum_eval import peer, second
from src.discount_curve import discounts
from src.forum_zoom import menu
from src.review_discount import Forecast, features, labels


def sample(seed, n):
    rng = np.random.default_rng(seed)
    ids = np.stack([rng.choice(100, 32, replace=False) for _ in range(n)])
    title = rng.normal(size=ids.shape)
    body = title + rng.normal(size=ids.shape)
    q = rng.integers(10, 30, size=ids.shape)
    x = Input(
        "android",
        "full",
        ids,
        rng.integers(1, 514, size=(n, 32, 4)),
        title,
        body,
        q,
        q + rng.integers(5, 300, size=ids.shape),
    )
    hit = rng.random(ids.shape) < 0.08
    count = 1 + hit.sum(1)
    g = Grade(
        hit,
        count,
        hit.sum(1) / count,
        ~hit[:, :4].any(1),
        hit / discounts(10).cumsum()[count.clip(max=10) - 1, None],
    )
    return x, g


class Always:
    def predictions(self, paid, keys):
        m, d = paid.title.shape
        idx = np.arange(len(menu(d)))
        return {key: np.broadcast_to(idx * 0.0001, (m, len(idx))).copy() for key in keys}


@pytest.mark.parametrize("view", ["a", "full"])
def test_invoice_without_files(monkeypatch, tmp_path, view):
    n = 3
    if view == "a":
        b, g = sample(888, 128)
        model = Forecast.fit(features(b.positions), labels(g.y, g.count), b.full)
    else:
        model = {k: Always() for k in (4, 8, 16, 32)}
    names = ["synthetic" + str(i) for i in range(n)]
    from experiments import forum_eval as e

    for target in (e, bill):
        monkeypatch.setattr(target, "store", lambda name, tag: tmp_path / (name + tag + ".npz"))
    monkeypatch.setattr(bill, "TASKS" if view == "a" else "TEST", names)
    monkeypatch.setattr(bill, "RESULTS", tmp_path)
    monkeypatch.setattr(bill, "DRAWS", 7)
    rows = []
    for i, name in enumerate(names):
        x, g = sample(i, [51, 26, 2][i])
        x.name = name
        if view == "a":
            r = peer(x, g, model)
            for sl in blocks(len(x.ids)):
                w = np.concatenate(r.counts, axis=1)[sl]
                keys = r.fixed + r.schedule
                a = w[:, keys.index("adaptive|8")].sum()
                b = w[:, keys.index("adaptive_permuted|8")].sum()
                np.testing.assert_allclose(a, b)
        else:
            keys = "all transfer direct matched blind blend neighbors maximum margin simple constant oracle best_oracle"
            r = second(
                x,
                g,
                model,
                {k: ("oracle" if "oracle" in k else "pooled") + "@8" for k in keys.split()},
            )
        rows.extend(r.rows)
    result = {}
    monkeypatch.setattr(bill, "write", lambda k, v: result.update({k: v}))
    import pandas as pd

    pd.DataFrame(rows).to_csv(tmp_path / (r.tag + "_tasks.csv"), index=False)
    bill.invoice(view)
    diff = result[r.tag + "_diff"]
    assert sum(a["primary"] for a in diff) == 3
    for a in diff:
        assert np.isclose(a["score"] - a["control"], a["difference"])
        assert a["query_family_lo"] <= a["query_lo"] <= a["query_hi"] <= a["query_family_hi"]
        assert a["domain_family_lo"] <= a["domain_lo"] <= a["domain_hi"] <= a["domain_family_hi"]


@pytest.mark.parametrize("seed", range(47))
def test_retrospective_mixture(seed):
    rng = np.random.default_rng(seed)
    keys = [f"full_{i}" for i in range(7)] + ["test"]
    y = rng.random((1, len(keys)))
    price = rng.integers(0, 20, size=y.shape).astype(float)
    price[0, 0] = 0
    p = price[0, -1]
    result = bill.bills([y, price, price], "b", keys, 7)
    best = max(y[0, :7][price[0, :7] <= p])
    for i, j in product(range(7), repeat=2):
        a, b = price[0, [i, j]]
        if a < p < b:
            v = (p - a) / (b - a)
            best = max(best, (1 - v) * y[0, i] + v * y[0, j])
    for value in result.values():
        np.testing.assert_allclose(value, [[best]])
