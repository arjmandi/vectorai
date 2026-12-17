import numpy as np
import pytest

from experiments.defer_live import orders
from experiments.defer_live_grade import inspect_current
from experiments.guten_live_report import COLUMNS, PAID
from experiments.sparse_live import ALL, PRIMARY, schedule
from experiments.sparse_live_report import summary
from src.defer import acquire


def test_precommitted_schedule():
    items = schedule()
    names = list(items)
    assert len(names) == 12 and items[PRIMARY][1].family == "second"
    assert items[ALL][1].minimum == 32
    seq = list(orders(range(60), items))
    assert sorted(k for k, _ in seq) == list(range(60))
    for k in names:
        slots = [v.index(k) for _, v in seq]
        assert np.all(np.bincount(slots) == 5)


def test_service_branch_ledger():
    rng = np.random.default_rng(515)
    for _, rule in schedule().values():
        s = rng.normal(size=(30, 32))
        y = rng.uniform(-1, 1, s.shape)
        v = acquire(rule, s, lambda i, j, y=y: y[i, j])
        work = v.seen[..., None] * np.array([128, 1])
        expansion = np.ones_like(s, dtype=int)
        item = dict(history=v.turns, work=work, expanded=expansion)
        size = int(v.counts.sum())
        stats = dict(
            questions=30,
            method=rule.name,
            rounds=v.turns.max(),
            pairs=size,
            tokens=size * 128,
            padded=size * 128,
            batches=size,
            calls=size,
            reply=size,
            syntax=s.size - size,
            waves=1,
            solves=60,
        )
        inspect_current(item, stats, rule)
        with pytest.raises(ValueError):
            inspect_current(item, dict(stats, reply=size + 1), rule)


@pytest.mark.parametrize("sparse_ok", [False, True])
def test_matching_preparation_and_fresh_qualification(sparse_ok):
    names = list(schedule())
    n = len(names)
    a = np.zeros((60, n, 30, 3), bool)
    a[..., -1] = True
    a[:, :, :15, 1] = True
    fixed = names.index("dense.fixed4")
    j = names.index(PRIMARY)
    prices = np.full((60, n), 10.0)
    prices[:, j] = 2.0
    prices[:, fixed] = 5.0
    prices[:, names.index("pair.fixed32")] = 1.0
    a[:, names.index("pair.fixed32")] = False
    if not sparse_ok:
        a[:, names.index("product.fixed8")] = False
    costs = {k: np.ones((60, n)) for k in (*PAID, *COLUMNS, "syntax", "reply", "waves")}
    costs["seconds"] = prices
    base = {
        k: np.ones(60)
        for k in (
            "parsing",
            "setup",
            "encoding",
            "load",
            "text",
            "dictionary",
            "library",
            "offsets",
            "vectors",
        )
    }
    base["encoding"] *= 50
    old = a[:, :1].copy()
    old[:36, 0, 15, 1] = True
    result = summary(
        dict(hits=a, starts=np.zeros_like(a)),
        names,
        costs,
        base,
        dict(methods=["bounded"], hits=old),
    )
    t = {r["condition"]: r for r in result["limits"] if r["method"] == PRIMARY}
    assert t["warm"]["sample"] and not t["new"]["sample"]
    assert t["warm"]["control"] == names[fixed]
    assert t["new"]["control"] == ("product.fixed8" if sparse_ok else names[fixed])
    assert t["warm"]["ratio"] == 2.5
    assert t["new"]["ratio"] == (12 if sparse_ok else 57) / 54
