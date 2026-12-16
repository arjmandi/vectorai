from itertools import product

import numpy as np
import pytest

from src.horizon_stats import buy, draw, hull, interval, primary


@pytest.mark.parametrize("seed", range(140))
def test_best_mixture(seed):
    rng = np.random.default_rng(seed)
    obj = [(int(rng.integers(1, 21)), int(rng.integers(18)), str(i)) for i in range(13)]
    vertices = hull(obj)
    for budget in range(1, 22):
        if budget < min(c for c, _, _ in obj):
            with pytest.raises(ValueError):
                buy(vertices, budget)
            continue
        brute = max(
            [v for c, v, _ in obj if c <= budget]
            + [
                v + (w - v) * (budget - c) / (d - c)
                for (c, v, _), (d, w, _) in product(obj, repeat=2)
                if c < budget < d
            ]
        )
        offer = buy(vertices, budget)
        assert np.isclose(brute, offer.success)
        assert offer.cost <= budget and 0 <= offer.weight <= 1
    assert hull(obj) == hull(list(reversed(obj)))


def test_large_integers():
    h = 10**14
    assert hull([(h, 1, "a"), (h * 2, 2, "b"), (h * 3, 3, "c")]) == [(h, 1, "a"), (h * 3, 3, "c")]
    data = hull([(h, 1, "a"), (h * 2, 2, "b"), (h * 3 + 1, 3, "c")])
    assert len(data) == 3
    assert buy(data, 2 * h).left == "b"
    assert buy(data, 2 * h).right == "b"
    assert buy(data, 3 * h).right == "c"
    with pytest.raises(ValueError):
        hull([])


def test_primary():
    rows = []
    static = []
    names = [
        "native",
        "wide",
        "low",
        "tangent",
        "relative",
        "share_1_1",
        "published",
        "once",
        "v_change",
    ]
    for i in range(9):
        for k, name in enumerate(names):
            n = 16 + i
            rows.append(
                dict(
                    name=name,
                    article=i,
                    n=n,
                    hard_n=5,
                    hard_correct=k // 2,
                    bill=1.5,
                    serve=4.5 - 0.2 * k,
                    correct=10 + k // 2,
                    same=n - k // 3,
                    kl=k * n,
                    mac=n * 30_000_000_000_000,
                )
            )
        for k in range(4):
            static.append(
                dict(
                    name=f"s{k}",
                    n=n,
                    article=i,
                    ops=n * (k + 1) * 10_000_000_000_000,
                    same=n - 3 + k,
                )
            )
        static.append(
            dict(
                name="extra", article=i, n=n, ops=30_000_000_000_000 * n, same=n if i % 2 else n - 2
            )
        )
    r, m, d = primary(rows, static, 9, 301)
    assert sum(t["draws"] for t in m) == 301
    assert sum(t["observed"] for t in m) == 1
    assert len(r) == 5 and len(d) == 36
    assert np.isclose(r[0]["estimate"], -5)
    assert np.isclose(r[1]["estimate"], -1)
    assert np.isclose(r[2]["estimate"], -1)
    assert np.isclose(r[3]["estimate"], 6 / (6 - 7 * 0.2))
    assert np.isclose(r[4]["estimate"], -5)
    assert len(m) > 1
    with pytest.raises(ValueError):
        primary(rows, static[:-1], 9, 10)
    with pytest.raises(ValueError):
        primary([*rows, rows[0]], static, 9, 10)
    with pytest.raises(ArithmeticError):
        primary(rows, [dict(static[0], n=3)] + static[1:], 9, 10)


def test_resampling():
    a = draw(86)
    assert a.shape == (20001, 86) and np.all(a.sum(1) == 86)
    assert np.all(a[0] == 1)
    assert np.array_equal(a[:10], draw(86, 9))
    v = interval("name", "u", np.arange(102))
    assert v["estimate"] == 0 and np.isclose(v["lo95"], 3.5) and v["draws"] == 101
    with pytest.raises(ValueError):
        interval("t", "m", [3, np.nan])
