import numpy as np
import pytest

from src.census import solve
from src.census_positions import generate, positions
from src.membership import vocabulary


@pytest.mark.parametrize(
    "kind", ["equal", "random", "peaks", "rising", "perturbed", "ties", "falling"]
)
@pytest.mark.parametrize("n", [1, 2, 3, 7, 13, 28, 40])
def test_positional_certificate(kind, n):
    rng = np.random.default_rng(n + 7629)
    if kind == "ties":
        s = rng.integers(-2, 3, (n, 2)).astype(float)
    elif kind == "falling":
        s = -generate("rising", n)
    else:
        s = generate(kind, n)
    full = positions(s, 0.2, dense=True)
    words = solve(s, vocabulary(list(map(str, range(n)))), 0.0, dense=True)
    ref = dict(zip(map(tuple, words.spans), words.conditional, strict=True))
    assert np.allclose(
        full.conditional, [ref[t] for t in map(tuple, full.spans)], atol=1e-12, rtol=0.0
    )
    assert len(full.spans) == n * (n + 1) // 2
    for translate in (False, True):
        fast = positions(s, 0.2, translate=translate)
        pairs = list(map(tuple, fast.spans))
        assert len(set(pairs)) == len(pairs)
        assert pairs == sorted(pairs, key=lambda t: (t[1] - t[0], t[0]))
        assert np.allclose(fast.conditional, [ref[t] for t in pairs], atol=1e-12, rtol=0.0)
        assert set(k for k, v in ref.items() if v.max() >= 0.2) <= set(pairs)
        assert fast.work["passed"] <= 4 * (n + 3) / 0.2 / (1.0 - 1e-7)
        assert fast.work["inspected"] <= 4 * n + 2 * fast.work["passed"]
        if translate and kind in ("equal", "rising", "falling"):
            assert fast.work["stationary"] == 1
            assert fast.work["leaders"] == (n if kind == "rising" else 1)
        if not translate and kind in ("rising", "perturbed"):
            assert fast.work["leaders"] == n * (n + 1) // 2
        if n > 1 and kind == "perturbed":
            assert not fast.work["stationary"]
        k = min(4, n + 1)
        for w in [
            *np.eye(4)[:k],
            *np.pad(rng.dirichlet(np.ones(k), size=10), ((0, 0), (0, 4 - k))),
        ]:
            v, e = full.probabilities(w)
            p, u = fast.probabilities(w)
            assert e == u and p.max() == pytest.approx(v.max(), abs=1e-11)
            for price in (0.2, 0.325, 0.8):
                idx = fast.plan(w).choose(price)
                ids = full.plan(w).choose(price)

                def performance(x, i, price=price, e=e):
                    return x[i].sum() - len(i) * price if len(i) else e - price

                assert performance(p, idx) == pytest.approx(performance(v, ids), abs=1e-11)
                if kind not in ("peaks", "ties"):
                    assert np.array_equal(fast.spans[idx], full.spans[ids])


def test_safety():
    with pytest.raises(ValueError):
        positions(np.zeros((2, 2)), 0.0)
    with pytest.raises(ValueError):
        positions(np.array([[np.inf, 0.0]]))
    with pytest.raises(ValueError):
        generate("other", 4)
    with pytest.raises(ValueError):
        positions(generate("rising", 60), translate=False, maximum=10)
