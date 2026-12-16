from types import SimpleNamespace

import numpy as np
import pytest

from experiments.rooted_policy import AUTOMATIC, BIDS, SHARES, fraction, plan, validate
from experiments.rooted_select import choose, menu


def panel():
    rng = np.random.default_rng(12871)
    n = 7
    s = -np.sort(-rng.normal(size=(n, 512)), axis=1)
    x = SimpleNamespace(scores=s, original=-s, ids=np.tile(np.arange(512), (n, 1)))
    d = dict(
        pi=rng.dirichlet(np.ones(14), size=n),
        local=s[:, 3:],
        pairs=s[:, 3:],
        conditioned=rng.normal(size=(n, 8, 509)),
    )
    p = dict(mask=(0.0, 1.0), local=(0.75, 1.0), pairs=(0.75, 1.0), conditioned=(0.75, 1.0))
    return x, d, p


def test_branches_and_first_three():
    x, d, p = panel()
    out, _ = plan(x, d, p)
    assert np.array_equal(out["pairs"], out["start"])
    assert np.array_equal(out["given"][:, 0], out["none"])
    assert np.array_equal(out["given"][:, 1], out["first"])
    assert np.array_equal(out["given"][:, 7], out["every"])
    assert np.all(out["original"][:, 0] == 511)
    for k in (*AUTOMATIC, "given"):
        broken = out[k].copy()
        broken[..., 3] = broken[..., 2]
        with pytest.raises(ValueError):
            validate(dict(out, **{k: broken}), len(x.ids))


def test_equal_interruption_cost_per_edition():
    x, d, p = panel()
    out, _ = plan(x, d, p)
    labels = np.array([1, 1, 1, 3, 3, 3, 3])
    for share in SHARES:
        for depth in (8, 16, 32):
            avg = fraction(out, labels, share, "random", depth)
            for name in BIDS:
                actual = fraction(out, labels, share, name, depth)
                assert np.all((actual == 0) | (actual == 1))
                for b in np.unique(labels):
                    idx = labels == b
                    assert actual[idx].sum() == pytest.approx(avg[idx].sum())
    out["gap_8"][:] = 0
    np.testing.assert_array_equal(fraction(out, labels, 25, "gap", 8), [1, 0, 0, 1, 0, 0, 0])


def test_likelihood_menu_ties_and_missing_cells():
    grid = [dict(family=a, beta=b, temperature=c, loss=2.0) for a, b, c in menu()]
    result = choose(list(reversed(grid)))
    assert all(v["temperature"] == 0.65 for v in result)
    assert result[-1]["beta"] == 0.25
    with pytest.raises(ValueError):
        choose(grid[:-1])
    with pytest.raises(ValueError):
        choose(grid + [grid[0]])
