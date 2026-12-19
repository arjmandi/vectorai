from itertools import product

import numpy as np
import pytest

from src.marker_channel import binned, features, forecast, revise, signal
from src.marker_plan import UNITS, all_plans, ideal, panels, random_plan


class Book:
    keys = ["a", "b"]
    ptr = np.array([0, 2, 4, 6])
    words = np.array([2, 10, 3, 7, 9, 1])
    cues = words < 5

    def __len__(self):
        return 3


def sample(seed):
    g = np.random.default_rng(seed + 905)
    b = Book()
    results = {k: g.random((6, 2)) for k in ("shared", "lexical", "one_new", "first", "one_direct")}
    lo = np.arange(12).reshape(6, 2).reshape(3, 2, 2).transpose(0, 2, 1).reshape(6, 2)
    hi = lo + 1
    hi[::2] += 1
    results.update(lower=lo, upper=hi, text=np.arange(12) // 4, topic=np.arange(12) // 2 % 2)
    x = features(b, results)
    model = {
        "prior": g.normal(size=x.features.shape[1]) * 0.05,
        "direct": g.normal(size=x.features.shape[1] + 11) * 0.03,
        "yes": g.normal(size=(x.small.shape[1], 10)) * 0.5,
        "no": g.normal(size=(x.small.shape[1], 10)) * 0.45,
    }
    sets = panels(b, results, [np.array([2, 1]), np.array([0])])
    pred = forecast(x, model)
    return g, b, results, x, model, sets, pred


@pytest.mark.parametrize("seed", range(40))
def test_purchases(seed):
    g, b, r, x, model, sets, pred = sample(seed)
    method = "plain" if seed % 2 else "corrected"
    reads, shown, price, rows, _ = all_plans(sets, r, pred, method, 2)
    assert np.isfinite(price).all() and all(v["gap"] < 1e-8 for v in rows)
    reads["random"], shown["random"] = random_plan(sets, 12, 12, 2, seed)
    assert len(shown) == len(UNITS) + 1
    specialist = g.random(12)
    complete = revise(x, model, specialist)
    bins = binned(pred[method], pred["yes"], pred["no"], specialist)
    for k, v in reads.items():
        assert sum(v[4:]) <= 4 and sum(v[:4]) <= 2
        mask = np.array(
            [
                v[start:stop].all()
                for start, stop in zip(r["lower"].ravel(), r["upper"].ravel(), strict=True)
            ]
        )
        assert np.array_equal(shown[k], mask)
        if k == "statement":
            assert (v[::2] == v[1::2]).all()
        poison = np.where(mask, specialist, np.nan)
        assert np.allclose(revise(x.take(mask), model, poison[mask]), complete[mask])
        update = binned(pred[method][mask], pred["yes"][mask], pred["no"][mask], poison[mask])
        assert np.allclose(update, bins[mask])
        if not mask.all():
            with pytest.raises(ValueError):
                revise(x, model, poison)
    assert np.array_equal(signal(np.array([0.0, 1.0])), [0, 9])


@pytest.mark.parametrize("seed", range(80))
def test_retrospective_optimum(seed):
    g, b, r, x, model, sets, pred = sample(seed)
    y = g.random(12) > 0.6
    take = g.random(12) > 0.3
    y[0] = take[0] = True
    a = g.random(12) > 0.45
    z = g.random(12) > 0.5
    bill = 2 + seed % 5
    result = ideal(sets, bill, y, take, a, z)
    plans = np.array(list(product([0, 1], repeat=12)), bool)
    plans = plans[(plans[:, :4].sum(1) <= 4 // bill) & (plans[:, 4:].sum(1) <= 8 // bill)]
    rec = np.column_stack(
        [
            plans[:, start:stop].all(1)
            for start, stop in zip(r["lower"].ravel(), r["upper"].ravel(), strict=True)
        ]
    )
    claim = np.where(rec, z, a) & take
    f = 2 * (claim & y).sum(1) / (claim.sum(1) + (y & take).sum())
    assert result["lower"] == pytest.approx(f.max())
    assert result["upper"] == pytest.approx(f.max())
