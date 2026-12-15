from itertools import product

import numpy as np
import pytest

from src.suggestions import complete, descriptors, mask, reading, score
from src.supplement import agenda, continue_reading, practical

CONFIG = dict(scale=1.0, null=0.5, center=13.0, limit=16.0)


def cases(seed):
    rng = np.random.default_rng(seed)
    b = np.sort(rng.normal(size=(64, 8)) * 5, 1)[:, ::-1]
    obs = rng.normal(size=(64, 8, 8)).astype("f")
    obs[:, :, 2] = 13 + obs[:, :, 2] * 8
    b[0] = 0
    obs[0] = 0
    return b, obs


@pytest.mark.parametrize("seed", range(11))
def test_no_hidden_information(seed):
    b, o = cases(seed)
    w, n, _ = complete(b, o, CONFIG)
    before = reading(b, o, n, CONFIG)
    first, h = descriptors(b, o, n, CONFIG)
    o[~mask(b.shape, n)] = np.nan
    np.testing.assert_equal(w, first)
    np.testing.assert_equal(before[:, 0], first)
    np.testing.assert_equal(before, reading(b, o, n, CONFIG))
    np.testing.assert_equal(h, descriptors(b, o, n, CONFIG)[1])


@pytest.mark.parametrize(
    "rule,cut", list(product(("risk", "gap", "spill", "extra"), (0, 0.1, 0.8, 1, 3)))
)
@pytest.mark.parametrize("style", ["direct", "robust"])
def test_online(rule, cut, style):
    b, o = cases(112)
    w, n, y = complete(b, o, CONFIG)
    policy = dict(signal=rule, threshold=cut, ordering=style)
    seen = np.zeros_like(b, int)

    def verify(rows, k):
        seen[rows, k] += 1
        return o[rows, k]

    order, counts, ans, risk = continue_reading(b, verify, CONFIG, policy)
    np.testing.assert_equal(order[:, 0], w)
    np.testing.assert_equal(seen, mask(b.shape, counts).astype(int))
    np.testing.assert_equal(ans, o[np.arange(len(b)), w])
    assert (counts >= n).all()
    if style == "direct":
        np.testing.assert_equal(order, reading(b, o, counts, CONFIG, 0.75, -1.25))
        if rule != "risk":
            seen.fill(0)
            z, k, x = practical(b, verify, CONFIG, policy)
            np.testing.assert_equal(z, order)
            np.testing.assert_equal(counts, k)
            np.testing.assert_equal(x, ans)
            np.testing.assert_equal(seen, mask(b.shape, counts).astype(int))
    if rule == "risk":
        assert (risk <= cut + 1.0e-12).all()
    if style == "robust":
        m = np.exp(b + y)
        a = np.take_along_axis(m, order, axis=1)
        r = (np.sort(m, 1)[:, ::-1].cumsum(1) - a.cumsum(1)) / m.sum(1, keepdims=True)
        assert np.all(r[:, [2, 4]].max(1) <= risk + 1.0e-12)
    if rule == "extra":
        np.testing.assert_equal(counts, np.minimum(n + np.ceil(cut), 8))


def test_unready():
    b, o = cases(112)
    with pytest.raises(ValueError):
        agenda(b, score(o[:, :1], CONFIG), 16)
    with pytest.raises(ValueError):
        reading(b, o, np.ones(len(o), int), CONFIG)
    with pytest.raises(ValueError):
        mask((2, 3), [1, 4])
    with pytest.raises(ValueError):
        practical(b, None, CONFIG, dict(signal="risk", ordering="robust", threshold=0))
