from dataclasses import replace

import numpy as np
import pytest
from scipy.special import expit

from src.beacon_field import SIZE
from src.overtake import BONUS, FEES, PREMIUMS, PRICES, RULES, Policy, Reader, chance, fit
from src.overtake_grid import Paths
from src.tilt import weights
from src.tilt_grid import SCALE
from tests.test_tilt import example


class Visible:
    def __init__(self, x, seed, tied):
        self.y = x.y
        self.n = x.n
        self.leader = x.pointer
        rng = np.random.default_rng(seed + 3456)
        self.values = dict(
            source=(
                np.full((x.n, 8), 0.13) if tied else rng.beta(0.2, 2, (x.n, 8)).clip(1e-6, 0.99999)
            ),
            shortfall=rng.random(x.n),
            repair=rng.random(x.n),
        )
        self.tied = tied

    def after(self, i, j, observation):
        if self.tied:
            return np.full(len(i), 0.5)
        return expit(self.y["prior"][i, j] + 0.6 * observation[:, 2] - 0.1 * observation[:, 3])


@pytest.mark.parametrize("seed", range(19))
def test_law(seed):
    rng = np.random.default_rng(108810 + seed)
    x = np.sort(rng.integers(-20, 25, size=32) / 8)
    x[:8] = x[4]
    base = rng.random((8, 8))
    offset = rng.random((8, 8))
    marks = base + 1.5 * x[rng.integers(32, size=(8, 8))] + offset
    earlier = rng.random((8, 8)) < 0.5
    for v in [marks, np.nextafter(marks, np.inf), np.nextafter(marks, -np.inf), rng.random((8, 8))]:
        a = chance(x, base, offset, v, earlier)
        diff = (base[:, :, None] + 1.5 * x + offset[:, :, None]) - v[:, :, None]
        np.testing.assert_array_equal(a, ((diff > 0) | ((diff == 0) & earlier[:, :, None])).mean(2))
    flat = np.full((2, 5), 1e38)
    assert np.all(chance(x, flat, flat, 2 * flat, np.ones((2, 5), bool)) == 1)


@pytest.mark.parametrize("seed", range(7))
@pytest.mark.parametrize("rule", RULES)
def test_reader(seed, rule):
    k = seed + 39
    x, raw, book = example(k, n=49)
    tied = seed == 0
    if tied:
        x.y["prior"].fill(0)
        raw[:, :, 2:4] = 0
    obj = Visible(x, k, tied)
    if tied:
        # Keep the original free candidate fixed in both computations.
        obj.values["shortfall"].fill(0.5)
    reader = Reader(obj, fit(raw, book.truth[:, 1::2]))
    paths = Paths(reader, raw)
    u, v = PREMIUMS[seed]
    tilt = seed % len(BONUS)
    base = Policy("field", rule, "shortfall", u, v, tilt, 0, 0)
    w = weights(reader.locator, u, v)
    risk = reader.start(w, base.reason)
    path = paths.get(rule, u, v, tilt)
    a = [0, 1, 25, 36, 49, 60, 74]
    b = [0, 8, 22, 32, 41, 49, 67, 73]
    data = path.events(book, reader.pointer, continuation=np.array(PRICES)[b])
    total = data.accumulate(risk, np.array(FEES)[a])[:, :, 0, :]
    for h, entry in enumerate(a):
        for j, price in enumerate(b):
            mask, code, trace = path.simulate(reader.pointer, risk, FEES[entry], PRICES[price])
            scores = book.score(mask, code)
            t = total[h, j]
            assert t[0] == scores["reads"].sum() and t[1] == scores["tokens"].sum()
            for measure in range(4):
                z = scores["source_delta" if measure == 1 else "f1_delta"][book.flags[:, measure]]
                assert (
                    t[measure + 2] == z.sum() * SCALE and t[measure + 6] == np.abs(z).sum() * SCALE
                )
            if (h + j) % 4 == 0:
                paths.check(raw, replace(base, start=entry, step=price))
    for count in range(9):
        fixed = reader.replay(raw, base, count)
        assert np.all(SIZE[fixed.act.mask] == count)
    r = replace(base, start=36, step=44)
    out = reader.replay(raw, r)
    alternate = raw.copy()
    mask = out.act.mask[:, None] & (1 << np.arange(8))
    alternate[:, :, 2:5][mask == 0] += 42.0
    again = reader.replay(alternate, r)
    np.testing.assert_array_equal(out.act.trace, again.act.trace)
    np.testing.assert_array_equal(out.code, again.code)
    with pytest.raises(ValueError):
        reader.replay(raw, replace(base, tilt=9))
    with pytest.raises(ValueError):
        reader.replay(raw, base, 9)
