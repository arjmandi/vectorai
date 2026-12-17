import numpy as np
import pytest

from src.capacity import CONTROL, fixed
from src.capacity_grade import adjust, encode, fixed_columns, validate
from src.overtake import PREMIUMS
from src.trail import Access
from tests.test_accord import fixture
from tests.test_rescue import inventory


@pytest.mark.parametrize("n", (1, 7, 30, 51))
def test_weighted_prefix(n):
    rng = np.random.default_rng(n + 247)
    count = rng.integers(1, 7, n)
    owner = np.repeat(np.arange(n), 8 * count)
    rng.shuffle(owner)
    delta = rng.uniform(-1, 1, (len(owner), 4))
    weight = rng.integers(0, 5, (27, n))
    weight[0] = 1
    for budget in (0, 1, 7, 8, 15, 16):
        out = adjust(owner, delta, count, weight, budget)
        for t, w in enumerate(weight):
            cut = count.sum() * budget // 16
            prior = delta[:cut].T @ w[owner[:cut]]
            copied = np.repeat(delta, w[owner], axis=0)
            limit = (w @ count) * budget // 16
            assert out[t, 0] == limit - w[owner[:cut]].sum()
            np.testing.assert_allclose(out[t, 1:], copied[:limit].sum(0) - prior, atol=1e-10)
    with pytest.raises(ValueError):
        adjust(owner, delta, count, weight + 0.1, 16)
    delta[2, 0] = 2.0
    with pytest.raises(ValueError):
        adjust(owner, delta, count, weight, 16)


@pytest.mark.parametrize("seed", range(3))
def test_fixed_grades(seed):
    base, raw, _, _ = fixture(seed)
    book = inventory(seed)[3]
    codes = {}
    for u, v in PREMIUMS:
        codes.update(fixed(base, u, v, Access(raw)))
    t = np.stack([codes[k] for k in CONTROL])
    counts, table = encode(book, base.y, t)
    for k, r in zip(CONTROL, fixed_columns(counts, table), strict=True):
        u, v, _, d = CONTROL[k]
        from src.tilt import weights

        w = weights(base.locator, u, v)
        order = np.argsort(-base.p * w, axis=1, kind="stable")
        mask = np.sum(1 << order[:, :d], axis=1).astype(np.uint8)
        assert r == book.columns(book.score(mask, codes[k]))
    table[0, 2, 1] += 1
    with pytest.raises(ValueError):
        validate(counts, table)
