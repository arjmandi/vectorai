from dataclasses import replace

import numpy as np
import pytest

from src.menu_bound import amount
from src.overtake import BONUS, PREMIUMS, Policy, Reader, fit
from src.yardstick import BASE, pack, replay, split, validate
from tests.test_overtake import Visible
from tests.test_tilt import example


@pytest.mark.parametrize("seed", range(11))
def test_roundtrip(seed):
    x, raw, book = example(374 + seed, n=44)
    book = replace(
        book,
        article=np.arange(book.n) % 4,
        quality=np.random.default_rng(seed).random(book.quality.shape),
    )
    a = Visible(x, seed, False)
    u, v = PREMIUMS[seed % len(PREMIUMS)]
    r = Reader(a, fit(raw, book.truth[:, 1::2]))
    order, code = replay(x.y, a.values["source"], u, v, raw)
    profiles = [("field", u, v)]
    assert not validate(x.y, raw, order[None], code[None], profiles=profiles)
    d, grades = pack(book, code[None])
    assert np.array_equal(d.sum(0), book.flags.sum(0))
    total = grades.sum(0)
    for k in range(9):
        for j in range(len(BONUS)):
            p = Policy("field", "trade", "shortfall", u, v, j, 0, 0)
            out = r.replay(raw, p, k)
            assert np.array_equal(out.code, code[:, j, k])
            cell = total[j * 9 + k]
            true = book.quality[np.arange(book.n), out.code]
            for group, col in [(0, 0), (2, 3), (3, 5)]:
                exact = (int(cell[col]) * BASE + int(cell[col + 1])) * 10000
                assert exact == sum(amount(t) for t in true[book.flags[:, group]])
            assert cell[2] == book.truth[np.arange(book.n), out.code].sum()
    code[0, 0, 1] = 0
    with pytest.raises(ValueError):
        validate(x.y, raw, order[None], code[None], profiles=profiles)


def test_large():
    block = split(np.full(10570, np.nextafter(1.0, 0.0))).sum(0)
    assert (int(block[0]) * BASE + int(block[1])) * 10000 == 10570 * amount(
        float(np.nextafter(1.0, 0.0))
    )
    with pytest.raises(ValueError):
        split([2.0**-100])
    with pytest.raises(ValueError):
        split([1.01])
