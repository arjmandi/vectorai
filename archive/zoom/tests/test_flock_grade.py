from types import SimpleNamespace

import numpy as np
import pytest

from src.breadth import first
from src.extent import BUDGET, allocate
from src.flock_grade import SHARED, paired, set_rows, shelf, versions
from src.flock_view import METHODS, REFERENCES
from src.reciprocal_grade import populations


def test_scheduled():
    book = np.repeat(np.r_[24:37, 38:44], 10)
    r = np.random.default_rng(591)
    n = len(book)
    need = np.tile([1, 1, 1, 2, 2, 3, 3, 4, 4, 4], 19)
    bits = np.zeros((n, 604), "B")
    for j in range(n):
        positions = r.choice(bits.shape[1], need[j], replace=False)
        bits[j, positions] = 1 << np.arange(need[j])
    p = SimpleNamespace(book=book, ticket=np.arange(n), need=need, support=bits)
    mask = populations(
        dict(book=book, four=need == 4, one=need == 1, mapped=need != 0, omitted=need == 0)
    )

    def ranked():
        return np.array([r.choice(bits.shape[1], size=512, replace=False) for _ in range(n)])

    paid = ranked()
    rows = {"paid": first(bits, need, paid)}
    for k in SHARED:
        for tag, v in versions(k, ranked(), paid):
            rows[tag] = set_rows(v, p)
    old = allocate(p, r.random((n, len(BUDGET) - 1)).cumsum(1) / 100)
    paths, levels, v = shelf(rows, book, mask, old)
    assert len(paths) == len(BUDGET) * 13 and len(levels) == 26
    for k in SHARED:
        for z in ("fixed", "protected", "floor", "reuse"):
            assert np.min(np.diff(v[k + "_" + z], axis=1)) >= -1e-14
        assert np.min(v[k + "_protected"][:, 96 - 8, :] - v["paid"][:, 64 - 8, :]) >= -1e-14
        np.testing.assert_array_equal(v[k + "_fixed"][:, 32 - 8], v[k + "_protected"][:, 32 - 8])
    screens = {
        (k, a, b): r.random((n, 2))
        for k in (*METHODS, *REFERENCES)
        for a, b in (("zoom", 4096), ("rank", 32))
    }
    u = paired(screens, v, book, mask, draws=500)
    assert len(u) == 29
    assert all(t["low"] <= t["change"] <= t["high"] for t in u)
    with pytest.raises((ArithmeticError, ValueError)):
        shelf(rows, book, mask, old + 5)
