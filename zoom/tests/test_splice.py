import numpy as np
import pytest
from rapidfuzz.distance import LCSseq

from experiments.splice import Problem, collect, describe, engines, stress


@pytest.mark.parametrize(
    "m", [0, 1, 7, 8, 9, 62, 63, 64, 65, 66, 127, 128, 129, 257, 512, 1025, 2049, 8193]
)
def test_direct_gain(m):
    p = stress(m, "repeats", 11)
    rng = np.random.default_rng(m)
    groups = p.units
    groups[0] = ()
    groups[-1] = ("unknown",)
    on = np.vstack([p.active, rng.random((8, 11)) < 0.34])
    p = Problem("r", "random", groups, p.target, on)
    glim = np.zeros_like(on, dtype="i")
    before = np.zeros(len(on), dtype="i")

    def score(bits):
        x = [v for yes, u in zip(bits, groups, strict=True) if yes for v in u]
        return LCSseq.similarity(x, p.target)

    for k, row in enumerate(on):
        before[k] = score(row)
        for j in range(len(row)):
            a = row.copy()
            a[j] = not a[j]
            sign = -1 if row[j] else 1
            glim[k, j] = sign * (score(a) - before[k])
    for fn in engines().values():
        g, b = p.execute(fn, "codes")
        np.testing.assert_array_equal(g, glim)
        np.testing.assert_array_equal(b, before)


@pytest.mark.parametrize("fn", ["join", "replay", "dense"])
def test_empty_and_invalid(fn):
    f = engines()[fn]
    p = Problem("e", "empty", [(), (), ()], (), np.ones((2, 3), bool))
    g, b = p.execute(f, "words")
    assert not g.any() and not b.any()
    with pytest.raises(ValueError):
        f(p.x, [0, 0, -1, 0], p.y, p.active)
    with pytest.raises(ValueError):
        f(p.x, p.p, p.y, p.active.T)
    with pytest.raises(ValueError):
        f(p.x, np.array([], dtype="i"), p.y, p.active)


def test_timing_contract():
    desc, rows = collect([stress(129, "mixed", 11), stress(5, "mixed", 23)], 2)
    result = describe(desc, rows, 2)
    assert len(result) == 6 and len(rows) == 24
    assert {v["comparisons"] for v in result} == {170}
    assert all(v["ratio"] > 0 for v in result)
    with pytest.raises(ValueError):
        describe(desc, rows[1:], 2)
    with pytest.raises(ValueError):
        describe(desc, rows + rows[:1], 2)
