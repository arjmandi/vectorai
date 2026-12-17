from functools import lru_cache

import numpy as np
import pytest

from experiments.ash_grade import scores, select, sets
from experiments.ash_read import PRIMARY, choose
from experiments.ash_report import KEYS, LOOK, contrast, grid, read, sample
from src.ash import BASIC, HEAT
from src.yew import METHODS


def test_select():
    # Deliberately put the winners at opposite ends of the two priority lists.
    rows = [
        dict(stage="tune", index=PRIMARY, mode=k, n=2048, f1=1000 + (k in (BASIC[0], HEAT[-1])))
        for k in BASIC + HEAT
    ]
    assert [r["mode"] for r in select(rows) if r["chosen"]] == [HEAT[-1], BASIC[0]]
    rows[0]["stage"] = "check"
    with pytest.raises(ValueError):
        select(rows)


def test_opening():
    order = np.array([np.arange(8), np.arange(7, -1, -1), np.arange(7, -1, -1), np.arange(8)])
    hits = np.array([3, 5, 0, 9])[:, None] == np.arange(8)
    groups = sets(hits, order)
    assert groups["given"].tolist() == [True, True, True, False]
    assert groups["late"].tolist() == [True, True, False, False]
    assert groups["hard"].tolist() == [True, False, True, False]
    with pytest.raises(ValueError):
        sets(hits, order * 0)


def test_answers():
    n = 3
    pages = np.tile(np.arange(8), (n, 1))
    gold = pages == np.array([1, 4, 8])[:, None]
    groups = sets(gold, pages)
    raw = np.zeros((n, 8, 7))
    raw[:, :, 1] = 1
    raw[0, 1, 2] = 4
    raw[1, 2, 2] = 3
    raw[2, 2, 3] = -1
    q = choose(np.zeros_like(pages), raw)
    assert q.tolist() == [1, 2, 2]
    base = np.array([[1, 0, 1], [4, 0, 1], [1, 0, 1]])

    @lru_cache(maxsize=40)
    def assess(i, j, a, b):
        assert (a, b) == (0, 1)
        return (int(i == j), 0.25 * j)

    out = scores(np.arange(n), pages, raw, q, groups, gold, base, assess)
    np.testing.assert_array_equal(out["f1"], [0.25, 0.5, 0.5])
    np.testing.assert_array_equal(out["given"], [0.25, 1, 0])
    np.testing.assert_array_equal(out["hard"], [0, 0.5, 0])
    np.testing.assert_array_equal(out["source"], [True, False, False])
    np.testing.assert_array_equal(out["identical"], [True, False, False])
    with pytest.raises(ValueError):
        choose(pages, raw[:, :, :6])


@pytest.mark.parametrize("seed", range(8))
def test_paired(seed):
    a = np.ones((5, len(KEYS)))
    a[:, LOOK["n"]] = [2, 2, 6, 9, 10]
    a[:, LOOK["n_hard"]] = [0, 0, 0, 0, 2]
    a[:, LOOK["hard"]] = [0, 0, 0, 0, 1]
    b = a.copy()
    b[:, 4:] = 0
    p = sample(5, 200, seed)
    assert (p.sum(1) == 5).all()
    z = contrast(a, b, p)
    assert z["hard"] == 0.5 and z["lo_hard"] == 0.5 and z["hi_hard"] == 0.5
    assert z["valid_hard"] < 200
    assert z["f1"] == 5 / 29 and z["same"] == 5 / (29 * 8)
    assert z["valid_f1"] == 200
    w = contrast(b, a, p)
    assert np.isclose(z["lo_f1"], -w["hi_f1"])
    b[0, 0] += 1
    with pytest.raises(ValueError):
        contrast(a, b, p)


def example():
    out = []
    for j, key in grid():
        reader, rate = METHODS[j]
        for i in range(32):
            row = dict.fromkeys(KEYS, 0)
            row.update(
                stage="tune",
                index=j,
                mode=key,
                reader=reader,
                rate=rate,
                article=i,
                n=64,
                n_given=64,
                n_hard=4,
                n_late=3,
                same=512,
                earlier=512,
                possible=512,
                identical=64,
                source=64,
                given=52,
                supported=52,
                f1=52,
            )
            out.append(row)
    return out


@pytest.mark.parametrize(
    ("col", "value"),
    [
        ("gained", 1),
        ("same", 511),
        ("n", 63),
        ("f1", 49),
        ("late", 4),
        ("restored", 1),
        ("mass_error", 1),
        ("tv", 520),
    ],
)
def test_audit(col, value):
    rows = example()
    labels, v = read(rows, "tune")
    assert labels == grid() and v.shape == (119, 32, len(KEYS))
    rows[77][col] = value
    with pytest.raises(ValueError):
        read(rows, "tune")
