from itertools import product

import numpy as np
import pytest

from src.dahlia import ceiling, ledger, pack, paired, pools


def oracle(pairs, caps, need):
    opts = []
    for assignments in product(range(len(caps) + 1), repeat=len(pairs)):
        shown = []
        for i, c in enumerate(caps):
            cost = mask = 0
            for d, (m, w) in zip(assignments, pairs, strict=True):
                if d <= i:
                    cost += w
                    mask |= m
            if cost > c:
                break
            shown.append(mask.bit_count())
        else:
            opts.append(tuple(shown))
    works = [
        sum(w for keep, (_, w) in zip(on, pairs, strict=True) if keep)
        for on in product((0, 1), repeat=len(pairs))
        if int(
            np.bitwise_or.reduce(
                [m for keep, (m, _) in zip(on, pairs, strict=True) if keep], initial=0, dtype="i"
            )
        ).bit_count()
        == need
    ]
    return (
        tuple(map(max, zip(*opts, strict=True))),
        max(opts, key=lambda x: (sum(x), x)),
        max([x[:3] for x in opts], key=lambda x: (sum(x), x)),
        min(works, default=None),
    )


@pytest.mark.parametrize("seed", range(19))
def test_reference_search(seed):
    rng = np.random.default_rng(seed)
    need = int(rng.integers(1, 5))
    pairs = [(int(rng.integers(0, 1 << need)), int(rng.integers(1, 12))) for _ in range(seed % 6)]
    caps = (3, 6, 9, 13)
    z = ceiling(need, pairs, caps)
    assert (z.separate, z.joint, z.short, z.minimum) == oracle(pairs, caps, need)


def test_tension_and_aliases():
    z = ceiling(2, [(1, 2), (3, 3), (3, 8)], (2, 3, 6))
    assert z.separate == (1, 2, 2)
    assert z.short == (1, 1, 2)
    assert z.minimum == 3
    assert z.available == 2
    assert ceiling(3, [(1, 5), (2, 6)]).minimum is None


def test_blocked():
    for need, marks in [(5, []), (0, []), (2, [(8, 2)]), (1, [(1, 0)]), (2, [(1.5, 4)])]:
        with pytest.raises(ValueError):
            ceiling(need, marks)
    with pytest.raises(ValueError):
        ceiling(3, [], [1, 2, 2])


def test_pricing():
    c = np.array([[4, 4, 1, 1], [9, 9, 1, 2], [5, 4, 4, 1]])
    m = np.array([[0, 1, 1, 2], [1, 1, 2, 4], [1, 4, 4, 0]])
    a, b = pack(c, m, (2, 4, 6, 9))
    assert a.tolist() == [[2, 2, 2, 2], [1, 2, 2, 2], [0, 0, 1, 1]]
    assert b.tolist() == [[2, 2, 6, 6], [1, 3, 3, 3], [1, 1, 6, 6]]


def test_different_pools():
    c = np.array([5, 3, 1])
    ids = np.array([[[0, 1, -1], [0, 1, 2]], [[2, 1, -1], [1, 0, 2]]])
    m = np.array([[1, 0, 2], [1, 2, 0]])
    e, o, s, w = pools(np.array([2, 2]), m, c, ids, (1, 3), (3, 6, 9))
    assert e[0].tolist() == [[1, 1], [1, 1], [2, 2]]
    assert o[1, 2].tolist() == [[1, 2, 2], [1, 1, 2]]
    assert (s <= o[:, :-1]).all() and (w <= 9).all()
    ids[0, 0, 1:] = [-1, 1]
    with pytest.raises(ValueError):
        pools(np.array([2, 2]), m, c, ids, (1, 3), (3, 6, 9))


def test_ledger():
    assert ledger(np.ones(6), *[np.arange(6) > i for i in range(5)]).tolist() == [1] * 6
    with pytest.raises(ValueError):
        ledger(np.ones(1), *[np.array([i == 4]) for i in range(5)])


def test_best_in_draw():
    x = np.array([35, 37, 43])
    m = np.array([[1, 0], [1, 0], [0, 1]])
    v = paired(x, {"x": m})["x"]
    assert np.isclose(v[0], 200 / 3)
    assert len(v) == 10001 and np.isclose(v, 100).sum() > 4200
