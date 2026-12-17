from itertools import combinations, combinations_with_replacement

import numpy as np
import pytest

from src.sequoia import ceildiv
from src.teak import Case, certificate, lower, violate


def sets(shape):
    n, m = shape
    for v in combinations_with_replacement(range(m + 1), n):
        k = tuple(reversed(v))
        yield k, np.arange(m)[None, :] >= np.asarray(k)[:, None]


@pytest.mark.parametrize("seed", range(80))
def test_separate(seed):
    rng = np.random.default_rng(seed)
    n, m = map(int, rng.integers(1, 7, 2))
    demand = rng.integers(0, 8, (n, m))
    b = 1 + seed % 9
    slot = rng.random((n, m)) * 6 / b
    data = {t: ceildiv(int(demand[x].sum()), b) - float(slot[x].sum()) for t, x in sets((n, m))}
    answers = list(violate(demand, slot, b, 12))
    assert abs(max(data.values()) - answers[0][0]) < 1.0e-10
    for v, path in answers:
        assert data[path] == pytest.approx(v, abs=1.0e-10)


def partitions(n, b):
    def one(a):
        if not a:
            yield []
            return
        for extra in combinations(a[1:], b - 1):
            ids = [a[0], *extra]
            for r in one([j for j in a if j not in ids]):
                yield ids + r

    return one(list(range(n)))


@pytest.mark.parametrize("seed", range(80))
def test_capacity(seed):
    rng = np.random.default_rng(seed)
    b = 1 + seed % 3
    n = b * 3
    sizes = np.sort(rng.integers(1, 6, (n, 2)), axis=1)[:, ::-1]
    c = Case(sizes, seed % 2, bool(seed % 4 < 2), b)
    solution = lower(c)
    bound, z = certificate(c, solution["bids"])
    assert z == solution["common"] and bound == solution["lower"]
    opt = min(c.charge(np.array(p)) for p in partitions(n, b))
    assert bound <= opt
    if solution["solved"] is not None:
        assert c.charge(solution["solved"]) >= opt
    for _ in range(12):
        counts = rng.multinomial(c.groups, np.full(len(c.boxes), 1 / len(c.boxes)))
        order = c.assign(counts)
        feasible = True
        for path, mask in sets(c.demand.shape):
            cells, count = c.cut(path)
            assert count == ceildiv(int(c.demand[mask].sum()), b) and np.array_equal(
                cells, mask[c.index]
            )
            if counts[cells].sum() < count:
                feasible = False
                break
        assert (order is not None) == feasible
        if feasible:
            assert opt <= c.charge(order) <= c.price @ counts


def test_bad():
    c = Case(np.array([[7, 4], [8, 3]], np.int64), 0, True, 2)
    with pytest.raises(ValueError):
        c.cut((0, 1))
    with pytest.raises(ValueError):
        certificate(c, [((1, 0), -1)])
    with pytest.raises(ValueError):
        c.assign(np.array([2]))


@pytest.mark.parametrize("seed", range(40))
def test_warm(seed):
    pytest.importorskip("highspy")
    from src.teak_warm import Engine, descend, transpose

    rng = np.random.default_rng(seed + 83)
    b = 1 + seed % 3
    n = b * 3
    sizes = np.sort(rng.integers(1, 8, (n, 2)), axis=1)[:, ::-1]
    c = Case(sizes, seed % 2, bool(seed % 4 < 2), b)
    for path, mask in sets(c.demand.shape):
        assert np.array_equal(
            mask.T,
            np.arange(mask.shape[0])[None, :]
            >= np.asarray(transpose(path, mask.shape[1]))[:, None],
        )
    e = Engine(c)
    result = e.root()
    a, common = certificate(c, result["bids"])
    price = min(c.charge(np.array(p)) for p in partitions(n, b))
    assert a == result["lower"] <= price
    assert common == result["common"]
    solution, high, steps = descend(e, 32, np.arange(n))
    assert high == c.charge(solution) == price and steps <= 32
