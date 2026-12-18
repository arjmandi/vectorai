import numpy as np

from src.mango_grade import FIELDS
from src.papaya import ARMS
from src.papaya_grade import ORDER, SHAPE, TOTAL, Study, choose, decode, index, positions
from src.papaya_stats import fixed_detail
from src.quince_fixed import SIZE


def toy():
    rng = np.random.default_rng(815)
    n = 16
    limit = np.ones((n, 3), "i")
    cluster = np.arange(n)
    order = np.stack([rng.permutation(n) for _ in ORDER]).astype("u2")
    depth = rng.integers(1, 9, (len(ARMS), n), dtype="u1")
    free = rng.uniform(size=(54, n, len(FIELDS)))
    free[:, :, 6] = 0
    pay = rng.uniform(size=(len(ARMS), n, 8, len(FIELDS)))
    pay[:, :, :, 6] = np.arange(1, 9)
    return Study(limit, cluster, order, depth, free, pay)


def test_same_cost_without_foreknowledge():
    book = toy()
    for i in [*positions().values(), 0, TOTAL - 1]:
        assert index(*decode(i)) == i
        result = book.paths(i)
        assert np.all(result[:, :, 6].sum(1) == result[0, :, 6].sum())
    assert fixed_detail(SIZE)["depth"] == 1 and fixed_detail(SIZE + 111)["depth"] == 8


def test_tuning_floor_and_equal_ties():
    x = np.zeros((*SHAPE, len(FIELDS)), "d")
    x[1, 2, 1, :, :4] = 8.0
    x[1, 2, 1, :, 6] = 4
    x[0, 0, 0, :, :4] = 7.0
    x[0, 0, 0, :, 6] = 1
    picks = choose(x.reshape(TOTAL, -1), np.ones((8, 3), "i"), np.ones(4))
    assert decode(picks["overall_6"]) == (1, 2, 3, 6)
    assert picks["overall_6"] == picks["solve_6"]
