import numpy as np

from src.caraway_features import features
from src.caraway_rank import NAMES, counts, locate, rankings, shortlist


def make(n):
    w = ("word Other " * (n + 1)).split()
    s = dict(
        id="id",
        question="where does the word appear",
        title="word",
        tokens=w,
        candidates=[[i, i + 2, int(i % 3 == 1)] for i in range(n)],
    )
    keys, _, x, point, _ = features(s)
    return keys, x, np.random.default_rng(92).random((n, 3))


def test_unaffected_by_field():
    keys, x, prob = make(63)
    a = rankings(keys, x, prob)
    prob[:, 2] = 1 - prob[:, 2]
    b = rankings(keys, x, prob)
    assert np.array_equal(shortlist(a), shortlist(b))
    assert np.array_equal(a[NAMES.index("primary_context")], b[NAMES.index("primary_context")])
    assert not np.array_equal(a[NAMES.index("transport")], b[NAMES.index("transport")])
    assert np.array_equal(a[NAMES.index("transport")], b[NAMES.index("transport")][::-1])
    assert len(set(shortlist(a))) == 16
    assert (a[NAMES.index("primary_transport"), :21] % 3 == 1).all()
    assert a[NAMES.index("top"), 0] == 1
    assert all(set(j) == set(range(63)) for j in a)
    assert counts(np.array([1.0, 0.0, 1.0, 0.0])).tolist() == [1, 3, 2, 4]


def test_empty_and_nested():
    keys, x, prob = make(4)
    d = dict(keys=np.array(keys), x=x, ptr=np.array([0, 0, 1, 4, 4], "i"))
    a = locate(d, prob)
    assert (a["positions"][[0, 3]] == -1).all()
    assert (a["positions"][1, :, 0] == 0).all()
    assert (a["positions"][1, :, 1:] == -1).all()
    assert (a["selected"][2, 3:] == -1).all()
    assert set(a["selected"][2, :3]) == {0, 1, 2}
