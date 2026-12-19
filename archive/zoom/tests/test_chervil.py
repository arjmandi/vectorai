import numpy as np

from experiments.chervil_fit import targets
from src.caraway_labels import Mark, Truth
from src.chervil import Page, assemble, distribution, endpoint_space, original_spans, pair, pieces


def request():
    w = "Brazil France and Canada beat Italy in 2013 .".split()
    ids = np.arange(len(w))
    s = dict(title="A game", question="Who beat Italy?")
    span = np.array([[0, len(w), 1], [1, 4, 0]])
    score = np.full((12, 2), -10.0, "f")
    score[1, 0] = score[3, 1] = 1.0
    score[9, 0] = score[11, 1] = 2.0
    info = dict(
        data=np.array([[0, 9, 13, 3, 1, 13], [1, 4, 7, 3, 1, 7]]),
        ptr=np.array([0, 9, 12]),
        sizes=np.ones(12, "i"),
        null=np.zeros((2, 2)),
        score=score,
    )
    return Page(
        "x",
        0,
        s,
        w,
        ids,
        span,
        span[:, 0],
        span[:, 1],
        np.array([]),
        np.arange(2),
        np.arange(20).reshape(2, 10),
        np.array([2, 4, 10]),
        np.array([[0.4, 0.1, 0.3], [0.2, 0.3, 0.2]]),
        info,
    )


def test_disjoint_mark_and_hidden_signal():
    p = request()
    v = assemble(p)
    assert v.guesses[0].part == ((1, 4),)
    t = Truth.from_marks([Mark(0, (0, 9), ((1, 2), (3, 4)))], 1)
    big, small = targets(p, v, t)
    assert big.tolist() == [[1, 1, 0, 0], [0, 1, 0, 0]]
    assert small[0].tolist() == [0, 1] and small[:, 0].sum() == 2
    p.features[:, 4:] = 0
    p.loc[:, 2] = 0
    z = assemble(p)
    assert np.array_equal(z.longs[:, : z.ends[0]], v.longs[:, : v.ends[0]])
    assert np.array_equal(z.tokens[:, : z.ends[1]], v.tokens[:, : v.ends[1]])
    assert not np.array_equal(z.tokens, v.tokens)


def test_endpoints_exhaustive():
    ids = np.array([1, 1, 3, 6, 9, 10, 10, 11, 12])
    sizes = np.array([5, 2, 2, 0, 8, 19, 3, 2, 2])
    for start in range(9):
        for stop in range(start, 10):
            a, b, c = endpoint_space(ids, start, sizes[start:stop])
            expected = []
            for i in range(start, stop):
                for j in range(i + 1, stop + 1):
                    cost = sizes[i:j].sum()
                    if not sizes[i] or not sizes[j - 1] or cost > 30:
                        continue
                    if i and ids[i] == ids[i - 1] or j < len(ids) and ids[j - 1] == ids[j]:
                        continue
                    expected.append((i - start, j - start, cost))
            assert list(zip(a, b, c, strict=True)) == expected
    assert original_spans(ids, ((0, 2), (4, 7))) == ((1, 2), (9, 11))


def test_lists_and_tempering():
    w = "Alpha , Bravo and Charlie".split()
    assert pieces(w, 0, len(w)) == ((0, 1), (2, 3), (4, 5))
    assert pair(w, [(2, 3), (0, 1)]) == (((0, 1), (2, 3)), 0)
    x = np.array([2.0, -1.0, 4.0, 0.7])
    h = 1e-5
    for b in [0.25, 0.5, 1.5]:
        p, _ = distribution(x, b)
        assert np.isclose(p.sum(), 1.0)
        assert np.allclose(
            (distribution(x, b + h)[0] - distribution(x, b - h)[0]) / (2 * h), p * (x - x @ p)
        )
