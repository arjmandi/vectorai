import numpy as np
import pytest

from src.fable_encoder import encode as reference
from src.guten import Shelf, center, nested, ranges
from src.guten_encoder import encode, similarities


@pytest.mark.parametrize("n", [1, 2, 95, 96, 97, 135, 190, 192, 193, 6761])
def test_ranges(n):
    rows = np.asarray(list(ranges(n)))
    lo, r, a, b = rows.T
    assert (r[-1], lo[0], a[0], b[-1]) == (n, 0, 0, n)
    assert np.array_equal(lo[1:], r[:-1])
    assert (a <= lo).all() and (r <= b).all() and (b - a <= 120).all()
    assert np.ptp(r - lo) <= 1


def test_shelf():
    d = Shelf.build([" α  β \n one\t", "  two\n three  ", " ".join(map(str, range(97)))])
    assert list(d.window(2, 7)) == [(0, 2, 3, "one"), (1, 3, 5, "two\n three"), (2, 5, 7, "0 1")]
    assert d.local(2) == " ".join(map(str, range(60)))
    assert d.local(3) == " ".join(map(str, range(36, 97)))
    assert d.aggregate(np.asarray([[3, 4, 5, 6], [1, 1, 7, 5]])).tolist() == [[3, 4, 6], [1, 1, 7]]
    for i, (lo, h) in enumerate(zip(d.lo, d.hi, strict=True)):
        for j in range(lo, h):
            assert d.locate(d.parent[i], d.begin[j]) == j
            assert d.locate(d.parent[i], d.end[j] - 1) == j
    with pytest.raises(ValueError):
        Shelf.build(["abc", "  "])
    with pytest.raises(ValueError):
        list(d.window(0, d.n + 1))


@pytest.mark.parametrize("n", [224, 225, 918, 1024])
def test_zooms(n):
    p = np.arange(n, dtype=float)
    a = center(p, n)
    assert nested(a, n).all()
    assert (a[:, 0] <= p).all() and (p < a[:, 0] + 48).all()
    assert not nested(np.array([1, 0, 1]), max(225, n))
    with pytest.raises(ValueError):
        nested(np.array([1, 1, 1]), 224)


class Tiny:
    prefix = [19, 20, 21, 22]

    def ids(self, texts):
        return texts

    def __call__(self, x, types):
        t = np.column_stack([x.sum(1), x[:, 1], (x != 0).sum(1)])
        return np.broadcast_to(t[:, None, :], (*x.shape, 3)).astype("f")


@pytest.mark.parametrize("q", [False, True])
def test_encoder(q):
    rand = np.random.default_rng(591)
    texts = [rand.integers(10, 300, size=n).tolist() for n in (5, 20, 508, 510, 511, 1021, 32, 1)]
    net = Tiny()
    bank, cost = encode(net, texts, q, 2)
    truth = reference(texts, net, net.prefix if q else ())
    np.testing.assert_array_equal(bank, truth.first.astype("f2"))
    assert cost["pieces"] == truth.stats["pieces"] and cost["chunks"] == truth.stats["chunks"]
    assert cost["count"] == len(texts) and cost["peak"] <= 512 and cost["padded"] >= cost["pieces"]
    p, d = similarities(dict(passage=bank, question=bank[:2], child=bank[2:]))
    assert p.shape == (2, 8)
    np.testing.assert_allclose(d, p[:, 2:], atol=2e-6)
