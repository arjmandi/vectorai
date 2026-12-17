import numpy as np
import pytest

from src.lily import components
from src.lily_choose import REGULAR, coordinates, scores, select, verify
from src.lily_model import PIVOTS


def sample():
    d = dict(
        question=[0, 0],
        mask=[3, 3],
        prefix=[[1, 0, -1, -1], [1, 0, 2, -1]],
        ids=[0],
        n=[2, 3],
        lengths=[[2, 2, 1]],
        membership=[
            [1, 0, 0, 0],
            [1, 1, 0, 0],
            [0, 1, 0, 0],
            [1, 0, 0, 0],
            [1, 1, 0, 0],
            [0, 1, 1, 0],
        ],
    )
    rows = {k: np.asarray(x) for k, x in d.items()}
    y = np.array([0, 0, 1] * 2, float)
    c, _ = components([1] * 6, PIVOTS)
    m = dict(
        moment=c * y[:, None],
        membership=y,
        length=np.ones(2),
        direct=np.array([0.3, 0.32, 0.4, 0.5, 0.5]),
    )
    return rows, m


def test_real_utility():
    d, m = sample()
    v = coordinates(d, m["moment"])
    np.testing.assert_allclose(v[:, :, -1], [[0, 2 / 3, 0, 0], [0, 2 / 3, 1, 0]])
    s = scores(d, m)
    np.testing.assert_allclose(s["membership"], v[:, :, -1])
    seq = np.array([[1, 0, 2]])
    selected = select(d, seq, s)
    assert selected["direct"].tolist() == [[[1, 0, 2]]]
    assert selected["direct_keep5"].tolist() == [[[1, 1, 2]]]
    assert selected["direct_keep10"].tolist() == [[[1, 1, 1]]]
    assert selected["rank6"].tolist() == [[[1, 0, 2]]]
    verify(d, seq, s, selected)
    selected["direct"][0, 0, 1] = 2
    with pytest.raises(ValueError):
        verify(d, seq, s, selected)


def test_empty_and_causality():
    d, m = sample()
    d["lengths"] *= 0
    d["mask"] *= 0
    d["membership"] = d["membership"][:0]
    for k in ("moment", "membership", "length"):
        m[k] = m[k][:0]
    a = scores(d, m)
    assert tuple(a) == REGULAR and all((v == 0).all() for v in a.values())
    seq = np.array([[1, 0, 2]])
    sel = select(d, seq, a)
    assert sel["both"].tolist() == [[[1, 0, 2]]]
    assert sel["both_keep5"].tolist() == [[[1, 1, 1]]]
    verify(d, seq, a, sel)
    with pytest.raises(ValueError):
        select(d, np.array([[1, 0, 1]]), a)
