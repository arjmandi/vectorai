import numpy as np
import pytest
from rapidfuzz.distance import LCSseq

from src.native import extension
from src.window_flow import Postings, engine, ids


@pytest.mark.parametrize("m", (0, 1, 16, 63, 64, 65, 112, 127, 128, 129, 322, 511))
@pytest.mark.parametrize("vocab", (1, 2, 13, 999))
def test_dense_on_demand(m, vocab):
    rng = np.random.default_rng(m * 1000 + vocab)
    x = rng.integers(0, vocab, 731, dtype=np.int32)
    y = rng.integers(-1, vocab + 2, m, dtype=np.int32)
    z = np.sort(rng.integers(0, len(x) + 1, (187, 2), dtype=np.int32), axis=1)
    direct = extension("window_direct")
    model = direct.Match(direct.Source(x), y)
    expected = ids([LCSseq.similarity(x[a:b].tolist(), y.tolist()) for a, b in z])
    assert np.array_equal(expected, model.lookup(z))
    p = Postings(x).query(y)
    assert np.array_equal(expected, p.index(16).lookup(z))
    for sparse in (True, False):
        assert np.array_equal(expected, engine().Direct(x, y, sparse).lookup(z))
    x[:] = 0
    assert np.array_equal(expected, model.lookup(z))


def test_bad_calls():
    direct = extension("window_direct")
    with pytest.raises(ValueError):
        direct.Source(ids([-1, 0, 1]))
    m = direct.Match(direct.Source(ids([0, 1])), ids([0]))
    with pytest.raises(ValueError):
        m.lookup(ids([[1, 4]], 2))
    empty = direct.Match(direct.Source(ids([])), ids([0, 1]))
    assert empty.lookup(ids([[0, 0]], 2))[0] == 0
