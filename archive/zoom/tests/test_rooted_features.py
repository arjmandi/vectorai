import numpy as np
import pytest

from experiments.rooted_read import pairs
from src.native import extension
from src.rooted_features import PAIRS, examples, lexical, patterns, session


def test_lexical():
    docs = [
        "Olive visits Rome",
        "Amber visits Rome",
        "Amber Amber visits",
        "Amber Olive Rome visits visits",
        "Azure",
    ]
    q = ["How did Olive find Amber?", "Rome visits"]
    ids = np.array([[0, 1, 2, 3, 4], [0, 1, 2, 3, 4]])
    lex = lexical(docs, q, ids)
    assert lex.shape == (2, 2, 21, 10)
    assert lex[0, 0, 0, 0] == 2
    assert lex[0, 0, 0, 4] == 2
    assert lex[0, 0, 1, 0] == 2
    assert lex[0, 0, 2, 0] == 1
    assert lex[0, 0, 1, 8] == 3
    assert lex[1, 0, 0, 0] == 2
    assert lex[0, 0, 19, 0] == 1
    assert lex[0, 0, 20, 0] == 0
    assert lex[1, 0, 19, 0] == 0
    assert lex[1, 0, 20, 0] == 1
    assert not np.any(lex[:, 1])
    for m in range(3):
        i = 1 + 2 * m
        j = 7 + 2 * ((1 << m) - 1)
        np.testing.assert_array_equal(lex[:, :, i : i + 2], lex[:, :, j : j + 2])
    np.testing.assert_array_equal(lex[1], lexical(docs, q[1:], ids[1:])[0])


def test_unchanged_unconditional_columns_and_state_bits():
    rng = np.random.default_rng(42)
    n = 2
    ids = np.tile(np.arange(512), (n, 1))
    v = rng.normal(size=ids.shape)
    role = rng.normal(size=(*ids.shape, 4)).astype("f")
    cost = rng.integers(10, 220, ids.shape)
    qs = ["Which city?", "What did Amber see in Rome?"]
    summary = session(qs, v, cost, role)
    assert summary.shape == (n, 80)
    word = rng.random((n, 509, 21, 10)).astype("f")
    obs = examples(summary, v, cost, role, ids, 512, word, np.array([0, 1]), np.array([3, 5]))
    a = obs.features("local")
    b = obs.features("pairs")
    assert a.shape == (2, 40) and b.shape == (2, 175)
    np.testing.assert_array_equal(b[:, : a.shape[1]], a)
    for m in range(8):
        x = obs.features("conditioned", m)
        assert x.shape == (2, 230)
        np.testing.assert_array_equal(x[:, : b.shape[1]], b)
        np.testing.assert_array_equal(patterns(x[:, 175:178] > 0), [m, m])
        assert x[0, 178] == m.bit_count()
        y = obs.features("conditioned", np.array([m, 7 - m]))
        np.testing.assert_array_equal(x[0], y[0])
    with pytest.raises(ValueError):
        obs.features("pairs", 0)


@pytest.mark.parametrize("value", [-1, 8, 2.4, True, None])
def test_bad_flags(value):
    from src.rooted_features import Samples

    obj = Samples(np.arange(2), None, None, None, None, None, None)
    with pytest.raises(ValueError):
        obj.features("conditioned", value)


def test_native_broken_pointers_and_counts():
    args = [
        np.arange(4, dtype="i")[None, :],
        np.arange(6, dtype="i"),
        np.arange(5, dtype="i"),
        np.ones(5, "i"),
        np.ones((5, 2), "f"),
        4,
    ]
    ext = extension("rooted")
    assert ext.overlap(*args).shape == (1, 1, 21, 10)
    for i in range(5):
        old = args[i].copy()
        args[i].flat[0] = -1
        with pytest.raises(ValueError):
            ext.overlap(*args)
        args[i] = old


def test_positive_cells_with_unseen_count_pair():
    class Fake:
        classes_ = np.array([1, 4, 5])

        def predict_proba(self, x, thread_count):
            return np.tile([0.0, 0.5, 0.5], (len(x), 1))

    q = pairs(Fake(), np.ones((4, 2)))
    assert q.shape == (4, len(PAIRS))
    assert np.min(q) == pytest.approx(0.02 / 14)
    np.testing.assert_allclose(q.sum(1), 1)
