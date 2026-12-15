"""Independent checks for ties, group boundaries and equality of static ablations."""

import numpy as np
import pytest

from src.dictionary_index import BLOCKS, TABLES, StaticBook, columns, groups, ranked


class Probe:
    def encode(self, strings, query=False):
        a = []
        for x in strings:
            row = np.bincount(np.array([ord(c) % 23 for c in x]), minlength=23).astype("f")
            a.append(row / np.linalg.norm(row))
        return np.stack(a)


class Score:
    def predict(self, x, **kwargs):
        return x[:, 0].astype("d") * 0.01


def test_small_book():
    docs = [
        f"The red glider travels into the valley near Berlin, river bridge {i} and other mountain {i % 13}."
        for i in range(526)
    ]
    x = dict(docs=docs, offsets=list(range(len(docs))))
    tables = {k: Probe() for k in TABLES}
    full = StaticBook(x, tables)
    lite = StaticBook(x, tables, ("static",))
    questions = [
        "How many gliders reach the red valley?",
        "When did the river bridge near Berlin vanish?",
    ]
    net = {"lex": Score(), "feedback": Score()}
    f = full.request(questions, tables, net, True)
    h = lite.request(questions, tables, net)
    np.testing.assert_array_equal(f.ids, h.ids)
    np.testing.assert_array_equal(f.raw["static"], h.raw["static"])
    assert f.features(BLOCKS).shape == (2, 512, 177)
    assert np.diff(np.sort(f.ids, axis=1), axis=1).min() > 0
    assert np.array_equal(f.controls["mixture"], f.ids)
    assert h.controls == {}
    with pytest.raises(ValueError):
        full.request([], tables, net)


@pytest.mark.parametrize("seed", range(23))
def test_group(seed):
    g = np.random.default_rng(seed)
    x = g.normal(size=(8, 3))
    y = g.normal(size=(3, 3))
    u = g.normal(size=(3, 3))
    v = g.normal(size=(5, 3))
    a = [0, 1, 6, 8]
    b = [0, 2, 3, 5]
    z = np.stack(groups(np.array(a), x, y, u, np.array(b), v), -1)
    for i, j in np.ndindex(3, 3):
        q = v[b[i] : b[i + 1]]
        docs = x[a[j] : a[j + 1]]
        focus = np.max(q @ docs.T, axis=1)
        whole = q @ y[j]
        target = [
            (u[i] @ docs.T).max(),
            focus.mean(),
            focus.max(),
            focus.min(),
            whole.mean(),
            whole.max(),
            whole.min(),
        ]
        np.testing.assert_allclose(z[i, j], target, atol=1.0e-12)
    raw = g.integers(0, 4, size=(3, 50))
    ids = ranked(raw)[:, :5]
    r = columns([raw], ids)
    for i, j in np.ndindex(3, 5):
        val = raw[i, ids[i, j]]
        assert r[i, j, 0] == val
        assert r[i, j, 3] == (raw[i] > val).sum()
