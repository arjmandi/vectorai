import re
from types import SimpleNamespace

import numpy as np
import pytest

from src.guten import Shelf
from src.guten_terms import Dictionary
from src.native import extension
from src.radial import FLAT, RADII, WAVE, Memory, Table, effective, match, normalize, query
from src.radial_rank import METHODS, combine, inputs, panels, rank


class Simple:
    """Deterministic pieces with two pieces for 'uv' and one unused word."""

    def encode_batch(self, texts, add_special_tokens):
        assert not add_special_tokens
        out = []
        for t in texts:
            parts = list(re.finditer("[a-z]", t))
            out.append(
                SimpleNamespace(
                    offsets=[m.span() for m in parts], ids=[ord(m.group()) - 97 for m in parts]
                )
            )
        return out


@pytest.mark.parametrize("r", [*RADII, 1, 2, 193, 750])
def test_comparable_scales(r):
    x = match(r)
    assert 0 < x < 1 and np.isclose(effective(x), 2 * r + 1, rtol=1e-12)
    z = np.arange(-r * 100, r * 100 + 1)
    w = x ** np.abs(z)
    assert abs(w.sum() ** 2 / np.square(w).sum() - (2 * r + 1)) < 1e-8


def simulate(seed, d=17):
    rng = np.random.default_rng(seed)
    chunks = [
        " ".join(rng.choice(["a", "b", "uv", "—", "h", "i", "k", "w"], size=n))
        for n in (1, 25, 97, 181)
    ]
    w = rng.standard_normal((26, d)).astype("f")
    lib = Table(Simple(), w)
    return Shelf.build(chunks), lib


@pytest.mark.parametrize("seed", range(16))
def test_direct_each_position_and_each_passage(seed):
    s, lib = simulate(seed, [2, 7, 8, 17][seed % 4])
    m, _ = Memory.make(lib, s)
    assert m.words.audit(lib, s) == len(s.left)
    q, _ = lib.questions(["hi ?", "uv x", "a"])
    z = query(lib, m.words, q)
    a = m.score(s, q)
    for k, t in m.project(s, z).items():
        np.testing.assert_allclose(t, a[k], atol=2e-14)
    f, p = m.fields(s, z)
    for j, page in enumerate(s.chunks):
        raw = lib.batch(page.split())
        v = np.stack([lib.weights[t.ids].sum(0, dtype="d") for t in raw])
        n = len(v)
        dist = np.abs(np.arange(n)[:, None] - np.arange(n))
        for k, r in enumerate(RADII):
            for name, matrix in ((FLAT[k], (dist <= r).astype("d")), (WAVE[k], match(r) ** dist)):
                direct = q @ normalize(matrix @ v).T
                for c in np.flatnonzero(s.parent == j):
                    first = s.ptr[j]
                    x = direct[:, s.left[c] - first : s.right[c] - first]
                    np.testing.assert_allclose(x.max(1), f[name][:, c], atol=3e-13)
                    actual = direct[np.arange(len(q)), p[name][:, c] - first]
                    np.testing.assert_allclose(x.max(1), actual, atol=3e-13)
                    sorted_values = np.sort(x)
                    if (
                        x.shape[1] == 1
                        or ((sorted_values[:, -1] - sorted_values[:, -2]) > 1e-11).all()
                    ):
                        np.testing.assert_array_equal(x.argmax(1) + s.left[c], p[name][:, c])


def test_negative_scores_ties_and_zero():
    s = Shelf.build(["a a a a a", "— —", "b"])
    model = Table(Simple(), np.array([[1.0], [-1.0]], "f"))
    m, _ = Memory.make(model, s)
    q, _ = model.questions(["b"])
    f, p = m.fields(s, query(model, m.words, q))
    for k in f:
        np.testing.assert_allclose(f[k], [[-1, 0, 1]])
        # Identical flat kernels have identical arithmetic. A zero response
        # must preserve the earliest position even on a reverse scan.
        assert p[k][0, 1] == 5
        if k in FLAT:
            assert p[k][0, 0] == 0


@pytest.mark.parametrize("kind", METHODS)
def test_independent_laws(kind):
    _, lib = simulate(7)
    s = Shelf.build([("a w h b " * (i + 1)) + "uv" for i in range(32)])
    d = Dictionary.build(s)
    questions = ["hi", "wu"]
    q, _ = lib.questions(questions)
    m, _ = Memory.make(lib, s)
    a, b = inputs(s, d, questions)
    a.update(m.score(s, q))
    y, w = m.fields(s, query(lib, m.words, q))
    a.update(y)
    b.update(w)
    plans, ranks = panels(s, a, b)
    rows, idx, reverse = combine(plans)
    assert len(rows) == len(idx) and ranks.shape[:2] == (2, 16)
    n, _ = Memory.make(lib, s, kind == "flat", kind == "wave")
    result = rank(lib, n, s, d, questions, q, kind)
    for k, v in result.items():
        np.testing.assert_array_equal(v, plans[kind][k])
    assert np.array_equal(idx[reverse[:, METHODS.index(kind)]], result["ids"])


def test_native_rejects_bad_inputs():
    lib = extension("radial")
    w = np.ones((5, 3), "f")

    def i(*a):
        return np.array(a, "i4")

    for idx, ptr, stop in ((i(5), i(0, 1), i(1)), (i(1), i(1, 1), i(1)), (i(2), i(0, 1), i(2))):
        with pytest.raises(ValueError):
            lib.norms(w, idx, ptr, stop, i(2), np.empty(0, "d"))
    for v in (0, -1.0, np.nan, 1.0, np.inf):
        with pytest.raises(ValueError):
            lib.norms(w, i(2), i(0, 1), i(1), i(), np.array([v], "d"))
    with pytest.raises(ValueError):
        lib.sums(w, i(2), i(0, 1), i(0), i(2))
