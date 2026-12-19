"""Small independent checks for repeated-source handling and continuous plane measurements."""

import itertools
from types import SimpleNamespace

import numpy as np
import pytest
from angular import MASS, geometry, survey
from drop_data import union
from drop_grade import grade, zoom_ranges
from qa_data import Source
from repeat_law import Repeat, links, normalize, posterior
from test_surface import sample
from turn_planes import LEVELS, butterfly, constants, ll, parameters, run


def test_source_chain():
    a, b, c = (np.arange(k, k + 28) for k in (0, 4, 8))
    # A and C only share 20 contiguous ids. B connects them.
    text = " ".join(map(str, range(16)))
    docs = [
        Source(v, t, [], str(i))
        for i, (v, t) in enumerate(
            (("x", a), ("y", b), (text, c), (text + " end", a + 100), ("z", a + 200))
        )
    ]
    union(docs)
    assert [right.group for right in docs] == [0, 0, 0, 0, 4]


def test_nesting():
    document = " ".join(f"{i:03d}" for i in range(250))
    assert zoom_ranges(document, 4, 4) == [None, None, None]
    for i in (0, 1, 55, 120, 248):
        a, b = i * 4, (i + 2) * 4 - 1
        windows = zoom_ranges(document, a, b)
        assert [len(document[left:right].split()) for left, right in windows] == [48, 112, 224]
        for left, right in windows:
            assert left <= a < b <= right
            a, b = left, right


def test_case_and_location_protected():
    tok = SimpleNamespace(decode=lambda ids, **kw: "".join(map(chr, ids)))
    text = "A0 " + " ".join(f"w{j}" for j in range(250))
    ref = np.array(list(map(ord, text)))
    q = dict(question="?", qid="q", spans=[(0, 2)], answers=["A0"])
    doc = Source(text, ref, [q], "a")
    pos = [(0, 2)]
    result = grade(doc, tok, ref, pos)
    assert result["trace"][0]["levels"] == [1, 1, 1]
    y = ref.copy()
    y[0] = ord("a")
    score = grade(doc, tok, y, pos)
    assert score["exact"] == score["located"] == 1 and score["verified"] == 0
    assert score["raw_48"] == score["raw_112"] == score["raw_224"] == 0
    y = ref.copy()
    y[text.index("w50")] = ord("W")
    assert grade(doc, tok, y, pos)["trace"][0]["levels"] == [1, 0, 0]
    assert grade(doc, tok, ref, [(1, 3)])["verified"] == 0


@pytest.mark.parametrize("prior", ["active", "broad"])
@pytest.mark.parametrize("policy", ["second", "entropy", "uncertain"])
def test_angles(prior, policy):
    rng = np.random.default_rng(902)
    d = normalize(rng.random((50, 64)))
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    p = dict(
        groups=np.arange(50)[None, :], valid=np.ones((1, 50), bool), hist=np.ones((1, 50), int)
    )
    p["valid"][0, -1] = False
    p.update(geometry(p, d))
    g = np.zeros(4, int)
    y = rng.normal(size=(4, 50))
    options = dict(priority=policy, profile=prior)
    b, m, n = survey(p, g, 4 * 48, cos=y, **options)
    _, right, u = survey(p, g, len(b), bits=b, **options)
    assert np.all(n == 48) and np.array_equal(n, u)
    assert (m.sum(1) == MASS).all() and (m[:, -1] == 0).all()
    np.testing.assert_array_equal(m, right)
    with pytest.raises(ValueError):
        survey(p, g, len(b) + 1, cos=y)


@pytest.mark.parametrize("size", [1, 2, 3, 5, 7])
def test_partitions(size):
    # Independent Pólya urn enumeration, in observation order.
    rng = np.random.default_rng(size)
    ll = rng.random((size, 3))
    a = rng.random(3) + 0.01
    mass = np.zeros_like(ll)
    for path in itertools.product(range(3), repeat=size):
        theta = a.copy()
        q = 1.0
        for j, k in enumerate(path):
            q *= theta[k] * ll[j, k] / theta.sum()
            theta[k] += 1
        mass[np.arange(size), path] += q
    np.testing.assert_allclose(posterior(ll, a), normalize(mass), atol=1.0e-12)


def test_cavity_paths():
    g = np.array([0, 2, 1, 0, 1, 0, 1, 3])
    dst, src, rev, *_ = links(g)
    assert len(dst) == 12
    np.testing.assert_array_equal(dst[rev], src)
    np.testing.assert_array_equal(rev[rev], np.arange(len(rev)))
    assert np.all(dst != src) and np.all(g[src] == g[dst])
    p = dict(prior=np.zeros((4, 3)), valid=np.ones((4, 3), bool))
    f = Repeat(g, p, np.zeros((len(g), 3)))
    m = f.initial.copy()
    m[(src == 0) & (dst == 3), :] += np.array([0.1, -0.1, 0.0])
    diff = f.transfer(m) - f.transfer(f.initial)
    assert np.allclose(diff[(src != 3) | (dst != 5)], 0)
    assert diff[(src == 3) & (dst == 5), 0][0] > 0
    for mode in ("field", "exact", "euler", "damped"):
        np.testing.assert_allclose(f.predict(mode), f.local)


@pytest.mark.parametrize("level", LEVELS)
def test_rotation(level):
    p, g, x = sample(13, 10)
    p.update(constants(p))
    q = parameters(p, g, level)
    t = butterfly(x.astype("f8"), level)[:, 0]
    np.testing.assert_allclose(
        (t * t).sum(1), float(1 << level) * np.square(x.astype(float)).sum(1)
    )
    real = butterfly(p["expected"][g], level) / np.sqrt(1 << level)
    np.testing.assert_allclose(q["expected"], real, atol=0.003)
    s, b = run(q, level, 77, x=x)
    out, _ = run(q, level, 77, bits=b)
    assert (np.sign(t) * s >= 0).all()
    np.testing.assert_array_equal(out, s)
    assert np.isfinite(ll(q, s, 12)).all()
