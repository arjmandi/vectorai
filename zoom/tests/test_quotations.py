from itertools import product

import numpy as np
import pytest

from src.edit_features import OBSERVED, Source, measure
from src.quotations import NEGATION, build, make_lens, protect, window


@pytest.mark.parametrize("seed", range(92))
def test_windows(seed):
    r = np.random.default_rng(seed)
    n = 1 + int(r.integers(5))
    length = r.integers(1, 14, n)
    sentences = [
        [r.choice(["up", "up", "up", "up", "alleged", "down", "never"]) for _ in range(k)]
        for k in length
    ]
    group = protect(sentences)
    raw = r.random((sum(length), 3, 4))
    if seed % 3 == 0:
        raw = np.round(raw)
    goal = make_lens(least=1 + seed % 5).goals(group, raw, (1 + seed % 10, 12, 30))[0]
    values = {j: (p, v) for p, v, j in window(goal)}
    best = {}
    addresses = []
    for j, k in enumerate(length):
        start = sum(length[:j]) + j
        for a, b in product(range(k), range(1, k + 1)):
            if not goal.aim.least <= b - a <= goal.cap:
                continue
            p = tuple(range(start + a, start + b))
            if group.scope.omitted(p):
                continue
            if NEGATION.search(" ".join(sentences[j])):
                assert a == 0 and b == k
            addresses.append(p)
            best[j] = max(best.get(j, -np.inf), goal.value(p))
    assert set(values) == set(best)
    for k, (p, v) in values.items():
        assert p in addresses
        assert np.isclose(v, best[k])
    assert np.isclose(goal.value(goal.solve()), max([0.0] + list(best.values())))


@pytest.mark.parametrize("seed", range(20))
def test_candidates_and_features(seed):
    r = np.random.default_rng(seed)
    lengths = r.integers(5, 55, size=4)
    words = [["example"] * int(k) for k in lengths]
    words[1][3] = "wouldn't"
    words[3][2] = "cannot"
    if seed == 0:
        lengths = np.array([60])
        words = [["Nobody"] * 60]
    n = sum(lengths)
    pred = {k: r.random((n, 3, 4)).astype("f") for k in OBSERVED}
    s = Source(
        r.random((n, 68)).astype("f"),
        r.random((len(words), 54)).astype("f"),
        r.integers(0, n, n),
        pred,
    )
    g = build(words, pred, s.sentence[:, 7:10])
    assert g.paths.count > 0
    for level, views in enumerate(g.vertices):
        assert len(set(views)) == len(views)
        for ids in views:
            for q in g.guarded.quote(ids):
                if NEGATION.search(" ".join(words[q.sentence])):
                    assert q.start == 0 and q.stop == lengths[q.sentence]
        z = measure(g, s, level)
        assert np.isfinite(z.x).all() and np.isfinite(z.common).all()
        assert z.x.shape == (len(views), 234)
        np.testing.assert_array_equal(z.x[:, 1], list(map(len, views)))
        f = z.inputs("difference")
        np.testing.assert_array_equal(f, -z.inputs("difference", True))
        h = z.inputs()
        assert h.shape == (z.graph().m, 457)
        take = np.arange(0, len(h), 3)
        np.testing.assert_array_equal(h[take], z.inputs(select=take))
        np.testing.assert_allclose(
            z.graph().solve(f[:, 0]), z.x[:, 0] - np.mean(z.x[:, 0]), atol=1.0e-6
        )
        for e, (i, j) in enumerate(zip(z.graph().i, z.graph().j, strict=True)):
            x, y = set(views[i]), set(views[j])
            np.testing.assert_array_equal(z.common[e, :, 0], [len(x - y), len(y - x), len(x & y)])
    for name, p in g.baseline.items():
        if not name.endswith("free"):
            a, b, c = g.unpack(p)
            assert set(a) <= set(b) <= set(c)


def test_matching_negations():
    for s in (
        "Not ours",
        "He CAN’T swim",
        "there is nobody.",
        "a nonparticipant is not enough",
        "cannot",
        "Nor can I",
    ):
        assert NEGATION.search(s)
    for s in ("Notation", "known", "informative", "normal", "Norway"):
        assert not NEGATION.search(s)
