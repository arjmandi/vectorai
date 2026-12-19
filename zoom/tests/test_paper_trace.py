from types import SimpleNamespace

import numpy as np
import pytest

from src.edit_graph import Comparison, Paths
from src.paper_trace import METHODS, decide, dense, phrases, save
from src.revision import grade, price


def test_repeated_and_overlapping_phrases():
    body = list("abcdefghijk")
    refs = [list(s) for s in ("abcdefghijxaabcdefgh", "abcde", "abcdefghijk", "abcdefghabcdefgh")]
    assert list(phrases(body, refs)) == [[18, 20], [0, 5], [11, 11], [16, 16]]
    with pytest.raises(ValueError):
        list(phrases(body, refs, 0))


def test_dense_readouts():
    rng = np.random.default_rng(42)
    for n in (1, 2, 10, 30, 55):
        graph = Comparison.make(n, rng.choice(n, min(n, 6), False))
        g = Comparison.make(n, graph.anchors, 1 + rng.random(graph.m))
        d = rng.normal(size=g.m)
        y, step, lap, b = dense(g, d)
        assert np.allclose(lap, g.matrix())
        assert np.allclose(b, g.divergence(d))
        assert np.allclose(y, g.solve(d))
        assert np.allclose(step, g.solve(d, "average"))
        assert abs(sum(y)) < 1e-10


def test_choose_preserves_weights_and_paths():
    rng = np.random.default_rng(7)
    a = rng.random((6, 7)) > 0.6
    b = rng.random((7, 13)) > 0.5
    paths = Paths(a, b)
    collection = {"ensemble": []}
    states, edges = [], []
    for n in paths.size:
        g = Comparison.make(n, np.arange(3))
        w = rng.random(g.m)

        def graph(factor=0, g=g, w=w):
            return Comparison.make(g.n, g.anchors, 1 + w * factor)

        states.append(SimpleNamespace(graph=graph))
        edges.append(rng.normal(size=g.m))
        collection["ensemble"].append(rng.normal(size=n))
        for k, v in grade(states[-1], edges[-1]).items():
            collection.setdefault("difference." + k, []).append(v)
    options = []

    def choose(spec):
        options.append(spec)
        return price(paths, collection[spec["add"]], spec["weights"])

    case = SimpleNamespace(
        record=SimpleNamespace(states=states, paths=paths),
        forecasts={"difference": edges},
        values=collection,
        choose=choose,
    )
    spec = dict(
        selected=dict(add="difference.weighted", weights=[0.8, 1, 1], mix=0.75),
        direct=dict(add="difference.endpoints", weights=[1, 1, 1], mix=0.25),
    )
    p, log = decide(case, spec)
    assert np.array_equal(p[0], p[-1])
    assert np.max(log[:, 2:]) < 1e-11
    assert len(options) == len(METHODS)
    for method, option in zip(METHODS, options, strict=True):
        if method not in ("selected", "direct"):
            assert option == dict(spec["selected"], add="difference." + method)


def test_save(tmp_path):
    p = tmp_path / "scores.npz"
    a = np.arange(5)
    save(p, {"a": a}, "export")
    save(p, {"a": a}, "verify")
    with pytest.raises(ValueError):
        save(p, {"a": a + 1}, "export")
