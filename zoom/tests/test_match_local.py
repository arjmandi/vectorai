import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")


@pytest.fixture(autouse=True)
def cpu():
    prior = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prior)


def test_padded():
    from src.match_fit import Head
    from src.match_local import padded
    from src.match_pack import mix, pack
    from src.orbit_first import Case, joint

    mx.random.seed(43161)
    n = 4
    a = 7
    g = 2
    d = 32
    heads = [
        Head(mx.random.normal((m, d)), mx.random.normal((m, d)), mx.random.normal((m,)))
        for m in (8, 21, 3, 14)
    ]
    q = mx.random.normal((1, n * g, a, d))
    k = mx.random.normal((1, n, a, d))
    v = mx.random.normal((1, n, a, d))
    for fee in (0, 10, 1000):
        m = pack(57, heads, fee, True)
        y = mix(m, q, k, v, d**-0.5)
        layer = padded(m)
        z = joint(Case(layer), q.reshape(n, g * a, d), k[0], v[0], mx.tile(mx.arange(a), g))[0]
        np.testing.assert_allclose(np.asarray(y).reshape(z.shape), np.asarray(z), atol=2e-6)


def test_local():
    pytest.importorskip("mlx_lm.models.qwen3")
    from experiments.folio_validate import synthetic
    from src.folio_handles import Book
    from src.match_local import observe
    from src.match_writer import Match, Route, Writer
    from src.spine_read import Exit

    mx.random.seed(431600)
    net = synthetic(64)
    doc = Book(list(range(101)), list(range(106)))
    menu = [
        Match("estimate", "future", 16, "energy", "slope"),
        Route("next", "estimate", Exit(1, "state")),
        Route("same", "full", Exit(2, "copy", 2)),
    ]
    frames, *_ = Writer(net, doc, menu, 33, gap=1, guard=8, limit=24).construct()
    rows = observe(net, frames, list(range(47)))
    assert len(rows) == 3 * 3 + 2 + 1
    for r in rows:
        assert r["norm"] > 0
        if r["name"] == "full":
            assert r["error"] == r["change"] == 0
        if r["kind"] == "state" and (r["name"] == "same" or r["layer"] == 1):
            assert r["error"] == 0
