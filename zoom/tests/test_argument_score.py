import numpy as np
import pytest

from src.argument_score import D, N, K, augment, normalized, check, direct, geometry, sample_check


def sample():
    g = np.random.default_rng(411)
    q = g.normal(size=(11, N, D)).astype("f")
    p = np.r_[0, np.cumsum(g.integers(3, 111, 240))]
    x = g.normal(size=(p[-1], D)).astype("f")
    return q, x, p


def test_direct():
    q, x, p = sample()
    a = normalized(q)[0]
    b = normalized(x)
    truth = a @ b.T
    result = np.array(
        [t.max(axis=1).sum(dtype=np.float64) for t in np.split(truth, p[1:-1], axis=1)]
    )
    y = direct(a, b, p)
    np.testing.assert_allclose(y, result, atol=2e-6, rtol=0.0)
    ids = np.argsort(-y, kind="stable")[:K]
    exact, delta = sample_check(a, b, p, ids, y)
    assert exact == 1 and delta < 1e-5
    with pytest.raises(ValueError):
        direct(a, b, p[1:])
    check(ids[None, :], (N - y[ids])[None, :], len(p) - 1)
    with pytest.raises(ValueError):
        check((ids * 0)[None, :], (N - y[ids])[None, :], len(p) - 1)


def test_star():
    q, x, p = sample()
    for data in (q, x):
        expanded = augment(data)
        np.testing.assert_allclose(expanded[..., :D], normalized(data))
        np.testing.assert_allclose(expanded[..., D : D + 6], 3 / 8)
        np.testing.assert_allclose(expanded[..., D + 6 :], 0.0)
        obs = geometry(data)
        assert obs["n"] == data.size // D
        assert obs["changed"] <= obs["above"] <= obs["n"]
    with pytest.raises(ValueError):
        augment(q[:, :, :-1])
    with pytest.raises(ValueError):
        normalized(np.zeros_like(x))


def test_external_small(monkeypatch, tmp_path):
    pytest.importorskip("colbandit")
    from experiments import argument_read as reader

    q, x, p = sample()
    monkeypatch.setattr(reader, "HOME", tmp_path)
    monkeypatch.setattr(reader, "N_DOC", len(p) - 1)
    monkeypatch.setattr(reader, "N_QUERY", len(q))
    monkeypatch.setattr(reader, "EVERY", 5)
    monkeypatch.setattr(reader, "BATCH", 4)
    for mode in reader.MODES:
        t, rows = reader.compute(mode, q, x, p, "test")
        assert t["width"] == (D + 16 if mode == "six" else D)
        for r in rows:
            tab, n = reader.resume(r["method"], "test")
            assert n == len(q) and tab["cost"].shape == (len(q), K)
            with pytest.raises(ValueError):
                reader.resume(r["method"], "wrong")
        assert rows[-1]["checked"] == 3 and rows[-1]["different"] == 0
        assert reader.compute(mode, q, x, p, "test")[1] == rows
