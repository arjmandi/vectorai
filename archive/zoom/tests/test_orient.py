import numpy as np
import pytest

from src.orient import DIM, RANK, Packet, Source, nodes, normalize, ordered, score, stop, weights


def chapter(seed, n=65):
    rng = np.random.default_rng(seed)
    v = normalize(rng.normal(size=(n, DIM)))
    c = rng.integers(1, 33, n)
    adj = rng.uniform(-3.0, 3.0, n)
    if seed % 3 == 0:
        adj[::2] = -3.0
        adj[1::2] = 3.0
    if seed % 3 == 2:
        adj[:] = 1.5
    return Source(v, c, adj)


@pytest.mark.parametrize("seed", range(9))
def test_limits(seed):
    c = chapter(seed, [1, 7, 111, 85, 503, 7, 2, 218, 32][seed])
    t = np.r_[0.0, 4.0, 0.125, 0.25, 0.5, 1.0, 2.0, 3.0, nodes(7), nodes(8), np.linspace(0, 4, 91)]
    rng = np.random.default_rng(seed)
    ref = c.full(t)
    z = normalize(rng.normal(size=ref.shape))
    z[::4] = ref[::4]
    z[1::4] = -ref[1::4]
    truth = np.einsum("ij,ij->i", z, ref)
    np.testing.assert_allclose(normalize(c.raw(t)), ref, rtol=0, atol=1.0e-12)
    packet = c.projector()
    assert packet.export().nbytes == 21992
    assert packet.export(False).nbytes < packet.export().nbytes
    for full in (True, False):
        p = Packet.load(packet.export(full), full=full)
        if not full:
            with pytest.raises(ValueError):
                p.depths(t, z)
        value, lo, hi = p.depths(t, z, full)
        assert lo.shape == (len(z), RANK)
        assert np.all(lo <= truth[:, None] + 1.0e-12) and np.all(hi >= truth[:, None] - 1.0e-12)
        assert np.all((value >= lo) & (value <= hi))
        if full:
            assert np.max(abs(p.residual - packet.residual)) < 1e-12
    for m in (1, 2, 5, 7, 8, 12, 24):
        beta, eta = weights(t, c.r, m)
        y = beta @ c.moments(m)
        u = c.raw(t) * np.exp(-abs(c.r * (t - 2)))[:, None]
        assert (np.linalg.norm(u - y, axis=1) <= eta).all()
        _, lo, hi = ordered(c.moments(m), z, t, c.r)
        assert (lo <= truth + 1e-12).all() and (hi >= truth - 1e-12).all()
        raw, err = c.interpolate(t, m)
        assert (np.linalg.norm(raw - c.raw(t), axis=1) <= err + 1e-11).all()
        _, lo, hi = score(raw, z, err)
        assert (lo <= truth + 1e-12).all() and (hi >= truth - 1e-12).all()
    with pytest.raises(ValueError):
        Packet.load(packet.export()[:-1])
    with pytest.raises(ValueError):
        c.full([4.01])


def test_stop_rule():
    lo = np.array(
        [
            [[0.5, 0.5, 0.5], [0.4, 0.4, 0.4], [0.0, 0.0, 0.0]],
            [[0.4, 0.6, 0.6], [0.5, 0.5, 0.5], [0.0, 0.0, 0.0]],
            [[0.8, 0.8, 0.8], [0.8, 0.8, 0.8], [0.8, 0.8, 0.8]],
            [[0.9, 0.9, 0.9], [0.1, 0.1, 0.1], [0.1, 0.1, 0.1]],
        ]
    )
    hi = np.array(
        [
            [[0.8, 0.8, 0.8], [0.5, 0.5, 0.45], [0.2, 0.2, 0.2]],
            [[0.9, 0.9, 0.9], [0.9, 0.58, 0.58], [0.9, 0.3, 0.3]],
            [[0.8, 0.8, 0.8], [0.8, 0.8, 0.8], [0.8, 0.8, 0.8]],
            [[1.0, 1.0, 1.0], [0.2, 0.2, 0.2], [0.4, 0.4, 0.4]],
        ]
    )
    live, bill, d, yes = stop(lo, hi)
    assert yes.tolist() == [True, True, False, True]
    assert d.tolist() == [3, 2, 3, 1]
    assert bill.tolist() == [7, 6, 9, 3]
    assert live.sum(1).tolist() == [1, 1, 3, 1]
    assert live[:, 0].all()
