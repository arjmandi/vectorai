from types import SimpleNamespace

import numpy as np

from src.saffron import Menu, flags, moments, normalize, plan, train


def example():
    z = np.full((4, 3, 6, 2), -1, "i")
    z[0, :, 0] = [[2, 8], [1, 12], [0, 30]]
    z[1, :, 0] = [[6, 10], [4, 14], [1, 32]]
    z[2] = z[0]
    z[3, :, 0] = [[1, 7], [1, 9], [1, 10]]
    guard = SimpleNamespace(valid=np.ones(33, bool))
    guard.valid[14] = False
    m = Menu.make(
        z,
        guard,
        [(2, 5), (5, 5), (9, 11), (20, 21)],
        [(6, 8)],
        0,
        np.array([False, True, True, True]),
    )
    return m


def test_public_promises_and_common_direct_screens():
    m = example()
    assert m.count.tolist() == [1, 2, 3]
    assert m.locked.tolist() == [1, 1, 1]
    assert len(m.z) == 9 and m.direct.all()
    assert m.source.sum() == 4 and m.pin.sum() == 8
    assert not m.wide.all()
    assert np.all(m.mask("all")[m.first])
    i = m.choose(np.arange(9)[:, None], m.mask("all")[:, None])
    assert m.source[i].all()


def test_centered_moments_equal_all_pairs():
    m = example()
    rng = np.random.default_rng(16)
    x = rng.random((len(m.z), 4))
    y = rng.integers(0, 2, (len(m.z), 3))
    h = moments(m, x, y)
    v = np.column_stack([x, y])
    ref = np.zeros_like(h)
    for t in range(3):
        q = v[m.scale == t]
        u = (q[:, None] - q[None]).reshape(-1, len(h))
        ref += u.T @ u / (6 * len(u))
    np.testing.assert_allclose(h, ref, atol=1.0e-14)
    names = ("one", "warm", "full_solve", "warm_solve")
    beta = train(h, names)
    assert not beta[0, :, 2:].any()
    assert beta[1, :, 2:].any()
    options = list(plan(names))
    d = flags(options)
    assert len(set(d["names"])) == len(options) + 1
    assert not (d["safe"] & ~d["pointer"]).any()
    assert normalize(np.zeros(4)).sum() == 0
