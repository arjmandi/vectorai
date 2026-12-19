import numpy as np
import pytest
from rapidfuzz.distance import LCSseq

from src.distinction_labels import CAPS, REPEATS, gains, hazards, masks, rewards, targets
from src.word_change import margins


@pytest.mark.parametrize(
    "m",
    [
        0,
        1,
        7,
        8,
        9,
        15,
        31,
        32,
        63,
        64,
        65,
        123,
        126,
        127,
        128,
        129,
        195,
        255,
        256,
        257,
        511,
        512,
        513,
        1001,
    ],
)
def test_splice(m):
    rng = np.random.default_rng(m)
    groups = [tuple(rng.integers(0, 8, size=n)) for n in rng.integers(0, 24, 17)]
    ref = tuple(rng.integers(0, 8, m))
    visible = rng.random((6, len(groups))) < rng.random((6, 1))
    visible[0] = False
    visible[1] = True
    g, b = gains(groups, ref, visible)
    exact, v = margins(groups, ref, visible)
    np.testing.assert_array_equal(g, exact[:, :, 0])
    np.testing.assert_array_equal(b, v)
    adj, change = rewards(g, b, visible, np.array(list(map(len, groups))), m)
    for k, row in enumerate(visible):
        for i in range(len(groups)):

            def seq(include, row=row, i=i):
                return [
                    w for j, x in enumerate(groups) if (include if i == j else row[j]) for w in x
                ]

            u = seq(False)
            z = seq(True)
            a = LCSseq.similarity(u, ref)
            h = LCSseq.similarity(z, ref)
            assert g[k, i] == h - a
            assert change[k, i] == pytest.approx(
                2 * h / max(1, m + len(z)) - 2 * a / max(1, m + len(u)), abs=1e-14
            )
            assert adj[k, i] == pytest.approx(change[k, i] * (m + len(z)) / 2)


def test_sampling():
    rng = np.random.default_rng(632)
    cost = rng.integers(1, 80, 40)
    rate = rng.uniform(0.1, 2, len(cost))
    p = hazards(rate, cost, np.array([0.0, 1.0, 64.0, 144.0, 256.0, 1e8]))
    np.testing.assert_allclose(p @ cost, [0, 1, 64, 144, 256, cost.sum()], atol=1e-8)
    assert (p[:-1] <= p[1:]).all()
    active = masks(rate, cost, rng)
    assert not active[0].any()
    assert active.shape == (1 + REPEATS * len(CAPS), len(cost))
    with pytest.raises(ValueError):
        gains([(1,)], (1,), np.array([[1]]))
    with pytest.raises(ValueError):
        hazards(-rate, cost, np.array([1.0]))
    labels, stat = targets(["a b", "a b", "c"], np.ones(3), np.array([2, 2, 1]), ["a b"], rng)
    assert stat["calls"] == 57 and stat["empty"] == 4
    np.testing.assert_array_equal(labels[:2, 1:4], 0)
    assert np.all(labels[:, 4:] < 0)
