import numpy as np

from src.sycamore import Score, Slice, explicit


def trial(rng):
    sizes = rng.integers(1, 11, 6)
    labels = np.repeat(np.arange(len(sizes)), sizes)
    center = 10000 * rng.integers(0, 200, len(sizes))
    a = center[labels] + rng.integers(-23, 50, len(labels))
    cover = np.column_stack([a, a + rng.integers(1, 251, len(a))])
    truth = np.column_stack([center, center + rng.integers(1, 251, len(center))])
    p = np.exp(rng.normal(size=len(labels)) * 3.0)
    p /= np.bincount(labels, p)[labels]
    return sizes, cover, truth, p


def test_all_placements():
    rng = np.random.default_rng(907413)
    for _ in range(12):
        sizes, cover, truth, p = trial(rng)
        for k in ("left", "right", "joint"):
            for w in (1, 48, 112, 224):
                s = Slice.make(sizes, cover, truth, w, k)
                a, x = s.evaluate(p, True)
                b, y = explicit(sizes, cover, truth, w, p, k)
                assert abs(a - b) < 1.0e-10
                np.testing.assert_allclose(x, y, atol=1.0e-9, rtol=1.0e-9)


def test_underflow_and_aliases():
    spans = np.array([[4, 5], [4, 5], [4, 9], [9, 100], [4, 209]])
    s = Slice.make([5], spans, np.array([[4, 5]]), 1)
    v, d = s.evaluate(np.array([0.4, 0.4, 0.1, 0.1, 0]), True)
    assert abs(v - (0.8 - np.log(0.801) - 0.001 * np.log(801))) < 1.0e-14
    assert np.allclose(d, [-0.2 / 0.801, -0.2 / 0.801, 0, 0, 0])
    t = Score([5], np.array([1.0, 0.0, 0.0, 0.0, 0.0]), spans, np.array([[4, 5]]))
    assert np.isfinite(t(np.array([-4000.0, 0.0, 2.0, 3.0, 5.0]), None)).all()


def test_logit_chain_rule():
    rng = np.random.default_rng(158829)
    for k in ("joint", "marginal"):
        for w in (0.0, 3.0):
            for _ in range(7):
                sizes, cover, truth, y = trial(rng)
                s = Score(sizes, y, cover, truth, w, k)
                z = rng.normal(size=len(y))
                grad, hess = s(z, None)
                g = rng.normal(size=len(y))
                assert (hess > 0).all()
                assert np.max(abs(np.add.reduceat(grad, s.starts))) < 1.0e-9

                def loss(t, s=s, w=w, g=g, z=z):
                    a, b, *_ = s.evaluate(z + t * g)
                    return a + w * b

                difference = (loss(2.0e-5) - loss(-2.0e-5)) / 4.0e-5
                assert abs(grad @ g - difference) < 1.0e-6
                shift = rng.normal(size=len(sizes))[s.groups]
                np.testing.assert_allclose(grad, s(z + shift, None)[0], atol=1.0e-10)


def test_expected_score_stationary_even_at_the_floor():
    spans = np.array([[0, 1], [1, 2]])
    for q in (0.0, 0.0004, 0.1, 0.9999, 1.0):
        p = np.array([q, 1 - q])
        grad = [Slice.make([2], spans, spans[i : i + 1], 1).evaluate(p, True)[1] for i in range(2)]
        assert np.max(abs(p @ np.array(grad))) < 1.0e-12
