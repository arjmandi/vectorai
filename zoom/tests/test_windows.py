import numpy as np
import pytest

from src.windows import Windows, endpoints, positive


@pytest.mark.parametrize("seed", range(17))
def test_legal_spans(seed):
    rng = np.random.default_rng(seed)
    n = 2 + 5 * seed
    score = rng.normal(size=(n, 3)) * 3
    cap = min(n, 15)
    for temp in [0.7, 1.5]:
        i, j = np.indices((n, n))
        valid = (i <= j) & (j < i + cap)
        probability = np.zeros_like(i, dtype="d")
        probability[valid] = positive((score[i[valid], 0] + score[j[valid], 1]) / temp)
        start, end = endpoints(score, cap, temp)
        np.testing.assert_allclose(start, probability.sum(1), atol=1.0e-12)
        np.testing.assert_allclose(end, probability.sum(0), atol=1.0e-12)
        law = Windows.posterior(score, cap, temp)
        for width in [cap, max(cap, n // 2), n, n + 2]:
            w = min(width, n)
            mass = [probability[k : k + w, k : k + w].sum() for k in range(n - w + 1)]
            np.testing.assert_allclose(law.values(width), mass, atol=1.0e-12)
            assert law.best(width).covered == pytest.approx(max(mass))
        for target in [0.0, 0.715, 0.93, 1.0]:
            pick = law.shortest(target)
            assert pick.covered + 1.0e-12 >= target
            if pick.end - pick.start > cap:
                assert law.best(pick.end - pick.start - 1).covered < target


def test_extreme_alignment():
    x = np.array([[-900.0, 900.0], [800.0, -800.0], [900.0, -10.0]])
    a, b = endpoints(x, 2)
    assert a.argmax() == b.argmax() == 2
    assert Windows(a, b, minimum=2).best(2).covered == pytest.approx(1.0)


def test_same_point():
    scores = Windows([0.2, 0.1, 0.4, 0.3])
    assert scores.best(2).start == 2
    assert scores.shortest(0.99).end == 4


def test_illegal_pairs():
    with pytest.raises(ValueError):
        Windows([1.0, 0.0], [0.0, 1.0], 1)
    with pytest.raises(ValueError):
        Windows([0.0, 1.0], [1.0, 0.0], 2)
    with pytest.raises(ValueError):
        Windows([1.0, 0.0, 0.0], [0.0, 0.0, 1.0], 1)
    with pytest.raises(ValueError):
        Windows.posterior(np.ones((10, 2)), 3).best(2)
