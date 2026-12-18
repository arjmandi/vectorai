from types import SimpleNamespace

import numpy as np

from src.lupine import Layout
from src.lupine_fit import Problem, target
from src.lupine_inputs import COUNT, NAMES, Sample, bounded
from src.lupine_model import METHODS, WIDTH, D, restrictions
from src.mulberry import Page


def synthetic(n=8):
    rng = np.random.default_rng(23)
    examples = []
    for i in range(n):
        visible = Page(np.arange(6), np.array([2, 1, 1, 0, 1, 1]), ((0, 4), (1, 5), (2, 6)))
        layout = Layout.make(visible)
        base = rng.uniform(-4, 1, (5, 2))
        x = bounded(rng.normal(size=(*base.shape, len(NAMES))))
        h = bounded(rng.uniform(-1, 1, len(COUNT)))
        answer = [(), ((0, 2),), ((1, 2), (4, 5)), ((0, 1), (1, 2), (2, 3))][i % 4]
        examples.append((Sample(layout, base, x, h), layout.convert(answer)))
    return examples


def test_adjoint_matches_dense_and_objective_differences():
    p = Problem.make([synthetic(), synthetic(5)])
    rng = np.random.default_rng(30)
    for mode in METHODS:
        allowed = restrictions(mode)
        beta = rng.uniform(-0.2, 0.2, WIDTH) * (allowed > 0)
        data = p.bank[0]
        z, _ = data.raw(beta)
        assert np.allclose(
            z, data.prior + data.x.astype(float) @ beta[:D] / 127, rtol=0, atol=2e-15
        )
        value, gradient = p.loss(beta, mode)
        for _ in range(10):
            delta = rng.normal(size=WIDTH) * (allowed > 0)
            h = 1e-5
            a = p.loss(beta + delta * h, mode)[0]
            b = p.loss(beta - delta * h, mode)[0]
            assert abs((a - b) / (2 * h) - gradient @ delta) < 2e-7
            assert a + b - 2 * value >= -1e-12
        coef, y = p.fit(mode, False)
        assert p.loss(coef, mode)[0] < value and y["projected"] < 0.001


def test_whole_set_required_for_fit_including_split_token():
    page = Page(np.array([1, 1, 3, 7, 9]), np.array([1, 1, 1, 0, 1]), ((0, 3), (2, 5)))

    def label(*items):
        return target(page, SimpleNamespace(text=(items,)))

    assert not label((1, 2), (9, 10))
    assert not label((1, 2), (7, 8))
    assert not label((1, 3))
    assert label((1, 2), (3, 4)) == ((0, 2), (2, 3))
    assert not target(page, SimpleNamespace(text=()))


def test_quantization_and_parameter_box():
    assert np.array_equal(bounded(np.array([-2.0, -0.5, 0.0, 0.5, 2.0])), [-127, -64, 0, 64, 127])
    for mode in METHODS:
        z = restrictions(mode)
        assert np.isclose(z[:D].sum() + 14, 42) or z[:D].sum() + 14 <= 42
        assert z[D:].reshape(6, -1).sum(1).max() + 15 <= 44
