from dataclasses import replace

import numpy as np
import pytest

from src.rays import ARMS, FORMATS, Arm, OutputFit, final, inputs, losses, schedule, select, teacher
from src.tangent import Memory, Regression, Signal, response


def toy(seed=127, n=320):
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(11, 6)).astype("f")
    m = Memory(rng.normal(size=(n, 6)), np.zeros(n), rng.normal(size=(n, 4))).cast()
    return q, m


@pytest.mark.parametrize("scale", [0.01, 1.0, 10.0, 30.0])
@pytest.mark.parametrize("block", [1, 6, 40])
def test_multiscale_teacher(scale, block):
    q, m = toy()
    q *= scale
    settings = (
        Arm("a", 8, (0.75, 1, 1.5)),
        Arm("b", 5, (1.0, 1.5), True),
        Arm("c", 11, (2.0,), True),
    )
    needs = schedule(settings)
    assert needs == {0.75: (8, 0), 1.0: (8, 5), 1.5: (8, 5), 2: (11, 11)}
    computed = teacher(q, m, needs, block)
    for arm in settings:
        x, answer = inputs(q, computed, arm)
        target = response(x.astype(float), m)
        mathematical = np.concatenate([q[: arm.n].astype(float) * t for t in arm.strengths])
        exact = response(mathematical, m)
        for actual, goal in zip(answer.as_tuple(), exact.as_tuple(), strict=True):
            if actual is None:
                assert not arm.field
                continue
            np.testing.assert_allclose(actual, goal, atol=5.0e-12, rtol=1.0e-10)
        np.testing.assert_allclose(answer.y, target.y, atol=0.0002)
    with pytest.raises(ValueError):
        inputs(q, computed, Arm("bad", 10, (1.0,), True))


def test_training_costs_and_scales():
    assert {a.products for a in ARMS} == {2048, 4096}
    assert [a.name for a in ARMS if a.products == 2048] == ["center", "ends"]
    assert schedule(ARMS)[1.0] == (4096, 1024)
    assert schedule(ARMS)[2.0] == (2048, 1024)


def test_value_solver_has_no_derivative_access():
    q, m = toy()
    a = response(q, m)
    _, r = toy(43, 12)
    estimate = OutputFit(q, r, Signal(a.y, a.z, None, None)).fit(0.001)
    truth = Regression(q, r, a).fit(0.001)
    np.testing.assert_allclose(estimate.v, truth.v, atol=1.0e-11)
    with pytest.raises(ValueError):
        final(m, 0)


def test_consistent_scoring_and_selection():
    q, m = toy()
    target = response(q, m)
    dev = np.vstack((q, 2 * q))
    held = response(dev, m)
    rows = []
    for width in FORMATS:
        _, z = toy(739, width)
        for arm in ARMS:
            for step in (128, 512) if arm.field else (0, 128, 512):
                subset = losses(arm, z, step, q, target, dev, held)
                rows.extend(subset)
                if arm is ARMS[0] and step == 128:
                    for s in subset:
                        expected = 0.5 * sum(
                            response(t * q, s.mem).loss(response(t * q, m)) for t in (1, 2)
                        )
                        np.testing.assert_allclose(expected, s.loss, atol=1.0e-11)
                        assert s.mem.size == 128 * 4 * (6 + 4 + 1)
    assert len(rows) == 220
    best = select(rows)
    assert len(best) == 41
    assert not best["direct"].field and best["field256"].field
    assert best["fixed_slope128"].step == 512 and best["fixed_slope128"].penalty > 0
    assert best["direct"].loss == min(c.loss for c in rows if not c.field)
    assert {k: v.name for k, v in select(rows[::-1]).items()} == {
        k: v.name for k, v in best.items()
    }
    with pytest.raises(ValueError):
        select([*rows, replace(rows[0])])
