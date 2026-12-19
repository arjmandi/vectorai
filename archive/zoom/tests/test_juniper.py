import numpy as np
import pytest

from experiments.hickory_check import Enumeration, graph
from experiments.juniper_check import binary, finite
from experiments.juniper_run import compare
from src.hickory import Design, Law
from src.juniper import CONTROLS, divergence, step, tilt, trace


@pytest.mark.parametrize("seed", range(48))
def test_exhaustive(seed):
    finite(seed)


@pytest.mark.parametrize("n", (2, 3, 7, 9, 65, 112))
def test_binary(n):
    v = binary(n)
    assert v["exp_bias"] < 1e-8 and v["unit_bias"] > 0.05


@pytest.mark.parametrize("seed", range(22))
def test_progress(seed):
    rows = compare(graph(seed), "example", seed, seed)
    for mode in CONTROLS:
        vals = [r for r in rows if r["method"] == mode]
        assert len(vals) == 6
        assert np.all(np.diff([r["gain"] for r in vals]) >= -2e-9)
        assert all(
            r["accepted"] + r["rejections"] == r["iteration"] and r["invalid"] <= r["rejections"]
            for r in vals
        )


def test_lost_support():
    law = Law([np.array([[0.99999, 0.00001]])])
    d = Design.on(law)
    result = d.measure(law)
    r = step(d, law, result, "exp", 1.0)
    assert not r.accepted and r.invalid and r.state is law
    with pytest.raises(ArithmeticError):
        divergence(law, Law([np.array([[1.0, 0.0]])]))
    with pytest.raises(ValueError):
        tilt(law, result.steps, -1.0)
    with pytest.raises(ValueError):
        list(trace(law, "unknown"))


@pytest.mark.parametrize("seed", range(26))
def test_sum_bound(seed):
    links = graph(seed)
    obj = Enumeration(links)
    law = Law.create(links)
    states = list(trace(law, "exp"))
    q = obj.probability(law)
    for a, b in zip(states, states[1:], strict=False):
        if not b.accepted:
            continue
        pa = obj.probability(a.state)
        pb = obj.probability(b.state)
        target = q @ (np.log(pb) - np.log(pa))
        old = a.info.logdet
        difference = states[0].info.logdet - old
        assert target + divergence(a.state, b.state) >= b.h * difference - 1e-8
        assert divergence(a.state, b.state) <= 2 * b.h * (b.info.logdet - old) + 1e-8
