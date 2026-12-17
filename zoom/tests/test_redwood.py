from dataclasses import replace

import numpy as np
import pytest

from experiments.hickory_check import Enumeration, graph
from experiments.redwood_check import finite
from experiments.redwood_report import series
from experiments.redwood_scale import compare
from src.hickory import Design, Law
from src.juniper import CONTROLS, trace
from src.redwood import RULES, centered, consistent, sequence, stable


@pytest.mark.parametrize("seed", range(56))
def test_checked(seed):
    assert finite(seed)["correction"] < 1e-10


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("mode", CONTROLS)
def test_history(seed, mode):
    law = Law.create(graph(seed))
    for (_, entry), old in zip(sequence(law, mode, 16, True), trace(law, mode), strict=True):
        x = entry.move
        assert x.accepted == old.accepted and x.invalid == old.invalid and x.h == old.h
        assert x.info.logdet == old.info.logdet and x.info.peak == old.info.peak


@pytest.mark.parametrize("seed", range(12))
def test_variance(seed):
    g = graph(seed)
    obj = Enumeration(g)
    law = Law.create(g)
    d = Design.on(law)
    info = d.measure(law)
    field = centered(law, info)
    for v, m in zip(field.scores, law.pair, strict=True):
        assert np.all(v[m == 0] == 0) and abs((m * v).sum()) < 1e-10
    q = obj.probability(law)
    ell, _ = obj.full(q)
    assert np.isclose(field.variance, q @ (ell - info.rank) ** 2)
    rows = compare(g, seed, 0, 4)
    for method in RULES:
        values = [r for r in rows if r["method"] == method]
        assert len(values) == 5
        assert all(r["when"] <= j and r["best"] <= r["relative"] for j, r in enumerate(values))


def test_perturbation_and_support():
    law = Law([np.array([[0.25, 0.25], [0.25, 0.25]])])
    step = law.pair[0].copy()
    step[0, 0] = 0
    with pytest.raises(ArithmeticError):
        consistent([step], law)
    with pytest.raises(ArithmeticError):
        consistent([2 * law.pair[0]], law)
    with pytest.raises(ValueError):
        list(sequence(law, "add"))
    field = centered(law, Design.on(law).measure(law))
    with pytest.raises(ValueError):
        field.clip(-0.1)
    with pytest.raises(ArithmeticError):
        series([])


def test_clip_survives_failure():
    class BadDesign:
        @staticmethod
        def measure(law):
            raise np.linalg.LinAlgError("test")

    law = Law([np.array([[0.99, 0.01]])] * 1)
    info = Design.on(law).measure(law)
    # Increase the directional scale so clipping precedes a later numerical failure.
    large = replace(info, steps=[g * 100 for g in info.steps])
    entry = stable(BadDesign(), law, large, 1)
    assert entry.move.invalid and entry.move.h == entry.attempted < 1
    assert "measure." in entry.reason
    assert entry.move.state is law


def test_identical_levels():
    law = Law([np.array([[1.0]])] * 64)
    x = list(sequence(law, "center", 3))
    assert all(r.move.info.relative == 1 for _, r in x)
    assert all(r.drift == 0.0 for _, r in x)
    assert x[-1][1].move.accepted
