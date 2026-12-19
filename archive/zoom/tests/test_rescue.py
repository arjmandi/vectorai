import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import logit

from src.chime_fit import positions
from src.data import OUT
from src.gather import SIZE
from src.overtake import fit
from src.rescue import Mixed, flow, responses, sites
from src.rescue_fixed import FIXED, make, validate
from src.rescue_policy import MATCH, ORDER, PRIMARY, Search, plan
from src.trail import Access
from tests.test_overtake import Visible
from tests.test_tilt import example


@pytest.mark.parametrize("seed", range(8))
def test_flow_identity(seed):
    rng = np.random.default_rng(seed)
    weak = rng.uniform(0.005, 0.995, (15, 8))
    strong = rng.uniform(0.005, 0.995, (15, 8))
    assert np.array_equal(flow(weak, strong, 0), weak)
    assert np.array_equal(flow(weak, strong, 1), strong)
    h = 1e-5
    for t in (0.15, 0.25, 0.5, 0.75, 0.9):
        x = flow(weak, strong, t)
        dx = (flow(weak, strong, t + h) - flow(weak, strong, t - h)) / (2 * h)
        np.testing.assert_allclose(dx, x * (1 - x) * (logit(strong) - logit(weak)), atol=2e-8)
        np.testing.assert_allclose(flow(weak, x, 0.5), flow(weak, strong, t / 2), atol=1e-13)
    for t, a in ((1.2, weak), (-0.1, weak), (0.5, weak * 0), (0.5, weak[:2])):
        with pytest.raises(ValueError):
            flow(a, strong, t)


@pytest.mark.parametrize("v", ["single", "field"])
def test_features(v):
    rng = np.random.default_rng(998)
    n = 21
    y = dict(
        question=np.arange(n) + 1,
        lead=np.arange(n),
        lengths=rng.integers(10, 50, (n, 8)),
        prior=rng.random((n, 8)),
    )
    words = rng.normal(size=(n, 8, 16))
    features = rng.normal(size=(n, 8, SIZE))
    expected = sites(y, words, features, v)
    for k in ("head", "starts", "ends", "initial", "last"):
        y[k] = rng.random((n, 8))
    words[:, :, [4, 11, 12]] = np.nan
    features[:, :, 18::7] = np.nan
    np.testing.assert_array_equal(expected, sites(y, words, features, v))
    a = np.ones((n, 7))
    a[:, 0] = 0
    i, j = np.arange(n), np.arange(n) % 8
    ret = responses(expected, i, j, a)
    a[6, 2] += 1
    assert (np.flatnonzero((ret != responses(expected, i, j, a)).any(1)) == [6]).all()
    with pytest.raises(ValueError):
        responses(expected, i, j + 8, a)
    a[13, 6] = 0
    with pytest.raises(ValueError):
        responses(expected, i, j, a)


def inventory(seed):
    x, raw, book = example(seed + 682, n=32)
    rich = Visible(x, seed, False)
    reduced = Visible(x, seed + 100, True)
    weak = SimpleNamespace(n=x.n, y=rich.y, source=reduced.values["source"], after=reduced.after)
    return rich, weak, raw, book


@pytest.mark.parametrize("seed", range(6))
def test_vote_invariance_and_cost(seed):
    rich, weak, raw, book = inventory(seed)
    rows = json.loads((OUT / "rescue-settings.json").read_text())
    choices = plan(rows)
    assert tuple(choices) == ORDER and len(ORDER) == 162
    for a, b in zip(MATCH[::2], MATCH[1::2], strict=True):
        t, c = choices[a]
        assert c is None
        mixed = Mixed(rich, weak, t.before, t.after_time)
        mixed.before_time = t.before
        engine = Search(mixed, fit(raw, book.truth[:, 1::2]))
        gate = Access(raw)
        x = engine.run(t, gate)
        gate.match(x.act)
        y = engine.replay(raw, choices[b][0])
        assert np.array_equal(x.act.trace, y.act.trace)
        assert np.array_equal(x.act.billed, y.act.billed)
        # A constant second opinion cannot change a choice.
        assert np.array_equal(x.code, y.code)
        with pytest.raises(ValueError):
            engine.replay(raw, replace(t, vote=3))
    assert choices[PRIMARY] == choices[MATCH[0]]
    with pytest.raises(ValueError):
        plan(rows[::-1])


@pytest.mark.parametrize("seed", range(4))
def test_fixed(seed):
    rich, weak, raw, book = inventory(seed)
    assert len(set(FIXED)) == len(FIXED) == 5508
    weak.after = rich.after
    orders, codes = make(rich.y, rich, weak, raw)
    q = weak.after(*positions(rich.y), raw.reshape(-1, 7)).reshape(-1, 8)
    validate(rich.y, raw, orders, codes, 1.5 * logit(q))
    codes[-1, 0, 3, -2] ^= 2
    with pytest.raises(ValueError):
        validate(rich.y, raw, orders, codes, 1.5 * logit(q))
