"""Algebra, block accounting and absence of future sign lookahead."""

import numpy as np
import pytest
import torch
from prior_equation import PROBES, extract, retention, step
from prior_lag import measure
from sign_forecast import evidence, scan
from sign_refresh import PROGRAMS
from test_sign_refresh import synthetic


@pytest.mark.parametrize("method", ["field", "frozen", "phase", "tied", "reset", "stack", "single"])
def test_fixed_forcing(method):
    m, p, w, blank, pkt, public = synthetic()
    obs = m.attach(np.zeros_like(blank["log_likelihood"]))
    rng = torch.Generator().manual_seed(627413)
    z = m.center(torch.randn(m.start.shape, dtype=m.start.dtype, generator=rng))
    force = m.center(torch.randn(z.shape, dtype=z.dtype, generator=rng))
    m.transfer = lambda x, o: force
    raw = m.advance(method, z, obs)
    r = retention(method)
    old = m.start if method == "reset" else z
    torch.testing.assert_close(raw, r * old + (1 - r) * force, rtol=0.0, atol=2e-14)
    torch.testing.assert_close(extract(raw, old, r), force, rtol=0.0, atol=2e-14)
    if method == "field":
        torch.testing.assert_close(step(m, "matched", z, obs), raw)
        torch.testing.assert_close(step(m, "force", z, obs), force)


@pytest.mark.parametrize("name", PROBES)
def test_forecast_partition(name):
    m, p, w, blank, pkt, public = synthetic()
    parts = evidence(w, p, 43)
    out = measure(m, name, parts)
    old = measure(m, name, [*parts[:-1], 0.25 * parts[-1]])
    assert out["stages"][:-1] == old["stages"][:-1]
    assert out["unique"] + out["repeated"] == pytest.approx(out["bits"])
    assert out["first"] == out["stages"][0]["bits"]
    if name in PROGRAMS:
        ref = scan(m, parts, name)
        assert [x["bits"] for x in out["stages"]] == ref["stages"]
        assert out["calls"] == ref["calls"]


def test_nonconstant_and_guards():
    m, p, w, blank, pkt, public = synthetic()
    obs = m.attach(evidence(w, p, 43)[0])
    z = step(m, "single", m.start, obs)
    out = step(m, "force", z, obs)
    torch.testing.assert_close(
        retention("field") * z + (1 - retention("field")) * out, step(m, "field", z, obs)
    )
    assert (out - step(m, "single", z, obs)).abs().max() > 1e-6
    with pytest.raises(ValueError):
        extract(z, z, 1)
    with pytest.raises(ValueError):
        retention("prior")
    with pytest.raises(ValueError):
        retention("field", n=0)
    with pytest.raises(ValueError):
        step(m, "other", z, obs)


def test_factorial_partition():
    from prior_report import effects

    vals = dict(single=5.0, matched=7.0, force=12.0, field=16.0)
    result = effects(vals)
    assert result["carry"] == 3.0
    assert result["recomputing"] == 8.0
    assert result["interaction"] == 2.0


@pytest.mark.parametrize("name", [x for x in PROBES if x.startswith("restart_")])
def test_reset(name):
    m, p, w, blank, pkt, public = synthetic()
    obs = m.attach(evidence(w, p, 43)[0])
    z = step(m, "single", m.start, obs)
    expected = step(m, name.removeprefix("restart_"), m.start, obs)
    assert torch.equal(step(m, name, z, obs), expected)
    assert not torch.equal(step(m, name, z, obs), step(m, name, z, 0 * obs))
