from dataclasses import replace

import numpy as np
import pytest

from src.bearings import weights
from src.compass import BITS, Packet, Reader, Shared, average, unit
from src.compass_fit import Target, full
from src.widths import EARLIER, MENU, PENALTIES, Alternative, Correction, Fit, decide, wanted


def instance():
    rng = np.random.default_rng(411)
    x = rng.normal(size=(27, 16))
    y = rng.normal(size=(27, 11))
    f = rng.normal(size=y.shape)
    a, b = rng.normal(scale=0.5, size=(2, 11, 16))
    return x, y, f, a, b


@pytest.mark.parametrize("reg", PENALTIES)
def test_ridge_optimum_and_kkt(reg):
    x, y, f, a, b = instance()
    model = Correction(x, y, f, a, b)
    rho = PENALTIES[reg]
    v, w, lam = model.solve(rho)
    h = v - a - lam[:, None] * (w - b)
    diff = model.x @ h.T - model.y + model.f * lam
    if rho is not None:
        np.testing.assert_allclose(model.x.T @ diff / len(x) + rho * h.T, 0, atol=5e-14)
    else:
        np.testing.assert_allclose(h, 0, atol=1e-15)
    dv = np.mean(model.f * diff, axis=0) + 1e-5 * (lam - 1)
    np.testing.assert_allclose(np.clip(lam - dv, 0, 2), lam, atol=5e-14)
    with pytest.raises(ValueError):
        model.solve(0)


@pytest.mark.parametrize("bits", BITS)
def test_best_offset_after_rounding(bits):
    x, y, f, a, b = instance()
    c = Correction(x, y, f, a, b)
    spec = Alternative("tilt", bits, "learned", "1", True)
    result = c.fit(spec, c.solve(1), None)
    from src.compass import compress, expand

    matrix = expand(*compress(result.coef, bits), bits, 16)
    exact = y - matrix.dot(x.T).T - f * result.lam.astype("<f2").astype(float)
    np.testing.assert_allclose(exact.mean(axis=0), result.bias, atol=5e-14)
    for shift in (-0.03, 0.04):
        np.testing.assert_allclose(
            np.mean((exact - result.bias - shift) ** 2 - (exact - result.bias) ** 2, axis=0),
            shift**2,
            atol=2e-15,
        )


def test_decision():
    assert len(MENU) == 112
    vals = dict.fromkeys(MENU, 0.0)
    vals[EARLIER.key] = 1
    assert decide(vals, vals)["precision"] == EARLIER
    assert decide(vals, vals)["maximum"].mode == "max"
    with pytest.raises(ValueError):
        decide(vals, {})
    item = replace(EARLIER, fit="unit", intercept=True)
    vals[item.key] = 2
    assert decide(vals, vals)["no_deviation"] == item
    assert decide(vals, vals)["precision"] == EARLIER
    assert len(wanted([{k: 8 for k in BITS}, {k: 16 for k in BITS}])) == 224


def test_reproduction_and_portability():
    rng = np.random.default_rng(415)
    p = 16
    table = Shared(
        unit(rng.normal(size=(31, p))).astype("<f2"), np.eye(p, dtype="<f4"), np.eye(p, dtype="<f4")
    )
    ptr = np.arange(0, 89, 4)
    ids = rng.integers(31, size=ptr[-1], dtype="u2")
    values = rng.normal(size=(len(ids), p))
    dev = dict(ptr=np.array([0, 5, 8]), v=rng.normal(size=(8, p)), ids=rng.integers(31, size=8))
    probes = rng.normal(size=(32, p))
    args = (table, values, ids, ptr, probes)
    held = Fit(*args, dev=dev)
    other = Fit(*args)
    jobs = {(v, 8) for v in MENU.values()}
    old = {s: (g, b) for s, _, g, b in held.candidates(jobs)}
    assert len(old) == 112
    scores = average(full(values, ptr, dev["v"]), dev["ptr"], weights(ids, ptr, dev["ids"]))
    teacher = Target(scores)
    for item, r, _, blob in other.candidates(jobs):
        assert r == 8
        report, original = old[item]
        assert original == blob
        reader = Reader(table, Packet.read(blob, table))
        proposal = reader.score(dev["v"], dev["ids"], dev["ptr"])
        metric = teacher.compare(proposal).summary()
        assert report["error"] == pytest.approx(metric["error"])
        assert report["overlap"] == metric["overlap"]
    with pytest.raises(ValueError):
        list(other.candidates({(EARLIER, 24)}))
