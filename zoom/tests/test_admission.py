import numpy as np
import pytest

from src.admission import choose, prices, state
from src.data import ROOT
from src.joint import Joint
from src.segmentation import sentences


@pytest.mark.parametrize("seed", range(5))
def test_dual_derivative_and_gradient(seed):
    rng = np.random.default_rng(seed)
    w = rng.integers(5, 66, size=100)
    v = rng.normal(size=(100, 2))
    t = np.array([5.6, 11.2])
    x = np.array([0.4, 0.9])

    def at(p):
        return state(v, w / 20, t, 0.25, p)

    f, g, regret = at(x)
    assert np.all(regret <= 1e-14)
    for j in np.eye(2):
        delta = j * 0.000001
        assert (at(x + delta)[0] - at(x - delta)[0]) / 2.0e-6 == pytest.approx(j @ g, abs=1e-6)
    ref = prices(v, w, temperature=0.25)
    alt = prices(v, w, temperature=0.25, mode="gradient", steps=500)
    assert np.all(ref.penalty <= 1e-13)
    assert np.max(np.abs(ref.price - alt.price)) < 1e-5
    assert ref.error < 1.0e-5 and alt.error < 1.0e-5
    assert ref.objective == pytest.approx(alt.objective, abs=1e-6)
    with pytest.raises(ValueError):
        prices(v, w, temperature=0.0)


def test_constraints_of_each_control():
    text = (ROOT / "examples" / "route.txt").read_text() * 3
    units = sentences(text)
    model = Joint()
    f = model.prepare([s for s, i in units], "Access to books")
    for kind in ["bank", "bank_nested", "forward", "rewrite", "progressive"]:
        v = choose(model, f, kind=kind, strength=0.22 if kind == "progressive" else 0.0)
        seen = set()
        for ids, cap in zip(v, (48, 112, 224), strict=True):
            assert f["lens"][ids].sum() <= cap
            seen.update(ids)
        if kind != "rewrite":
            assert f["lens"][list(seen)].sum() <= 224
        if kind in ["progressive", "bank_nested"]:
            assert set(v[0]) <= set(v[1]) <= set(v[2])
