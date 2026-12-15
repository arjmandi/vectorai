import numpy as np
import pytest

pytest.importorskip("torch")

from experiments.half_effects import KEYS, PRIMARY, bootstrap, counts, scores


def test_mean_of_ratios_and_correct_refusal():
    g = np.array([[[[1, 2, 1, 2, 4]], [[1, 0, 7, 3, 10]]]])
    f1, em, rec, prec, tnr = scores(g)[0, 0]
    assert f1 == pytest.approx((2 / 3 + 0.2) / 2)
    assert em == pytest.approx((3 / 4 + 0.1) / 2)
    assert rec == pytest.approx((1 / 2 + 1 / 3) / 2)
    assert prec == pytest.approx((1 + 1 / 7) / 2)
    assert tnr == 0.5
    with pytest.raises(ArithmeticError):
        scores(g * 0)


def test_paired_property_aggregation():
    rng = np.random.default_rng(815)
    roles = np.repeat(np.arange(19), np.arange(1, 20))
    yes = rng.integers(0, 2, (len(roles), len(KEYS)))
    pos = np.broadcast_to(rng.integers(0, 2, (len(roles), 1)), yes.shape)
    tp = pos * yes
    tn = (1 - pos) * (1 - yes)
    vals = np.stack([tp, tn, yes, pos], axis=-1).astype("B")
    v = KEYS.index("many")
    w = KEYS.index("taught_many")
    vals[:, v] = vals[:, w]
    points = counts(vals, roles)
    sim = bootstrap([points, points], draws=64)
    sub = [r for r in sim if r["primary"]]
    assert len(sub) == len(PRIMARY)
    for r in sub:
        assert r["groups"] == len(np.unique(roles))
        if r["reference"] == "many":
            assert r["diff"] == r["adjusted_lo"] == r["adjusted_hi"] == 0
        if r["metric"] == "f1":
            want = 2 * tp[:, w].sum() / (pos[:, w] + yes[:, w]).sum()
            assert r["mean"] == pytest.approx(want)
