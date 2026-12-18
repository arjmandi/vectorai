import numpy as np
import pytest
from scipy.special import softmax

from src.azalea_display import atoms
from src.guten_windows import fixed
from src.tulip_display import ESTIMATES, MENUS, assignments, policy_names
from src.tulip_forecast import STEPS


def test_identical_priors_and_effect_of_the_raw_temperature():
    rng = np.random.default_rng(413)
    d = {}
    for k in (*STEPS, "margin", "prior"):
        d[k + "_mass"] = softmax(rng.normal(size=(1, 8, 32)), axis=2)
        d[k + "_location"] = rng.normal(size=(1, 8))
        d[k + "_span"] = np.arange(512).reshape(1, 8, 32, 2)
    a = assignments(d)
    assert len(ESTIMATES) == 43 and tuple(a) == ESTIMATES and len(MENUS) == 215

    def expected(k, p):
        w = softmax(d[k + "_location"][0] * p)
        return (w[:, None] * d[k + "_mass"][0]).ravel()

    for name in ESTIMATES:
        table, alias = a[name]
        s, x = atoms(table, 0, alias)
        if name == "margin_best":
            v = np.zeros_like(d["margin_mass"][0])
            pick = d["margin_location"].argmax()
            v[pick] = d["margin_mass"][0, pick]
            y = v.ravel()
        elif name.startswith("margin"):
            y = expected("margin", 0.5 if name == "margin_half" else 1.0)
        else:
            k, p, b = name.split("_")
            y = expected(k, float(p) / 100)
            if int(b):
                y = np.r_[y, expected("prior", 1)] * 0.5
        assert np.array_equal(fixed(y), x)
        assert s.shape == (len(y), 2)
    assert len(policy_names("thinpulse_100_50__coupled")) == 217
    with pytest.raises(ValueError):
        policy_names("slope8_100_50__coupled")
