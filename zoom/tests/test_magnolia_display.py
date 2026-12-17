import numpy as np
import pytest
from test_azalea_display import example

from src.azalea_display import atoms, expose
from src.magnolia_display import ESTIMATES, MENUS, assignments, policy_names


def test_families():
    assert len(set(MENUS)) == 135
    assert len(policy_names("integral_exact_65_0__coupled")) == 137
    with pytest.raises(ValueError):
        policy_names("tangent_exact_65_0__coupled")


def test_same_decode_and_direct_likelihood():
    g, d = example()
    for i, k in enumerate(("direct", "integral", "tangent", "raw")):
        d[k + "_location"] = (1 + i) * d["prior_location"]
        for tag in ("near", "exact"):
            d[k + "_" + tag + "_mass"] = d["prior_mass"]
            d[k + "_" + tag + "_span"] = d["prior_span"]
    u = assignments(d)
    assert tuple(u) == ESTIMATES
    for name, (assigned, alias) in u.items():
        s, w = atoms(assigned, 0, alias)
        assert abs(sum(w) - 2**30) < len(w)
        if name.startswith("direct"):
            np.testing.assert_array_equal(w, atoms(d, 0, name)[1])
        if name.startswith("tangent"):
            np.testing.assert_array_equal(assigned["direct_location"], d["tangent_location"])
        _, cert = expose(g, assigned, 0, alias)
        assert cert[5] == cert[7] == cert[8]

    def portion(key):
        a, b = u[key]
        return atoms(a, 0, b)[1][:2].sum()

    assert portion("raw_one") > portion("raw_eight") > portion("raw_best") == 0
