from types import SimpleNamespace

import numpy as np

from src.cress_compare import fixed_links, floor_rows, paired, reference
from src.cress_finish import menu
from src.thyme import FORMER


def test_reselect_per_width_and_single_policy_mean_are_different():
    x = np.arange(4 * 3 * 8).reshape(4, 3, 8) / 2
    table = dict(mine=x.copy(), control=x.copy())
    table["control"][..., 6:] = 1.0
    labels = {(i, "control"): [("", "", 0)] * 8 for i in range(3)}
    z = paired(SimpleNamespace(names=["a", "b", "c"]), "all", 100, [0, 1, 2], table, labels)
    assert len(z) == 30
    assert z[6]["delta"] == 2 and z[8]["delta"] == 2
    assert all(v["available"] == 3 for v in z)
    assert z[8]["rival"] == 1 and z[9]["rival"] == 1.5


def test_bridge_and_subset_packing():
    m = menu()
    g = SimpleNamespace(names=m.names + (FORMER,))
    ids = [
        m.names.index(t + "_power_stop_10_predicted_nested") for t in ("medium", "support", "low")
    ] + [0, 1, 2, 3]
    links = fixed_links(g, ids)
    assert links.shape == (3, 8) and links[0, 3] == ids[0] + 1
    assert g.names[links[2, -1]] == "low_prior_all_0_predicted_nested"
    x = np.arange(9).reshape(3, 3)
    assert (reference(x, "many") + reference(x, "few") == reference(x, "all")).all()
    assert (reference(x, "diffuse") + reference(x, "concentrated") == reference(x, "all")).all()


def test_missing_comparator_and_failed_quality_are_not_successes():
    g = SimpleNamespace(names=list("abcdefg"))
    score = np.ones((5, 4, 8))
    score[:, 3, :6] += 2
    price = np.ones((5, 4)) * 100
    low = np.full((5, 4, 2, 3), 205.0)
    low[2:4] = np.nan
    win = np.zeros((4, 2, 3), "i")
    out = floor_rows("all", g, np.arange(7), score, price, low, win, np.full(5, 30))
    for z in out:
        assert z["eligible"] == 2
        if z["threshold"] == "subject":
            assert z["doubled"] == 2 and z["enough"]
        else:
            assert z["doubled"] == 0 and not z["enough"] and not z["qualifies"]
