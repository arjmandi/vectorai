import numpy as np

from src.orchid_compare import SEED, columns, contrasts, distribution, references
from src.orchid_policy import ALL, chosen


def test_policy_selection_and_reselection():
    policies = chosen(np.zeros((len(ALL), 3)))
    prior = ["archive_control", "archive_direct_free"]
    r = references(policies, prior)
    assert (
        set(prior) <= set(r["direct"]) and prior[0] in r["nested"] and prior[1] not in r["nested"]
    )
    assert "tangent_free" in r["all_free"] and "tangent_free" not in r["direct"]
    assert "selected" not in r["direct"] and "finite" not in r["direct"]
    names = list(policies) + prior
    x = np.random.default_rng(815).uniform(0, 1, size=(24, len(names), 3))
    v = distribution(x, draws=2000)
    out = contrasts("test", 24, v, names, r, SEED)
    el = [t for t in out if t["against"] == "direct" and t["subject"] == "selected"]
    z = v[:, [names.index(t) for t in r["direct"]]]
    actual = v[:, 0] - np.max(z, axis=1)
    assert np.allclose([t["delta"] for t in el[:3]], actual[0])
    assert np.allclose(el[3]["lo"], np.quantile(actual[1:].mean(1), 0.025))
    assert np.allclose(columns(z)[:, -1], z.mean(2).max(1))
    assert all(t["sim_lo"] <= t["lo"] <= t["hi"] <= t["sim_hi"] for t in out)


def test_preserve_aggregate_versus_different_winners():
    z = np.array([[[0, 10, 5], [5, 4, 0], [1, 1, 7]]])
    a = columns(z)[0]
    assert np.array_equal(a[:3], [5, 10, 7]) and a[3] == 22 / 3 and a[4] == 5
