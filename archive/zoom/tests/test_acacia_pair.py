import numpy as np

from src.acacia_decision import LAST, MAIN, forecast_names, names
from src.acacia_flow import Q
from src.acacia_pair import contrast, forecast_pairs
from src.azalea_compare import weights


def test_reselection_keeps_question_weights_and_strongest_rival():
    k = 11
    labels = forecast_names(k)
    cost = np.full((2, 30, 31), Q**2 // 2, dtype="i8")
    n = np.ones((2, 30, 3), "i")
    n[0, 0, 0] = 100
    cost[:, :, 0] = 0
    cost[0, 0, 0] = Q**2 * 100
    cost[:, :, 1] = 0
    cost[1, 0, 1] = Q**2
    cost[:, :, labels.index(LAST)] = 0
    d = dict(labels=np.array(labels), loss=cost, counts=n, pick=k, books=np.arange(2))
    w = weights(2)
    rows = forecast_pairs(d, w)
    (best,) = [t for t in rows if t["against"] == "best_original"]
    assert best["methods"] == 12 and np.isclose(best["gain"], 1 / 60)
    assert best["lo"] == 0 and best["positive"] == np.sum(w[1:, 0] == 1)


def test_pooled_test_comparison_keeps_matched_independent_and_protected():
    k = 11
    actions = names(k)
    x = np.zeros((2, 30, 93, 3), bool)
    x[:, :5, actions.index(MAIN)] = True
    x[:, :6, actions.index(LAST + "__independent")] = True
    x[:, :7, actions.index("fitted_mean__coupled"), 0] = True
    old = ["a", "old.unprotected", "twin"]
    v = np.array([[[1, 8, 1], [29, 29, 29], [1, 8, 1]]] * 2)
    d = dict(
        labels=np.array(forecast_names(k)),
        methods=np.array(actions),
        hit=x,
        books=np.arange(2),
        pick=k,
    )
    pairs, ablate = contrast(d, (old, v))
    z = [r for r in pairs if r["against"] == "registered"]
    assert len(z) == 5 and z[0]["methods"] == 45 and z[0]["distinct"] == 4
    assert [r["rival"] for r in z] == [14, 16, 12, 42, 36]
    assert all(
        r["rival"] == 58
        for r in pairs
        if r["against"] == "including_unprotected" and r["level"] in ("48", "112", "224")
    )
    assert len(ablate) == 19 * 3 * 5
