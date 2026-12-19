import numpy as np
import pytest

from src.lantana_field import STATS
from src.lantana_options import MAIN, MENU, ORDER, chosen, policies, relative_choice
from src.lantana_solve import GROUPED, Evidence, models
from src.lavender_fit import Supervision


def mock(n):
    rng = np.random.default_rng(1282)
    x = rng.normal(size=(n, 4, 11, 3))
    w = np.tile([0, 47, 105, 159], (n, 1))
    m = np.tile([0, 2, 4, 6], (n, 1))
    field = {k: rng.normal(size=(n, 4, d)) for k, d in STATS.items()}
    field["shortcut"][:, :2] = field["energy"][:, :2]
    return Evidence(x, w, m, field)


def test_paired_training_selection_and_substitution():
    assert len(policies()) == 420
    n = len(MENU)
    a = np.full((3, n), 12)
    model = [j for j, s in enumerate(MENU) if s.eligible(MAIN)]
    a[:, model[1]] = 14
    a[:, model[2]] = [13, 19, 21]
    a[:, model[3]] = [18, 18, 3]
    _, picks = relative_choice(a, np.zeros(n, int), 1000, 250)
    ids = chosen(picks)
    assert ids[MAIN] == model[1]
    sub = ids["many_substitute"]
    assert sub == ORDER[MENU[ids[MAIN]].alternative("substitute")]
    assert MENU[sub].cost == "small_history"
    assert MENU[ids[MAIN]].cost == "full"
    _, bad = relative_choice(a, np.zeros(n, int), 1000, 250)
    for x in bad:
        if x["group"] == "many_substitute":
            x["index"] = sub + 1
            x["name"] = MENU[sub + 1].tag
    with pytest.raises(ValueError):
        chosen(bad)


def test_history_only_sees_prefix_and_the_requested_readers():
    a = mock(3)
    a.audit()
    one = a.history("one")
    many = a.history("many")
    a.scores[:, 2:] += np.array([6, -4, 9])
    assert np.array_equal(a.history("many")[:, :2], many[:, :2])
    a.scores[:, 2:] -= np.array([6, -4, 9])
    a.scores[:, :, 0, :] += np.array([6, -4, 9])
    assert GROUPED != 0
    assert np.allclose(one, a.history("one"))
    assert not np.allclose(many, a.history("many"))
    a.field["shortcut"][0, 0, 0] += 1
    with pytest.raises(ValueError):
        a.audit()


def test_matched_weights_and_short_menu(monkeypatch):
    from src import lantana_solve as fitted

    monkeypatch.setattr(fitted, "FIT", (("ridge", 1.0),))
    monkeypatch.setattr(fitted, "FORMS", ("history", "energy", "shortcut", "substitute"))
    n = 21
    a = mock(n)
    truth = Supervision(np.arange(n * 3) % 3, np.arange(n * 3), np.arange(n * 3))
    out = {s.tag: (z, row) for s, z, row in models(a, np.arange(n), truth, a, np.arange(n))}
    assert len(out) == 8
    for v in ("one", "many"):
        e, u = out[v + "_energy_ridge_1"]
        c, r = out[v + "_substitute_ridge_1"]
        assert np.allclose(e[:, :2], c[:, :2])
        assert not np.allclose(e[:, 2:], c[:, 2:])
        assert (r["parameters"], r["scaling"]) == (u["parameters"], u["scaling"])
