import numpy as np

from src import tulip_report as r
from src.tulip_display import MENUS, policy_names
from src.tulip_grade import select


def test_same_grid_counterparts_and_older_protection(monkeypatch):
    x = np.zeros((len(MENUS), 3), dtype="i")
    x[MENUS.index("thinpulse_100_50__coupled")] = 42
    c = select(x)
    names = policy_names(c["policy"])
    books = np.zeros((60, len(names), 3), "i")
    historic = ["gardenia.a__coupled", "magnolia.b__independent", "azalea.unprotected"]
    prior = np.ones((60, 3, 3), "i")

    def record(w, tag, subject, est, others, values):
        assert values.shape == (60, len(others), 3)
        return [(tag, subject, others)]

    monkeypatch.setattr(r, "compare", record)
    out = r.contrasts(names, books, historic, prior, c, {"gardenia": historic[0]})
    table = {k: t for k, s, t in out if s == c["policy"]}
    assert len(table["combined"]) == 157
    assert len(table["all_other"]) == 217
    assert len(table["incl_unprotected"]) == 219
    assert table["same_slope"] == ["thinslope_100_50__coupled"]
    assert table["same_raw"] == ["thinraw_100_50__coupled"]
    assert table["same_whole"] == ["whole_100_50__coupled"]
    assert ("acquisition", "pulse8_100_50__coupled", [c["policy"]]) in out
    assert all(not k.endswith("__independent") for k in table["ordered_direct"])
