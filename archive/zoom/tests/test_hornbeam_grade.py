import numpy as np
import pytest

from src.hornbeam import MENU, key
from src.hornbeam_grade import changes, fidelity, fit


def test_select_only_frozen_depth_sets():
    x = [
        dict(stage="tune", arm=key(*a), depth=a[0], rate=a[1], method=a[2], f1=0.4, source=0.8)
        for a in MENU
    ]
    y = fit(x)
    assert len(y) == 8
    for z in y:
        assert z["depth"] == (1 if z["period"] == "early" else 7)
        assert z["method"] == ("half" if z["family"] == "harmonic" else "masked")
    x[MENU.index((5, 0.25, "harmonic"))]["f1"] = 0.5
    x[MENU.index((7, 0.25, "harmonic"))]["f1"] = 1
    x[MENU.index((5, 0.25, "fresh"))]["f1"] = 1
    a = fit(x)[0]
    assert a["depth"] == 5 and a["method"] == "harmonic"
    for r in x:
        r["stage"] = "check"
    with pytest.raises(ValueError):
        fit(x)


def test_changes_use_the_winning_source_and_endpoints():
    doc = np.array([5, 2, 7, 9, 4, 0])
    x = np.tile([0, 2, 4, 0.0, 0.0, 0.0], (6, 1))
    v = x.copy()
    v[1, 3] = -1
    v[3, 3] = 2
    v[5, 2] = 5
    y = changes(x, v, doc, v)
    assert y["new_hit"].tolist() == [False, True, False]
    assert y["lost_hit"].tolist() == [True, False, False]
    assert y["winner_change"].tolist() == [True, True, False]
    assert y["address_change"].all()
    assert not y["teacher_reply"].any()


def test_restore_storage_separate_from_diagnostic_prefix():
    data = dict(
        skipped=5,
        receivers=6,
        depth=7,
        method="half",
        trimmed=1,
        state_error=384 * 5 * 4,
        context_error=384 * 6,
        mac=10,
        full=30,
        padded_mac=17,
        padded_full=40,
    )
    bank = dict(depth=7, positions=4, bytes=4 * 768, mac=2, padded_mac=3)
    v = fidelity(data, bank)
    assert v["state_rms"] == 2 and v["context_rms"] == 1
    assert v["reader_ratio"] == 1 / 3 and v["with_build"] == 0.4 and v["padded_with_build"] == 0.5
    assert v["data_bytes"] == 4 * 768
    data["method"] = "fresh"
    v = fidelity(data, bank)
    assert v["data_bytes"] == 0 and v["padded_with_build"] == 17 / 40
