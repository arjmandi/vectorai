import numpy as np
import pytest

from src.lantana_grade import PRIOR, competitions, differences
from src.lantana_options import MAIN, MENU, chosen, relative_choice


def dummy():
    _, p = relative_choice(np.ones((3, len(MENU)), int), np.arange(len(MENU)), 100, 25)
    return chosen(p)


def test_comparison_counts_and_matched_models():
    k = dummy()
    tests = competitions(k, PRIOR + len(MENU))
    assert len({(a, c) for a, b, c, d, e in tests}) == len(tests)
    assert len(tests[0][3]) == 3057 and tests[0][0] == MAIN
    for target, j, name, rivals, fixed in tests:
        assert k[target] == j and fixed == (name == "fixed")
        assert j not in rivals and len(set(rivals)) == len(rivals)
        if name.startswith("matched_"):
            assert len(rivals) == 1
            r = MENU[rivals[0]]
            assert r.alternative("energy") == MENU[j]


def test_short_differences_include_every_answer():
    raw = [dict(label=k) for k in ("yes", "no", "don't know", "unsupported")]
    counts = np.tile([0, 2, 4, 12], (4, 1))
    v = np.zeros((4, 4, len(MENU)), "i1")
    k = dummy()
    j = k["one_substitute"]
    v[:, -1, j] = 1
    r = differences(raw, k, v, counts)
    assert r.shape == (2, 4, 13, 6)
    assert r[0, -1, -1].tolist() == [4, 4, 1, 1, 1, 1]
    assert not r[1, :, :, 1:4].any()
    v[0, 1, j] = 1
    with pytest.raises(ValueError):
        differences(raw, k, v, counts)
