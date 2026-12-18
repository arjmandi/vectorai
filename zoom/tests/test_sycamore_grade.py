import numpy as np
from test_sycamore_probe import inputs

from src.azalea_scope import Guard
from src.sycamore_display import NAMES, raw, registered, solve
from src.sycamore_grade import flags, select
from src.sycamore_probe import Probe


def test_full_sentence_selection_even_when_tempted_by_independence():
    f = flags(NAMES)
    m = np.full((720, 3), 193)
    m[f["direct"]] = 200
    m[~f["full"]] = 240
    m[~f["ordered"]] = 342
    valid = np.flatnonzero(f["full"] & f["field"] & f["copy"] & f["coupled"])
    m[valid[1]] = [232, 239, 240]
    m[valid[2]] = [232, 239, 278]
    m[valid[3]] = [231, 260, 300]
    s = select(m)
    assert s["policy"] == NAMES[valid[2]] and s["best_short"] == 342 and s["worst"] == -110
    assert len(registered(s["policy"])) == 721
    assert s["direct"].startswith("sentences_") and s["guard"].startswith("guard_")


def test_literal_placement_support_and_prices():
    query, obs = inputs()
    p = Probe.read(query, obs, "copy")
    g = Guard.make("He was not late. They left. Yet he never went out.".split())
    ptr = np.array([0, 6, 11])
    candidates = raw(p, g, ptr)
    assert len(candidates) == 12
    for span, prob in candidates.values():
        assert abs(prob.sum() - 1) < 1.0e-10
        assert np.all(
            ptr.searchsorted(span[:, 0], "right") == ptr.searchsorted(span[:, 1] - 1, "right")
        )
        for k in ("sentences", "guard"):
            options, cert = solve(g, span, prob, k)
            for path, gain in options.values():
                for v in path:
                    counts = g.inspect(v)
                    assert not counts["broken"]
                    if k == "sentences":
                        assert not counts["partial"]
                assert min(gain) > 0 and sum(gain) == cert[-1]


def test_full_checks_keep_the_question_first():
    import pytest

    from src.azalea_grade import TERMS
    from src.sycamore_grade import verify_panel
    from src.tulip_grade import LABELS

    whole = flags(NAMES)["full"]
    views = dict(gain=np.zeros((30, len(NAMES), 3), int), proof=np.zeros((30, 144, 9), int))
    p = np.zeros((30, len(NAMES), 3, len(TERMS)), int)
    extra = np.zeros((len(NAMES), 3, 4), int)
    lost = np.zeros((30, len(NAMES), 2), int)
    c = np.zeros((30, 3, 3), bool)
    c[4, 2, :] = True
    p[4, whole, :, 0] = 1
    y = verify_panel(NAMES, views, p, lost, extra, c)
    assert y["totals"].shape == (720, 3, len(LABELS))
    p[3, whole, :, 0] = 1
    with pytest.raises(ValueError):
        verify_panel(NAMES, views, p, lost, extra, c)
