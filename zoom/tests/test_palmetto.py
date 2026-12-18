import numpy as np
import pytest

from src.palmetto import (
    BLENDS,
    DIM,
    FORMS,
    SIZE,
    WHOLE,
    direct,
    factor,
    memories,
    observe,
    quadratic_area,
    sequence,
    untrained,
)


def samples():
    w = np.array(
        [
            [0, 0, 0, 0],
            [0, 2, 2, 2],
            [0, 0, 9, 10],
            [0, 3, 7, 9],
            [0, 0, 0, 10],
            [0, 8, 8, 15],
            [0, 5, 7, 7],
        ]
    )
    x = np.random.default_rng(39).normal(size=(len(w), 4, 11, 3))
    for j in range(1, 4):
        same = w[:, j] == w[:, j - 1]
        x[same, j] = x[same, j - 1]
    return x, w


def test_reading_order_is_a_history_quadratic():
    x, w = samples()
    for blend in BLENDS:
        z = observe(x, w, factor(x), blend)
        h = memories(z, w)
        a = sequence(z, w, "area")[:, :, WHOLE:]
        np.testing.assert_allclose(direct(z), a, atol=1.0e-13)
        np.testing.assert_allclose(quadratic_area(h), a, atol=1.0e-13)
        assert not a[0].any()
        assert a[3, 1].any()
    assert untrained(x).shape == (len(x), 4, 14, 3)


def test_past_and_other_requests_are_invisible():
    x, w = samples()
    z = observe(x, w, factor(x), "bounded")
    for mode in FORMS:
        a = sequence(z, w, mode)
        assert a.shape == (len(z), 4, SIZE[mode])
        assert not np.diff(a, axis=1)[np.diff(w, axis=1) == 0].any()
        np.testing.assert_array_equal(a[::-1], sequence(z[::-1], w[::-1], mode))
        for t in (1, 2, 3):
            new = z.copy()
            new[:, t:] = new[:, t - 1 : t]
            tw = w.copy()
            tw[:, t:] = tw[:, t - 1 : t]
            b = sequence(new, tw, mode)
            np.testing.assert_array_equal(b[:, :t], a[:, :t])
    x[0, 2] += 1
    with pytest.raises(ValueError):
        observe(x, w, factor(x), "raw")


def test_same_endpoints_opposite_paths():
    a = np.zeros((2, 4, DIM))
    a[0, 1, 0] = a[1, 1, 1] = 1.0
    a[0, 2, 1] = a[1, 2, 0] = 1.0
    w = np.broadcast_to([0, 5, 7, 9], (2, 4))
    z = sequence(a, w, "area")
    assert z[0, 3, WHOLE] == 1.0 and z[1, 3, WHOLE] == -1.0
    b = sequence(a, w, "symmetric")
    np.testing.assert_array_equal(b[0, 3, WHOLE:], b[1, 3, WHOLE:])


def test_all_direct_pools_and_ties_are_stable():
    from src.palmetto_options import MENU, chosen, policies, selection

    raw = [
        dict(PassageID="p", QuestionID=i, PassageEditID=0, sentence2="same", label="yes")
        for i in range(3)
    ]
    y = np.zeros((3, 4, len(MENU)), int)
    assert len(set(s.name for s in policies())) == 232
    assert sum(r.eligible("direct") for r in MENU) == 202
    scores, choices = selection(raw, y)
    assert len(scores) == 232 and chosen(choices)["direct"] == 0
    j = chosen(choices)["area"]
    assert MENU[j].blend == "raw" and MENU[j].kind == "ridge" and MENU[j].level == 0.1
    y[0, 2, j] = 1
    _, choices = selection(raw, y)
    assert chosen(choices)["area"] == j + 1
