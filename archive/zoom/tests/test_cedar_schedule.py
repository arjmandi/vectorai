from functools import lru_cache

import numpy as np
import pytest

from src import cedar, larch
from src.cedar_schedule import panel, reconstruct


@lru_cache(None)
def settings():
    f = larch.Field("held", "context", "balanced", 0.5)
    rules = [cedar.Rule(family, 0.75, 3.0, 0.9, 0.06) for family in cedar.FAMILIES]
    laws = {k: larch.Rule(f, k, k in ("twice", "option"), 0.05) for k in larch.FAMILIES}
    cases = panel(rules, rules[1], laws)
    rng = np.random.default_rng(744)
    s = np.sort(-rng.normal(size=(33, 32)), axis=1) * -1
    t = s + rng.standard_normal(s.shape)
    y = rng.integers(0, 4, size=(len(s), 9))
    return cases, {f: larch.train(f, s, t, y)[0]}


@pytest.mark.parametrize("j", range(30))
def test_limited_callback(j):
    cases, trained = settings()
    schedule = list(cases.values())[j]
    rng = np.random.default_rng(77)
    s = rng.normal(size=(18, 32))
    s[0] = 0
    t = rng.normal(size=s.shape)
    visits = np.zeros_like(s, int)

    def pay(i, c):
        assert len(set(zip(i, c, strict=True))) == len(i) and not visits[i, c].any()
        visits[i, c] += 1
        return t[i, c]

    used, fallback = schedule.purchase(s, pay, trained)
    assert fallback >= 0 and np.array_equal(visits, used.seen)
    assert reconstruct(schedule, trained, s, used.score, used.turns) == visits.sum()
    hidden = np.where(visits, t, np.nan)
    again, _ = schedule.purchase(s, lambda i, c: hidden[i, c], trained)
    np.testing.assert_array_equal(again.turns, used.turns)
    wrong = used.score.copy()
    wrong[~used.seen] -= 1
    with pytest.raises(ValueError):
        reconstruct(schedule, trained, s, wrong, used.turns)
    copy = used.turns.copy()
    copy[0, used.order[0, -1]] = 1
    with pytest.raises(ValueError):
        reconstruct(schedule, trained, s, used.score, copy)


def test_same_law():
    cases, trained = settings()
    rng = np.random.default_rng(29)
    s, t = rng.normal(size=(2, 64, 32))
    for scale in (8, 128, 4096):
        result = [
            p.purchase(s, lambda i, c: t[i, c], trained)[0]
            for p in cases.values()
            if p.rule.family == "twice" and p.bins == scale
        ]
        assert len(result) == (2 if scale == 4096 else 3)
        for z in result[1:]:
            np.testing.assert_array_equal(z.turns, result[0].turns)
            np.testing.assert_array_equal(z.score, result[0].score)
