import json
from dataclasses import replace

import numpy as np
import pytest

from src.data import OUT
from src.overtake import Reader, fit
from src.overtake_grid import Paths
from src.scout import CAP, FIXED, NAMES, ORDER, PRIMARY, plan, raw_rank
from tests.test_overtake import Visible
from tests.test_tilt import example


def settings():
    return json.loads((OUT / "scout-settings.json").read_text())


def test_menu_and_tamper():
    r = settings()
    q = plan(r)
    assert len(set(FIXED)) == len(FIXED) == 3708 and len(q) == 90
    assert len(NAMES) == 80 and tuple(q) == ORDER
    assert q[PRIMARY] == q["pair_field"] and r[3]["name"] == CAP
    for k, v in (
        ("price", 34.0),
        ("view", "box"),
        ("step", 76),
        ("name", CAP),
        ("reason", "repair"),
        ("fallback", 1),
    ):
        with pytest.raises(ValueError):
            plan([{**r[0], k: v}] + r[1:])
    with pytest.raises(ValueError):
        plan(r[::-1])
    p = q[PRIMARY][0]
    for v in [replace(p, view="other"), replace(p, start=True), replace(p, tilt=-1)]:
        with pytest.raises(ValueError):
            v.checked()


@pytest.mark.parametrize("seed", range(7))
def test_comparison(seed):
    x, raw, book = example(2903 + seed, n=39)
    reader = Reader(Visible(x, seed, seed == 1), fit(raw, book.truth[:, 1::2]))
    paths = Paths(reader, raw)
    for k, (rule, count) in plan(settings()).items():
        if k in NAMES and k not in [PRIMARY, CAP]:
            continue
        assert count is None
        a = paths.check(raw, rule)
        b = book.score(a.act.mask, a.code)
        assert np.array_equal(a.act.billed, b["tokens"])
        if k == "pair_force":
            assert np.all(b["reads"] >= 1)


def test_raw_scores():
    x = np.arange(18 * 8 * 75, dtype=float).reshape(18, 8, 75) / 150
    assert np.all(raw_rank(x).argmax(1) == 7)
    np.testing.assert_allclose(raw_rank(x).sum(1), 1)
    x[0, 2, 0] = 10000
    r = raw_rank(x)
    assert (r > 0).all() and (r < 1).all()
    x[3, 1, 1] = np.inf
    with pytest.raises(ValueError):
        raw_rank(x)
    with pytest.raises(ValueError):
        raw_rank(x[:, :7])
