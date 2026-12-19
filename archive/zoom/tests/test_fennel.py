from types import SimpleNamespace

import numpy as np
import pytest

from src.azalea_scope import contains, spread
from src.caraway_scope import boundaries
from src.chervil_field import decide
from src.fennel import NAMES, NESTED, POLICIES, Ledger, audit, pack, panels
from src.native import extension


def test_exhaustive_masks_with_previous_words():
    lib = extension("fennel")
    rng = np.random.default_rng(3496)
    for n in range(1, 10):
        masks = [spread((i, i + 1) for i in range(n) if (v >> i) & 1) for v in range(1 << n)]
        for trial in range(16):
            legal = np.r_[0, 1 + np.flatnonzero(rng.random(n - 1) > 0.25), n]
            events = [tuple(sorted(rng.choice(legal, size=2, replace=False))) for _ in range(9)]
            weights = rng.integers(0, 20, len(events))

            def value(runs, events=events, weights=weights):
                return sum(w for e, w in zip(events, weights, strict=True) if contains(runs, [e]))

            k = trial % 3 + 1
            keep = [v for v in masks if len(v) <= k and all(u in legal for p in v for u in p)]
            old = keep[rng.integers(len(keep))] if trial % 4 else ()

            def price(m):
                return sum(b - a for a, b in m)

            options = [(price(m), value(m)) for m in keep if contains(m, old)]
            budgets = list(range(max(1, price(old)), n + 1))
            for w, x in zip(budgets, lib.best(events, weights, old, budgets, k), strict=True):
                assert tuple(x) in keep and contains(x, old) and price(x) <= w
                assert value(x) == max(v for cost, v in options if cost <= w)


def test_empty_and_invalid():
    lib = extension("fennel")
    assert lib.best([], [], [], [48, 112], 3) == [[], []]
    assert lib.best([(0, 2), (2, 5)], [3.0, 7.0], [], [5], 1) == [[(0, 5)]]
    with pytest.raises(ValueError):
        lib.best([], [], [(0, 3), (4, 7)], [5], 2)
    for val in (np.nan, -0.1, np.inf):
        with pytest.raises(ValueError):
            lib.best([(0, 1)], [val], [], [48], 3)
    with pytest.raises(ValueError):
        lib.Page([0, 2, 2, 5])
    page = lib.Page([0, 1, 3, 4, 5, 9])
    assert page.fill([(1, 3), (4, 5)], [(1, 9)], 7) == [(1, 5)]
    assert page.fill([(1, 3)], [(0, 3)], 4) == [(0, 3)]
    with pytest.raises(ValueError):
        page.fill([(1, 2)], [(1, 9)], 8)
    with pytest.raises(ValueError):
        page.fill([(1, 3)], [(4, 9)], 8)


def record(n=650):
    w = ["space" if i % 50 != 49 else "Done." for i in range(n)]
    for i in range(50, n - 4, 150):
        w[i] = "Never"
    # Capitalize the new sentence start, since the scanner checks it.
    for j in range(0, n, 50):
        w[j] = w[j].capitalize()
    ids = np.arange(n)
    ids[20] = 19
    x = np.array([5, 160, 287, 600])
    return SimpleNamespace(
        src=np.column_stack([np.arange(4), x, x + 30, x, x + 30]),
        ids=ids,
        w=w,
        bits=boundaries(w, ids),
        cs=np.column_stack([x, x + 30, np.ones(4)]),
        pc=np.full((4, 2, 4), 0.01),
        ps=np.arange(1, 17).reshape(4, 2, 2) / 17,
        father=np.arange(4),
        unit=(((15, 18),), ((168, 172),), ((288, 289), (305, 308)), ((609, 610),)),
        primary=np.ones(4, bool),
        raw=np.array([[0.4, 0.4], [0.2, 0.3], [0.5, 0.4], [0.1, 0.1]]),
        prob=np.ones((4, 3)) * 0.4,
    )


def test_whole_panel_boundaries_and_retention():
    e = record()
    raw, _, _ = decide(e)
    forced = np.broadcast_to([0, 0], raw.shape)
    out, ledgers = panels(e, raw, forced)
    wide = ledgers["wide"].scope
    cue = ledgers["cue"].scope
    assert not wide.valid[20] and not wide.valid[52] and wide.valid[50]
    assert len(set(NAMES)) == len(out) == 136
    assert sum(p.candidate for p in POLICIES) == 17
    assert sum(p.control for p in POLICIES) == 94
    data = pack(out)
    used, nruns, kept, broken = audit(data, e.ids, wide, cue)
    for policy, views in zip(POLICIES, out, strict=True):
        if policy.task != "unpinned":
            assert all(contains(v, [(15, 18)]) for v in views)
        for v in views:
            assert not wide.inspect(v)["broken"]
    assert kept[NESTED].all() and (nruns <= 3).all() and not broken.any()
    with pytest.raises(ValueError):
        changed = data.copy()
        changed[0, 0, 0, 0] = 20
        audit(changed, e.ids, wide, cue)


def test_block_reward_and_pin():
    e = record()
    ledger = Ledger(e, "wide", np.arange(4))
    mass = np.ones(4) * 0.25, np.ones(4) * 0.25
    assert ledger.pin([0, 0]) == [(15, 18)] and ledger.pin([0, -3]) == []
    assert np.isclose(sum(ledger.money("blocks", mass)[1]), 1.0)
    assert np.isclose(sum(ledger.money("mixed", mass)[1]), 1.3)
    assert ledger.nearest(76, 48) == [(100, 101)]
    assert ledger.nearest(76, 112) == [(50, 100)]
