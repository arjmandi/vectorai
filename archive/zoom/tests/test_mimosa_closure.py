from itertools import product

import numpy as np
import pytest

from src.azalea_display import closed
from src.azalea_path import couple
from src.azalea_scope import Guard
from src.mimosa_closure import (
    Active,
    absolute,
    geometry,
    integrate,
    menu,
    place,
)
from src.mimosa_features import Record
from src.mimosa_fit import initialize
from src.mimosa_forecast import BY_NAME, feature_digest, predict, receipt
from src.mimosa_spans import MODES


def example():
    # Physical source order differs from ranking. One protected sentence spans a break.
    g = Guard.make("It is not cold. New snow. It never happened. Long ago. First and last.".split())
    y = Record(
        1,
        np.array([0, 5, 7, 10, 12, 14]),
        np.array([9, 0, 6, 2, 4]),
        np.ones((14, 1)),
        np.ones((5, 1)),
    ).check()
    w = {k: v.astype(float) for k, v in initialize((1, 1)).items()}
    rng = np.random.default_rng(42)
    y.x[:] = rng.standard_normal((14, 1))
    w["intercept"][:] = 6
    return g, y, w


@pytest.mark.parametrize("mode", MODES)
def test_complete_transfer_matches_explicit_normalized_words(mode):
    guard, y, w = example()
    o = BY_NAME["aligned_" + mode + "_e3_l1"]
    u = predict(y, w, o)
    r, (s, _, t) = receipt(y, o, u, feature_digest(y))
    geo = geometry(y, guard)
    a = integrate(y, u, o, geo, 0, s[0, 1])
    raw, p = absolute(y, t[0])
    assert len(raw) == r["intervals"]
    tiny = integrate(y, u, o, geo, 0, s[0, 1], limit=3)
    for k, scope in enumerate(("sentences", "guard")):
        v, q = closed(guard, raw, p, scope)
        entries, n, legal, large = a[k]
        np.testing.assert_array_equal(entries[:, :2], v)
        np.testing.assert_allclose(entries[:, 2], q, atol=1e-14)
        assert n == len(v) and abs(legal - q.sum()) < 1e-12 and large == 0
        if k:
            ids = np.lexsort((v[:, 1], v[:, 0], -q))[:3]
            np.testing.assert_allclose(tiny[k][0], entries[sorted(ids)])
    views = list(menu(y, guard, t[0], a, s[0, 2]))
    assert len(views) == 6
    for scope, _, spans, mass, *_ in views:
        out, info = place(guard, scope, spans, mass)
        assert all(path[0] == path[-1] for path in out.values())
        assert info["independent"] == info["achieved"] == info["upper"]
    with pytest.raises(ValueError):
        integrate(y, u, o, geo, 0, s[0, 1] + 0.01)


def test_too_large_closure_empty_and_cue_budget():
    _, y, w = example()
    o = BY_NAME["raw_conditioned_e7_l1"]
    u = predict(y, w, o)
    _, (s, _, t) = receipt(y, o, u, feature_digest(y))
    guard = Guard.make(["Never"] + ["again"] * 260)
    full = integrate(y, u, o, geometry(y, guard), 0, s[0, 1])
    for scope, _, spans, mass, n, legal, large in menu(y, guard, t[0], full, s[0, 2]):
        assert n == 0 and legal == 0 and large > 0
        offers, cert = place(guard, scope, spans, mass)
        assert cert["upper"] == 0 and all(path == ((), (), ()) for path in offers.values())


def test_compressed_cells_match_all_word_subsets_and_nested_triples():
    rng = np.random.default_rng(94)
    # Interior words without edges may be uncovered, but prices still pay every covered word.
    masks = np.array(list(product([0, 1], repeat=7)), bool)
    caps = (2, 4, 6)
    for _ in range(10):
        spans = (
            np.array(sorted({(int(i), int(j)) for i, j in rng.integers(8, size=(20, 2)) if j > i}))
            .reshape(-1, 2)
            .astype(int)
        )
        cost = rng.integers(0, 51, len(spans))
        g = Active.from_spans(spans, cost)
        s = couple(g, caps, 10000)
        gains = sum(
            (masks[:, a:b].all(1) * c for (a, b), c in zip(spans, cost, strict=True)),
            start=np.zeros(len(masks), int),
        )
        budgets = [masks.sum(1) <= k for k in caps]
        optimum = [gains[ok].max() for ok in budgets]
        np.testing.assert_array_equal(optimum, s.choices["independent"].gain)
        best = max(
            gains[budgets[0] & (~masks | v).all(1)].max()
            + gain
            + gains[budgets[2] & (masks | ~v).all(1)].max()
            for v, gain in zip(masks[budgets[1]], gains[budgets[1]], strict=True)
        )
        assert s.upper == s.lower == best
        for mask, c in zip(s.choices["coupled"].mask, s.choices["coupled"].gain, strict=True):
            raw = np.zeros(7, bool)
            for a, b in g.decode(mask):
                raw[a:b] = True
            assert c == gains[(masks == raw).all(1)].item()


def test_rank_limits_before_and_after_merging_can_disagree():
    guard = Guard.make((["one"] * 47 + ["period."] + ["Two"] * 47 + ["period."]))
    spans = np.array([[0, 1], [1, 2], [48, 49]])
    p = np.array([0.26, 0.26, 0.48])
    u, v = closed(guard, spans, p, "sentences")
    full, _ = place(guard, "sentences", u, v)
    u, v = closed(guard, spans[2:], p[2:], "sentences")
    top, _ = place(guard, "sentences", u, v)
    assert full["independent"][0] == ((0, 48),)
    assert top["independent"][0] == ((48, 96),)


def test_full_book_path_certificate_and_unrounded_reward():
    from src.mimosa_views import display, pack, verify

    g, y, w = example()
    y.x = np.tile(y.x, (30, 1))
    y.z = np.tile(y.z, (30, 1))
    y.ptr = np.r_[0, np.cumsum(np.tile(np.diff(y.ptr), 30))]
    y.anchor = np.tile(y.anchor, 30)
    y.check()
    o = BY_NAME["aligned_transport_e12_l1"]
    u = predict(y, w, o)
    _, r = receipt(y, o, u, feature_digest(y))
    channels = display(y, g, o, u, r)
    out = pack({o.meeting: channels})
    assert out["pieces"].shape == (30, 30, 3)
    assert np.max(out["actual"]) > 0
    np.testing.assert_allclose(out["actual"][:, 0, 0], 1 - r[0][:, 2])
    out["actual"][0, 0, 0] = 0
    with pytest.raises(ValueError):
        verify(out, tuple(out["names"]))
