from itertools import product

import numpy as np
import pytest

from src.grid_limit import BINS, enclosed
from src.grid_limit_question import (
    contraction,
    masses,
    pooled,
    possible,
    project,
    response,
    scores,
    verify,
)
from src.grid_limit_read import modes, replies
from src.response_audit import address, lookup_score, normalized, probability
from src.tangent import Memory


def test_signs_and_contractions_on_all_box_vertices():
    rng = np.random.default_rng(411)
    low = rng.normal(size=(1, 8))
    high = low + rng.uniform(size=low.shape)
    m = rng.normal(size=(8, 3))
    box = contraction((low, high), m)
    for vertex in product((False, True), repeat=8):
        x = np.where(vertex, low, high)
        enclosed(box, x @ m)
    with pytest.raises(ValueError):
        contraction((high, low), m)


def test_weighted_average_even_at_gap_cap():
    v = np.array([[1.0, -1.0, 30.0], [-5.0, -6.0, 4.0], [-3.0, 0.0, 0.5], [55.0, -9.0, 412.0]])
    gap = np.array([[0.0, 0.002, 32.0, 810.0], [32.0, 31.99, 0.0, 0.0], [0.004, 0.012, 0.02, 0.0]])
    table = np.exp(-np.linspace(0, 32, BINS))
    lo, hi = table * 0.99, np.minimum(1.0, table + 0.0001)
    reply = response(gap, v, (lo, hi))
    enclosed(reply, probability(gap, table) @ v)
    mm = masses(gap, (lo, hi))
    for pick in product((False, True), repeat=4):
        w = np.where(pick, *mm)
        y = w @ v / w.sum(axis=1, keepdims=True)
        enclosed(reply, y)
        enclosed(pooled(reply, np.array([0, 2, 3])), np.vstack([y[:2].mean(0), y[2]]))
    with pytest.raises(ValueError):
        response(gap, v, (lo * 0, hi))


def test_third_place_includes_ties_even_if_stable_sort_excludes_them():
    low = np.array([[8.0, 9.0, 5.0, 4.0, 1.0, -5.0]])
    high = np.array([[8.0, 9.0, 5.0, 5.0, 8.0, -2.0]])
    np.testing.assert_array_equal(possible((low, high)), [[True, True, True, True, True, False]])
    with pytest.raises(ValueError):
        possible((low, high), 7)


def test_centered_scores_and_ordinal_sets():
    rng = np.random.default_rng(1453)
    q = rng.normal(size=(30, 384))
    rot = normalized(rng.normal(size=(384, 384))).astype("f")
    p = address(rng.normal(size=(74, 384)), rot)
    b, z = project(p, rot)
    box = scores((q - 0.001, q + 0.001), (b, z))
    for _ in range(12):
        y = q + rng.uniform(-0.001, 0.001, q.shape)
        raw = lookup_score(y, p, rot)
        order = np.argsort(-raw, axis=1, kind="stable")[:, :3]
        verify(y, raw, z, box, order)
    with pytest.raises(ValueError):
        verify(y, raw + 1, z, box, order)


def test_replies_agree_with_direct_and_table_equations():
    rng = np.random.default_rng(451)
    memories = []
    for _ in range(12):
        memories.append(
            Memory(
                rng.normal(size=(256, 32)).astype("f2"),
                rng.normal(size=256).astype("f2"),
                rng.normal(size=(256, 32)).astype("f2"),
            )
        )
    q = rng.normal(size=(261, 384)).astype("f2")
    ptr = np.array([0, 7, 50, 261])
    mass = np.exp(-np.linspace(0, 32, BINS))
    r = replies(
        {"q": q, "ptr": ptr}, memories, {"grid": {257: mass}}, [("direct", 0), ("grid", 257)]
    )
    for key, table in ((("direct", 0), None), (("grid", 257), mass)):
        for h, m in enumerate(memories):
            p = slice(32 * h, 32 * h + 32)
            x = q[:, p].astype("d") @ m.k.T.astype("d") / np.sqrt(32.0) + m.b
            w = probability(x.max(1, keepdims=True) - x, table)
            y = w @ m.v.astype("d")
            target = np.stack([y[i:j].mean(0) for i, j in zip(ptr[:-1], ptr[1:], strict=True)])
            np.testing.assert_allclose(r[key][:, p], target, atol=2e-15, rtol=3e-15)
    assert len(set(modes())) == 535 and len(set(modes(True))) == 25
