"""Wire boundaries, exact replay and no-query invariants for the natural reader."""

import numpy as np
import pytest
import qa_direct as stat
import qa_rate as rate
import qa_wire as initial
from natural_code import pack as original
from qa_conditional import conditional
from qa_data import Source, components, target_span
from qa_flow import context, probability
from qa_head import best, starts
from qa_metrics import canonical, f1
from test_research import corrupt


def test_span_coverage():
    for n in (1, 32, 124, 320, 321, 353, 560, 942, 1024):
        grid = starts(n)
        assert grid == sorted(set(grid))
        for i in range(n):
            assert any(a <= i and min(n, i + 32) <= a + 320 for a in grid)
    a = np.array([0.0, 3.0, 1.0, 0.0])
    b = np.array([4.0, 0.0, 0.0, 8.0])
    assert best(a, b) == (1, 4, 11.0)
    assert best(a, b, 1) == (3, 4, 8.0)
    assert target_span(np.array([[0, 2, 7], [1, 6, 9]]), 3, 5) == (1, 2)
    assert target_span(np.array([[0, 2, 7], [1, 6, 9]]), 2, 7) == (1, 3)
    assert canonical("A fox, in THE hall.") == ["fox", "in", "hall"]
    assert f1(["bb", "bb"], ["bb", "cb"]) == 0.5


def test_source_components():
    docs = [
        Source("", np.asarray(d, dtype="u2"), [], "")
        for d in ([2, 3, 4], [4, 5, 6], [1, 3, 4, 5], [0, 9, 7])
    ]
    components(docs, n=2)
    assert [a.group for a in docs] == [0, 0, 0, 3]


def test_region_count():
    rng = np.random.default_rng(42)
    groups = rng.integers(rate.SIZE, size=721)
    freq = np.full(rate.SIZE, 64)
    blob = rate.encode_regions(groups, freq)
    assert blob == original(groups, freq)
    np.testing.assert_array_equal(rate.decode_regions(blob, len(groups), freq), groups)
    for broken in (blob[:-1], blob + b"X", b""):
        with pytest.raises(ValueError):
            rate.decode_regions(broken, len(groups), freq)


def dummy(rng):
    shape = (rate.SIZE, initial.WIDTH)
    valid = np.ones(shape, bool)
    valid[::2, -1] = False
    expected = rng.normal(size=(*shape, initial.MAX_SIGNS))
    hist = rng.integers(1, 55, size=shape)
    hist[:10] *= 1000
    return rate.combine(dict(valid=valid, prior=np.log(hist + 0.5), expected=expected))


@pytest.mark.parametrize("profile", rate.PROFILES)
def test_adaptive_measurements(profile):
    rng = np.random.default_rng(888)
    p = dummy(rng)
    for n, cap, high in [(1, 125, 1), (31, 128, 10), (625, 1280, 10), (246, 824, 1024)]:
        g = rng.integers(high, size=n)
        obs = rng.normal(size=(n, rate.MAX_SIGNS)) > 0.0
        wire, cost = rate.encode(g, obs, p, profile=profile, cap=cap)
        assert len(wire) == cap and cost["header"] == 32
        assert (32 + cost["regions"] + cost["padding"]) * 8 + cost["signs"] + cost[
            "rounding"
        ] == 8 * cap
        re = rate.relabel(wire, "ode_hard")
        assert re[32:] == wire[32:]
        m, pro, c, b = rate.parse(re, p)
        assert m == "ode_hard" and pro == rate.PROFILES.index(profile)
        assert cost["signs"] == (b != 0).sum()
        assert np.all((b == 0) | ((b > 0) == obs))
        np.testing.assert_array_equal(g, c)
        # A perturbation confined to unmeasured directions cannot change this record.
        other = np.where(b != 0, obs, ~obs)
        assert rate.encode(g, other, p, profile=profile, cap=cap)[0] == wire
        for bad in corrupt(wire):
            with pytest.raises(ValueError):
                rate.parse(bad, p)


def test_uniform_wire():
    rng = np.random.default_rng(42)
    n = 853
    g = rng.integers(1024, size=n)
    obs = rng.normal(size=(n, rate.MAX_SIGNS)) > 0.0
    packet, cost = initial.serialize(g, obs, "ode", 0)
    _, _, c, b = initial.parse(packet)
    np.testing.assert_array_equal(g, c)
    assert (b != 0).sum() == cost["signs"] and ((b == 0) | ((b > 0) == obs)).all()
    for bad in corrupt(packet):
        with pytest.raises(ValueError):
            initial.parse(bad)


@pytest.mark.parametrize("method", stat.MODES)
def test_static_modes(method):
    rng = np.random.default_rng(42)
    p = dict(
        mu=np.zeros(384, "f4"),
        basis=np.eye(384, dtype="f4"),
        books=rng.normal(size=(12, 256, 384)).astype("f4"),
        axis=np.arange(96),
        levels=np.zeros((96, 5, 16), "f4"),
    )
    x = rng.normal(size=(222, 384)).astype("f4")
    r = max(k for k in stat.BLOCKS if k * 4 <= (1536 - 32) * 8 // len(x))
    p[f"rot{r}"] = p["basis"]
    for j, a in enumerate(np.array_split(x, r, axis=1)):
        p[f"c{r}_{j}"] = a[:16]
    wire, cost = stat.fit(x, p, method, 1536)
    assert len(wire) == 1536 and sum(cost[k] for k in ("header", "body", "padding")) == 1536
    y = stat.solve(wire, p)
    assert y.shape == x.shape and np.isfinite(y).all()
    if method == "opq":
        np.testing.assert_array_equal(y[:16], x[:16])
    for bad in corrupt(wire):
        with pytest.raises(ValueError):
            stat.solve(bad, p)


def test_full_and_branch_share_context():
    import torch
    from transformers import BertConfig, BertForQuestionAnswering

    torch.manual_seed(875)
    torch.set_num_threads(1)
    cfg = BertConfig(
        vocab_size=120,
        hidden_size=24,
        num_hidden_layers=3,
        num_attention_heads=4,
        intermediate_size=31,
    )
    cfg._attn_implementation = "eager"
    m = BertForQuestionAnswering(cfg).eval().double()
    a = np.random.default_rng(71).standard_normal((139, 24))
    b = conditional(m.bert, a, np.repeat(a[:, None, :], 2, axis=1))
    y = context(m, a)
    np.testing.assert_allclose(b[:, 0], y, atol=1.0e-10)
    np.testing.assert_allclose(b[:, 1], y, atol=1.0e-10)
    aa = a.copy()
    aa[12] += np.arange(24)
    diff = conditional(m.bert, aa, a[:, None, :])[:, 0] - y
    assert np.linalg.norm(diff[:12]) > 1.0e-7
    assert np.linalg.norm(diff[128:]) < 1.0e-10
    np.testing.assert_allclose(probability(np.array([[0.0, 0.0]])), [[0.5, 0.5]])


def test_group_draws_and_fresh_max():
    from qa_report import DRAWS, draws, gain

    w = draws([9, 9, 10, 11, 15, 15], 8801)
    assert w.shape == (DRAWS + 1, 6)
    np.testing.assert_array_equal(w[:, 0], w[:, 1])
    np.testing.assert_array_equal(w[:, 4], w[:, 5])
    assert np.all(w[:, [0, 2, 3, 4]].sum(1) == 4)
    a = np.arange(DRAWS + 1) % 2
    v = {"field": np.zeros(len(a)) + 0.6, "x": a, "z": 1 - a}
    for sign in (-1, 1):
        stat = gain(v, "field", ["x", "z"], sign)
        assert np.isclose(stat["lo"], -0.6 if sign < 0 else -0.4)
        assert np.isclose(stat["lo"], stat["hi"])


def test_nested_leading_and_trailing_words():
    from qa_metrics import interval

    indices = np.arange(0, 800, 3)
    for i in [0, 5, 199, 511, 799]:
        small, medium, large = [interval(indices, 800, i, n) for n in (48, 112, 224)]
        assert large[0] <= medium[0] <= small[0] <= i < small[1] <= medium[1] <= large[1]
    assert interval(indices[:47], 140, 22, 48) is None
