import numpy as np
import pytest

from src.guava import Bursts, literal
from src.mango_stats import envelope
from src.switch_limit import Runs, encode, larger, masks, mixture_slope, pointwise, schedule


def test_replicated_bursts_cover_every_prefix():
    rng = np.random.default_rng(744)
    for _ in range(40):
        g = rng.integers(0, 4, 12)
        w = rng.integers(1, 4, (3, 4))
        w[0, g[0]] = 0
        bids = rng.integers(1, 5, (len(g), 4)).astype(float)
        counts = rng.integers(1, 5, len(g))
        bids[np.arange(4) >= counts[:, None]] = 0
        bill = np.maximum((w[:, g] @ counts) * 2 // 3, 1)
        t = Bursts.make(bids, counts)
        ix = schedule(t, g, w, bill)
        for j, c in enumerate(w[:, g]):
            z = literal(bids, counts, c, bill[j])
            a = ix[j, : bill[j]]
            assert [(i, k) for i, _, k in z] == list(zip(t.question[a], t.step[a], strict=True))
    with pytest.raises(ValueError):
        schedule(t, g, w, bill + 1000)


def test_closed_form_for_all_depth_mixtures_below_one():
    rng = np.random.default_rng(65)
    a = rng.random((30, 9))
    x0, slope = mixture_slope(a)
    for x in np.linspace(0, 1, 39):
        y = envelope(a, np.full(len(a), x))[2]
        np.testing.assert_allclose(x0 + slope * x, y, rtol=0, atol=1e-14)


def test_executes_zero_and_positive_repaired_bound():
    a = np.full((2, 4), 9.0)
    n = np.full((2, 4), 10)
    calls = np.array([1, 1])
    y = n * np.array([0.6, 0.8, 0.9, 0.9])
    p = np.array([0.78, 0.8])
    cap, extra, future, upper = larger(y, calls, n, a / n, p, 0)
    assert cap.tolist() == [3, 4] and extra.tolist() == [3, 3] and future.all()
    assert upper.tolist() == [False, True]
    b = larger(a, calls, n, a / n, p, 0)[1]
    assert b.tolist() == [1, 1]


def test_half_price_and_four_rule_bits():
    count = np.array([[4, 4, 2, 1]])
    x = np.array(
        [[[4.0, 4.0, 2.0, 1.0], [4.0, 4.0, 2.0, 1.0], [3.0, 4.0, 2.0, 1.0], [3.0, 4.0, 2.0, 0.0]]]
    )
    b = masks(x, count, np.ones_like(count), np.array([0.5]), 0, np.array([[1.0, 0.75, 0.7, 0.5]]))
    assert (b[0] & 63).tolist() == [16, 0, 33, 41]
    assert (b[0] >> 6).tolist() == [0, 0, 33, 41]


def test_all_quotas_including_skipped_integer_with_mixed_sizes():
    rng = np.random.default_rng(21)
    n = np.array([2048, 2000, 2400, 1024, 4268])
    limit = 38
    bill = n * limit // 2048
    for _ in range(30):
        z = rng.integers(0, 4, (len(n), bill.max() + 1), dtype="u2")
        flags = z | ((z & 1) << 6)
        runs = Runs.from_code(encode(flags, bill), bill)
        q = np.arange(limit + 1)
        status = z[np.arange(len(n))[:, None], q * n[:, None] // 2048]
        assert np.array_equal(runs.totals(n, limit), (status[1:] == 0).sum(0))
        assert np.array_equal(runs.totals(n, limit, True), ((status[1:] & 1) == 0).sum(0))
        assert np.array_equal(
            runs.exists(),
            np.array([(row[: b + 1] == 0).any() for row, b in zip(z, bill, strict=True)]),
        )
        assert runs.valid_intervals() == [(i, j) for i, j in contiguous(z[0, : limit + 1] == 0)]


def contiguous(ok):
    first = None
    for j, x in enumerate([*ok, False]):
        if first is None and x:
            first = j
        if not x and first is not None:
            yield first, j - 1
            first = None


def test_pointwise_keeps_source_and_never_uses_an_audit():
    y = np.array(
        [
            [[0.4, 1, 0, 0], [1, 0, 0, 0], [0.7, 1, 0, 0]],
            [[0.5, 0, 0.5, 0], [0.5, 1, 0.5, 0], [1, 1, 1, 0]],
            [[0.9, 1, 0, 0.9], [0.9, 1, 0, 0.9], [1, 1, 0, 1]],
        ]
    )
    c, u = pointwise(y, np.array([2, 1, 1]))
    assert c.tolist() == [2, 1, 0]
    assert u[:, 0].tolist() == [0.7, 0.5, 0.9]
