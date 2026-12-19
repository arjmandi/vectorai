from types import SimpleNamespace

import numpy as np
import pytest

from src.conduit import uncertainty
from src.pointer import anchors
from src.squadshifts_observe import Replies


def fake():
    rng = np.random.default_rng(413)
    n = 27
    length = 45
    j = np.arange(n) % 8
    raw = rng.normal(size=(n, length, 3)).astype("f2")
    packet = anchors(raw)
    y = dict(
        question=np.full(n, 10),
        lengths=np.full((n, 8), length),
        prior=np.tile(np.arange(8, 0, -1), (n, 1)),
        head=np.tile(packet[:, None, :], (1, 8, 1)),
    )
    data = dict(
        pointer=j,
        extra=uncertainty(raw, np.full(n, length), packet),
        exchange=packet,
        equilibrium=packet.copy(),
        step=packet.copy(),
        equilibrium_locator=packet.copy(),
        step_locator=packet.copy(),
        maps=rng.normal(size=(n, 8, 75)),
    )
    return y, data


def test_pricing():
    y, data = fake()
    r = Replies(y, data)
    i = np.arange(r.n)
    np.testing.assert_array_equal(r.record("exchange")[0], data["exchange"])
    np.testing.assert_array_equal(r.lead, 0)
    np.testing.assert_array_equal(r.record("main")[0], data["exchange"])
    for k in ("equilibrium", "step", "exchange"):
        q = r.access(k)
        with pytest.raises(ValueError):
            q(i, (r.j + 1) % 8)
        q(i, r.j)
        with pytest.raises(ValueError):
            q(i, r.j)
    with pytest.raises(ValueError):
        r.access("exchange_locator")
    for k in ("equilibrium_locator", "step_locator"):
        r.access(k)(i, r.lead)
        with pytest.raises(ValueError):
            r.access(k)(i, r.j)


def test_wrong_copy():
    y, data = fake()
    data["step_locator"][0, 2] += 1
    with pytest.raises(ValueError):
        Replies(y, data)
    y, data = fake()
    data["hidden"] = data["pointer"]
    with pytest.raises(ValueError):
        Replies(y, data)


def test_projection_order_when_lengths_tie():
    pytest.importorskip("mlx.core")
    from src.squadshifts_device import Pair

    lengths = np.array([3, 5, 3, 2, 1])
    ptr = np.r_[0, np.cumsum(lengths)]
    b = SimpleNamespace(length=lengths, ptr=ptr, token=np.arange(ptr[-1]))
    p = Pair.__new__(Pair)
    p.chunks = [np.full((2, 6, 64), -1, dtype=np.int8), np.full((3, 7, 64), -1, dtype=np.int8)]
    for k, i in enumerate(np.argsort(lengths, kind="stable")):
        p.chunks[int(k >= 2)][k if k < 2 else k - 2, 1 : lengths[i] + 1] = i + 1
    result = p.terms(b)
    np.testing.assert_array_equal(result[:, 0], np.repeat(1 + np.arange(5), lengths))
    with pytest.raises(ValueError):
        p.terms(b)
