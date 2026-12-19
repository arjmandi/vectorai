"""Small independent checks for paired projections and message directions."""

import numpy as np
import pytest
import qa_rate
from qa_flow import probability
from qa_wire import MAX_SIGNS, SIZE
from surface_field import Field
from surface_grade import limits
from surface_wire import hops, pack, relations, tag, unpack


def sample(n=15, width=10):
    r = np.random.default_rng(5507)
    p = qa_rate.combine(
        dict(
            groups=np.arange(SIZE * width).reshape(SIZE, width),
            expected=r.normal(size=(SIZE, width, MAX_SIGNS)).astype("f4"),
            valid=np.ones((SIZE, width), bool),
            prior=np.log(r.integers(10, size=(SIZE, width)) + 0.5).astype("f4"),
        )
    )
    g = r.integers(SIZE, size=n)
    x = r.normal(size=(n, MAX_SIGNS)).astype("f4")
    return p, g, x


@pytest.mark.parametrize("r", [0, 1, 2, 4])
def test_paid_contrasts(r):
    p, g, x = sample(15)
    wire, cost = pack(g, x, p, 73, r, mode="field")
    assert len(wire) == 73
    packet = unpack(wire, p)
    assert np.array_equal(packet["g"], g)
    assert np.array_equal(packet["edges"] > 0, relations(x, r) >= 0)
    assert int((packet["signs"] != 0).sum()) == cost["unary"]
    assert cost["pair"] == r * len(g) * 2
    assert np.all(packet["signs"] * x >= 0.0)
    assert tag(wire, "bp", 12.0, True) == pack(g, x, p, 73, r, "bp", slope=12.0, soft=True)[0]
    for j in (0, 5, 11, 24, 31, 32, 56, 72):
        bad = bytearray(wire)
        bad[j] ^= 4
        with pytest.raises(ValueError):
            unpack(bytes(bad), p)
    for bad in (wire[:-1], wire + b"\0", b""):
        with pytest.raises(ValueError):
            unpack(bad, p)
    with pytest.raises(ValueError):
        pack(g, x, p, 32, r)


def test_orientation_and_cavity():
    p, g, x = sample(17, 5)
    w, _ = pack(g, x, p, 72, 2, "field")
    f = Field(p, unpack(w, p), "f8")
    n = len(g)
    v = np.random.default_rng(0).normal(size=f.initial.shape)
    predicted = f.transfer(v)
    # Independent reference, accumulating all incoming messages excluding the reverse edge.
    for i in [0, 5, n - 1]:
        for j, k in enumerate(hops(n)):
            dst = (i + k) % n
            left = f.base[i].copy()
            right = f.base[dst].copy()
            for h, q in enumerate(hops(n)):
                left += v[(i - q) % n, h, 1]
                right += v[dst, h, 0]
                if h != j:
                    left += v[i, h, 0]
                    right += v[(dst - q) % n, h, 1]
            for z, term in enumerate(
                (f.kernel[i, j] @ probability(right), probability(left) @ f.kernel[i, j])
            ):
                expected = np.log(term)
                np.testing.assert_allclose(
                    predicted[i, j, z], expected - expected.max(), atol=1.0e-10
                )


def test_factor_with_zero_pairs_is_identity():
    p, g, x = sample(8, 4)
    w, _ = pack(g, x, p, 70, 0, "field")
    f = Field(p, unpack(w, p), "f8")
    assert np.array_equal(f.base, f.endpoint())
    assert np.allclose(f.drift(f.initial), 0.0)


def test_nested_windows():
    s = " \n" + "\t  ".join("t" + str(i) for i in range(261))
    for pos in [0, 10, len(s) // 2, len(s) - 1]:
        a, b, c = limits(s, pos)
        assert c[0] <= b[0] <= a[0] < a[1] <= b[1] <= c[1]
        assert [len(s[slice(*bounds)].split()) for bounds in (a, b, c)] == [48, 112, 224]
    assert limits("short example", 0) == [None, None, None]
