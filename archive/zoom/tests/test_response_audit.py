from dataclasses import replace

import numpy as np
import pytest
from scipy.special import softmax

from src.response_audit import (
    BINS,
    CAP,
    DRAWS,
    address,
    decode,
    lookup_score,
    normalized,
    pool,
    probability,
    responses,
    stamp,
    table_set,
    unrounded,
)
from src.tangent import Memory


def synthetic(n=32):
    rng = np.random.default_rng(9074)
    q = rng.normal(size=(n, 384)).astype("e")
    m = Memory(
        rng.normal(size=(256, 32)).astype("e"),
        rng.normal(size=256).astype("e"),
        rng.normal(size=(256, 32)).astype("e"),
    )
    return q, m


def test_gate_endpoints():
    x = np.array([[0, 1e-4, 2, CAP, CAP + 1.0, 98]])
    table = np.exp(-np.linspace(0, CAP, BINS))
    output = probability(x, table)
    assert output[0, -1] == output[0, -2] == output[0, -3]
    assert np.max(abs(output - softmax(-x, axis=1))) < 1e-6
    np.testing.assert_allclose(probability(x), softmax(-x, axis=1), rtol=1e-14)
    np.testing.assert_allclose(probability(x, np.ones_like(table)), 1 / 6)


def test_tiled_means_and_mass():
    q, m = synthetic()
    ptr = np.array([0, 5, 21, 32])
    x = responses(q, ptr, [m] * 12, {"draw2": np.ones(BINS)}, ("direct", "draw2"), 7)
    a = np.concatenate(
        [
            softmax(
                q[:, i : i + 32].astype("d") @ m.k.astype("d").T / np.sqrt(32) + m.b.astype("d"),
                axis=1,
            )
            @ m.v.astype("d")
            for i in range(0, 384, 32)
        ],
        axis=1,
    )
    np.testing.assert_allclose(x.means["direct"], pool(a, ptr), atol=2e-15)
    np.testing.assert_allclose(
        x.means["draw2"], np.tile(m.v.astype("d").mean(0), (3, 12)), atol=2e-15
    )
    assert x.cells == len(q) * 12 * 256 and x.high == 0
    assert x.sums["direct"][0] == x.sums["draw2"][0]
    assert x.sums["direct"][1] == 0 and 0 < x.sums["draw2"][2] < len(q) * 12
    assert x.tag == stamp(x.means)
    with pytest.raises(ValueError):
        responses(q, ptr, [m] * 11, {}, ("direct",))
    with pytest.raises(ValueError):
        responses(q, ptr, [replace(m, b=m.b.astype("d"))] * 12, {}, ("direct",))


def test_address_and_center():
    a, m = synthetic()
    rotation = np.eye(384, dtype=np.float32)
    x = a.astype("d")
    code = address(x, rotation)
    assert code.shape == (len(a), 192)
    v = decode(code)
    np.testing.assert_array_equal(v, np.clip(np.rint(normalized(x).astype("f") * 48), -7, 7) / 48)
    np.testing.assert_allclose(
        lookup_score(x, code, rotation), normalized(x) @ normalized(v).T, atol=2e-7
    )
    np.testing.assert_allclose(np.diag(unrounded(x, x, True)), 1, atol=1e-14)
    np.testing.assert_allclose(unrounded(x, x, True), unrounded(x + 3, x + 3, True), atol=1e-13)
    with pytest.raises(ValueError):
        decode(np.full(code.shape, 255, dtype="B"))


def test_valid_table_and_pin():
    a = {k: np.ones(BINS) for k in DRAWS}
    a["rotation"] = np.eye(384, dtype=np.float32)
    table_set(a)
    before = stamp(a)
    a[DRAWS[0]][42] = 1.01
    assert before != stamp(a)
    with pytest.raises(ValueError):
        table_set(a)
    with pytest.raises(ValueError):
        pool(np.empty((7, 384)), np.array([0, 5, 4, 7]))
