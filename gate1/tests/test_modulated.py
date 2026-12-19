import numpy as np
import pytest
from modulated import HEADER, MODES, WIDTH, derivative, encode, layout, mix, read, solve
from pairs import generate


def test_matched_scenes():
    docs, qs = generate(count=32)
    assert len(docs[0]) == 9 * 32 and len(qs[0]) == 6 * 32
    assert [a.question for a in qs[0]] == [b.question for b in qs[1]]
    assert all(a.answer != b.answer for a, b in zip(*qs, strict=True))


@pytest.mark.parametrize("n,cap", [(5290, 3073), (2000, 1169), (4398, 2613), (4608, 2722)])
def test_bit_budget(n, cap):
    active = layout(n, (cap - HEADER.size) * 8)
    pattern = np.random.default_rng(998).choice([-1, 1], size=active.shape) * active
    record = encode(pattern, n, "dynamic", "roles", cap)
    assert HEADER.size == 32 and len(record) == cap
    assert set(active.sum(1)) == {18, 19}
    k, kind, loss, c = read(record)
    assert (k, kind, loss) == (n, "dynamic", "roles")
    np.testing.assert_array_equal(c, pattern)
    dirty = bytearray(record)
    dirty[-1] ^= 1
    with pytest.raises(ValueError):
        read(dirty)


@pytest.mark.parametrize("kind", ("dynamic", "static"))
def test_public_model_parity(kind):
    mx = pytest.importorskip("mlx.core")
    from modulation_train import endpoint, initialize, split_params

    _, public = split_params(initialize(kind, 34))
    params = {k: mx.array(v, mx.float32) for k, v in public.items()}
    active = layout(32, 144)
    c = np.random.default_rng(12).choice([-1, 1], size=active.shape) * active
    wire = encode(c, 32, kind, "state", 50)
    out = solve(wire, **public)
    actual = endpoint(params, mx.array(c[None], mx.float32), kind)
    np.testing.assert_allclose(np.array(actual).reshape(1, -1, 24), out, atol=5e-6)
    if kind == "dynamic":
        ref = solve(wire, reference=True, **public)
        np.testing.assert_allclose(out, ref, atol=2e-5)


def test_common_start_and_distinct_acceleration():
    rng = np.random.default_rng(822)
    p = {
        "b": rng.normal(size=WIDTH),
        "m": rng.normal(size=(WIDTH, WIDTH)) * 0.03,
        "u": rng.normal(size=(WIDTH, MODES)) * 0.2,
        "v": rng.normal(size=(MODES, WIDTH)) * 0.1,
    }
    h = np.zeros((20, WIDTH))
    c = mix(rng.choice([-1, 1], size=(len(h), MODES)))
    d0 = derivative(h, c, p)
    np.testing.assert_array_equal(d0, derivative(h, -c, p))
    eps = 1e-6
    change = (derivative(d0 * eps, c, p) - derivative(d0 * eps, -c, p)) / eps
    expected = (1 + 0.125 - 0.0625) * ((2 * c) * (p["v"] @ p["b"])) @ p["u"].T
    assert np.linalg.norm(change) > 0.01
    np.testing.assert_allclose(change, expected, atol=1e-8)
