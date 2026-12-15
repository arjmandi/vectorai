import itertools

import numpy as np
import pytest

from src.sole import make_terms, no_others, presence, raw_margins, tilt


def distribution(bits, a, b):
    cond = np.where(np.column_stack((np.zeros(len(bits), bool), bits[:, :-1])), b, a)
    return np.where(bits, cond, 1 - cond).prod(axis=1)


@pytest.mark.parametrize("seed", range(80))
def test_law_and_coefficients(seed):
    rng = np.random.default_rng(seed)
    n, d = (1 + seed % 9, 1 + seed % 6)
    a, b = np.sort(rng.uniform(size=(2, n, d)), axis=0)
    if seed % 2:
        b[::3] = a[::3]
    s = rng.uniform(size=d)
    w = rng.uniform(size=d)
    m = raw_margins(a, b)
    f = no_others(m, s, presence(a))
    for j in range(d):
        np.testing.assert_allclose(f[:, j], np.delete(1 - m / presence(a) * s, j, 1).prod(1))
    bits = np.array(list(itertools.product([False, True], repeat=n)))
    shown = rng.random(n) > 0.3
    fits = (bits <= shown).all(1)
    more = rng.uniform()
    for method in ("path", "scalar", "fraction", "independent"):
        u, v, t, z, sole = make_terms(a, b, s, w, method)
        if method == "independent":
            p, q = m, m
        else:
            p, q = a, b
        free = no_others(m, s, presence(p))
        new = tilt(p, q, free)
        direct = 0.0
        for j in range(d):
            law = distribution(bits, p[:, j], q[:, j])
            np.testing.assert_allclose(law @ bits, m[:, j])
            inner = law * np.where(bits, free[:, j], 1).prod(1)
            assert np.exp(new.log_z[j]) == pytest.approx(inner.sum())
            assert sole[j] == pytest.approx(inner[1:].sum() / law[1:].sum())
            changed = distribution(bits, new.p[:, j], new.q[:, j])
            np.testing.assert_allclose(changed, inner / inner.sum(), atol=1e-14)
            if method == "fraction":
                h = bits[:, shown].sum(1)
                k = bits.sum(1)
                direct += w[j] * (
                    (h @ law) / (k @ law) + more * sole[j] * (h @ inner) / (k @ inner)
                )
            else:
                extra = law * sole[j] if method == "scalar" else inner
                direct += w[j] * ((law + more * extra)[1:] @ fits[1:]) / law[1:].sum()
        if u is None:
            got = shown @ (t + more * z)
        else:
            final = []
            for x, y in zip(u.T, v.T, strict=True):
                out = distribution(bits, x, y)[1:]
                final.append(out @ fits[1:] / out.sum())
            got = (t + more * z) @ final
        assert got == pytest.approx(direct, abs=1e-11)


def test_underflow_and_deterministic_competitors():
    a = np.array([[1.0, 0.2, 1], [1, 0.3, 0.5]])
    np.testing.assert_allclose(no_others(a, np.ones(3), np.ones(3)), [[0, 0, 0], [0.35, 0, 0]])
    p = np.full((1000, 2), 1e-220)
    q = np.full_like(p, 0.25)
    result = tilt(p, q, np.column_stack((np.zeros(1000), np.ones(1000))))
    np.testing.assert_allclose(result.unique, [0.0, 1.0])
    x = np.full((256, 2), 0.99)
    t = tilt(x, x, np.zeros_like(x))
    assert np.all(t.log_z < -1000)
    assert not t.p.any() and not t.unique.any()


@pytest.mark.parametrize("bad", [np.nan, 2, -0.5, np.inf])
def test_bad_chain(bad):
    p = np.full((2, 1), 0.25)
    with pytest.raises(ValueError):
        tilt(p, p, p * 0 + bad)
    with pytest.raises(ValueError):
        no_others(p, [bad], [0.5])
    with pytest.raises(ValueError):
        tilt(p * 0 + bad, p, p)
    with pytest.raises(ValueError):
        tilt(0 * p, p, p)
