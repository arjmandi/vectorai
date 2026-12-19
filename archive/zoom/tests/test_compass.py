import numpy as np
import pytest
from scipy.special import logsumexp

from src.compass import (
    BITS,
    CAP,
    MODES,
    Packet,
    Plan,
    Reader,
    Shared,
    compress,
    expand,
    frequencies,
    inflate,
    pack_codes,
    unit,
    unpack_codes,
)
from src.compass_fit import (
    Ridge,
    Target,
    Weights,
    angular,
    full,
    learn,
    moments,
    proxies,
    slope,
    top8,
)


@pytest.fixture
def sample():
    rng = np.random.default_rng(411)
    ids = rng.integers(10, size=128, dtype=np.uint16)
    values = rng.normal(size=(128, 16))
    word = rng.normal(size=(13, 16))
    ptr = np.r_[0, np.arange(7, 128, 9), 128]
    q = rng.normal(size=(37, 16))
    shared, counts = learn(word, [(ids[:80], values[:80]), (ids[80:], values[80:])])
    assert counts.sum() == len(ids)
    return ids, values, ptr, q, shared


def test_basis(sample, tmp_path):
    ids, _, _, _, s = sample
    assert np.isfinite(s.table).all() and len(s.table) > ids.max() + 1
    np.testing.assert_allclose(
        s.query.astype(float) @ s.dual.astype(float).T, np.eye(16), atol=2e-7
    )
    s.save(tmp_path / "words.npz")
    other = Shared.load(tmp_path / "words.npz")
    assert s.digest() == other.digest()
    np.testing.assert_allclose(np.linalg.norm(s.table.astype(float), axis=1), 1, atol=5.0e-4)


@pytest.mark.parametrize("bits", [2, 4, 8])
def test_codes(bits):
    rng = np.random.default_rng(78)
    ids = rng.integers(1 << bits, size=(49, 24), dtype=np.uint8)
    z = pack_codes(ids, bits)
    assert len(z) * 8 == bits * ids.size
    np.testing.assert_array_equal(unpack_codes(z, bits), ids.reshape(-1))


@pytest.mark.parametrize("bits,error", [(2, 0.5), (4, 0.16), (8, 0.02), (16, 0.001)])
def test_compression(bits, error):
    a = np.random.default_rng(645).normal(size=(132, 32))
    a[1] = 0
    scale, buf = compress(a, bits)
    x = expand(scale, buf, bits, 32)
    assert len(buf) * 8 == a.size * bits
    assert np.linalg.norm(x - a) / np.linalg.norm(a) < error
    assert not x[1].any()
    with pytest.raises(ValueError):
        expand(scale, buf[:-1], bits, 32)


def test_full(sample):
    ids, x, p, q, shared = sample
    t = np.sqrt(x.shape[1]) / 2
    z = unit(q) @ unit(x).T
    u = unit(q) @ shared.table[ids].astype(float).T
    lexical = proxies(shared.table, ids, p, q, block=3)
    y = full(x, p, q, chunk=23, batch=4)
    for i, (a, b) in enumerate(zip(p[:-1], p[1:], strict=True)):
        np.testing.assert_allclose(
            y[:, i], (logsumexp(t * z[:, a:b], axis=1) - np.log(b - a)) / t, atol=1e-14
        )
        np.testing.assert_allclose(lexical["mean"][:, i], u[:, a:b].mean(axis=1), atol=1e-14)
        np.testing.assert_allclose(lexical["max"][:, i], u[:, a:b].max(axis=1), atol=1e-14)
        np.testing.assert_allclose(
            lexical["tilt"][:, i],
            (logsumexp(t * u[:, a:b], axis=1) - np.log(b - a)) / t,
            atol=1e-14,
        )


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("bits", BITS)
def test_deployed(sample, bits, mode):
    ids, x, p, q, s = sample
    rng = np.random.default_rng(1)
    n = len(p) - 1
    plan = Plan.make(ids, p, len(s.table), s.digest(), 16, mode != "none")
    r = plan.room(bits)
    assert r == 16
    lam = rng.uniform(size=n) if mode != "none" else np.zeros(n)
    fitted = Weights(rng.normal(size=(n, r)), rng.normal(size=n), lam)
    blob = fitted.write(plan, mode, bits)
    assert len(blob) < CAP
    packet = Packet.read(blob, s)
    if mode != "none":
        np.testing.assert_array_equal(ids, packet.ids)
        np.testing.assert_array_equal(p, packet.ptr)
    np.testing.assert_array_equal(packet.df, frequencies(ids, p, len(s.table)))
    ids_q = ids[: len(q)]
    ask_p = np.array([0, 5, 11, 13, 14, 26, 37])
    scored = Reader(s, packet).score(q, ids_q, ask_p, block=4)
    w = packet.idf(ids_q)
    sim = unit(q) @ s.table[ids].astype(float).T
    z = (unit(q) @ s.query) @ packet.coef.T + packet.bias
    for i, (a, b) in enumerate(zip(p[:-1], p[1:], strict=True)):
        part = sim[:, a:b]
        if mode == "tilt":
            u = (logsumexp(2 * part, axis=1) - np.log(b - a)) / 2
        elif mode == "max":
            u = part.max(axis=1)
        else:
            u = part.mean(axis=1)
        z[:, i] += packet.lam[i] * u
    exact = np.array(
        [
            np.average(z[a:b], axis=0, weights=w[a:b])
            for a, b in zip(ask_p[:-1], ask_p[1:], strict=True)
        ]
    )
    np.testing.assert_allclose(exact, scored, rtol=2e-12, atol=2e-12)
    with pytest.raises(ValueError):
        Packet.read(blob[:-3], s)
    with pytest.raises(ValueError):
        Packet.read(blob, s, b"0" * 32)


def test_corrupt(sample):
    ids, _, p, _, s = sample
    n = len(p) - 1
    plan = Plan.make(ids, p, len(s.table), s.digest(), 16, True)
    with pytest.raises(ValueError):
        plan.write("tilt", 2, np.ones((n, 24)), np.ones(n), np.ones(n))
    with pytest.raises(ValueError):
        plan.write("none", 2, np.ones((n, 16)), np.ones(n), np.ones(n))
    with pytest.raises(ValueError):
        plan.write("tilt", 2, np.ones((n, 16)), np.ones(n), 3 * np.ones(n))
    with pytest.raises(ValueError):
        inflate(b"bad", 100)
    with pytest.raises(ValueError):
        frequencies(ids, p, 2)


@pytest.mark.parametrize("n", [500, 1800, 2750, 4600])
def test_budget(n):
    plan = Plan(n, 117000, b"x" * 150000, b"0" * 32, 384)
    for bits in BITS:
        r = plan.room(bits)
        b = plan.write("max", bits, np.zeros((n, r)), np.zeros(n), np.ones(n))
        assert len(b) <= CAP
        assert r == 384 or len(b) + n * bits > CAP


def test_allocation():
    with pytest.raises(ValueError):
        Plan(400, 200000, b"x" * CAP, b"0" * 32, 384).room(4)


@pytest.mark.parametrize("r", [3, 8, 16])
@pytest.mark.parametrize("rho", [0.001, 0.05])
def test_linear_matches(sample, r, rho):
    ids, x, p, q, s = sample
    design = unit(q) @ s.query
    y = full(x, p, q)
    z = proxies(s.table, ids, p, q)["tilt"]
    reg = Ridge(design, y, r, rho)
    direct = reg.direct()
    one, fit = reg.corrections(z)
    aug = np.column_stack((design[:, :r], np.ones(len(q))))
    for j in range(len(p) - 1):
        matrix = np.column_stack((aug, z[:, j]))
        left = matrix.T @ matrix / len(q) + np.diag([rho] * (r + 1) + [1.0e-5])
        right = matrix.T @ y[:, j] / len(q)
        right[-1] += 1.0e-5
        sol = np.linalg.solve(left, right)
        for record, k in [(direct, 0), (one, 1), (fit, np.clip(sol[-1], 0, 2))]:
            ref = np.linalg.solve(left[:-1, :-1], right[:-1] - left[:-1, -1] * k)
            np.testing.assert_allclose(record.coef[j], ref[:-1], atol=2e-12)
            np.testing.assert_allclose(record.bias[j], ref[-1], atol=2e-12)
            np.testing.assert_allclose(record.lam[j], k, atol=2e-12)


@pytest.mark.parametrize("match", [True, False])
def test_alignment(sample, match):
    ids, x, p, q, s = sample
    orig = moments(x, p, chunk=7)
    lex = moments(ids, p, s.table)
    for j, (a, b) in enumerate(zip(p[:-1], p[1:], strict=True)):
        np.testing.assert_allclose(orig.var[j], unit(x[a:b]).var(0).sum())
        np.testing.assert_allclose(lex.var[j], s.table[ids[a:b]].astype(float).var(0).sum())
    fit = slope(s.dual, 16, orig, lex, match)
    initial = fit.score(unit(q) @ s.query, unit(q) @ lex.center.T)
    np.testing.assert_allclose(initial, unit(q) @ orig.center.T, atol=1e-6)
    if match:
        lam = angular(orig, lex)
        ok = (lam > 0) & (lam < 2)
        np.testing.assert_allclose(lam[ok] * lex.var[ok], orig.var[ok])


def test_agreement():
    scores = np.arange(5)[:, None] + np.tile(np.arange(16), (5, 1)) ** 2
    scores[2, :] = 0
    scores[1, 8] = scores[1, 7]
    top = top8(scores)
    np.testing.assert_array_equal(top, np.sort(np.argsort(-scores, kind="stable")[:, :8], axis=1))
    result = Target(scores).compare(scores + np.arange(5)[:, None])
    assert result.summary() == dict(error=0.0, overlap=1.0, selection=0.0)
