from types import SimpleNamespace

import numpy as np
import pytest

from src.fans import (
    FULL,
    RULES,
    Book,
    D,
    Gate,
    N,
    Rule,
    ball_upper,
    bounds,
    fit_radius,
    length,
    lookup,
    tree,
)
from src.fans_menu import (
    CAP,
    CONTROLS,
    FAMILIES,
    MAX_PRICE,
    OUT,
    Policy,
    parse,
    requirements,
    select_rates,
    winners,
)
from src.gauge import K, unit
from src.last_live import Coarse, Full
from src.native import extension
from src.vertex_support import Index


def vectors(seed, n=N):
    return unit(np.random.default_rng(seed).standard_normal((n, D)).astype("f"))


def support(q, cloud):
    return (q @ cloud.T).max(1)


def reduced(x, labels):
    return np.stack([x[labels == i].astype(float).sum(axis=0) for i in np.unique(labels)])


@pytest.mark.parametrize("seed", range(7))
def test_question_tree(seed):
    x = vectors(seed)
    q = x.astype(float)
    if not seed:
        x[:] = x[0]
        q = x.astype(float)
    t = tree(x)
    prior = np.arange(N)
    previous = 0.0
    cloud = vectors(seed + 21)
    truth = float(support(q, cloud).sum())
    for k in range(N, 0, -1):
        ids = t.split(k)
        assert np.array_equal(np.unique(ids), np.arange(k))
        groups = [np.unique(ids[prior == j]) for j in np.unique(prior)]
        assert all(len(s) == 1 for s in groups)
        u = reduced(x, ids)
        raw, loss = t.reduced(x, k, 0, np.inf)
        assert np.allclose(raw, u, rtol=1.0e-6, atol=1.0e-6)
        np.testing.assert_allclose(loss, (length(q).sum() - length(u).sum()) / N, atol=1.0e-10)
        inflated, d = t.reduced(x, k, 1, np.inf)
        rep, h = t.reduced(x, k, 2, np.inf)
        assert d == h == loss and loss >= previous - 1.0e-10
        mass = np.bincount(ids, weights=length(q))
        for v in (inflated, rep):
            np.testing.assert_allclose(length(v), mass, rtol=1.0e-6)
        for i in range(k):
            dot = q[ids == i] @ u[i] / length(q[ids == i])
            assert rep[i] @ u[i] / length(rep[i]) == pytest.approx(dot.max(), abs=1.0e-5)
        score = float(support(u, cloud).sum())
        assert score <= truth + 1.0e-10
        previous, prior, truth = loss, ids, score


@pytest.mark.parametrize("seed", range(3))
def test_greedy_pair(seed):
    x = vectors(seed)
    t = tree(x)
    for k in range(N, 1, -1):
        u = reduced(x, t.split(k))
        v = reduced(x, t.split(k - 1))
        a = np.triu_indices(k, 1)
        options = length(u[a[0]]) + length(u[a[1]]) - length(u[a[0]] + u[a[1]])
        assert np.isclose(options.min(), length(u).sum() - length(v).sum(), atol=1.0e-10)


def test_parent_first_continuous_path():
    x = vectors(586)
    t = tree(x)
    cloud = vectors(8, 117)
    stack = {frozenset([i]): (0, 0.0) for i in range(N)}
    terms = {}
    for k in range(N - 1, 0, -1):
        a = t.split(k)
        after = {frozenset(np.flatnonzero(a == j)) for j in range(k)}
        left, right = set(stack) - after
        joint = left | right
        assert joint in after
        v = reduced(x, np.array([0 if j in left else 1 if j in right else 2 for j in range(N)]))
        gain = (
            support(v[:2], cloud).sum() - support(v[:2].sum(axis=0, keepdims=True), cloud)[0]
        ) / N
        assert gain >= -1.0e-10
        del stack[left], stack[right]
        stack[joint] = (0, gain)
        terms[joint] = gain
    power = np.array([sum(c < other for other in terms) for c in terms])
    gain = np.array(list(terms.values()))
    s0 = support(x.astype(float).sum(0, keepdims=True), cloud)[0] / N
    s1 = support(x.astype(float), cloud).mean()
    assert abs(s0 + gain.sum() - s1) < 1.0e-11
    z, w = np.polynomial.legendre.leggauss(16)
    integral = ((z[:, None] * 0.5 + 0.5) ** power @ ((power + 1) * gain)) @ (0.5 * w)
    assert abs(integral + s0 - s1) < 1.0e-11


def test_reversal():
    x = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    u = np.array([[0.0, 0.0], [0.0, 2.0], [0.0, -2.0]])
    v = np.array([[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0]])
    win = []
    for y in (
        x.sum(0, keepdims=True),
        x.reshape(2, 2, 2).sum(1),
        np.vstack([x[:2], x[2:].sum(0)]),
        x,
    ):
        win.append(support(y, u).sum() / 4 + 1 / 8 > support(y, v).sum() / 4)
    assert win == [True, True, False, True]


@pytest.mark.parametrize("h", [-1.0, -0.8, -0.01, 0.0, 0.3, 1.0])
def test_sharp_cap(h):
    x = vectors(80, 6).astype(float)
    u = vectors(123, 1)[0].astype(float)
    u /= np.linalg.norm(u)
    mag = length(x)
    angle = (x @ u) / mag
    b = ball_upper(angle, mag, np.array([h]), np.ones(1))
    w = x / mag[:, None] - angle[:, None] * u
    contact = u * h + np.sqrt(1 - h * h) * w / length(w)[:, None]
    contact[angle <= h] = x[angle <= h] / mag[angle <= h, None]
    cloud = np.vstack([u * h, contact])
    assert max(cloud @ u) == pytest.approx(h)
    assert b[0] == pytest.approx(support(x, cloud).sum())
    assert np.all(length(cloud) <= 1 + 1.0e-10)


def test_bound_including_null_group():
    x = np.eye(2)[[0, 0, 1, 1]]
    x[1] *= -1
    mask = np.array([0, 0, 1, 1])
    v = np.array([[0.0, 0.0], [1.5, 2.0]])
    lo, hi = bounds(x, mask, v, np.ones(2))
    np.testing.assert_allclose(lo, [0.375, 0.5])
    np.testing.assert_allclose(hi, [0.875, 1.0])
    with pytest.raises(ValueError):
        bounds(x, mask, v + 2.0, np.ones(2))


def test_realizable_bounds_and_translation():
    x = vectors(1).astype(float)
    t = tree(x.astype("f"))
    clouds = [vectors(k, 25).astype(float) for k in (7, 8, 9)]
    centers = vectors(11, 3).astype(float)
    for k in (1, 4, 8, 16, 24, 32):
        ids = t.split(k)
        u = reduced(x, ids)
        s = np.stack([support(u, c) for c in clouds], axis=1)
        lo, hi = bounds(x, ids, s, np.array([max(length(c)) for c in clouds]))
        full = np.array([support(x, c).mean() for c in clouds])
        assert np.min(full - lo) > -1.0e-12 and np.min(hi - full) > -1.0e-12
        if k == N:
            np.testing.assert_allclose(lo, hi)
        trans = np.array(
            [support(u, c + b).sum() / N for c, b in zip(clouds, centers, strict=True)]
        )
        np.testing.assert_allclose(trans - lo, centers @ x.mean(axis=0), atol=1.0e-11)


def test_radius_projection():
    x = np.linspace(0, 0.3, 90)
    radius = np.linspace(0, 8, 60)
    np.testing.assert_allclose(fit_radius(x, x[:, None] * radius), radius)
    assert not fit_radius(x * 0, x[:, None] * radius).any()
    with pytest.raises(ValueError):
        fit_radius(x, -x[:, None] * radius)


def record(marker=True):
    size = 23
    rng = np.random.default_rng(116)
    idx = Index(
        size,
        vectors(3, 60),
        rng.integers(0, size, 130),
        rng.integers(0, 60, 130),
        marker=vectors(4, size) if marker else None,
    )
    return SimpleNamespace(
        groups=size,
        index=idx,
        slopes=vectors(5, size),
        mean=vectors(6, 1)[0],
        bias=rng.standard_normal(size),
    )


@pytest.mark.parametrize("marker", [True, False])
def test_end_to_end(marker):
    obj = record(marker)
    older = Coarse(obj)
    reader = Book(obj)
    reader.fit(np.stack([vectors(i) for i in range(8)]))
    x = vectors(135)
    np.testing.assert_allclose(reader.read(x, FULL)[0], older.full(x), atol=1.0e-6)
    teacher = Full(vectors(10, 23 * 4), np.arange(0, 23 * 4 + 1, 4))
    target = teacher.full(x, 128)
    full = np.argsort(-target, kind="stable")[:K]
    assert len(RULES) == len({v.key for v in RULES}) == 52
    for rule in RULES:
        v, k, deficit = reader.read(x, rule)
        w, receipt = reader.profile(x, rule)
        assert receipt["width"] == k and receipt["gap"] == deficit and np.array_equal(v, w)
        assert k >= rule.width
        if np.isfinite(rule.cut):
            assert deficit <= rule.cut
            t = tree(x)
            if k > rule.width:
                assert t.reduced(x, k - 1, 0, np.inf)[1] > rule.cut
        ids, scores, n, loss, m = lookup(reader, teacher, x, rule, Gate(count=23))
        assert np.array_equal(ids, full) and n == k and loss == deficit and m == 23
        np.testing.assert_allclose(scores, target[ids], atol=1.0e-6)


@pytest.mark.parametrize("n", [8, 15, 53, 512, 819])
def test_inverse_purchase(n):
    rng = np.random.default_rng(128660 + n)
    for j in range(8):
        y = rng.integers(0, j + 1, n).astype(float)
        direct = rng.permutation(n)[:K]
        fixed, margin = requirements(y, direct)
        for kind, levels in enumerate((fixed, margin)):
            for addr, t in zip(direct, levels, strict=True):

                def gate(level, kind=kind):
                    return Gate(units=int(level)) if kind else Gate(count=int(level))

                if t == OUT:
                    assert addr not in gate(MAX_PRICE if kind else CAP).choose(y)
                else:
                    assert addr in gate(t).choose(y)
                    if t > (0 if kind else K):
                        assert addr not in gate(t - 1).choose(y)


def test_calibration_and_selection():
    rng = np.random.default_rng(543)
    c = np.stack([requirements(rng.normal(size=870), np.arange(8)) for _ in range(160)])
    res = list(select_rates(FULL, c))
    assert not res[0][1]["admissible"] and not res[1][1]["admissible"]
    assert res[0][0].gate.count == CAP and res[1][0].gate.units == MAX_PRICE
    a = np.tile(np.arange(8, dtype="i"), (100, 2, 1))
    a[:, 0, :] = 9
    a[:4, :, :] = 512
    assert [v.gate.count or v.gate.units for v, _ in select_rates(FULL, a)] == [512, 512]
    a[:] = 0
    a[:, 0, :] = 11
    assert [v.gate.count or v.gate.units for v, _ in select_rates(FULL, a)] == [11, 0]
    all_ = list(CONTROLS) + [Policy(r, Gate(count=38)) for r in RULES]
    assert all(v == parse(v.name) for v in all_)
    table = [
        dict(method=v.name, seconds=i + 0.1, exact=0.98, overlap=0.995) for i, v in enumerate(all_)
    ]
    result = winners(table)
    assert set(result) == set(FAMILIES) and result["full"] == CONTROLS[0]
    assert result["changing"].rule.cut < np.inf
    table[0]["exact"] = 0.94
    assert winners(table)["full"] == CONTROLS[1]


def test_rejections():
    with pytest.raises(ValueError):
        tree(np.zeros((32, 96), "f"))
    with pytest.raises(ValueError):
        Rule("other", 8)
    with pytest.raises(ValueError):
        Gate(count=5)
    with pytest.raises(ValueError):
        parse("bad__fixed5")
    with pytest.raises(ValueError):
        extension("fans").Support(2, np.array([0, 2], "i"), np.array([3, 5], "i"), False)
    with pytest.raises(ValueError):
        Book(record()).read(vectors(3), Rule("radius", 8))
