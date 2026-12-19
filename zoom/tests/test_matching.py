from dataclasses import replace

import numpy as np
import pytest
import torch
from scipy.special import logsumexp, softmax

from experiments.matching_fit import choice, losses
from experiments.matching_parity import measure
from experiments.matching_storage import pack, unpack
from src.matching import (
    SELECTORS,
    SIZES,
    TASKS,
    columns,
    evaluate,
    match_total,
    prepare,
    refit,
    select,
    survey,
    teacher,
)
from src.matching_read import CONTROLS, PROBES, compare_archive, references, scores
from src.matching_release import BASE, verified
from src.rays_score import Evaluate
from src.tangent import Memory
from src.tangent_remove import eliminate


@pytest.fixture(scope="module", autouse=True)
def thread_limit():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def example(seed=1010, n=91, d=8, rows=21):
    r = np.random.default_rng(seed)
    q = r.normal(size=(rows, d)).astype("f")
    return q, Memory(r.normal(size=(n, d)), np.zeros(n), r.normal(size=(n, d))).cast()


def dense(q, m):
    x = q.astype("d") @ m.k.astype("d").T / np.sqrt(m.k.shape[1]) + m.b
    return softmax(x, axis=1), logsumexp(x, axis=1)


@pytest.mark.parametrize("block", [1, 6, 40])
def test_statistics(block):
    q, m = example()
    data = survey(q, m, block)
    p, z = dense(q, m)
    y = p @ m.v
    eta = ((m.v[None] - y[:, None]) ** 2).sum(axis=-1)
    disruption = (eta * p**2 / ((1 - p) ** 2 + 0.001)).sum(axis=0)
    np.testing.assert_allclose(data.target, y, atol=5e-7)
    np.testing.assert_allclose(data.rms, np.sqrt(np.mean(p**2, axis=0)), rtol=2e-6)
    np.testing.assert_allclose(data.removal, disruption, rtol=3e-6)
    np.testing.assert_allclose(data.high + np.log(data.total), z, atol=1e-6)
    idx = select(data, m, "rms", 10)
    np.testing.assert_array_equal(idx, np.argsort(-np.sum(p * p, axis=0))[:10])
    np.testing.assert_allclose(columns(data, m, idx) / data.total[:, None], p[:, idx], atol=1e-7)
    with pytest.raises(ValueError):
        select(data, m, "other", 7)
    with pytest.raises(ValueError):
        survey(q, replace(m, b=np.ones(len(m.b))))


def test_floor_matters_when_one_key_dominates():
    q, m = example(n=31, rows=2)
    q[0] = 0
    q[0, 0] = 1
    m.k[4, 0] = 19
    p, _ = dense(q, m)
    err = ((m.v[None] - (p @ m.v)[:, None]) ** 2).sum(axis=-1) * p**2
    exact = (err / ((1 - p) ** 2 + 0.001)).sum(axis=0)
    unstable = (err / (1 - p) ** 2).sum(axis=0)
    assert unstable[4] > exact[4] * 1.3
    np.testing.assert_allclose(survey(q, m).removal, exact, rtol=8e-4, atol=5e-6)


def brute(x, y, t, ridge, block):
    keep = np.arange(x.shape[1])

    def solve(ids):
        a = x[:, ids]
        w = np.linalg.solve(a.T @ a + ridge * np.eye(len(ids)), a.T @ y)
        return w, ((a @ w - y) ** 2).sum() + ridge * np.sum(w * w)

    while len(keep) > t:
        cost = np.array([solve(np.delete(keep, i))[1] for i in range(len(keep))])
        drop = np.argsort(cost, kind="stable")[: min(block, len(keep) - t)]
        keep = np.delete(keep, drop)
    return keep, solve(keep)[0]


@pytest.mark.parametrize("block", [1, 4, 32])
def test_reverse_ridge_direct_recompute(block):
    q, m = example(n=19)
    p, _ = dense(q, m)
    w, r, inv = eliminate(p, q, 8, 1e-3, block)
    ids, coeff = brute(p, q, 8, 1e-3, block)
    np.testing.assert_array_equal(w, ids)
    np.testing.assert_allclose(r, coeff, atol=1e-11)
    np.testing.assert_allclose(
        inv @ (p[:, ids].T @ p[:, ids] + 1e-3 * np.eye(8)), np.eye(8), atol=1e-11
    )


def test_published_selection_pipeline():
    q, m = example(n=67, rows=55)
    data = survey(q, m)
    surface = np.argsort(-data.removal)[:44]
    p, _ = dense(q, m)
    y = p @ m.v
    rhs = np.column_stack([y, np.full(len(q), np.sqrt(np.mean((y * y).sum(axis=1))))])
    x = p[:, surface]
    ids, _ = brute(x, rhs, 11, 0.01 * (x * x).sum() / 44, 32)
    np.testing.assert_array_equal(select(data, m, "surgeon", 11), surface[ids])


@pytest.mark.parametrize("scale", [0.01, 1.0, 100.0])
def test_references_and_evaluation(scale):
    q, m = example()
    q = q.astype("d") * scale
    for t, out in zip(PROBES, references(q, m, 5), strict=True):
        p, z = dense(t * q, m)
        for obj in [teacher(t * q, m, 9), out, evaluate(t * q, m)]:
            np.testing.assert_allclose(obj.y, p @ m.v, atol=1e-12)
            np.testing.assert_allclose(obj.z, z, atol=1e-12)
    with pytest.raises(ValueError):
        references(q, replace(m, b=np.ones(len(m.k))))


def test_recover_offset():
    q, m = example(n=256, d=32)
    a = np.linspace(-3, 3, 256)
    shifted = match_total(a, 121462)
    x = evaluate(q, replace(m, b=a))
    y = evaluate(q, replace(m, b=shifted))
    np.testing.assert_allclose(x.y, y.y, atol=1e-12)
    np.testing.assert_allclose(y.z - x.z, shifted[0] - a[0], atol=1e-12)
    assert np.exp(shifted).sum() == pytest.approx(121462)
    np.testing.assert_allclose(evaluate(0 * q, replace(m, b=shifted)).z, np.log(121462))
    assert np.linalg.norm(evaluate(q, prepare(replace(m, b=shifted))).y - x.y) > 0


def test_storage_and_alignment():
    q, m = example(n=256, d=32)
    small = prepare(m)
    assert small.size == 33280
    m.v[13, 3] = 65505
    assert prepare(m) is None
    m.v[7, 1] = 1e10
    large = prepare(Memory(m.k[:128], m.b[:128], m.v[:128]))
    assert large.size == 33280 and large.v[7, 1] == m.v[7, 1]
    encoded = pack(m)
    assert all(v.dtype == np.uint16 for v in encoded.values())
    assert sum(v.nbytes for v in encoded.values()) == 33280
    decoded = unpack(encoded)
    np.testing.assert_allclose(decoded.v, m.v, rtol=0.004)
    np.testing.assert_array_equal(decoded.v, torch.from_numpy(m.v).bfloat16().float().numpy())
    with pytest.raises(ValueError):
        unpack(dict(encoded, b=m.b))
    with pytest.raises(ValueError):
        verified("base.py", b"unexpected")


def test_restricted_fit():
    q, m = example(n=11, rows=70)
    goal = teacher(q, m)
    prior = np.zeros_like(m.v)
    fits = dict(refit(q, goal.y, m.k, m.b, prior))
    assert len(fits) == 5
    np.testing.assert_allclose(fits["qr"], m.v, atol=1e-11)
    ev = losses(q, goal, replace(m, v=fits["qr"]))
    np.testing.assert_allclose(ev, 0, atol=1e-22)
    assert np.linalg.norm(fits["r1"]) < np.linalg.norm(fits["r1e-06"])


def test_valid_choices():
    records = {
        (m, t, k, v): [j, 1 - j, 0, 0, 0.5]
        for m in SELECTORS
        for t in SIZES
        for j, k in enumerate(TASKS)
        for v in ["published", "shift"]
    }
    del records["rms", 256, "balanced", "published"]
    winners = choice(records)
    assert "rms_256_balanced_published" not in winners
    assert winners["rms_256_first"] == ("rms", 256, "balanced", "shift")
    assert winners["rms_256_second"] == ("rms", 256, "ordinary", "published")
    assert len(winners) == 27


def test_per_question_reference_direct_difference():
    q, source = example()
    qs = q.astype("d")
    edges = np.array([0, 5, 8, 19, 21])
    ref, engines, lengths = [], [], []
    for k in range(4):
        _, actual = example(k + 3, 64 + k)
        ref.append(references(qs, actual, 9))
        lengths.append(len(actual.k))
        engines.append(Evaluate({name: actual if j else source for j, name in enumerate(CONTROLS)}))
    table, mass = scores(qs, edges, ref, engines, lengths, group=7)
    assert table.shape == (2, 3, 4, 6) and mass.shape == (2, 4, 4, 4)
    for i, _t in enumerate(PROBES):
        np.testing.assert_allclose(table[i, 1:, :, [1, 3, 4]], 0, atol=1e-23)
        np.testing.assert_allclose(table[i, 0, :, 3], table[i, 0, :, 2], atol=1e-12)
        for j, (a, b) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
            x = [r[i].y[a:b] for r in ref]
            contrast = sum(np.sum((x[u] - x[v]) ** 2) for u in range(4) for v in range(u))
            assert table[i, 0, j, 2] == pytest.approx(contrast)
            np.testing.assert_allclose(
                mass[i, -1, j], [r[i].z[a:b].sum() for r in ref] - (b - a) * np.log(lengths)
            )
            assert table[i, 0, j, 5] == (b - a) * 4
    panel = dict(methods=CONTROLS, totals=table, mass=mass, strength=PROBES)
    assert compare_archive(panel, panel) == 0
    with pytest.raises(ValueError):
        compare_archive(panel, dict(panel, totals=table + 1))


@pytest.mark.skipif(not (BASE / "base.py").is_file(), reason="Separate public reference download")
def test_release_small():
    q, m = example(n=59, d=8, rows=87)
    r = measure(q, m, 12, q[:8], 303)
    assert r["changed"] == 0 and float(r["forced_drift"]) < 2e-6 and float(r["held_drift"]) < 1e-4
