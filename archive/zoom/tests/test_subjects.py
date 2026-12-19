from itertools import combinations

import numpy as np
import pytest
from scipy.special import softmax

from experiments.race_panel import display
from src.subjects import Vocabulary, draw, matches, norm
from src.subjects_history import (
    TEMPERATURE,
    address,
    book,
    learned,
    lift,
    project,
    subject_stream,
    update,
)
from src.subjects_policy import Plan, comparisons, fast, order


def law(weights, sets):
    mass = np.where(sets, weights, 1.0).prod(1)
    return mass / mass.sum()


@pytest.mark.parametrize("n,m", [(2, 1), (3, 2), (4, 1), (4, 2), (4, 3), (7, 3), (9, 5), (10, 9)])
@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize("noise,drift", [(0.25, 0.01), (0.95, 0.5), (0.1, 1.0), (1.0, 0.1)])
def test_against_exact_sets(n, m, single, noise, drift):
    p = softmax(np.random.default_rng(m * 104 + n).normal(size=(19, n)) * 6.0, axis=1)
    sets = np.zeros((len(list(combinations(range(n), m))), n), bool)
    for i, c in enumerate(combinations(range(n), m)):
        sets[i, list(c)] = True
    trace = project(p, m, single, noise, drift)
    for q, observation in enumerate(p):
        mass = law(trace.weight[q], sets)
        prior = mass @ sets
        np.testing.assert_allclose(prior, trace.prior[q], atol=1.0e-12, rtol=0.0)
        scores = mass * (noise + (1.0 - noise) * n / m * (sets @ observation))
        target = (1.0 - drift) * ((scores / scores.sum()) @ sets) + drift * m / n
        np.testing.assert_allclose(target, trace.target[q], atol=2.0e-13, rtol=0.0)
        fit = law(trace.weight[q + 1], sets) @ sets
        if single:
            w = trace.weight[q] * target * (1.0 - prior) / ((1.0 - target) * prior)
            np.testing.assert_allclose(fit, law(w, sets) @ sets, atol=1.0e-11, rtol=0.0)
        else:
            np.testing.assert_allclose(fit, target, atol=1.1e-10, rtol=0.0)
    assert trace.steps.min() >= 1
    if single:
        assert trace.steps.max() == 1


def test_extreme():
    p = np.eye(320)[np.arange(180) % 5]
    t = project(p)
    assert t.prior[-1, :5].min() > 0.92
    assert t.error.max() < 1.0e-9
    assert np.isfinite(t.weight).all()
    np.testing.assert_allclose(t.prior.sum(1), 5.0, atol=2.0e-13)


@pytest.mark.parametrize("size", [-1, 0, 9, 10])
def test_bad_size(size):
    with pytest.raises(ValueError):
        project(np.ones((4, 9)) / 9, size)


@pytest.mark.parametrize("noise,drift", [(0, 0.2), (-0.1, 0.2), (1.2, 0.2), (0.2, 0), (0.2, 1.1)])
def test_bad_resets(noise, drift):
    with pytest.raises(ValueError):
        project(np.full((4, 12), 1.0 / 12), noise=noise, drift=drift)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -0.01, 0.11])
def test_bad_mass(bad):
    p = np.full((3, 10), 0.1)
    p[1, 2] = bad
    with pytest.raises(ValueError):
        project(p)


@pytest.mark.parametrize("t", TEMPERATURE)
@pytest.mark.parametrize("seed", [0, 9431])
def test_causal_and_reset(t, seed):
    rng = np.random.default_rng(42)
    arr = {k: rng.normal(size=(38, 17)) for k in ("names", "shared", "recurring")}
    seq = order(seed, 40, 38)
    future = {k: x.copy() for k, x in arr.items()}
    for x in future.values():
        x[seq[12:]] += rng.normal(size=x[seq[12:]].shape)
    before, _ = book(arr, t, seq)
    after, _ = book(future, t, seq)
    repeat, _ = book(arr, t, seq)
    for key in before:
        np.testing.assert_array_equal(before[key][seq[:12]], after[key][seq[:12]])
        np.testing.assert_array_equal(before[key], repeat[key])
        assert not np.array_equal(before[key][seq[12:]], after[key][seq[12:]])
        if key[0] not in ("names", "shared"):
            np.testing.assert_array_equal(before[key][seq[0]], before["cold", 0][seq[0]])
    assert not np.array_equal(before["broken", 0], before["set", 0])


@pytest.mark.parametrize("feedback", [False, True])
@pytest.mark.parametrize("prior", [1, 5, 20])
def test_frequencies(feedback, prior):
    p = softmax(np.random.default_rng(75).normal(size=(26, 11)), axis=1)
    sequence = learned(p, prior, feedback)
    history = sequence if feedback else p
    for i, v in enumerate(sequence):
        target = update(p[i], (history[:i].sum(0) + prior / p.shape[1]) / (prior + i))
        np.testing.assert_allclose(v, target)
    key = "posterior" if feedback else "mean"
    np.testing.assert_array_equal(sequence, subject_stream(p)[key, prior])


def test_identity():
    rng = np.random.default_rng(94)
    s = rng.normal(size=512)
    m = rng.random((47, 512)) < 0.17
    m[0] = 0
    m[1] = 1
    p = softmax(rng.normal(size=(12, 47)), axis=1)
    v = lift(s, m, p)
    np.testing.assert_allclose(np.exp(v) @ softmax(s / 2), 1.0, atol=1.0e-13)
    np.testing.assert_allclose(lift(s, m, np.eye(len(m))[:2]), 0.0, atol=1.0e-13)
    a = address(
        dict(base0=s[None], exact=np.packbits(m.T[None], axis=-1)),
        {j: t[None] for j, t in enumerate(p)},
        "exact",
    )
    np.testing.assert_array_equal(np.vstack(list(a.values())), v)


@pytest.mark.parametrize("cap", [1, 13, 48, 49, 1024, 12000])
@pytest.mark.parametrize("cols", [1, 3, 48, 100, 512, 1024])
def test_fast_display(cap, cols):
    rng = np.random.default_rng(407 + cols)
    priority = rng.integers(-2, 3, (12, cols)).astype("d")
    costs = rng.integers(1, 111, (12, cols))
    costs[0, :] = 1
    out = fast(priority, costs, cap)
    for row, (c, v) in enumerate(zip(costs, priority, strict=True)):
        take = np.zeros(len(v), bool)
        left = cap
        for i in np.argsort(-v, kind="stable"):
            if c[i] <= left:
                take[i] = True
                left -= c[i]
        np.testing.assert_array_equal(out[row, 0], take)
    if cap == 1024:
        np.testing.assert_array_equal(display(priority, costs, "single"), out)


def test_dictionary():
    docs = [
        "Paper in a field. Here is PaP.",
        "paper and PAPER!",
        "PAP",
        "p",
        "ap",
        "Isn’t it paper?",
    ]
    m, loose = matches(docs, ["pap", "isn't", "ap"])
    np.testing.assert_array_equal(m[0], [1, 0, 1, 0, 0, 0])
    np.testing.assert_array_equal(loose[0], [1, 1, 1, 0, 0, 1])
    np.testing.assert_array_equal(m[1], [0, 0, 0, 0, 0, 1])
    np.testing.assert_array_equal(loose[2], [1, 1, 1, 0, 1, 1])
    assert norm(" This  Isn’t   TRUE. ") == "this isn't true."
    with pytest.raises(ValueError):
        Vocabulary.write([""])


def test_inputs():
    v = Vocabulary.write(
        [f"Alice Oberon arrives by sea. Now Bob reads record {k}." for k in range(512)]
    )
    x, h = v.inputs("Did Alice arrive first?", np.arange(512), np.linspace(0, 1, 512))
    assert h == 38 and x.shape == (len(v.terms), 146) and np.isfinite(x).all()
    assert "alice" in v.terms and "alice oberon" in v.terms
    x2, _ = v.inputs(
        "Did Alice arrive first?", np.arange(511, -1, -1), np.linspace(0, 1, 512)[::-1]
    )
    np.testing.assert_array_equal(x, x2)
    with pytest.raises(ValueError):
        v.inputs("Who?", np.zeros(512, int), np.zeros(512))


def test_sample():
    a = np.zeros((3, 320), bool)
    b = a.copy()
    a[:, 260] = b[:, 77] = True
    i, j, w = draw(a, b, 12)
    required = (j < 32) | (j == 260) | (j == 77)
    assert len(set(zip(i, j, strict=True))) == len(i)
    assert required.sum() == 34 * 3 and (w[required] == 1).all() and (w[~required] == 6).all()


def test_plans():
    p = Plan("set", 64, 0.75, 0, "loose", 0.25, 0.5)
    assert p.key == "set_64"
    assert len(set(comparisons())) == 24
    with pytest.raises(ValueError):
        Plan("original", 64, 0.75, 0, "none", 0, 0.5)
    with pytest.raises(ValueError):
        Plan("set", 64, 0.75, 1, "loose", 0.25, 0.5)
