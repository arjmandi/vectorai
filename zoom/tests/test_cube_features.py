from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from src.cube_features import BITS, INDICES, Message, Screen, distribution, legal_follow
from src.cube_solve import ADD, ARC
from src.probes import designs, gradients

Q = "Who took the two blue stones and the key?"
DOCS = ("Blue key stones", "Two key.", "blue stones took", "Other.")
PRICE = [30 + sum((9, 6, 8, 3)[j] for j in indices) for indices in INDICES]
REPLY = Message("The blue stones.", 5, False)


def make(shift=0):
    return Screen(Q, DOCS, [shift + x for x in (20, 45, 50, 180)], PRICE)


def test_fixed_rules_and_prices():
    a = make()
    result = a.heuristic()
    assert len(result) == 28
    assert a.hits == [3, 2, 3, 0]
    assert result["first2"] == 3 and result["last2"] == 12
    assert result["joint2"] == 6 and result["single2"] == 5
    assert result["shortest2"] == 10 and result["longest2"] == 5
    assert result["greedy1"] == 4 and result["greedy2"] == 6
    assert all(v.bit_count() == int(k[-1]) for k, v in result.items())
    assert all(result[f"greedy{k}"] & ~result[f"greedy{k + 1}"] == 0 for k in (1, 2, 3))


def test_translation_and_visible_answer():
    a, b = make(), make(4309)
    np.testing.assert_array_equal(a.v, b.v)
    np.testing.assert_array_equal(a.edges(), b.edges())
    for s, t in ADD:
        assert a.follow(s, t, REPLY) == b.follow(s, t, REPLY)
        assert a.follow(s, t, REPLY) != a.follow(s, t, replace(REPLY, text="Unknown"))


def test_a_single_visible_answer_and_zero_unpaid_observations():
    a = make()
    for s in range(1, 16):
        secrets = {k: Message(str(k), k + 1, False) for k in range(16)}
        changed = {k: replace(v, text="Other", generated=40) for k, v in secrets.items() if k != s}
        changed[s] = secrets[s]
        labels, data = legal_follow(a, s, secrets[s])
        assert (labels, data) == legal_follow(a, s, changed[s])
        assert labels == [t for t in range(16) if t != s and t & s == s]
        assert all(len(x) == len(a.follow(1, 3, REPLY)) for x in data)
    with pytest.raises(ValueError):
        legal_follow(a, 1, secrets)
    with pytest.raises(ValueError):
        a.follow(3, 5, REPLY)


def test_features_match_their_stated_gradient_component():
    a = make()
    edges = a.edges()
    assert len(edges) == 32
    # In direction i the derivative is insensitive to the i-th exposure.
    for j, (s, t) in enumerate(ARC):
        i = (s ^ t).bit_length() - 1
        np.testing.assert_array_equal(edges[j], a.component(BITS[t], i))
    for k in ("d4", "ordered", "grid", "corners"):
        points = designs()[k]
        x = a.probes(points)
        assert x.shape == (len(gradients(points)), edges.shape[1])
        for j, p in enumerate(points):
            for i in range(4):
                z = list(p)
                z[i] = 0.123
                np.testing.assert_array_equal(x[j * 4 + i], a.component(z, i))
    for p in product((0, 0.3, 1), repeat=4):
        assert np.isclose(distribution(p).sum(), 1)
        np.testing.assert_allclose(distribution(p) @ BITS, p)


def test_reject_bad_exposure_and_price():
    with pytest.raises(ValueError):
        distribution([0.1, 0.9, 0.5, 1.1])
    with pytest.raises(ValueError):
        distribution([0.5, 0.5])
    with pytest.raises(ValueError):
        make().component([0, 1, 0, 0], 4)
    with pytest.raises(ValueError):
        Screen(Q, DOCS, [20, 45, 50, 180], [1, 2, 3])
