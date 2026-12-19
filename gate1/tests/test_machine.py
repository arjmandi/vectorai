from functools import lru_cache

import mlx.core as mx
import numpy as np
import pytest
from machine.data import independent
from machine.equation import evaluate, restore
from machine.learner import generate, initialize, split, tensor
from machine.packet import BASE, FAMILIES, HAAR, Design, masks, prefix, read, write


@lru_cache(maxsize=1)
def parameters():
    return split(initialize(109))[1]


def sample(design, n=43, cap=58):
    lower, active = masks(n, cap, design.hierarchy)
    c = np.random.default_rng(108).choice([-1.0, 1.0], size=active.shape) * active
    return c, lower, write(c, n, cap, design, 8)


@pytest.mark.parametrize("flags", range(16))
@pytest.mark.parametrize("family", FAMILIES)
def test_round_trip(flags, family):
    d = Design(family, flags)
    c, lo, wire = sample(d)
    assert len(wire) == 58 and len(prefix(wire)) == BASE.size + 13
    assert prefix(prefix(wire)) == prefix(wire)
    mode, use, n, code = read(wire)
    assert (mode, use, n) == (d, 8, 43)
    np.testing.assert_array_equal(code, c)
    np.testing.assert_array_equal(read(prefix(wire))[-1], c * lo)
    assert prefix(write(np.where(lo, c, -c), n, len(wire), d, 8)) == prefix(wire)
    first, final = restore(wire, parameters())
    early, skipped = restore(wire, parameters(), early_only=True)
    np.testing.assert_allclose(first, early)
    assert skipped is None and final.shape == (43, 24)
    a, b = generate(mx.array(c[None], mx.float32), tensor(parameters()), d)
    np.testing.assert_allclose(np.array(a)[0, :43], first, atol=2e-6)
    np.testing.assert_allclose(np.array(b)[0, :43], final, atol=2e-6)


def test_packet_protection():
    _, _, wire = sample(Design("ode", 15))
    for k in (0, 7, 9, 21, 24, 28, 33, 45, len(wire) - 1):
        with pytest.raises(ValueError):
            read(wire[:k] + bytes([wire[k] ^ 1]) + wire[k + 1 :])
    for malformed in (b"", wire[:-1], prefix(wire)[:-1], wire + b"\x00"):
        with pytest.raises(ValueError):
            read(malformed)


def test_state_scope_and_numerical_check():
    np.testing.assert_allclose(HAAR.T @ HAAR, np.eye(4), atol=1e-14)
    for flag in (1, 3):
        d = Design("ode", flag)
        c, _, _ = sample(d)
        other = c.copy()
        other[0, 0] *= -1
        _, base = evaluate(c, parameters(), d)
        _, changed = evaluate(other, parameters(), d)
        if d.global_graph:
            assert np.linalg.norm(changed[-16:] - base[-16:]) > 1e-5
        else:
            np.testing.assert_array_equal(changed[-16:], base[-16:])
        _, ref = evaluate(c, parameters(), d, reference=True)
        np.testing.assert_allclose(base, ref, atol=1e-5)


def test_no_story_overlap():
    halves = independent()
    sets = []
    for docs in halves.values():
        assert len(docs) == 135
        records = {s.sentences for doc in docs for s in doc.scenes}
        assert len(records) == 2700
        sets.append(records)
        for doc in docs:
            assert len(doc.questions()) == 100
            assert all(max(q.support) < q.prefix <= len(doc.sentences()) for q in doc.questions())
    assert sets[0].isdisjoint(sets[1])
