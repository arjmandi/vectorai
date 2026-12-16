import numpy as np
import pytest

from src.enumeration import Request
from src.enumeration_addresses import Surface
from src.referral import audit
from src.revision_area import LEVELS
from src.revision_inputs import Design, entry, features


def case(s=0):
    x = Request(("who", "was", "first"), ("An", "Aunt", "met", "Bea", "beside", "AUNT"))
    logits = np.random.default_rng(s).normal(size=(6, 2))
    tags = np.random.default_rng(s + 5).normal(size=(6, 3))
    return x, [logits, tags, tags[::-1]]


@pytest.mark.parametrize("seed", range(21))
def test_inputs(seed):
    x, v = case(seed)
    surface = Surface.from_request(x)
    a = entry(x, v[:1])
    b = entry(x, v)
    assert a.menu.mapping.keys() <= b.menu.mapping.keys()
    for r in (a, b):
        assert tuple(surface.names(r.menu.addresses)) == r.menu.names
        assert np.isfinite(features(r, r.menu)).all()
        audit(surface, tuple(r.menu.spans(t) for _, t in LEVELS))
        assert len(r.examples) == len(r.menu.p)
    assert a.menu.shift(b.menu) >= 0.0
    with pytest.raises(ValueError):
        entry(x, v[:2])


def test_missing():
    x, v = case()
    u = entry(x, [np.full((6, 2), -100.0)])
    a = entry(x, v[:1])
    assert not len(u.menu.names)
    assert u.examples.shape[1] == a.examples.shape[1]
    assert np.isfinite(features(u, u.menu)).all()
    z = Design.from_rows([u, a, u, a, u])
    e, p = z.labels([{"missing"}, set(), set(), set(a.menu.names), set()])
    assert e.tolist() == [0, 1, 1, 0, 1]
    assert p.sum() == len(a.menu.names)
    ids = np.asarray([True, False, True, True, True])
    b, c = z.inputs(ids)
    assert len(b) == 4 and len(c) == len(a.menu.names)
    outputs = z.assign(e[ids], p[ids[z.owner]], ids)
    assert list(outputs) == [0, 2, 3, 4]
    assert outputs[3].decision(0.7) == frozenset(a.menu.names)
    assert not outputs[2].decision(0.1)
    with pytest.raises(ValueError):
        z.assign(e, p, ids)


def test_tie_for_location():
    x, v = case()
    v = [s.copy() for s in v]
    v[0][:] = -50.0
    v[0][1] = 50.0
    for s in v[1:]:
        s[:] = [50.0, -50.0, -50.0]
        s[-1] = [-50.0, 50.0, -50.0]
    a = entry(x, v)
    assert a.menu.names == ("aunt",)
    assert a.menu.addresses == Surface.from_request(x).convert([(1, 2)])
    assert a.menu.p[0] == pytest.approx(1.0)
