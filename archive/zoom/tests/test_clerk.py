from types import SimpleNamespace

import numpy as np
import pytest

from src.clerk import (
    PASSES,
    bill,
    combine,
    methods,
    old_show,
    raw,
    refined,
    select,
    sequence,
    short,
    validate,
    verify_order,
)
from src.enumeration import Request
from src.enumeration_addresses import Surface
from src.graft import costs
from src.revision_area import LEVELS
from src.tally_choice import Decision


class Fixed:
    def __init__(self, v):
        self.v = v

    def predict(self, x, thread_count):
        return np.full(len(x), self.v)

    def predict_proba(self, x, thread_count):
        return np.tile([1 - self.v, self.v], (len(x), 1))


def test_sequence():
    methods1 = methods()
    assert len(set(methods1)) == 18
    jobs = list(sequence())
    assert jobs == list(sequence()) and len(jobs) == 54
    assert {t for t, i, n in jobs} == set(PASSES)
    assert all(len({n for t, i, n in jobs if t == k}) == 18 for k in PASSES)


def test_pieces():
    z = SimpleNamespace(pieces=(range(101), range(50)))
    c = bill([z], [z])
    assert c.tolist() == [[costs([101, 50], 384), costs([101, 50], 768), 151, 151, 2, 2]]
    with pytest.raises(ValueError):
        bill([z], [])


@pytest.mark.parametrize("seed", range(16))
def test_cutoffs(seed):
    x = Request(
        ("who",), ("The", "story", "began", "with", "Sam", "and", "the", "story", "ended", "here")
    )
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(len(x.words), 2)) * ((seed % 4) + 1)
    if not seed:
        q.fill(-30.0)
    h = rng.normal(size=4)
    a = short(x, (q, h))
    shown = old_show(x, (q, h))
    assert tuple(a.menu.spans(t) for _, t in LEVELS) == shown
    validate(x, shown)
    for k in (4, 8, 12):
        d = Decision(k, 4, 0.75, 1.5, 1.0, 0.0, 2.0, 0.45)
        z = refined(x, (q, h), d)
        reference = d.decide(x, raw((q, h), d))
        surface = Surface.from_request(x)
        assert tuple(surface.convert(v) for v in reference.values()) == z
        validate(x, z)


@pytest.mark.parametrize("name", ("discount350", "discount500", "signed500", "fused"))
def test_calls(name):
    x = Request(("what",), ("We", "travel", "on", "foot", "."))
    rng = np.random.default_rng(57645)
    n = 64
    samples = [(rng.normal(size=(5, 2)), rng.normal(size=4)) for i in range(n)]
    rows = [short(x, v) for v in samples]
    c = np.tile([23, 100, 10, 10, 1, 1], (n, 1))
    proc = methods()[name]
    gates = [Fixed(0.2)] if name == "signed500" else [Fixed(0.3), Fixed(0.4)]
    p = select(rows, c, 0.05, gates, proc)
    verify_order(rows, c, 0.05, gates, proc, p)
    with pytest.raises(ArithmeticError):
        verify_order(rows, c, 0.05, gates, proc, ~p)
    d = Decision(12, 4, 0.75, 1.5, 1.0, 0.0, 2.0, 0.45)
    late = [v for v, use in zip(samples, p, strict=True) if use]
    result = combine([x] * n, rows, p, late, d, [Fixed(0.1), Fixed(0.6)])
    for i, spans in enumerate(result):
        validate(x, spans)
        if not p[i]:
            assert spans == old_show(x, samples[i])
    with pytest.raises(ArithmeticError):
        combine([x] * n, rows, p, late[:-1], d, [Fixed(0.1), Fixed(0.6)])
