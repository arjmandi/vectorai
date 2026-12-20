"""The twelve edges of a three-factor comparison must hold the other choices fixed."""

import pytest

pytest.importorskip("mlx.core")
from angular_wire import read, write
from counter_lift import flip, validate_reading
from counter_lift_report import ARMS, edges
from counter_reader import flat, tag
from test_relation import inputs


@pytest.mark.parametrize("soft", [False, True])
def test_flip_only_lift(soft):
    p, g, x = inputs(42)
    w, _ = write(p, g, x, 148, level=1, gain=12, slope=24.0, divisor=128, profile="active", shift=0)
    _, b = flat(tag(w, "field", soft))
    other = flip(b, dict(soft=soft), "prior")
    name, newbase = flat(other)
    assert name == "prior" and other[32:] == b[32:] and read(newbase, p)["soft"] is not soft
    assert flat(flip(newbase, dict(soft=not soft), "field")) == ("field", b)


def test_lift_validation():
    base = dict(shift=0, profile="active", soft=False, index=0, sse=1.0)
    other = dict(base, soft=True, sse=2.0)
    side = dict(
        outcomes=dict(field=dict(write=base), prior=dict(write=dict(choices=[base, other])))
    )
    a = dict(initial_correct=2, first_edits=[1, 0], tokens=10, trace=[], sse=2.0)
    validate_reading(a, side, "field", "prior", dict(a, sse=1.0))
    for k in (dict(first_edits=[1, 1]), dict(sse=1.0), dict(initial_correct=3)):
        with pytest.raises(ValueError):
            validate_reading(dict(a, **k), side, "field", "prior", a)


def test_all_edges_unique():
    e = list(edges())
    assert len(e) == len(set(e)) == 12
    for where, a, b in e:
        assert a in ARMS and b in ARMS
        j = ("plan", "reader", "lift").index(where)
        assert [x != y for x, y in zip(a.split("_"), b.split("_"), strict=True)] == [
            i == j for i in range(3)
        ]
