"""An urgent sign must be reproducible without its coordinates or target."""

import numpy as np
import pytest
from angular_wire import read as plain
from angular_wire import write
from polarity_wire import T, contrast, original, read, repair, tag
from test_pool import break_bytes
from test_relation import inputs


def test_best_contrast():
    # The first axis separates two classes perfectly. The second leaves one crossing.
    t = np.array([[[1.0, 1.0], [2.0, -1.0], [-1.0, -1.0], [-2.0, -1.0]]]) * T
    neg = np.array([[False, False, True, True]])
    live = np.ones_like(neg)
    taken = np.zeros((1, 2), int)
    assert contrast(t.astype(int), taken, live, neg) == (0, 0, 0)
    taken[0, 0] = 1
    assert contrast(t.astype(int), taken, live, neg)[:2] == (0, 1)
    taken[0, 1] = 1
    assert contrast(t.astype(int), taken, live, neg) is None


@pytest.mark.parametrize("cap", [120, 140, 200])
def test_paid_repair(cap):
    p, g, x = inputs(56)
    old, _ = write(
        p, g, x, cap, level=1, gain=12, slope=24.0, profile="active", shift=384, divisor=128
    )
    marks = np.arange(int(p["groups"].max()) + 1) % 5 == 0
    before = plain(old, p)
    src, info = read(original(old, "field"), p, marks)
    for k in ("g", "signs", "center", "log_likelihood"):
        np.testing.assert_array_equal(src[k], before[k])
    fixed, receipt = repair(old, p, marks, x)
    assert len(fixed) == len(old) == cap
    assert receipt["previous"] == info["conflicts"] >= receipt["conflicts"]
    for k in ("field", "prior", "fast"):
        after, check = read(tag(fixed, k), p, marks)
        assert check == {t: receipt[t] for t in check}
        assert after["method"] == k and np.count_nonzero(after["signs"]) + check[
            "unused"
        ] == np.count_nonzero(src["signs"])
        np.testing.assert_array_equal(after["g"], before["g"])
    for bad in break_bytes(fixed):
        with pytest.raises(ValueError):
            read(bad, p, marks)


def test_no_class_no_replacement():
    p, g, x = inputs(35)
    old, _ = write(
        p, g, x, 116, level=1, gain=12, slope=24.0, profile="active", shift=384, divisor=128
    )
    marks = np.zeros(int(p["groups"].max()) + 1, bool)
    new, receipt = repair(old, p, marks, x)
    assert new[32:] == old[32:] and receipt["discarded"] == 0 and receipt["conflicts"] == 0
