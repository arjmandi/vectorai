from dataclasses import replace

import numpy as np
import pytest

from src.macadamia_time import ALL_EIGHT, MAIN, PROGRAMS, archive, close_receipt, order, report


def test_trials():
    a, b = order(1), order(2)
    assert a == b[::-1] and a[0] == ALL_EIGHT and a[-1].key == "fixed_tolerance_eager"
    assert len(set(PROGRAMS)) == 31 and set(a) == set(order(0))
    assert MAIN.limit(17) == 13 and MAIN.limit(2048) == 1535
    assert [t.limit(17) for t in PROGRAMS if t.family == "adaptive"] == [13, 12, 12, 15]
    assert len({archive(k, r, t) for k in ("pilot", "check") for r in (1, 2) for t in a}) == 124
    assert {t.index for t in a} == {"eager", "plain", "direct", "single"}
    assert MAIN.index == "eager" and ALL_EIGHT.index == "direct"
    with pytest.raises(ValueError):
        archive("test", 1, MAIN)
    with pytest.raises(ValueError):
        order(3)
    with pytest.raises(ValueError):
        archive("pilot", 2, replace(MAIN, mode="plain"))


def test_receipt():
    tags = np.zeros((3, 6), int)
    tags[:, 3] = [1, 2, 0]
    tags[:, 4] = [40, 50, 0]
    raw = np.full((3, 8, 7), np.nan)
    raw[0, 2] = 0
    raw[1, 3:5] = 0
    t = next(t for t in PROGRAMS if t.name == "selective")
    z = dict(response=tags, paid=raw)
    out = close_receipt(z, t)
    assert np.isfinite(out["paid"]).all() and np.isnan(z["paid"][2]).all()
    m = dict(n=3, calls=3, tokens=90, padded=128, proposals=2, elapsed=2.1)
    assert report(t, out, m) == dict(n=3, calls=3, active=90, padded=128, proposals=2, internal=2.1)
    with pytest.raises(ValueError):
        report(t, out, dict(m, padded=89))
    with pytest.raises(ValueError):
        report(t, out, dict(m, calls=2))
    raw[0, 1, 1] = 0
    with pytest.raises(ValueError):
        close_receipt(z, t)
    raw[0, 1] = 0
    with pytest.raises(ValueError):
        close_receipt(z, t)


def test_charged():
    tags = np.zeros((17, 6), int)
    tags[:13, 3:5] = [1, 70]
    m = dict(n=17, reads=13, paid_pieces=910, paid_padded=1024, compact=17, service=1.5)
    z = dict(tags=tags)
    a = report(MAIN, z, m)
    b = report(PROGRAMS[0], z, dict(m, full_tokens=910, full_padded=1024))
    assert a == b and a["calls"] == 13
    tags[13, 3] = 1
    with pytest.raises(ValueError):
        report(MAIN, z, dict(m, reads=14))
