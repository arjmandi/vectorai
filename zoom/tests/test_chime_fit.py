import numpy as np
import pytest

from src.chime_fit import (
    LEVELS,
    NAMES,
    Chance,
    Observation,
    calibration,
    fit,
    positions,
    time_from,
    truth,
)
from src.lantern import channel
from tests.test_lantern_stage import example


def test_private(tmp_path):
    y, raw, prior, est, ledger = example(75, 39)
    source = np.arange(8) == np.arange(len(raw))[:, None] % 8
    fit(y, raw, source, tmp_path, 3)
    tables = {(k, h): channel(est, k, prior[k, False], h) for k in NAMES for h in (2, 5, 15)}
    view = Observation(y, tables, Chance(tmp_path))
    actual = truth(y, raw, source)
    i, j = positions(y)
    sl = slice(11, 40, 4)
    for name in NAMES:
        p = getattr(est, name)
        for level in LEVELS:
            times = view.replay(name, level, raw)
            hidden = np.full_like(raw, np.nan)
            hidden[i[sl], j[sl]] = raw[i[sl], j[sl]]
            np.testing.assert_array_equal(
                times[i[sl], j[sl]], view.clock(name, level, i[sl], j[sl], hidden[i[sl], j[sl]])
            )
            if level == "direct":
                with pytest.raises(ValueError):
                    view.replay(name, level, hidden)
                p = getattr(est, name)
            else:
                summary = calibration(actual[name], name, level, p, times)
                assert summary["n"] == len(raw) and 0 <= summary["uniform_ks"] <= 1
    (tmp_path / "winner.cbm").write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        Chance(tmp_path)


def test_times():
    p = np.linspace(0.01, 0.999, 20)
    q = np.linspace(0.99, 0.001, 20)
    np.testing.assert_allclose(np.exp(-(1 - p) * time_from(q, p)), q)
    for a, b in [(q * 10, p), (q, p * 0), (q, p * 2)]:
        with pytest.raises(ValueError):
            time_from(a, b)
