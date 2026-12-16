import pytest

from experiments.stable_online_cost import PRIMARY, labels, practical, regime, simulate
from src.stable import free
from src.stable_tail import Threshold


def test_new_risk():
    seqs = [(0,) * 428 + (1,) * 43, (0,) * 780 + (1,) * 43, (0,) * 1499 + (1,) * 43, (0,) * 2235]
    low = free(seqs, PRIMARY)
    cost = simulate(seqs, low, Threshold())
    assert cost["short"] == 1 and cost["transfer"] == 0 and cost["tokens"] == low.tokens
    risk = practical(seqs, low.retained)
    assert risk["terminal"] >= 1 and risk["active"] >= 1
    assert risk["earlier"] == 0


def test_inherited():
    seqs = [(1,) * 518, (1,) * 600]
    low = free(seqs, PRIMARY)
    risk = practical(seqs, low.retained)
    assert risk["earlier"] == 1 and risk["terminal"] == 0
    z = simulate(seqs, low, Threshold())
    assert z["stop_previous"] == 1 and z["lost_tail"] == 6


def test_transfer():
    seqs = [(1,) * 516, (1,) * 517, (1,) * 524, (1,) * 526]
    low = free(seqs, PRIMARY)
    z = simulate(seqs, low, Threshold())
    assert z["transfer"] >= 1 and z["lost_block"] == 8
    assert z["tokens"] > low.tokens


def test_labels():
    assert labels(0) == b""
    assert labels(518) == bytes([3]) * 512 + bytes([1]) * 6
    assert labels(521)[-1] == 2
    assert [regime(n) for n in (1, 5, 6, 7, 8, 9, 10, 11, 512)] == [0, 0, 1, 1, 1, 2, 3, 3, 3]
    with pytest.raises(ValueError):
        regime(0)
