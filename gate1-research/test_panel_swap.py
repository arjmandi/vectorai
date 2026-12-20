"""Exact archive membership, full trace checks and unique one-site changes."""

import hashlib
import lzma

import numpy as np
import pytest
from panel_swap import interventions, match, packed, share_window


def test_inventory(tmp_path):
    p = tmp_path / "a.xz"
    d = b"ABCD"
    rows = [
        dict(
            cap=2,
            outcomes={
                k: dict(sha256=hashlib.sha256(v).hexdigest())
                for k, v in (("x", d[2:]), ("a", d[:2]))
            },
        )
    ]
    p.write_bytes(lzma.compress(d))
    assert packed(p, rows, {(0, "x")}) == {(0, "x"): d[2:]}
    for bad in (d + b"!", d[1:], d[::-1]):
        p.write_bytes(lzma.compress(bad))
        with pytest.raises(ValueError):
            packed(p, rows, {(0, "a")})


def test_unique():
    streams = {
        a: np.array(q) for a, q in zip("abc", [[0, 1, 7], [0, 2, 7], [0, 3, 8]], strict=True)
    }
    trials = list(interventions(streams))
    assert len(trials) == 9
    for name, j, donors, seq in trials:
        assert np.flatnonzero(seq != streams[name]).tolist() == [j]
        assert set(donors) == {k for k in streams if streams[k][j] == seq[j]}
    assert share_window(1024, 319, [(0, 1)]) and not share_window(1024, 320, [(0, 1)])


def test_trace():
    match([dict(a=0, b=5)], [dict(a=0)])
    for data in ([], [dict(a=1)]):
        with pytest.raises(ValueError):
            match([dict(a=0)], data)
