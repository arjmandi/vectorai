from dataclasses import replace

import numpy as np
import pytest

from src.data import OUT
from src.semantic import Memory, Site, excerpts


def test_reopen_every_price_and_cap(tmp_path):
    m = Memory.load(OUT / "tea.vzf")
    assert len(m.units) == 136
    old = set()
    for c in np.r_[0, np.cumsum([v.words for v in m.units])]:
        z = m.view(words=int(c))
        assert z["words"] == c
        here = {(v["book"], i) for v in z["fragments"] for i in range(v["start"], v["stop"])}
        assert old <= here
        old = here
        a, b = z["estimated_reward_bounds"]
        assert 0 <= a <= b <= m.presence + 1e-10
        assert b <= z["optimum_upper_bound"] + 1e-10
    for v in m.units:
        z = m.view(price=v.level)
        assert not z["partial_tie"]
        assert z["sites"] == sum(s.level >= v.level for s in m.units)
    assert m.view(words=21)["sites"] == 2
    assert "nothing on it but tea" in m.view(words=21)["fragments"][0]["text"]
    assert m.view(words=32)["partial_tie"]
    assert "There isn’t any" in m.view(words=39)["fragments"][0]["text"]
    path = tmp_path / "reopen.vzf"
    m.save(path)
    assert Memory.load(path) == m
    v = bytearray(path.read_bytes())
    for k in [0, 20, -7]:
        v[k] ^= 1
        path.write_bytes(v)
        with pytest.raises(ValueError):
            Memory.load(path)
        v[k] ^= 1


def test_edition():
    pytest.importorskip("catboost")
    from src.novel import editions

    m = Memory.load(OUT / "tea.vzf")
    src = editions()
    assert m.verify(src) == len(m.units)
    src[m.units[0].book][m.units[0].sentence] += " extra"
    with pytest.raises(ValueError):
        m.verify(src)


def test_merge():
    units = (
        Site("A", 3, 1, 0.6, "here"),
        Site("B", 4, 1, 0.1, "there"),
        Site("A", 4, 2, 0.1, "with you"),
        Site("A", 6, 1, 0.1, "or"),
    )
    seq = excerpts(units)
    assert [v["text"] for v in seq] == ["here with you", "or", "there"]
    m = Memory("one", "", {"A": "0" * 64, "B": "1" * 64}, units, 1.0)
    with pytest.raises(ValueError):
        replace(m, units=units[::-1])
    with pytest.raises(ValueError):
        replace(m, presence=0.3)
    with pytest.raises(ValueError):
        replace(m, units=(units[0], units[0]))
    with pytest.raises(ValueError):
        m.view(price=1.0, words=1)
    with pytest.raises(ValueError):
        m.view(words=-1)
    with pytest.raises(ValueError):
        m.view(price=float("nan"))
