from dataclasses import replace

import numpy as np
import pytest

from experiments.vertices_read import outcome
from src.vertex_packet import choose as shape
from src.vertex_study import choose, identity, validation


def test_choices():
    menu = validation()
    info = {v.key: dict(error=0.3, overlap=0.4) for v in menu}
    assert len(menu) == len(info) == 43
    info["offset_gradient_2"] = dict(error=0.20, overlap=0.81)
    info["word_gradient_1"] = dict(error=0.30, overlap=0.82)
    info["word_ordinary_0"] = dict(error=0.22, overlap=0.75)
    info["offset_ordinary_2"] = dict(error=0.26, overlap=0.74)
    info["rate12"] = dict(error=0.001, overlap=1.0)
    picked = choose(info)
    by_name = {v.key: v for v in picked}
    assert len(by_name) == len(picked) == 26
    assert (by_name["field"].group, by_name["field"].ridge) == ("offset", 5)
    assert (by_name["direct"].group, by_name["direct"].ridge) == ("word", 0.05)
    assert (by_name["same_direct"].group, by_name["same_direct"].ridge) == ("offset", 1)
    assert by_name["same_twice"].probes == 2 * by_name["field"].probes
    assert identity(picked) != identity([replace(picked[0], probes=255), *picked[1:]])
    info.pop("rate12")
    with pytest.raises(ValueError):
        choose(info)


def test_primary_cap():
    for g, t, n, z in [(2816, 8705, 106809, 77010), (11000, 13045, 601123, 423117)]:
        for rate in (2, 3, 4, 6, 12, 24):
            plan = shape(n, g, t, int(n * 0.72), z, rate, "extra")
            assert 0 < plan.nbytes <= rate * n
            assert 0 <= plan.levels <= 8 * t
            assert 1 <= plan.slopes <= 96 * 8
            if rate <= 3:
                assert plan.context == 0


def test_ratio_uses_sums():
    z = np.zeros((2, 9))
    z[0, :3] = 1, 2, 0.75
    z[1, :3] = 3, 14, 0.5
    assert outcome(z) == dict(error=0.5, overlap=0.625, same=0, certified=0)
