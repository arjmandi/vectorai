import numpy as np
import pytest

from experiments.distinction_report import KEYS, summarize
from src.distinction import PREVIOUS, candidates, validation


def study():
    names = (*PREVIOUS, *validation())
    main, other = candidates(False)[1], candidates(True)[0]
    v = []
    for i, n in enumerate((2, 7, 5)):
        x = np.full((n, len(names), 3, len(KEYS)), 0.4)
        x[:, names.index(main), :, 0] = 0.6 if i == 0 else 0.5
        x[:, names.index(other), :, 0] = 0.44
        x[:, names.index(main), 1, 0] += 0.06
        x[:, names.index(main), :, 1] -= 0.002
        v.append(x)
    return names, v, main, other


def test_equal_books():
    names, values, main, other = study()
    settings, r = summarize(names, values, dict(books=3), None, 100)
    assert settings == dict(main=main, control=other)
    a = next(v for v in r["summary"] if v["method"] == main and v["slot"] == -1)
    assert a["top"] == pytest.approx(1.6 / 3 + 0.02)
    assert r["goals"][0]["observed"] and r["goals"][0]["lower"]
    b = next(
        v for v in r["changes"] if v["method"] == main and v["measure"] == "top" and v["early"] == 1
    )
    assert b["worse"] == 14
    assert b["delta"] == pytest.approx(-0.06)


def test_locked_fail():
    names, values, main, other = study()
    for x in values:
        x[:, names.index(main), :, 1] -= 0.01
    s, r = summarize(names, values, {}, (main, other), 100)
    assert s["main"] == main
    assert not r["goals"][0]["observed"]
    assert not r["goals"][0]["lower"]
    assert r["goals"][0]["rougeL_lower"] == pytest.approx(-0.007)
