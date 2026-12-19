
import numpy as np
import pytest

from experiments.clerk_grade import BASE, changes, summarize
from src.enumeration import Request
from src.enumeration_addresses import Surface
from src.enumeration_metrics import measure
from src.tally_choice import LEVELS


def test_competitors():
    x = Surface.from_request(Request(("hello",), ("hi", "there")))
    right = measure(x, {"hi"}, [(0, 2)])
    wrong = measure(x, {"hi"}, [])
    names = [BASE, "a", "b", "fast"]
    results = {k: [np.array([right] * 100) for _ in range(3)] for k in names}
    results["fast"][0] = np.array([right] * 98 + [wrong] * 2)
    results["a"][1] = np.array([right] * 96 + [wrong] * 4)
    blank = dict.fromkeys(
        (
            "wall",
            "setup",
            "encode",
            "first",
            "priority",
            "second",
            "decision",
            "pack",
            "tokens",
            "padded",
            "operations",
            "upgrades",
            "peak",
            "rss",
        ),
        1.0,
    )
    times = {
        BASE: [10.0, 11.0, 12.0],
        "a": [2.0, 2.0, 2.1],
        "b": [5.0, 6.0, 4.0],
        "fast": [0.1, 0.2, 0.3],
    }
    data = {k: [dict(**blank, total=v) for v in group] for k, group in times.items()}
    effects = [dict(mode=k, low=-0.015 if k == "fast" else 0.0) for k in names if k != BASE]
    out = {v["mode"]: v for v in summarize(data, results, 20.0, effects)}
    assert out["a"]["vs_full"] == 5.5 and out["a"]["nearest"] == "b"
    assert out["a"]["vs_near"] == 2.5 and out["a"]["strict"] == pytest.approx(4 / 2.1)
    assert out["a"]["passes"] == 0 and out["fast"]["eligible"] == 0
    assert out["a"]["min_f1"] < out["a"]["em_f1"]
    assert out[BASE]["nearest"] == "a" and out[BASE]["retained"] == 1


def test_changed_address():
    s = Surface.from_request(Request(("who",), ("Miss", "MISS", "Mr")))

    def views(span):
        return {k: [(span,)] for k in LEVELS}

    a = views((0, 4))
    b = views((5, 9))
    v = changes([s], (a, np.array([True])), (b, np.array([False])))
    assert v["buys"] == v["center_spans"] == 1
    assert v["center_sets"] == 0
