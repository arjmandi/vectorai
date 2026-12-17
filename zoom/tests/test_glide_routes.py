import numpy as np

from experiments.glide_routes import evaluate, select
from src.glimpse_policy import Panel
from src.glimpse_read import CAPS, SELECTORS


def test_replay():
    rng = np.random.default_rng(855)
    q = 12
    w = np.repeat(np.eye(3), 4, axis=1) / 4.0
    y = np.tile([1, 1, 2, 2], 3)
    words = np.minimum(np.arange(1, q + 1)[:, None] * 20, [*CAPS[:-1], 1000])
    x = np.arange(q)
    d = dict(
        top=rng.integers(0, 2, (q, 5)).astype(float),
        hit=rng.integers(0, 2, (q, 5)),
        rr=np.ones((q, 5)),
        winner=rng.integers(1, 3, (q, 5)),
        words=words,
        terminal=(words == words[:, -1:]).astype(int),
        gap=rng.random((q, 5)) * 8.0,
        distinct=words,
        postings=words * 4,
    )
    p = Panel(
        [(i // 4, i % 4, 0) for i in x],
        {f: d for f in SELECTORS},
        w,
        y,
        rng.integers(3, size=(40, 3)),
    )
    initial = dict(full="order", models={}, stops={f: dict(first=1, gap=2.0) for f in SELECTORS})
    settings, records = select(p, initial)
    items = evaluate(p, initial, settings)
    assert len(records) == 16 and len(items["summary"]) == 24
    assert all(v["losses"] == 0 for v in items["stages"] if v["terminal"])
    for v in items["summary"]:
        assert v["words"] == sum(
            z["words"]
            for z in items["books"]
            if z["method"] == v["method"] and z["mode"] == v["mode"]
        )
        assert abs(v["top"] - v["margin"] - v["frontier"]) < 1e-8
