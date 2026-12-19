from types import SimpleNamespace

import numpy as np

from experiments.glint_routes import evaluate, name
from src.glimpse_read import CAPS, SELECTORS
from src.glint import MENU, select


def test_replay():
    rng = np.random.default_rng(42)
    m = 7
    q = 4 * m
    w = np.repeat(np.eye(4), m, axis=1) / m
    words = np.minimum(rng.integers(10, 400, size=q)[:, None], [24, 48, 96, 192, 500])
    hit = rng.integers(0, 2, size=words.shape)
    d = dict(
        top=hit.astype(float),
        hit=hit,
        winner=hit + 1,
        gap=rng.random(words.shape),
        rr=0.5 + 0.5 * hit,
        terminal=(words == words[:, -1:]).astype(int),
        words=words,
        postings=words * 3,
        distinct=words // 2,
    )
    p = SimpleNamespace(
        q=q,
        weights=w,
        books=len(w),
        resample=rng.integers(len(w), size=(50, len(w))),
        items=[(str(i // m), i % m + 1, 1) for i in range(q)],
        by={k: d for k in SELECTORS},
    )
    members = {name(f, v): d for f, v in MENU}
    plan = dict(
        primary="history_p75", filtered="order_p50", rules={k: [-1, -1, -1, -1] for k in members}
    )
    results = evaluate(p, dict(models={}), members, np.full(q, m), plan)
    assert len(results["fixed"]) == (len(MENU) + len(SELECTORS)) * len(CAPS)
    assert len(results["books"]) == len(MENU) * p.books
    for r in results["summary"]:
        assert (
            r["cheap"] == r["early"] == r["checks"] == 0
            and r["delta"] == 0
            and r["bottom"] <= 1.0e-12
        )
    a, b = select(
        [
            dict(
                method=f,
                view=v,
                index=i,
                ns=100 - i,
                words=8,
                band=int(i == len(MENU) - 2),
                low=0,
                delta=0,
            )
            for i, (f, v) in enumerate(MENU)
        ]
    )
    assert a["view"] == "all" and b["method"] == "order" and b["view"] == "content"
