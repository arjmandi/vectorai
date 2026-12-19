from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from src.distinction import prepare as vocabulary
from src.landmarks import Dictionary
from src.portrait import CAPS
from src.voice_encoder import normalize
from src.voice_menu import Rule, select, validation
from src.voice_menu import evaluation as extension
from src.voice_views import EPS, SHARPNESS, State, directions, prepare, write


def inputs(seed):
    rng = np.random.default_rng(seed)
    vocabulary0 = "river hills flower fire clock letter voice return month year blue wind dove air wall office leak".split()
    docs = []
    ranges = []
    n = 2 + seed
    for _ in range(n):
        cluster = rng.choice(vocabulary0, 10)
        units = [" ".join(rng.choice(cluster, size=m)) for m in rng.integers(1, 47, size=23)]
        ranges.append((len(docs), len(docs) + len(units)))
        docs.extend(units)
    d = Dictionary.build([" ".join(docs[a:b]) for a, b in ranges])
    cost = np.asarray([len(t.split()) for t in docs])
    obj = SimpleNamespace(
        forecast=rng.uniform(size=(len(d.keys), 2)),
        counts=d.queries(docs),
        cost=cost,
        prior=rng.normal(size=len(docs)),
        dictionary=d,
        ranges=ranges,
    )
    cols = vocabulary(obj, dict(effect=rng.normal(size=(len(docs), 3))))
    emb = normalize(1 + rng.normal(size=(len(docs), 32)))
    address = np.r_[0, [b for a, b in ranges]]
    q = directions(emb, address, cost, rng.uniform(-2, 2, size=len(docs)))
    return prepare(cols, emb, q), q


def test_select():
    d = validation()
    assert len(d) == 26 and sum(p.kind == "balance" for p in d.values()) == 8
    v = {k: dict(top=0.5, rougeL=0.18) for k in (*d, "specialist")}
    x, y = select(v)
    assert d[x].kind == "balance" and d[y].kind == "column"
    v[x]["top"] = 1
    v[x]["rougeL"] = 0.1769
    assert select(v)[0] != x
    e = extension(x, y)
    assert {p.order for p in e.values()} == {"backward", "forward", "restart"}
    assert {p.direction for p in e.values()} == {"learned", "words", "uniform"}
    assert len({p.kind for p in e.values()}) == 6
    with pytest.raises(ValueError):
        Rule("balance", "other", 1.0, 0.5)


@pytest.mark.parametrize("seed", range(3))
def test_dense_scores(seed):
    items, q = inputs(seed)
    for t in items:
        rule = Rule("balance", "forward", 0.5, 0.5)
        cur = State(t, rule, np.ones(len(t.word.costs), bool))
        for idx in (0, 1, 3, 7):
            scores = cur.offers()
            for i in np.flatnonzero(~cur.on):
                active = cur.on.copy()
                active[i] = True
                u = t.dense[active].sum(0)
                pred = 0.5 * t.word.verify(active) + 0.5 * SHARPNESS * q["learned"] @ u / np.sqrt(
                    EPS + u @ u
                )
                np.testing.assert_allclose(scores[i], pred, atol=1e-10, rtol=0)
            cur.add(idx)
            np.testing.assert_allclose(scores[idx], cur.direct(), atol=1e-10, rtol=0)


@pytest.mark.parametrize("seed", range(4))
def test_laws(seed):
    items, _ = inputs(seed)
    rules = validation()
    main = list(rules)[seed]
    rules.update(extension(main, "own_backward_50_100"))
    for rule in rules.values():
        masks, logs = write(items, rule)
        assert rule.restart or (masks[:-1] <= masks[1:]).all()
        assert max(v["error"] for v in logs) < 1e-9
        if rule.kind in ("balance", "slope"):
            for v in logs:
                assert v["lower"] <= v["net"] + 1e-7 <= v["upper"] + 2e-7
        for t in items:
            c = t.word
            for k, cap in enumerate(CAPS):
                shown = masks[k, c.lo : c.hi]
                allowed = (
                    masks[k + 1, c.lo : c.hi]
                    if rule.order == "backward" and k < 2
                    else np.ones(len(shown), bool)
                )
                left = cap - shown @ c.costs
                assert left >= 0 and (c.costs[allowed & ~shown] > left).all()
        if rule.kind == "balance":
            backward = replace(rule, order="backward")
            full, _ = write(items, replace(rule, order="restart"))
            inv, _ = write(items, backward)
            np.testing.assert_array_equal(inv[2], full[2])
