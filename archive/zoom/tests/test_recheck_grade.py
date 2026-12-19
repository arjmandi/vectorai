from itertools import product

import numpy as np
import pytest
from test_recheck import fixture

from src.outside_data import KINDS, STAGES, WIDTHS
from src.recheck import Plan, Probe, scores
from src.recheck_grade import champion, diagnosis, outcome, primary, registry
from src.recheck_run import serve


def test_registry():
    plans = []
    for kind, width, depth in product((*KINDS, "original"), WIDTHS, STAGES):
        if kind == "original" and depth == 7:
            continue
        plans.extend(registry(Probe(kind, width, depth)))
    assert len(plans) == len(set(plans)) == len({p.name for p in plans}) == 2556
    assert len(list(primary())) == 10
    assert {e for pair in primary() for e in pair} <= set(plans)


def test_select():
    def row(name, cap, f1, hit, excess):
        return dict(name=name, cap=cap, f1=f1, hit=hit, excess=excess)

    trial = [
        row("a", 128, 0.89, 0.92, 0.01),
        row("b", 160, 0.85, 0.92, 0),
        row("c", 160, 0.85, 0.91, 0),
        row("d", 192, 0.89, 0.97, 0),
        row("e", 160, 0.84, 0.97, 0),
        row("f", 160, 0.85, 0.92, 0),
    ]
    assert champion(trial[::-1]) == trial[1]


@pytest.mark.parametrize("seed", range(28))
def test_outcome_account(seed):
    a, c, y, f, g = fixture(seed, 67)
    p = Probe("plain", 48, 12)
    mode = ("paired", "last", "score", "free")[seed % 4]
    k = Plan(p, "need", mode, 256, 3, 65 if mode == "last" else 100)
    if seed % 2:
        f[:, :, 2:4] = 0
        # The complete scores can tie, including with an unobserved challenger.
        a["prior"][:] = np.round(a["prior"], 0)
    first = (a["prior"] + 2 * a["head"][:, :, 2]).argmax(1)
    opening = 3 + a["question"] + np.minimum(a["lengths"][c.r, first], 48)
    s = serve(
        a,
        k,
        lambda *v: (y, opening),
        lambda i, j: (f[i, j], c.full[i, j]),
        lambda *v: g.random((c.n, 8)),
        lambda h: g.dirichlet(np.ones(4), len(h)),
    )
    w = scores(a["prior"], f).argmax(1)
    obs, state, correct = outcome(first, f[:, :, :2], y[:, :2], w, s)
    d = diagnosis(s, state)
    assert d["decisions"] == sum(d["realized_" + z] for z in "wdru")
    assert obs["matches"] == correct.sum()
    assert obs["available"] == obs["matches"] + obs["override"] + obs["refused"]
    if mode == "paired":
        assert obs["override"] == obs["refused"] == 0
