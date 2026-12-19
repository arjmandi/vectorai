from types import SimpleNamespace

import numpy as np

from src.caraway_scope import END
from src.oregano_display import (
    CONTROL,
    MAPS,
    MENU,
    NAMES,
    PATHS,
    PRIMARY,
    SELECT,
    UNIFORM,
    eligibility,
    options,
    select,
    winner,
)
from src.oregano_place import Page
from src.oregano_rewards import Crops, Rewards, older, priors


def test_order_ties_and_restricted_selection():
    a = np.array([[4, 4, 0], [4, 4, 0], [2, 4, 2], [4, 3, 1], [9, 9, 9]])
    assert winner(a, np.arange(5) < 4) == 0
    z = np.zeros((3, 2, len(PATHS), 3))
    z[:, :, PATHS.index("earlier_middle")] = 3
    z[:, :, PATHS.index("rank_single_long")] = 1
    z[:, :, PATHS.index("parent_complete_free")] = 5
    index = select(z)
    for k, j in zip(SELECT, index, strict=True):
        if k[1] == "limited" and k[2] == "nested":
            assert PATHS[j] == "rank_single_long"
        elif k[1] != "limited":
            assert PATHS[j] == ("earlier_middle" if k[2] == "nested" else "parent_complete_free")
    d, m, r = eligibility()
    assert len(NAMES) == len(set(NAMES)) == 752 and len(MENU) == 94
    assert (not d[PRIMARY]) and d[CONTROL] and m[PRIMARY] and m[CONTROL]
    assert not r[PRIMARY] and not r[CONTROL]
    assert np.array_equal(m[: len(MENU)], UNIFORM)


def synthetic():
    n = 380
    ids = np.arange(n)
    bits = np.zeros(n, "u1")
    bits[19::20] = END
    windows = np.array([[0, 40, 44, 3, 0, 0], [50, 90, 44, 3, 0, 0]], "i")
    a, b = windows[:, 0], windows[:, 1]
    score = np.full((80, 4), -12.0)
    score[0, 0] = 4.0
    score[10, 1] = 4.0
    score[3, 3] = score[6, 2] = 4.0
    null = np.zeros((2, 11))
    null[:, 6] = 5.0
    return SimpleNamespace(
        ids=ids,
        bits=bits,
        chosen=np.arange(2),
        a=a,
        b=b,
        shard=0,
        j=1,
        s={"question": "q"},
        info=dict(
            data=windows, ptr=np.array([0, 40, 80]), sizes=np.ones(80, "i"), score=score, null=null
        ),
    )


def test_deduplicated_old_proposal_and_layout():
    row = synthetic()
    earlier = SimpleNamespace(
        unit=[((1, 2),), ((1, 2),), ((55, 56),)],
        ps=np.array([0.01, 0.5, 0.5])[:, None, None],
        ids=row.ids,
        pc=np.full((2, 1, 1), 0.3),
        bits=row.bits,
        src=np.array([[0, 0, 0, 0, 40], [1, 0, 0, 50, 90]]),
        shard=0,
        j=1,
        question="q",
    )
    p = older(earlier)
    assert np.allclose(p[[1, 55]], 0.5) and p.sum() == 1
    source = Crops.from_reader(row)
    weights = priors(row, [earlier, earlier])
    forecasts = Rewards.load(source, row, weights)
    assert tuple(forecasts.maps) == MAPS and len(forecasts.unit) >= 2
    pages = {k: Page(row.bits, k) for k in ("wide", "cue")}
    solutions = options(pages, row.ids, forecasts)
    for i, layout in enumerate(solutions):
        assert layout.presentations().shape == (len(MENU), 3, 3, 2)
        assert layout.summary[1] == (i != 1)
        assert (layout.score[0] <= layout.score[2] + 1e-10).all()
        assert np.allclose(layout.bounds[1], layout.score[2, 1, -1], atol=1e-10, rtol=0.0)
