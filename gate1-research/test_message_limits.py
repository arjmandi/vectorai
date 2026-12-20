"""Tiny crossed sample where the strongest single direct rule changes across draws."""

import pytest

pytest.importorskip("mlx.core")
from message_limits import MAPS, PLANS, estimate, observations


def panel():
    return [
        dict(
            i=i,
            site=1,
            side=s,
            plan=p,
            reader=r,
            target=1,
            correct=int(r == "field" or (i == 0 and r == "stack") or (i == 1 and r == "prior")),
        )
        for i in range(2)
        for s in ("before", "after")
        for p in PLANS
        for r in MAPS
    ]


def test_best():
    tbl = estimate(panel(), (2, 2, 2), 123)
    pair = next(r for r in tbl if r["metric"] == "pairs" and r["versus"] == "direct")
    assert (
        pair["field"] == 2
        and pair["other"] == 1
        and pair["gain"] == 50
        and pair["lo"] == 0
        and pair["hi"] == 50
    )
    assert all(r["n"] == (4 if r["metric"] == "pieces" else 2) for r in tbl)


def test_errors():
    rows = panel()
    for data in (rows[1:], rows + rows[:1], [dict(rows[0], target=0)] + rows[1:]):
        with pytest.raises(ValueError):
            observations(data)
