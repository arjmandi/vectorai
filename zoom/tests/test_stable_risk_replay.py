import pytest

from experiments.stable_risk_replay import METHODS, TOTALS, draws, recalc
from src.stable_risk import schedule


def test_replay():
    shapes = [(471, 0), (823, 428), (1542, 780), (2401, 1493)]
    p = schedule(shapes)
    assert sum(x["risk"] for x in p) == 1
    groups = [dict(session=0, role="brief")]
    rows = []
    totals = []
    for i, m in enumerate(METHODS):
        for j, (n, k) in enumerate(shapes):
            pay = [n, n - k, n - 512 * (k // 512), p[j]["paid"]][i]
            b = p[j]["calls"] if i == 3 else (pay + 511) // 512
            rows.append(
                dict(
                    session=0,
                    slot=i,
                    level=j,
                    method=m,
                    role="brief",
                    positions=n,
                    tokens=pay,
                    blocks=b,
                    seconds=4 - i,
                    planner=0.0,
                    first=0.5,
                    elements=n * 36 * 2 * 1024,
                    vocab=151936,
                    words=0,
                    changed=0,
                    key=0,
                    value=0,
                    logits=0,
                    changed_layers=0,
                    generated=1,
                    discrepancy=0,
                    **p[j],
                )
            )
        for role in ("all", "brief"):
            totals.append(
                dict(
                    method=m,
                    n=4,
                    role=role,
                    seconds=4 * (4 - i),
                    first=2.0,
                    **{k: sum(r[k] for r in rows[-4:]) for k in TOTALS},
                )
            )
    idx = recalc(rows, groups, totals)
    a = list(draws(rows, idx, n=250))
    assert len(a) == 6 and a[3]["lower"] == a[3]["upper"] == 4.0
    for change in (
        dict(tokens=5),
        dict(key=2),
        dict(discrepancy=1),
        dict(logits=-1),
        dict(seconds=float("nan")),
        dict(slot=3),
        dict(risk=1),
        dict(positions=7),
    ):
        with pytest.raises(ValueError):
            recalc([dict(rows[0], **change), *rows[1:]], groups, totals)
