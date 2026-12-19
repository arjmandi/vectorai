import itertools

import pytest

pytest.importorskip("mlx.core")


def mock():
    from src.match_menu import chart, pilot

    menu = pilot()
    rows = [dict(name=t, logits=[1.0, 2.0, 3.0, 5.0]) for t in chart(menu)]
    x = dict(article=0, n=1, calls=rows, writer=dict(methods={t: {} for t in chart(menu)}))
    return menu, x


@pytest.mark.parametrize("fails", list(itertools.product([False, True], repeat=4)))
def test_all_checks(fails):
    from experiments.match_repeat import PAIRS, parity

    menu, x = mock()
    for fail, (a, _b) in zip(fails, PAIRS, strict=True):
        t = next(r for r in x["calls"] if r["name"] == a)
        t["logits"][0] += 5.0 if fail else 0.5
    rows = parity(x, menu)
    assert [r["fail"] for r in rows] == list(fails)
    assert [r["changes"] for r in rows] == list(fails)
    assert [r["max_drift"] for r in rows] == [5.0 if v else 0.5 for v in fails]


def test_incomplete_or_invalid():
    from experiments.match_repeat import parity

    menu, x = mock()
    x["calls"][0]["logits"][0] = float("nan")
    with pytest.raises(ArithmeticError):
        parity(x, menu)
    x["calls"].pop()
    with pytest.raises(ValueError):
        parity(x, menu)
