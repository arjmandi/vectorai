import numpy as np
import pytest

from experiments.verdict_select import leaders
from src.beacon_field import POWERS
from src.beacon_panel import build, result_table
from src.beacon_stats import column_totals, totals
from src.trail import Access
from src.verdict import forecast, play
from src.verdict_grade import Answers, replay
from tests.test_verdict import sample


@pytest.mark.parametrize("seed", range(12))
def test_scores(seed):
    y, raw, law = sample(seed, 48)
    rng = np.random.default_rng(seed + 121)
    raw[:6, :, :2] = np.stack((y["starts"], y["ends"]), 2)[:6]
    scores = rng.random((48, 8, 2))
    scores[:6, :, 1] = scores[:6, :, 0]
    source = rng.integers(0, 9, (48, 1)) == np.arange(8)
    groups = rng.integers(20, 29, 48)
    ledger = build(y, raw, scores, source, groups)
    book = Answers.make(y, raw, scores, source, groups)
    journey = play(y, forecast(y, law, 0, 0), Access(raw), count=8)
    counts = np.broadcast_to(np.arange(9)[:, None], (9, 48))
    mask, code = replay(journey, counts, 2)
    a = book.table(mask, code)
    b = result_table(ledger, mask)
    for k in b:
        np.testing.assert_allclose(a[k], b[k], rtol=0, atol=1e-14)
    for v, w in zip(mask, code, strict=True):
        first = ledger.choose(v)
        r = book.score(v, w)
        for k in first:
            np.testing.assert_array_equal(r[k], first[k])
        assert column_totals(ledger, v) == book.columns(r)
        for row, new in zip(totals(ledger, first), book.by_article(r), strict=True):
            for key in row:
                assert row[key] == pytest.approx(new[key], abs=1e-12)
    masks, code = replay(journey, counts, 0)
    for v, w in zip(masks, code, strict=True):
        row = book.score(v, w)
        for i, j in enumerate(w):
            target = ledger.addresses[i, 255]
            assert row["f1"][i] == scores[i, j // 2, j % 2]
            assert row["source"][i] == source[i, j // 2]
            assert row["contains"][i] == bool(v[i] & POWERS[target])
            assert row["equal"][i] == (
                target == j // 2
                and (
                    j % 2
                    or np.all(raw[i, target, :2] == [y["starts"][i, target], y["ends"][i, target]])
                )
            )
    with pytest.raises(ValueError):
        book.score(np.zeros(48, np.uint8), np.ones(48, int))


def test_select():
    def row(k, cost, f1, worst):
        return dict(family="two", step=k, reads=cost, f1=f1, worst=worst, tokens=cost * 128)

    rows = [
        row(0, 0, 0.4, -0.23),
        row(1, 1, 0.6, -0.015),
        row(2, 0.8, 0.61, -0.02),
        row(3, 2, 0.61, -0.008),
        row(4, 3, 0.62, -0.003),
        row(5, 2, 0.61, -0.009),
    ]
    chosen = list(leaders("two", rows, {}))
    assert [r["step"] for r in chosen] == [3, 1, 2, 4]
    assert all(r["met"] == 1 for r in chosen)
    chosen = list(leaders("two", rows[:3], {}))
    assert chosen[0]["fallback"] == 1 and not chosen[0]["met"]
