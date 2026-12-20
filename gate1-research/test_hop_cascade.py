"""Small fixtures for the post-score history intervention."""

import pytest

pytest.importorskip("mlx.core")
from hop_cascade import compare, summarize


def entry(ok, guess="x"):
    return dict(verified=ok, predicted=guess)


def test_same_first_failure():
    r = [entry(0), entry(1), entry(0), entry(0)]
    assert compare(r, r[:-1] + [entry(1)]) == 2
    for new in (
        [entry(1)] + r[1:],
        r[:2] + [entry(1), entry(0)],
        r[:2] + [entry(0, "b"), entry(0)],
        r[:-1],
    ):
        with pytest.raises(ValueError):
            compare(r, new)
    good = [entry(0), entry(1), entry(1)]
    assert compare(good, good) is None
    with pytest.raises(ValueError):
        compare(good, good[:-1] + [entry(1, "b")])


def fixture(i, before, after):
    a = dict(verified=0, forced=0, dependent=0, changed_span=0, changed_prompt=0)
    b = dict(
        verified=before,
        forced=after,
        dependent=1,
        changed_span=int(before != after),
        changed_prompt=1,
    )
    return dict(i=i, group=i, first=1, detail=[{}, a, b])


def test_pair_intervention():
    rows = [fixture(0, 0, 1), fixture(1, 1, 0)]
    _, totals, tests = summarize(rows, False)
    assert totals["chain"] == 0 and totals["verified"] == totals["forced"] == 1
    assert totals["gained"] == totals["lost"] == 1
    assert tests[0]["lo"] == -50 and tests[1]["hi"] == 100
    assert summarize(rows, True)[-1] == []


def test_impossible_move():
    row = fixture(0, 0, 1)
    row["detail"][-1]["changed_prompt"] = 0
    with pytest.raises(ValueError, match="Impossible"):
        summarize([row], True)
