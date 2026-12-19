import pytest

from experiments.glide_timing import ROUNDS, clocks


def test_paired_rounds():
    rows = [
        dict(book="a", round=str(j), method=f, seconds=2 + i + j, task="service", slot=i)
        for j in range(ROUNDS)
        for i, f in enumerate(("b", "c"))
    ]
    data = clocks(rows, ["b", "c"], ["a"])
    assert data["c"]["seconds"] == 3 + ROUNDS // 2
    for extra in [
        [],
        [rows[1]],
        [dict(rows[0], slot="1")],
        [dict(rows[0], seconds=-1)],
        [dict(rows[0], task="setup")],
    ]:
        with pytest.raises(ValueError):
            clocks(extra + rows[1:], ["b", "c"], ["a"])
