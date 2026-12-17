import pytest

from experiments.glide_profile import table


def test_audit():
    rows = [
        dict(
            book="a",
            method=k + "_full",
            task=t,
            rank=j,
            queries=3,
            seconds=1.2,
            clear_ns=f,
            parse_ns=f,
            match_ns=f,
            score_ns=f,
            hits=30 + f,
            misses=2 - f,
        )
        for f, t in enumerate(("cold", "profile"))
        for j, k in enumerate(("a", "b"))
    ]
    receipts = [dict(book="a", queries=3)]

    def test(new):
        return table(new, receipts, (("a", "full"), ("b", "full")))

    assert len(test(rows)) == 4
    for changes in (
        dict(queries=4),
        dict(rank=1),
        dict(book="e"),
        dict(parse_ns=1),
        dict(misses=4),
        dict(seconds=float("nan")),
    ):
        with pytest.raises(ValueError):
            test([dict(rows[0], **changes), *rows[1:]])
    with pytest.raises(ValueError):
        test(rows[1:])
