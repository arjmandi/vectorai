from dataclasses import replace
from itertools import product

import pytest

from src.atlas import Atlas, digest


def fixture():
    x = "  Îl signe.\r\n‘No!’\nB follows.\t越來越好。\nC here. \n"
    return Atlas(
        x,
        "Book",
        digest(x.encode()),
        [["Î", 2, True], ["B", 5, True]],
        [2, 1, 2, 1, 2],
        [2, 0, 1, 1, 3],
        [2.5, 2.0, 2.0, 2.0, 0.25],
        "test",
    )


@pytest.mark.parametrize("order", ["arranged", "price"])
def test_pin(order):
    d = fixture()
    b = Atlas.unpack(d.pack())
    assert b.pack() == d.pack()
    assert b.contents()["chapters"][1]["words"] == 5
    assert b.contents()["words"] == 8
    for q, r in product(range(10), repeat=2):
        main = b.open(q, order=order)
        assert main == d.open(q, order=order)
        previous = set(main["sentences"])
        if q >= 8:
            assert main["excerpts"][0]["text"] == d.text
        assert main["words"] <= q
        if main["next_limit"] is not None:
            assert main["next_limit"] > q
        for c, (a, e) in enumerate(b.bounds[1:], 1):
            o = previous & set(range(a, e))
            child = b.open(r, c, order=order)
            assert child["words"] <= r
            z = b.open(r, c, q, order)
            assert set(z["sentences"]) == set(child["sentences"]) | o
            assert set(z["sentences"]) == set(b.open(z["words"], c, order=order)["sentences"])
            assert z["overrun"] == max(0, sum(d.cost[i] for i in o) - r)
            assert z["words"] == max(z["inherited"], child["words"])
            for p in z["excerpts"]:
                assert p["text"] == d.text[p["start"] : p["end"]]


@pytest.mark.parametrize(
    "changes",
    [
        dict(edition=""),
        dict(title=7),
        dict(cost=[2, 2, 2, 1, 2]),
        dict(cost=[2, 1, 2, 1, 1]),
        dict(ranks=[4, 0, 1, 1, 3]),
        dict(ranks=[1, 0, 1, 1, 2]),
        dict(cost=[3, 0, 2, 1, 2]),
        dict(rates=[1, 3, 4, 0, 2]),
        dict(rates=[1, 3, 4, 4, float("nan")]),
        dict(sections=[["only", 4, True]]),
        dict(sections=[["only", 5, 0]]),
    ],
)
def test_bad_entry(changes):
    with pytest.raises(ValueError):
        replace(fixture(), **changes)


@pytest.mark.parametrize(
    "request_body",
    [
        (3, 0, 0),
        (1, 3, None),
        (-1, 1, None),
        (3, 2, -1),
        (True, 0, None),
        (0.5, 0, None),
        (1, 2, 3, "x"),
    ],
)
def test_wrong_request(request_body):
    with pytest.raises(ValueError):
        fixture().open(*request_body)


def test_damaged_record():
    p = fixture().pack()
    for b in [p[1:], p[:-1], p + b"\n", p[:31] + b"z" * 8 + p[39:]]:
        with pytest.raises(ValueError):
            Atlas.unpack(b)
