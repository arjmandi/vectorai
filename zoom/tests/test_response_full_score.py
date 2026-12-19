from collections import Counter

import numpy as np
import pytest

from src.response_cross import menu
from src.response_display import methods
from src.response_full_score import (
    combine_status,
    comparisons,
    complete,
    effects,
    hidden,
    indices,
    routes,
    selection,
)


def ids():
    return [np.array([k.name() for k in m]) for m in (menu(), methods())]


def test_pool_definition():
    add, labels, lookup = indices(*ids())
    pool = selection(lookup, ids()[1])
    assert len(labels) == 279 and len(add) == 178
    assert len(pool["extended"]) == 201
    assert all(
        lookup[hidden(k)] not in pool["extended_diagnostics"] for k in ("packed", "means", "center")
    )
    assert lookup[complete("packed")] in pool["extended"]
    assert Counter(f for f, *_ in comparisons()) == dict(
        hidden=3, precision=2, both=48, address=48, reader=48, last_address=24, last_reader=24
    )


def test_restoring_one_side_and_union():
    def block(labels):
        return dict(
            labels=labels,
            book=np.array([24, 24, 27, 41]),
            required=np.ones(4),
            fields=np.array(["any3", "complete8", "complete32"]),
            values=np.zeros((4, len(labels), 3)),
            top=np.zeros((4, len(labels), 3), dtype="i"),
        )

    a, b = map(block, ids())
    a["values"][0, list(a["labels"]).index(complete("packed")), 0] = 1
    idx = list(b["labels"]).index(hidden("packed"))
    b["values"][:2, idx, 0] = 1
    info = combine_status(a, b, "rank")
    take = np.ones(4, dtype=bool)
    costs = list(routes({"rank": info}, [("all", take)]))
    x = next(r for r in costs if r["menu"] == "extended" and r["outcome"] == "any3")
    assert x["possible"] == 1 and x["best"] == 1 and x["only_reference"] == 1
    y = next(effects("rank", info, take, np.full((10001, 4), 0.25)))
    assert y["delta_pp"] == y["lo_pp"] == y["hi_pp"] == -25 and y["second_only"] == 1
    b["book"][0] = 99
    with pytest.raises(ValueError):
        combine_status(a, b, "rank")
