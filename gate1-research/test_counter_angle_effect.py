"""An edit is preserved only if both versions are correct for the same site."""

import numpy as np
import pytest
from counter_angle_effect import ARMS, estimates, kind, totals


def observations():
    rows = []
    totals = []
    for reader in ARMS:
        for side in ("before", "after"):
            totals.append(
                dict(
                    i=0,
                    writer="field",
                    reader=reader,
                    positions=12,
                    side=side,
                    edit_signs=7,
                    right=9,
                )
            )
            for j in (0, 1):
                rows.append(
                    dict(
                        i=0,
                        writer="field",
                        reader=reader,
                        side=side,
                        site=j,
                        target=int(j == 1),
                        available=1,
                        compatible=1,
                        signs=5 - 3 * j,
                        alternatives=1 + j,
                        required="1",
                        read="1",
                        profile="active",
                        shift=384,
                        soft=0,
                        correct=int(
                            (j == 1 if reader == "prior" else (side == "before") == bool(j))
                        ),
                    )
                )
    return rows, totals


def test_paired_site_counts():
    xs, ys = observations()
    table, s = totals(xs, ys, "field")
    assert table["unique"] == dict(n=2, field=1, prior=0, both=0)
    assert table["ambiguous"] == dict(n=2, field=1, prior=2, both=1)
    result = estimates(np.ones((1, 1)), s)
    assert result["edited_signs"] == 3.5
    assert result["unique_match"] == 50 and result["field_words"] == 75
    assert result["prior_edited"] == 50 and result["field_edited"] == 0
    assert result["prior_targets"] == 100 and result["field_targets"] == 0
    xs[0]["signs"] = 4
    with pytest.raises(ValueError):
        totals(xs, ys, "field")


def test_wrong_unique_is_counted_separately():
    xs, _ = observations()
    assert kind(dict(xs[0], compatible=0)) == "contradicted"
    assert kind(dict(xs[0], available=0, compatible=0)) == "absent"
    assert kind(dict(xs[1], signs=0)) == "unmeasured"
