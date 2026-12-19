from itertools import product

import numpy as np
import pytest

from experiments.guten_control_grade import ARMS, TAGS, contrasts, time_summary
from experiments.guten_control_read import DIRECT, NAMES, arrays


def test_prior_comparison_never_borrows_a_fresh_neural_reply():
    rng = np.random.default_rng(328)
    assert [a + "__" + k for a in ARMS for k in TAGS] == NAMES
    probs = rng.normal(size=(5, 30, 80))
    choices = np.argsort(probs, axis=2)[:, :, ::-1]
    plans = dict(fusion=probs, parent=choices[:, :, :32], full=choices[:, :, :20])
    obs = [{k: rng.normal(size=(30, 20 if k == "whole" else 32)) for k in DIRECT} for _ in ARMS]
    before, _ = arrays(plans, obs)
    for k in DIRECT:
        obs[1][k] = -obs[1][k]
    after, _ = arrays(plans, obs)
    assert not np.array_equal(
        after[:, NAMES.index("four__all")], before[:, NAMES.index("four__all")]
    )
    for j, name in enumerate(NAMES):
        if not name.startswith("four") or name.endswith(("__prior_only", "__initial")):
            np.testing.assert_array_equal(before[:, j], after[:, j])


def test_controls_keep_diagnostic_out_of_total_comparison():
    direct = [row for row in contrasts() if row[1] == "direct_rerankers"]
    assert len(direct) == 1
    assert all(
        not x.endswith("prior_only") and not x.startswith(("additive", "original"))
        for x in direct[0][2]
    )


def test_each_call_is_charged_once_for_one_of_four_families():
    log = [
        dict(
            arm=k,
            book=i,
            kind=kind,
            pairs=600 if kind == "whole" else 960,
            seconds=1,
            calls=960,
            tokens=1234,
            padded=1234,
            batches=100,
            split=0,
        )
        for i, k, kind in product(range(100), ARMS, ("whole", "reader", "modern", "cross"))
    ]
    assert all(r["pairs"] == 348000 for r in time_summary(log) if r["kind"] == "combined")
    with pytest.raises(ValueError):
        time_summary(log[:-1])
