from dataclasses import replace

import numpy as np
import pytest

from experiments.fusion_test import parity
from src.beacon_field import PRICES
from src.chime_policy import Rule, reader
from src.fusion_grade import (
    PRIMARY,
    alternative,
    commit,
    controls,
    diagnostic,
    queue,
    reference,
)
from src.fusion_policy import Setting, labels
from tests.test_chime_policy import sample
from tests.test_fusion_policy import enrollment


def test_grade(tmp_path):
    est, view, raw, ledger = sample(tmp_path)
    jobs = labels(enrollment(est, view, raw, ledger))
    assert queue(jobs)[0] == PRIMARY and len(queue(jobs)) == len(set(queue(jobs)))
    actions, receipts, deltas = commit("test", est, view, raw, jobs)
    assert len(actions) == len(receipts) == 144 and len(deltas) == 16
    for act in actions.values():
        assert np.array_equal(act.billed, ledger.choose(act.mask)["tokens"])
    older = []
    for name, args in controls():
        ref = reference(name)
        if ref is None:
            continue
        target, _, a, b, opening, fee, h = args
        rule = Rule(
            target + "_now" + ("_paid" if opening is None else ""),
            a,
            b,
            PRICES.index(fee),
            False,
            h,
        )
        _, expected = reader(est, view, raw, rule)
        act = actions[name]
        assert np.array_equal(act.trace, expected.trace)
        older.append(
            dict(
                **{
                    k: v
                    for k, v in next(q for q in receipts if q["method"] == name).items()
                    if k != "method"
                },
                method=ref,
            )
        )
    assert parity(receipts, older) == 16
    older[0]["mask_sha"] = ""
    with pytest.raises(ValueError):
        parity(receipts, older)
    source = np.arange(8) == np.arange(len(raw))[:, None] % 8
    source[:10] = False
    detail = list(diagnostic("test", est, view, raw, source))
    assert len(detail) == 210 and all(t["miss"] == 10 for t in detail if t["target"] == "source")
    assert all(t["miss"] == 0 for t in detail if t["target"] == "winner")
    for d in detail:
        assert 0 <= d["brier"] <= 1 and d["missed"] <= d["confident"]
    a = actions[PRIMARY]
    assert np.min(a.mask) > 0


@pytest.mark.parametrize("name", ["winner", "source"])
def test_split_price(tmp_path, name):
    est, view, raw, _ = sample(tmp_path)
    k = PRICES.index(0.125)
    for opening in (-1, k):
        g = Setting(name + "_sum_" + ("paid" if opening == -1 else "single"), 8, 8, opening, k)
        decision = alternative(est, raw, view, g)
        rule = Rule(name + "_full" + ("_paid" if opening == -1 else ""), 8, 8, k)
        result = reader(est, view, raw, rule)[1]
        assert np.array_equal(decision.trace, result.trace)
        assert np.array_equal(decision.billed, result.billed)
        hidden = raw.copy()
        hidden[(decision.mask[:, None] & (1 << np.arange(8))) == 0] = np.nan
        assert np.array_equal(alternative(est, hidden, view, g).trace, result.trace)
    hard = replace(g, family=name + "_time_split", opening=len(PRICES) - 1)
    assert np.all(alternative(est, raw, view, hard).mask == 0)
