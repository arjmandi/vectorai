from dataclasses import replace

import numpy as np
import pytest

from src.chime_grade import commit, contrast, inspect, queue
from src.chime_policy import PRIMARY, configurations
from tests.test_chime_policy import enrollment, sample


def test_grade(tmp_path):
    est, view, raw, ledger = sample(tmp_path)
    rules = configurations(enrollment(est, view, raw, ledger))
    assert queue(rules)[0] == PRIMARY and len(queue(rules)) == len(set(queue(rules)))
    actions, receipts, deltas = commit("demo", est, view, raw, rules)
    assert len(actions) == len(receipts) == 164 and len(deltas) >= 48
    for r in actions.values():
        if r.bill is not None:
            assert np.array_equal(ledger.choose(r.mask)["tokens"], r.bill)
    source = np.arange(8) == np.arange(len(raw))[:, None] % 8
    details = list(inspect("demo", view, est, raw, source))
    assert len(details) == 8
    item = actions[PRIMARY]
    with pytest.raises(ValueError):
        contrast("demo", "left", "right", item, replace(item, value=item.value + 1))
