from collections import defaultdict

import numpy as np
import pytest

from src.beacon_field import buy_count, ordered
from src.crossing import DEPTH, ORDER, predetermined, summarise, verify
from src.fusion_grade import receipts
from tests.test_lantern_stage import example


def test_archive():
    y, raw, _, est, ledger = example(241, 147)
    records = []
    logs = []
    collection = defaultdict(list)
    assert len(set(ORDER)) == len(ORDER) == 44
    for name in DEPTH:
        order, k = name.split("_")
        a = predetermined(raw, ordered(y, est, order), int(k))
        assert np.array_equal(a.mask, buy_count(y, est, order, int(k)))
        assert np.array_equal(a.billed, ledger.choose(a.mask)["tokens"])
        entry, data = summarise("sample", name, ledger, a)
        collection[name].extend(data)
        records.append(entry)
        logs.append(receipts("sample", name, a, 0.0))
    assert verify(collection, records, logs, {"sample": ledger.n}, DEPTH) == 27
    logs[0]["tokens"] = 1
    with pytest.raises(ValueError):
        verify(collection, records, logs, {"sample": ledger.n}, DEPTH)
    with pytest.raises(ValueError):
        predetermined(raw, np.zeros_like(est.order), 2)
