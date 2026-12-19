from types import SimpleNamespace

import numpy as np

from src.linden_bill import AUX, charges, comparisons, match_offsets
from src.pine import Layout
from src.rowan import Input


def test_overhead():
    pack = Input.make([([3001, 3002], [4000, 4001, 4002]), ([11], [25])])
    path = Layout.make(pack, np.array([[1, 0, 2], [2, 0, 0]], "i"))
    bill = charges(pack, path)
    assert bill["msg"].tolist() == [13 * AUX, 10 * AUX]
    assert bill["inactive"].tolist() == [3, 0]
    assert bill["source_visits"].tolist() == [6, 2]
    assert (bill["padded_msg"] >= bill["msg"]).all()


def test_literal():
    data = SimpleNamespace(
        passage=SimpleNamespace(
            ptr=np.array([0, 2, 5]), slots=np.array([[0, 2], [3, 4], [0, 2], [3, 4], [5, 7]])
        ),
        ask=np.array([0, 0]),
        addr=np.array([0, 1]),
    )
    answers = np.array([[0, 0, 2, 1, 1, 1], [0, 0, 2, 0, 1, 1]])
    refs = np.array([[[1, 4], [0, 4]]])
    assert match_offsets(data, answers, refs)[0].item()
    assert not match_offsets(data, answers[::-1], refs)[0].item()


def test_independent_controls():
    keys = [
        ("linden", k, "heat", f, "both")
        for k in ("flux", "none", "self", "average", "nearest", "previous")
        for f in (0.125, 0.25)
    ]
    who, pools = comparisons(keys, 0.25)
    assert who not in pools["equal"] and len(pools["equal"]) == 5
    assert len(pools["same_fit"]) == 3 and len(pools["up_to"]) == 11
