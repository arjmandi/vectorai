import numpy as np
import pytest

from src.cashew_audit import inspect
from src.pansy import PRODUCT


def test_rebuild_ledger_and_reject_unpaid_reply_wrong_source_or_overstatement():
    pages = [" one ", " two ", " three ", " four ", " five ", " six ", " seven ", " eight "]
    z = dict(
        ids=np.array([np.arange(8), np.arange(8)]),
        tags=np.array([[0, 1, 4, 0, 0, 0], [1, 1, 4, 1, 11, 1]]),
        p=np.full((2, 8), 0.05),
        leader=np.array([0, 0]),
        endpoints=np.array([[0, 5], [0, 5]]),
        credit=np.zeros((2, 8)),
        cost=np.full((2, 8), 11),
        raw=np.zeros((2, 8, 7)),
        posterior=np.zeros((2, 8)),
        peak=np.zeros((2, 8)),
        paid_nonempty=np.zeros((2, 8), bool),
        sizes=np.array([1]),
        asked=np.array([1]),
        ranked=np.array([1]),
        order=np.full((2, 8), -1),
        depth=np.array([0, 1]),
        price=np.zeros((2, 8)),
        choices=np.zeros((2, 10, 8)),
        chosen=np.array([8, 1]),
        nonempty=np.ones(2, bool),
    )
    z["order"][1, 0] = 1
    z["price"][1, 0] = 0.5
    z["credit"][1, 1] = 1.0
    z["posterior"][1, 1] = z["peak"][1, 1] = 0.9
    z["raw"][1, 1] = 1, 4, 1, 2, 3, 1, 11
    z["paid_nonempty"][1, 1] = True
    z["choices"][:, PRODUCT, 1] = 1

    def audit(row, budget=1):
        return inspect(row, pages, ["first?", "second?"], str.split, budget)

    assert audit(z)["paid_pieces"] == 11
    with pytest.raises(ValueError):
        audit(z, 0)
    for name, key, v in (
        ("chosen", 0, 3),
        ("ranked", 0, 3),
        ("credit", (0, 1), 2.0),
        ("raw", (0, 0, 0), 1),
        ("tags", (0, 0), 3),
        ("tags", (1, 1), 2),
        ("tags", (1, 4), 13),
        ("price", (1, 1), 1.0),
        ("nonempty", 0, False),
    ):
        q = {k: t.copy() for k, t in z.items()}
        q[name][key] = v
        with pytest.raises(ValueError):
            audit(q)
