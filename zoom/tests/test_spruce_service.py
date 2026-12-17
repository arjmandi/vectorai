from dataclasses import replace

import numpy as np
import pytest

from experiments.spruce_host import POLICY, Replay, examine, match
from src.grove import SOURCE
from src.guten import Shelf
from src.guten_service import Index
from src.guten_session import blank
from src.guten_terms import Dictionary
from src.punct import Packed
from src.sparse_budget import INDEX
from src.sparse_model import TreeSet
from src.spruce_service import serve


class Mock(TreeSet):
    def __init__(self):
        self.mode = SOURCE

    def predict(self, s, t, names, x):
        if t == "extent":
            return -np.abs(x[..., names.index("length")].astype("d") - 24) / 12
        return -x[..., names.index("candidate")].astype("d") * 0.52 + (0.25 if s == "read" else 0)


def example():
    s = Shelf.build(["At the door, tea is a most welcome sight. " * 13 for _ in range(32)])
    q = ["When did they stop for tea?", "At the door?", "Elsewhere, what weather?"]
    rng = np.random.default_rng(42)
    idx = Index(
        s,
        (Packed.build(s), Dictionary.build(s)),
        dict(
            passage=rng.normal(size=(len(s.chunks), 384)).astype("f2"),
            child=rng.normal(size=(len(s.lo), 384)).astype("f2"),
        ),
    )
    x = rng.normal(size=(len(q), 384)).astype("f2")
    plan = idx.initial(q, x)
    data = {k: v for k, v in plan.items() if k != "fusion"} | blank(plan)
    data["reader_work"] = np.broadcast_to([19, 1], (len(q), 32, 2))
    source = Replay(data, x, dict(question_pieces=24, question_padded=48))
    return q, idx, source


@pytest.mark.parametrize("policy", [POLICY, INDEX["fixed0"], INDEX["fixed3"], INDEX["next_1_8_6"]])
def test_replay(policy):
    q, idx, source = example()
    y, z = [serve(policy, source, Mock(), idx, q, fast) for fast in (False, True)]
    result = examine(y, z, source, None)
    assert result["initial"] == len(q) * 32
    assert result["read"] == z.stats["pairs"]
    assert bool(result["reply_rows"]) == (policy.maximum > 0)
    assert (
        result["predictions"]
        == 2 * (result["initial"] + result["read"]) + result["reply_rows"] + result["syntax_rows"]
    )
    z.inputs["starts"][0, 0] += 1
    with pytest.raises(ValueError):
        match(y, z)


def test_wrong_ids():
    q, idx, source = example()
    bad = replace(source, data=source.data | {"ids": source.data["ids"] + 1})
    with pytest.raises(ValueError):
        serve(POLICY, bad, Mock(), idx, q, True)
