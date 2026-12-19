import numpy as np
import pytest

from src.almond import SETS, admit, key, prefix
from src.almond_inputs import arrays, audit
from src.almond_labels import count, labels
from src.caraway_reader import Sample


def test_admission():
    class Tokenizer:
        def encode(self, q, add_special_tokens):
            return type("Encoded", (), dict(ids=[112]))()

    z = type("Reader", (), dict(t=Tokenizer()))()
    s = dict(title="Bright garden", question="Which tree?", tokens=[None, "A ", "Bee!", "c" * 200])
    assert prefix(s) == "abee" + "c" * 156
    pool = {k: set() for k in SETS}
    seen = set()
    for f, k in (
        ("title", "brightgarden"),
        ("question", "whichtree"),
        ("prefix", prefix(s)),
        ("mrqa", "whichtree"),
        ("reserved", "whichtree"),
    ):
        pool[f].add(key(k))
        assert admit(s, z, pool, seen)[0] == f
        pool[f].clear()
    assert not seen
    assert admit(s, z, pool, seen)[0] == "admitted"
    assert admit(s, z, pool, seen)[0] == "duplicate"


def fake():
    v = Sample(0, 0, 3, [101, 111, 102, 12, 13, 14, 15, 102], 3, np.array([1, 2, 1]), 1)
    w = Sample(2, 2, 4, [101, 111, 102, 15, 16, 102], 3, np.array([1, 1]), 1)
    chosen = np.r_[1, 2, 0, np.full(13, -1)]
    x = arrays(
        [
            (key("q"), key("t"), False, False, chosen, np.zeros((16, 3)), 2),
            (key("p"), key("t"), False, True, np.full(16, -1), np.zeros((16, 3)), 0),
        ],
        [v, w],
    )
    audit(x)
    return x


def annotation(ident, spans, idx=0, polar=-1):
    cs = [[0, 6, 1], [0, 4, 0], [1, 1, 0]]
    start, end = cs[idx][:2] if idx >= 0 else (-1, -1)
    labels = dict(
        id=["z"],
        long_answer=[dict(candidate_index=idx, start_token=start, end_token=end)],
        yes_no_answer=[polar],
        short_answers=[dict(start_token=[a for a, _ in spans], end_token=[b for _, b in spans])],
    )
    return ident, cs, [0, 2, 3, 5], dict(id=ident, annotations=labels)


def test_targets_keep_partial_and_unavailable():
    x = fake()
    y = labels(x, [annotation("q", [(2, 3), (3, 4)]), annotation("p", [], idx=-1)])
    assert y["span"].tolist() == [[0, 0, 4, 5], [0, 1, 6, 6], [1, 1, 3, 3]]
    assert y["flag"].tolist() == [[0, 2, 1], [1, 1, 0]]
    a, b = count(x, y)
    assert a["complete1"] == a["source4"] == a["empty"] == a["multi"] == 1
    assert a["joint4"] == a["source1"] == b["n"] == 0 and a["shared"] == 1
    y = labels(x, [annotation("q", [], polar=0), annotation("p", [(0, 1)])])
    v = count(x, y)[0]
    assert v["polar"] == v["single"] == 1 and v["complete16"] == 0


def test_corrupt_inputs_detected():
    x = fake()
    x["length"][0] += 1
    with pytest.raises(ValueError):
        audit(x)
