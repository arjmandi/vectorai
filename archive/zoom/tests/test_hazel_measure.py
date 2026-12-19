from types import SimpleNamespace

import numpy as np
import pytest

from src.hazel import END, targets
from src.hazel_flow import make
from src.hazel_measure import Reply, choose, compress, identical, openings, recheck, unpack


class Letters:
    def encode(self, text, **kw):
        return SimpleNamespace(
            ids=[ord(v) for v in text], offsets=[(i, i + 1) for i in range(len(text))]
        )

    def decode(self, seq, **kw):
        return "".join(map(chr, seq))


def prepared(body="Near the door Near now"):
    t = Letters()
    pieces = [(0, 7, 7 + len(body.split()), 0, body)]
    row = [[7, 8], pieces, targets(t, pieces).tolist()]
    ids, _, z, tree = make(row)
    probs = np.zeros(len(tree.tokens) - 1, "f")
    for node in tree.edges:
        if node:
            probs[np.asarray(list(node.values())) - 1] = np.log(0.8 / len(node))
    picked, w, norm = openings(t, pieces, z, tree, probs)
    ends = np.full((sum(len(v.bounds) for v in picked), 2), -3.0, "f")
    return t, row, Reply.make(ids, tree, probs, w, norm, picked, ends)


def test_separated_replies_remain_tied_to_their_offsets():
    seq = [prepared(), prepared("Easy to see it there here")]
    key = "b" * 64
    z = compress(key, [v[-1] for v in seq])
    restored = unpack(z, key, len(seq))
    assert 0 <= choose(key) < 30
    for (t, row, r), s in zip(seq, restored, strict=True):
        assert r.summary["terminal"] == 4 and r.summary["missed"] == 0
        assert r.summary == recheck(t, row, s).summary
        identical(r.values, s)
        assert s["cuts"][-1, 3] == END
    with pytest.raises(ValueError):
        unpack(z, "a" * 64, len(seq))
    z["cuts_ptr"][1] += 1
    with pytest.raises(ValueError):
        recheck(*seq[0][:2], unpack(z, key, 2)[0])


def test_reject_modified_stop_and_start():
    t, row, r = prepared()
    changed = {k: x.copy() for k, x in r.values.items()}
    changed["ends"][-1, 0] = -3.25
    with pytest.raises(ValueError):
        recheck(t, row, changed)
    changed["ends"][-1, 0] = -3
    changed["nominated"][0, 0] += 1
    with pytest.raises(ValueError):
        recheck(t, row, changed)
