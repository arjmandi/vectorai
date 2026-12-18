import numpy as np
import pytest

from src.almond_read import batches, collect, differences, pack, replay, restored
from src.caraway_reader import MISSING, Sample
from src.cumin_read import verify_samples


class Dummy:
    def predict(self, ids, types, mask):
        return np.stack((ids, ids + 2), axis=-1).astype("f")


def fake():
    v = Sample(2, 100, 103, [101, 0, 102, 12, 16, 24, 102], 3, np.array([2, 0, 1]), 1)
    w = Sample(7, 300, 301, [101, 102, 50, 102], 2, np.array([1]), 0)
    d = np.zeros((16, 6), "i")
    for s in (v, w):
        d[s.slot] = s.begin, s.end, len(s.ids), s.prefix, s.query, 7
    ptr = np.cumsum(np.r_[0, d[:, 1] - d[:, 0]])
    a = dict(
        data=d,
        ptr=ptr,
        sizes=np.array([2, 0, 1, 1]),
        score=np.zeros((4, 2), "f"),
        null=np.zeros((16, 2), "f"),
    )
    return a, [v, w]


def test_accidental_pad():
    a, s = fake()
    sig = verify_samples(a, s)
    d = pack(a, s)
    e = replay(a, d, sig)
    group, (ids, side, vis) = next(batches(e))
    assert [v.slot for v in group] == [7, 2]
    assert vis[1, 1] and not vis[0, 4] and ids[1, 1] == ids[0, 4] == 0
    assert side.tolist() == [[0, 0, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1, 1]]
    d["pieces"][1] = 1
    with pytest.raises(ValueError):
        replay(a, d, sig)


def test_scatter_and_diffs():
    a, s = fake()
    e = replay(a, pack(a, s), verify_samples(a, s))
    b = restored(a, collect(Dummy(), a, e))
    assert b["score"].tolist() == [[12, 18], [MISSING, MISSING], [24, 26], [50, 52]]
    assert b["null"][2].tolist() == [101, 103]
    assert b["null"][1].sum() == 0
    d = differences(b, b)
    assert d == dict(endpoints=10, delta=0, peak=0, changed=0)
    c = dict(b, score=b["score"].copy())
    c["score"][0, 0] = 30
    assert differences(b, c) == dict(endpoints=10, delta=18, peak=18, changed=1)
    c["score"][1, 0] = 40
    with pytest.raises(ValueError):
        restored(b, {k: c[k].astype("e") for k in ("score", "null")})
