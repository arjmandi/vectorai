import numpy as np

from src import mimosa_reader as reader
from src.mimosa import Batch, fuse
from src.mimosa_teach import WIDTH, P


def sample():
    index = np.tile(np.arange(5), (30, 1))
    v, _ = fuse([114], np.array([115, 116, 117]))
    meta = np.array([[i, 1, 3, 1, 3, 3, 0, 0] for i in range(150)])
    return Batch(
        index,
        meta,
        np.arange(151) * len(v),
        np.arange(151) * 2,
        np.tile(v, 150),
        np.tile([[3, 4], [5, 5]], (150, 1)),
    ).verify()


def test_gather_and_memory_order():
    d = sample()
    at, rows, u, v = reader.gather(d, np.array([147, 1]))
    assert at.tolist() == [294, 295, 2, 3] and rows.tolist() == [0, 0, 1, 1]
    assert u.tolist() == [3, 5, 3, 5] and v.tolist() == [4, 5, 4, 5]


def test_projection_and_sufficient_statistics(monkeypatch):
    d = sample()
    rng = np.random.default_rng(8149)
    h = rng.normal(size=(3, 300, WIDTH)).astype("f")
    logits = rng.normal(size=(300, 2)).astype("f")

    def fake(net, ids, types, index):
        assert len(ids) == len(types)
        return h[:, index[0]], logits[index[0]]

    monkeypatch.setattr(reader, "forward", fake)
    y = rng.uniform(size=(300, 2 * P))
    moments, bill = reader.accumulate(None, d, y)
    assert bill["words"] == 300 and bill["active"] == len(d.ids)
    a = np.concatenate([h, np.ones((3, 300, 1))], axis=2)
    assert np.allclose(moments["moment"], a.transpose(0, 2, 1) @ a)
    assert np.allclose(moments["cross"], a.transpose(0, 2, 1) @ y)
    beta = rng.normal(size=(3, WIDTH + 1, 2 * P))
    z, r = reader.project(None, d, beta)
    assert np.array_equal(z[:, :-2], (a @ beta).transpose(1, 0, 2).reshape(300, -1).astype("e"))
    assert np.array_equal(z[:, -2:], logits.astype("e"))
    assert r["active"] == len(d.ids) and r["projection_rounding"] > 0
