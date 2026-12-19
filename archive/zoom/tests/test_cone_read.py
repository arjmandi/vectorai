from types import SimpleNamespace

import numpy as np

from experiments import cone_read as read
from src.bend import DIM, ORDER, PIECES, RANK
from src.orient_compare import raw_scores


def test_tags(monkeypatch, tmp_path):
    rng = np.random.default_rng(42)
    monkeypatch.setattr(read, "HOME", tmp_path)
    n, m = 4, 12
    b = np.stack([np.linalg.qr(rng.normal(size=(DIM, RANK)))[0].T for _ in range(n)]).astype("f")
    q = np.zeros((n, PIECES, ORDER, RANK + 1))
    q[..., 0] = 1.0
    q[..., -1] = 1e-6
    curve = (b, q)
    unit = np.zeros((n, 11, DIM), "f")
    unit[:, 0] = b[:, 0]
    chapters = [
        SimpleNamespace(full=lambda x, r=u: np.broadcast_to(r, (len(x), DIM))) for u in b[:, 0]
    ]
    lib, notes = read.build_all("val", "1", curve, {"k2p6": (2, 6)})
    assert len(notes) == 1 and lib["k2p6"].size == notes[0]["bytes"]
    keys = [(i % n, i // n) for i in range(m)]
    t = rng.random(m) * 4.0
    z = rng.normal(size=(m, DIM))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    truth = raw_scores(chapters, t, z)
    timings = read.measure("val", "1", n, t, z, read.suite(curve, unit, lib), repeat=2)
    assert len(timings) == 4 * 2 * 2 and all(r["seconds"] > 0 for r in timings)
    rows = read.describe("val", "1", curve, unit, lib, t, z, keys, truth)
    assert len(rows) == m * 4 and all(r["agree"] for r in rows)
    checks = read.probes(
        "1", chapters, curve, unit, lib, keys, z, [(keys[0], 0.25, int(truth[0].argmax()))]
    )
    assert len(checks) == 8 and all(
        x["wrong"] == 0 and x["queries"] == x["matched"] for x in checks
    )
    assert sum(x["refined"] for x in checks) == 0
