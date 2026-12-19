import numpy as np
import pytest

from src.last import RULES
from src.last_service import PLAIN, READERS, TARGETS, Book, resources, schedule, stages


def test_order():
    n = 21
    trace = list(schedule(n, 33))
    assert len(READERS) == 20 and len(trace) == 2 * n * len(READERS)
    p = len(trace) // 2
    assert len({(i, a) for t, i, j, a in trace[:p]}) == p
    for (t, i, j, a), (s, k, rev, b) in zip(trace[:p], trace[p:][::-1], strict=True):
        assert (i, a) == (k, b) and t == 0 and s == 1 and j + rev == len(READERS) - 1
    assert all(set(resources(a)) <= set(PLAIN) for a in READERS)
    with pytest.raises(ValueError):
        resources("missing")


def test_cost():
    e = ["load", "word_groups", "teacher_gradients"]
    e += [
        f"{key}_{name}"
        for key in ("design", "support", "write", "verify")
        for name in ("word", "offset", "rate12")
    ]
    r = stages(1, dict(codes=1, original=10), [dict(event=x, seconds=1, book=1) for x in e])
    assert r["bm"] == 0 and r["original"] == r["lex128"] == 10
    assert r["word"] == r["offset"] == r["fine"] == r["reference_live"] == 18
    assert r["rate12_live"] == 22


class Mock:
    def __init__(self, x):
        self.x = x
        self.read_count = 0

    def full(self, q, step=None):
        self.read_count += len(self.x)
        return self.x

    def single(self, s):
        return self.full(s)

    def prepare(self, q):
        return self

    def read(self, ids):
        self.read_count += len(ids)
        return self.x[ids]


@pytest.mark.parametrize("arm", READERS)
def test_complete(arm):
    n = 83
    rng = np.random.default_rng(413)
    out = rng.random(n)
    out[0:10] = 2
    out[1] = 3
    memories = {tag: Mock(out.copy()) for tag in PLAIN}
    calls = []

    def encoder(s):
        calls.append(s)
        return np.ones((32, 96), "f")

    app = Book(
        encoder,
        [str(i) + " ⏳" for i in range(n)],
        memories,
        {r: {(0.05, rule): 1.6 for rule in RULES} for r in TARGETS},
        128,
    )
    result = app.serve("input", arm)
    result.confirm(app.docs)
    assert result.ids == (1, 0, 2, 3, 4, 5, 6, 7)
    assert abs(sum(result.times.values()) - 2 * result.times["seconds"]) < 1e-12
    assert calls == (["input"] if arm != "bm" else [])
    names = resources(arm)
    for k, data in memories.items():
        assert data.read_count == (n if k == names[0] else (result.depth if k in names else 0))
    with pytest.raises(ValueError):
        result.confirm(["bad"] * n)
