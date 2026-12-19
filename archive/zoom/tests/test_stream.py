import numpy as np
import pytest
from scipy import sparse

from src.stream import RULES, SCAN, identical, index, select, summarize
from src.water_live import ERROR, apportion, make_index


@pytest.mark.parametrize("q", [1, 2, 3, 7, 8, 13, 16, 24, 31, 32, 63, 94, 256])
@pytest.mark.parametrize("size", [1, 9, 87, 111])
def test_fast(q, size):
    rng = np.random.default_rng(q + size)
    n = 56
    count = rng.integers(0, 20, size=(size, n))
    count[:, 0] += 1
    h = sparse.csr_matrix(count)
    old = make_index(h)
    fast = index(h)
    K = np.exp2(rng.uniform(-48, 48, (q, n)))
    w = apportion(1 + rng.uniform(0, 100, q))
    a = rng.uniform(-63, 63, size)
    b = rng.uniform(0, 1, size)
    if size > 2:
        a[:2] = 64
        b[:2] = 0
    args = (K, w, a, b)
    scores = old.all(*args)
    assert old.bytes() == fast.bytes()
    for k in set((1, min(8, size), size)):
        full = old.search(*args, k, -1, False)
        for key, m in RULES.items():
            ans = fast.answer(*args, k, m, True)
            identical(full, ans)
            assert ans["opened"] == len(ans["visits"]) == len(set(ans["visits"]))
            if key in SCAN:
                assert ans["opened"] == size and ans["pairs"] == q * h.nnz
            else:
                assert (scores <= ans["bounds"]).all()
                skip = np.ones(size, bool)
                skip[ans["visits"]] = False
                assert (ans["bounds"][skip] < full["values"][-1] - 2 * ERROR).all()
            assert ans["set"] <= full["set"] and ans["order"] <= full["order"]
        with pytest.raises(ValueError):
            fast.answer(*args, k, 9, True)


def test_select():
    table = [
        dict(input=u, method=m, seconds=s, groups=4, pairs=2, opened=1, set_cert=1, order_cert=1)
        for u in ("static", "context")
        for m, s in (("mean", 1), ("post1", 1), ("term", 3), ("paragraph", 4))
    ]
    result = summarize(table, ["mean", "post1", "term", "paragraph"])
    assert [r["method"] for r in select(result)] == ["term", "mean"]
    assert sum(r["n"] for r in result) == 16
    with pytest.raises(ValueError):
        summarize(table, ["mean", "term"])
