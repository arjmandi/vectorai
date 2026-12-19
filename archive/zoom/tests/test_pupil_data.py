import numpy as np
import pytest

from src.enumeration import Example, Request, arrange, pack
from src.pupil_data import Memory, outputs, package, weights


def cases():
    rows = []
    items = []
    for n in (1, 2, 6, 9, 21):
        q = Request(("who",), tuple("word" for _ in range(n)))
        rows.append(Example(str(n), q, ()))
        items.append(arrange([4, 5], [[3, 4, 5] if i % 3 == 0 else [5] for i in range(n)], 16, 4))
    return rows, items


def test_segments():
    _, items = cases()
    x, visible, a, b, owner, avg, valid, y, c, segment = package(items)
    ids, shape, loc, mask = pack(items)
    t = ids.shape[1]
    assert np.array_equal(x[:, :t], ids) and not x[:, t:].any()
    assert np.array_equal(visible[:, :t], shape != 0)
    assert np.array_equal(segment[:, :t], shape > 1)
    assert not valid[:, 21:].any() and np.array_equal(valid, mask)
    assert np.array_equal(owner, loc[0])
    assert np.array_equal(a - x.shape[1] * owner, loc[1])
    assert np.array_equal(b - x.shape[1] * owner, loc[2])
    assert np.allclose(avg.sum(1), 1) and not y.any() and not c.any()


def test_memory(tmp_path):
    examples, items = cases()
    ptr = np.cumsum([0, *[len(x.owner) for x in items]])
    rng = np.random.default_rng(625)
    obj = Memory.from_scores(ptr, rng.normal(size=(ptr[-1], 2)), rng.normal(size=(len(items), 4)))
    path = tmp_path / "store.npz"
    obj.write(path, examples, "m")
    check = Memory.load(path, examples, "m")
    g = [3, 0, 2]
    v = package([items[j] for j in g])[6]
    u, p, h = check.select(g, v)
    assert not u[~v].any()
    for i, j in enumerate(g):
        assert np.array_equal(obj.means[ptr[j] : ptr[j + 1]], u[i, v[i]])
        assert np.array_equal(p[i], obj.prior[j])
        assert np.array_equal(h[i], obj.entropy[j])
    with pytest.raises(ValueError):
        Memory.load(path, examples, "other")
    with pytest.raises(ValueError):
        Memory.load(path, examples[::-1], "m")
    with pytest.raises(ValueError):
        check.select(g, v[:, 1:])


def test_artifacts():
    with pytest.raises(ValueError):
        weights("other", 1)
    with pytest.raises(ValueError):
        outputs("train", "hard", 1)
    with pytest.raises(ValueError):
        weights("guard", 5)
    assert weights("guard", 2) != weights("posterior", 2)
