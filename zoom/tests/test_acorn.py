import numpy as np
import pytest

from src.acorn import Basis, analyze, support
from src.walnut import matrices, rank_mod


def flat(text):
    return [s for s in text.lower().replace("!", "").split() if s not in ("a", "an", "the")]


def raw(seq):
    text = " ".join(seq)
    p = np.r_[0, np.cumsum([len(x) + 1 for x in seq])]
    return text, np.column_stack([p[:-1], p[1:] - 1])


@pytest.mark.parametrize("seed", range(51))
def test_distinct_hypotheses(seed):
    rng = np.random.default_rng(seed)
    seq = list(
        rng.choice(
            ["red", "red", "pear", "green", "blue", "the", "a", "blue!", "apple"],
            rng.integers(6, 23),
        )
    )
    text, p = raw(seq)
    sizes = (1, 3, 5, 8)
    rows = analyze(text, p, flat, True, sizes)
    for r in rows:
        possible = []
        for i in range(len(p)):
            for j in range(i, min(i + r["width"], len(p))):
                words = flat(text[p[i, 0] : p[j, 1]])
                if words:
                    possible.append(tuple(words))
        cand = set(tuple(sorted(s)) for s in possible)
        assert (
            r["nonempty"] == len(possible)
            and r["ordered"] == len(set(possible))
            and r["bags"] == len(cand)
        )
        if not cand:
            assert r["rank"] == 0
            continue
        abc = sorted(set(w for a in cand for w in a))
        y = np.array([[a.count(k) for k in abc] for a in cand])
        d, f, j = matrices(y)
        assert r["rank"] == rank_mod(f, 1000003)
        assert r["bags"] == rank_mod(j, 1000003)
        assert d > 0


def test_repetition():
    x, y, z = analyze(*raw(["the", "a", "A", "the", "!"]), flat, True, (1, 4, 8))
    assert x["raw"] == 5 and y["raw"] == 14 and z["raw"] == 15
    assert x["nonempty"] == y["nonempty"] == z["nonempty"] == 0
    assert len(support(["a", "a", "b"])) == 3
    assert support(["a", "b", "a"]) == support(["b", "a", "a"])


def test_wrong_bounds():
    with pytest.raises(ValueError):
        analyze("red", np.array([[0, 5]]), flat)
    with pytest.raises(ValueError):
        analyze("red", np.array([[0, 3]]), flat, caps=(4, 1))


@pytest.mark.parametrize("seed", range(23))
def test_integer_elimination(seed):
    rng = np.random.default_rng(seed)
    a = Basis()
    w = int(rng.integers(2, 20))
    rows = [support(rng.integers(0, 8, size=w).tolist()) for j in range(120)]
    for k in rows:
        a.add(k)
    a.verify(rows)
    assert a.bits >= 1
