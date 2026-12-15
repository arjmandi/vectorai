import numpy as np
import pytest

from src.clause_data import Answers, Book
from src.clause_metric import evaluate
from src.clause_sampling import estimate


def mini(ids, ptr, truth, tag, guess, score):
    take = np.concatenate([np.arange(ptr[i], ptr[i + 1]) for i in ids])
    book = Book(
        "example", tuple(range(3)), (), tuple(ids), (), (), np.r_[0, np.diff(ptr)[ids].cumsum()]
    )
    return book, Answers(tag[ids], truth[take]), score[take], guess[ids]


@pytest.mark.parametrize("seed", range(47))
def test_ties_and_repeats(seed):
    g = np.random.default_rng(seed)
    n = 7
    ptr = np.r_[0, g.integers(1, 17, n).cumsum()]
    truth = g.uniform(size=(ptr[-1], 3)) < 0.15
    truth[ptr[:-1], 0] = True
    tag = g.integers(1, 3, (n, 3)) * np.logical_or.reduceat(truth, ptr[:-1], axis=0)
    guess = g.integers(0, 3, size=tag.shape)
    score = g.integers(-2, 3, size=truth.shape)
    spec = (ptr, truth, tag, guess, score)
    ids = [g.integers(0, n, g.integers(1, 11)) for _ in range(8)]
    draw = np.stack([np.bincount(j, minlength=n) for j in ids])
    result = estimate(*mini(np.arange(n), *spec), draw)
    for j, selected in enumerate(ids):
        direct = evaluate(*mini(selected, *spec))
        for k, v in result.items():
            assert v[j] == pytest.approx(direct[k], nan_ok=True)
    with pytest.raises(ValueError):
        estimate(*mini(np.arange(n), *spec), -draw)
