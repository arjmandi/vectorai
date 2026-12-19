from types import SimpleNamespace

import numpy as np
import pytest

from src.guten import Shelf
from src.guten_features import feature_rows
from src.guten_service import Index
from src.guten_session import blank
from src.guten_terms import Dictionary
from src.pool import METHODS, WRITERS, memory
from src.pool_rank import LISTS, combine, lexical, panels


def fixture(seed):
    rng = np.random.default_rng(seed)
    shelf = Shelf.build(
        ["Blue " + "small word " * j + ("water" if j % 2 else "book") for j in range(1, 48)]
    )
    questions = ["sea cat", "blue book", "small word", "water blue"]

    def x(n):
        return rng.normal(size=(n, 384)).astype("f2")

    books = {
        k: dict(
            passage=x(len(shelf.chunks)),
            lift=x(len(shelf.chunks)),
            child=x(len(shelf.left)),
            late=x(len(shelf.left)),
            question=x(len(questions)),
        )
        for k in WRITERS
    }
    d = Dictionary.build(shelf)
    terms = lexical(shelf, d, questions)
    plans, ranks = panels(shelf, terms, books)
    return SimpleNamespace(**locals())


@pytest.mark.parametrize("seed", range(6))
def test_direct_comparison(seed):
    f = fixture(seed)
    q, i, address = combine(f.plans)
    assert f.ranks.shape == (4, 24, 20)
    for j, k in enumerate(METHODS):
        a, b = k.split("_")
        vec = memory(f.books[a], b)
        x = Index(f.shelf, (None, f.d), vec).initial(f.questions, f.books[a]["question"])
        for name, expected in f.plans[k].items():
            np.testing.assert_array_equal(x[name], expected)
        assert np.array_equal(f.ranks[:, LISTS.index(k)], x["full"])
        assert np.array_equal(i[address[:, j]], x["ids"])
        assert (q[address[:, j]] == np.arange(4)[:, None]).all()
        assert feature_rows(x, "initial").x.shape[:2] == (4, 32)
        assert feature_rows(x | blank(x), "read").x.shape[:2] == (4, 32)
    assert len(set(zip(q, i, strict=True))) == len(q)


def test_ties_and_duplicates():
    f = fixture(4)
    for v in f.books.values():
        for x in v.values():
            x.fill(1)
    plans, ranks = panels(f.shelf, f.terms, f.books)
    q, _, _ = combine(plans)
    assert len(q) == 32 * 4
    np.testing.assert_array_equal(ranks[:, 0], np.tile(np.arange(20), (4, 1)))
    plans[METHODS[0]]["ids"][1, 2] = plans[METHODS[0]]["ids"][1, 3]
    with pytest.raises(ValueError):
        combine(plans)


def test_single_question_survives():
    f = fixture(33)
    for i, question in enumerate(f.questions):
        small = {k: v | dict(question=v["question"][i : i + 1]) for k, v in f.books.items()}
        terms = lexical(f.shelf, f.d, [question])
        plans, ranks = panels(f.shelf, terms, small)
        np.testing.assert_array_equal(ranks[0], f.ranks[i])
        for k in f.plans:
            np.testing.assert_array_equal(plans[k]["ids"][0], f.plans[k]["ids"][i])
