from collections import defaultdict

import numpy as np
import pytest

from src.guten import Shelf
from src.guten_controls import arguments, common, distance, positional, postings, shortlist
from src.guten_rank import rank
from src.guten_terms import Dictionary, solve


def test_density_matches_full_gaussian_sum_and_counts_repeated_stems():
    s = Shelf.build(["sky,sky and moon", "sky ---- bee planet", "moon moon"])
    d = Dictionary.build(s)
    questions = ["moon and sky", "sky", "the", "moon moon moon"]
    a = arguments(d, questions)
    assert a[2].tolist() == [0, 2, 3, 3, 4]
    for width in (1, 4, 36, 175):
        x = positional(a, width)
        mat = np.subtract.outer(np.arange(s.n), np.arange(s.n))
        kernel = np.exp(-(mat * mat) / (2 * width**2))
        density = kernel @ np.diff(d.counts)
        for j, q in enumerate(questions):
            score = np.zeros(s.n)
            for loc in postings(d, q):
                prior = len(loc) / d.counts[-1]
                score += np.log((kernel[:, loc].sum(1) + 1000 * prior) / (density + 1000))
            np.testing.assert_allclose(x[j], np.maximum.reduceat(score, s.left), atol=1e-12, rtol=0)


def test_native_rejects_unpaired_or_malformed_inputs():
    shelf = Shelf.build(["red green red", "blue"])
    d = Dictionary.build(shelf)
    a = arguments(d, ["red blue"])
    for k in (0, 1, 2, 3, 4):
        b = [v.copy() for v in a]
        b[k][-1] = -1
        with pytest.raises(ValueError):
            positional(b, 36)
    with pytest.raises(ValueError):
        positional(a, 0)


def test_closed_form_equals_dense_search_even_at_ties():
    rng = np.random.default_rng(128387)
    vocab = ["new", "green", "leaf", "apple", "sky", "sky", "bird", "kite", "sky", "sky", "and"]
    chunks = [" ".join(rng.choice(vocab, int(n))) for n in rng.integers(10, 300, 11)]
    d = Dictionary.build(Shelf.build(chunks))
    for q in ["sky", "green and green", "and", "sky bird kite apple", "missing"]:
        values, locations, _ = solve(d.inputs(q), 1)
        full, peak, add, locus = distance(d, q)
        np.testing.assert_allclose(values, [full, add], atol=1e-13, rtol=0)
        np.testing.assert_array_equal(locations, [peak, locus])


def test_no_field_control_chooses_without_access_to_old_ranks():
    s = Shelf.build([" ".join(["kite", "and", "bird"] * 21)] * 45)
    rng = np.random.default_rng(57)
    t = defaultdict(lambda: rng.random((2, len(s.left))))
    vectors = {
        k: rng.normal(size=(size, 10)) for k, size in dict(question=2, passage=45, child=45).items()
    }
    base = common(s, t["bm25"], t["small"], vectors)
    full = rank(s, t, vectors)
    planned = shortlist(s, base, t["word"])
    blank = shortlist(s, base)
    np.testing.assert_array_equal(planned["full"], full.whole)
    np.testing.assert_array_equal(planned["ids"], full.shortlist)
    np.testing.assert_array_equal(blank["fusion"], full.scores["without"])
    t["word"] *= -1
    assert (shortlist(s, base, t["word"])["ids"] != planned["ids"]).any()
    np.testing.assert_array_equal(shortlist(s, base)["ids"], blank["ids"])
