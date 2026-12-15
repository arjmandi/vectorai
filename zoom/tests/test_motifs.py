"""Training evidence must be absent from every retrieval input."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scipy.special import expit

from src.motifs import Material, clue_inputs, interleave, ranks, summary, truth


@pytest.mark.parametrize("seed", range(12))
def test_dictionary_request_has_no_reference_or_batch_dependency(seed):
    rng = np.random.default_rng(seed)
    docs = [
        f"Tom climbs a tree beside Casey {i}. "
        + ("Sam catches Tom. " if i % 2 else "A river. ")
        + ("There is music." if i < 9 else "Outside boats.")
        for i in range(24)
    ]
    book = Material.from_text(docs)
    ids = rng.choice(24, 16, replace=False)
    score = rng.normal(size=len(ids))
    q = "Why does Tom stop?"
    terms, x, p, m = book.search(q, ids, score, 12)
    assert m.shape == (12, 16) and p.shape == (12,) and x.shape[0] == 12
    np.testing.assert_array_equal(m, book.dictionary.count[ids][:, terms].toarray().T > 0)
    book.search("What did Sam do?", ids, -score, 12)
    perm = rng.permutation(len(ids))
    keys, y, valid, changed = book.search(q, ids[perm], score[perm], 12)
    np.testing.assert_array_equal(keys, terms)
    np.testing.assert_array_equal(y, x)
    np.testing.assert_array_equal(valid, p)
    np.testing.assert_array_equal(changed, m[:, perm])
    assert np.isfinite(x).all()


@pytest.mark.parametrize("seed", range(16))
def test_repeated_words_in_one_passage_count_once(seed):
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 4, (10, 20))
    keys = rng.permutation(x.shape[1])[:9]
    for k in (1, 2, 3, 4):
        docs = rng.choice(x.shape[0], k, replace=False)
        common, pair, count = truth(csr_matrix(x), keys, docs)
        expected = (x[docs] > 0).sum(0)
        np.testing.assert_array_equal(common, (expected[keys] == k) & (k > 1))
        np.testing.assert_array_equal(pair, expected[keys] > 1)
        assert count == ((expected == k) & (k > 1)).sum()


@pytest.mark.parametrize("seed", range(12))
def test_mass_of_agreement_excludes_self(seed):
    rng = np.random.default_rng(seed)
    logits = np.sort(rng.normal(size=16))[::-1]
    c = rng.integers(0, 3, size=(6, len(logits)))
    df = (c > 0).sum(1) + 2
    x = clue_inputs(c, logits, df)
    w = expit(logits)
    w /= w.sum()
    ref = [
        sum(w[i] * w[j] for i in range(len(row)) for j in range(i) if row[i] and row[j])
        for row in c
    ]
    np.testing.assert_allclose(x[:, -28], ref, rtol=2e-6)


def test_combining_proposals_and_ties():
    x = [[10, 5, 0, 1], [9, 9, 10, 4]]
    np.testing.assert_array_equal(interleave(x, 4), [0, 2, 1, 3])
    np.testing.assert_array_equal(ranks(np.array([1, 1, 3, 4, 0])), [2, 2, 1, 0, 4])


def test_invalid_or_empty_inputs():
    with pytest.raises(ValueError):
        Material.from_text(["the and then"])
    with pytest.raises(ValueError):
        interleave([[1, np.nan]], 1)
    with pytest.raises(ValueError):
        truth(csr_matrix(np.eye(3)), [0, 1], [0, 0])
    with pytest.raises(ValueError):
        summary([np.inf] * 16)
    with pytest.raises(ValueError):
        clue_inputs(np.ones((8, 8)), np.arange(8), np.ones(8))
    tiny = Material.from_text(["Sam looks outside"] * 12)
    with pytest.raises(ValueError):
        tiny.search("Sam?", np.zeros(12, "i"), np.ones(12))
