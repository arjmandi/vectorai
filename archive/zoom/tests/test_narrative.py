from itertools import combinations

import numpy as np
import pytest

from experiments.hop_data import compile_book
from experiments.hop_fit import candidates, gather
from experiments.volume_features import BASIC, LEX, representations
from src.connections import Dictionary, feedback
from src.novel_hops import features, lexical, mixture, refine, standard
from src.volumes import alignment, evaluate, normalize, paragraphs, positions


def test_source_offsets():
    text = "Preamble\r\n*** START OF THE PROJECT GUTENBERG EBOOK X ***\r\n\n A bee.\r\n A toy!\r\n  \r\nWe talk.\n\n\n\n  Later.\n*** END OF THE PROJECT GUTENBERG EBOOK X ***\r\nNumbers"
    items = list(paragraphs(text))
    assert [z for _, _, z in items] == ["A bee. A toy!", "We talk.", "Later."]
    for start, end, phrase in items:
        assert phrase == " ".join(text[start:end].split())
        assert not text[start].isspace() and not text[end - 1].isspace()
    with pytest.raises(ValueError):
        list(paragraphs(text + text))
    assert positions(["toy", "hats"], [(1, 2), (4, 9)], [1, 0, 1]) == [(1, 2), (4, 9)]


def test_unique_and_alternate():
    p = ["A big house, yes", "A big House! yes?", "This piece", "This piece"]
    exact, relaxed = alignment(
        p, ["This piece", "A big house, yes", "big house", "A BIG HOUSE yes?"]
    )
    assert exact == [[2, 3], [0], [], []] and relaxed == [[2, 3], [0], [], [0, 1]]
    assert list(evaluate([[1, 2], [2, 3], [0, 2]], relaxed, [[0, 3], [0, 1], [1, 2]], 2)) == [
        (True, True, 1.0, True),
        (True, False, 0.5, True),
        (False, False, 0.5, True),
    ]
    assert normalize("_Apples_ and café #12") == "apples and café 12"


def test_scramble_no_leakage():
    rows = [
        dict(
            question="Which?", context="Paragraph 1: Rose\n\nParagraph 2: Amber", number_of_hops=2
        ),
        dict(question="Why?", context="Lady", number_of_hops=1),
    ]
    x, y = compile_book(rows)
    changed = [
        dict(
            rows[0],
            context="Paragraph 1: Amber\n\nParagraph 2: Lady",
            answer="Privileged",
            keywords="Amber",
            book="Test",
        ),
        dict(rows[1], context="Rose"),
    ]
    a, b = compile_book(changed[::-1])
    assert x == a and y != b and set(x) == {"docs", "questions"}
    with pytest.raises(ValueError):
        compile_book(rows * 2)


@pytest.mark.parametrize("seed", range(19))
def test_connection_moments(seed):
    rng = np.random.default_rng(seed)
    n = 2 + seed % 9
    x = rng.random((8, n))
    true = np.zeros((8, 4))
    for k in range(1, 5):
        for ids in combinations(range(n), k):
            true[:, k - 1] += x[:, ids].prod(1)
    np.testing.assert_allclose(feedback(x), true, atol=1.0e-10)


@pytest.mark.parametrize("seed", range(15))
def test_reorder(seed):
    rng = np.random.default_rng(seed)
    m = rng.random((3, 45, 17))
    x = rng.normal(size=(3, 45, 7))
    w = rng.permutation(45)
    q = rng.permutation(17)
    y = list(refine(m, x))
    a = list(refine(m[:, w][:, :, q], x[:, w]))
    for p, r in zip(y, a, strict=True):
        np.testing.assert_allclose(p[:, w], r, atol=1.0e-5)
    assert np.abs(y[-1]).max() <= np.abs(x).max() + 1.0e-5
    with pytest.raises(ValueError):
        list(refine(m, x, alpha=1))


def test_same_features_after_blocking():
    rng = np.random.default_rng(42)
    docs = [f"Peggy and Mr Hill have {v} buildings for rent" for v in range(40)]
    book = {"docs": docs, "questions": ["Peggy?", "How many buildings?", "Is 36 more than 22?"]}
    s = lexical(docs, book["questions"], lambda d: np.tile([0.3, 0.01], (len(d.keys), 1)))
    tokens = rng.normal(size=(3, 40, 32)).astype("f2")
    for mode in ("dense", "raw", "late"):
        s[mode] = rng.random((3, 40)).astype("f")
    s["mixed"] = mixture(s)
    s["full"] = np.argsort(-s["mixed"], axis=1, kind="stable")[:, :32]
    chunk = representations(book, s, tokens)
    assert chunk["lex"].shape[2] == LEX
    for mode in ("lex", "basic", "local", "once", "flow", "scrambled"):
        expected = gather(features(book, s, tokens, mode), candidates(s, mode))
        actual = chunk["lex"] if mode == "lex" else chunk["local"]
        if mode == "basic":
            actual = actual[:, :, :BASIC]
        if mode in ("once", "flow", "scrambled"):
            actual = np.concatenate([actual, chunk[mode]], -1)
        np.testing.assert_allclose(actual, expected, atol=2.0e-6)
    assert (standard(np.ones((4, 2))) == 0).all()


def test_surface_permutation():
    passages = [
        f"Betty wears coral. Other people have a {p} cat."
        for p in ("red", "red", "white", "white", "blue", "blue")
    ]
    ranking = np.array([5, 2, 1, 3, 4, 0])
    x = Dictionary.build(passages)
    r = np.arange(6, dtype=float)
    a, c = x.inputs("Betty and a red cat", ranking, [r, r])
    perm = np.array([2, 4, 3, 1, 5, 0])
    y = Dictionary.build([passages[j] for j in perm])
    b, d = y.inputs("Betty and a red cat", np.argsort(perm)[ranking], [r[perm], r[perm]])

    def vocab(d, keys):
        return [v for v, k in d.index.items() if k in keys]

    first, second = vocab(x, a), vocab(y, b)
    assert sorted(first) == sorted(second)
    np.testing.assert_allclose(c[np.argsort(first)], d[np.argsort(second)], atol=1.0e-6)
    pred = np.linspace(-4, 1, len(a))
    stats, _, _ = x.assign(a, pred, c)
    assert stats.shape == (6, 19) and np.isfinite(stats).all()
