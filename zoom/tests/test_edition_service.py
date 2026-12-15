from types import SimpleNamespace

import numpy as np
import orjson
import pytest

from src.dictionary_index import ranked, take
from src.edition_review import CUTS, Decide, Hist, Study, priority
from src.edition_service import Source, formatted, plan, quote, service, verify
from src.shelf import Text


class Orders:
    def __init__(self, lengths):
        self.prices = lengths
        self.opened = []

    def row(self, i, j):
        self.opened.append((i, j))
        return [i * 100 + j] * int(self.prices[i, j])


def experiment(seed, n=5):
    g = np.random.default_rng(seed)
    lengths = g.integers(1, 188, size=524)
    text = Text(
        [" ".join([str(i)] * int(k)) for i, k in enumerate(lengths)], list(range(len(lengths)))
    )
    scores = g.normal(size=(n, 512))
    ids = np.stack([g.permutation(len(lengths))[:512] for _ in range(n)])
    loc = ranked(scores)[:, :64]
    tokens = g.integers(4, 385, size=(n, 64))
    study = Study(scores, lengths[ids], loc, tokens)
    prior = Hist(
        g.dirichlet(np.ones(16), size=(2, len(CUTS) + 1)),
        0.1,
        1.2,
        np.array([0.25, 0.25, 0.25, 0.15]),
    )
    source = Source(text, None, None, ids, study, Orders(tokens))
    return source, Decide(prior, None)


@pytest.mark.parametrize("seed", range(19))
@pytest.mark.parametrize("kind", ["number", "buyer", "list"])
def test_amount_and_access(seed, kind):
    s, d = experiment(seed)
    budget = [4, 8, 16, 32][seed % 4]
    price = ["0", "discount", "1.0"][seed % 3]
    opt = dict(
        kind=kind,
        anchor=budget,
        after=dict(rule="blend", price=price),
        option="law8",
        options=dict(names=["cheap", "edge", "prefix"], duty="all", number=False),
    )
    schedule, bill, mask, cap = plan(s.study, opt, d, None)
    np.testing.assert_array_equal(
        np.sort(schedule, 1), np.broadcast_to(np.arange(64), schedule.shape)
    )
    np.testing.assert_array_equal(mask.sum(1), bill)
    assert cap == s.pairs.prices[:, :budget].sum()
    assert not s.pairs.opened

    def answer(inputs):
        return np.array([3 + 0.001 * v[0] for v in inputs])

    x, y, a = service(s, opt, d, None, answer)
    i, j = np.nonzero(mask)
    assert a["spent"] == s.pairs.prices[i, j].sum() <= cap
    assert a["budget"] == cap and a["pairs"] == len(i)
    assert s.pairs.opened == list(zip(i, j, strict=True))
    assert a["late"] == (j >= 32).sum()
    assert a["skipped"] == (bill == 0).sum()
    z = s.study.prior.copy()
    z[i, s.study.positions[i, j]] += 0.5 * (3 + 0.001 * (100 * i + j) - 5)
    np.testing.assert_array_equal(x, take(s.ids, ranked(z)[:, :32]))
    np.testing.assert_array_equal(y, take(s.ids, ranked(priority(z, s.study.words, price))[:, :32]))


def test_same_candidate_order_at_quote():
    s, _ = experiment(207)
    seen = []

    def ask(t, q, docs):
        seen.append((t, q, docs))
        return s.pairs

    questions = list(range(len(s.ids)))
    a = quote(
        SimpleNamespace(text=s.text),
        23,
        SimpleNamespace(ask=ask),
        questions,
        (s.ids, s.study.prior, s.study.words),
    )
    assert seen[0][:2] == (23, questions) and not a.pairs.opened
    np.testing.assert_array_equal(seen[0][2], take(s.ids, s.study.positions))
    np.testing.assert_array_equal(a.study.tokens, s.study.tokens)


def test_failed_invoices():
    s, d = experiment(2)
    op = dict(kind="number", anchor=4, after=dict(rule="blend", price="0"))
    with pytest.raises(ArithmeticError):
        service(s, op, d, None, lambda v: np.full(len(v), np.nan))
    with pytest.raises(ValueError):
        plan(s.study, dict(op, kind="mistyped"), d, None)


def test_exact_boundary_and_first_too_long():
    text = Text(["word " * x for x in [1024, 1025] + [32] * 510], list(range(512)))
    ids = np.broadcast_to(np.arange(512), (3, 512)).copy()
    ids[1, :2] = [1, 0]
    ids[2] = np.roll(ids[2], -2)
    score = np.broadcast_to(-np.arange(512) / 512, (3, 512))
    a, b, k, result = formatted(text, ids, score, "0", text.sizes[ids])
    verify(text, a, b, k, result)
    assert list(k) == [1, 0, 32]
    assert [len(orjson.loads(z)[2]) for z in result] == list(k)
