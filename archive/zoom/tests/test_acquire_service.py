import numpy as np
import orjson
import pytest

from src.acquire_service import Index, Segment, demand, display, guided, light, prepare, signals
from src.shelf import Lexicon, Reader, Text, signed


class Toy:
    def __init__(self, width):
        self.width = width

    def predict(self, x, **kw):
        assert x.shape[1] == self.width
        return np.sum(x[:, :20] * np.linspace(-0.2, 0.1, 20), axis=1) + 0.1 * x[:, -1]


def fixture(seed):
    rng = np.random.default_rng(seed)
    n, m = 4, 117
    paragraphs = [f"Do you trust the {i} messenger? " + ("The book " * (i % 6)) for i in range(m)]
    text = Text(paragraphs, [["edition", i, i + 1] for i in range(m)])
    lex = Lexicon(paragraphs)
    words = [f"What did messenger {i} say?" for i in range(n)]
    base = signals(text, lex, words)
    data = prepare(text, base, words, Toy(58))
    encodings = [rng.uniform(-0.2, 0.2, (int(i % 9 + 1), 96)).astype("f") for i in range(m)]
    questions = [signed(rng.uniform(-0.2, 0.2, (32, 96))) for _ in words]
    return text, lex, words, data, encodings, questions


def deposit(bank, docs, ids):
    bank.add(Segment.create(ids, [[docs[k] for k in ids]]))


@pytest.mark.parametrize("seed", range(19))
def test_deferred(seed):
    text, lex, words, data, docs, questions = fixture(seed)
    _, anchor, base = data
    bank = Index(len(docs))
    all_ids = np.arange(len(docs))
    full = Index(len(docs))
    deposit(full, docs, all_ids)
    bought = demand(base, anchor, bank.paid, text.sizes, "uniform", 32)
    assert bought[anchor].all()
    ids = np.flatnonzero(bought)
    np.random.default_rng(seed).shuffle(ids)
    for batch in np.array_split(ids, 5):
        deposit(bank, docs, batch)
    for q in questions:
        np.testing.assert_array_equal(full.read(q, ids), bank.read(q, ids))
    a, v = light(data, bank, questions, Toy(100), 32)
    b, w = light(data, full, questions, Toy(100), 32)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(v, w)
    if not bought.all():
        with pytest.raises(ValueError):
            bank.read(questions[0], all_ids)
        deposit(bank, docs, np.flatnonzero(~bought))
    for p, r in zip(
        light(data, bank, questions, Toy(100)), light(data, full, questions, Toy(100)), strict=True
    ):
        np.testing.assert_array_equal(p, r)
    with pytest.raises(ValueError):
        deposit(bank, docs, [0])
    rank, price, count, results = display(text, a)
    for t, out in enumerate(results):
        predictions = orjson.loads(out)
        assert [x[0] for x in predictions[0]] == rank[t, :8].tolist()
        assert [x[0] for x in predictions[1]] == rank[t].tolist()
        assert [x[0] for x in predictions[2]] == price[t, : count[t]].tolist()
        assert sum(len(row[2].split()) for row in predictions[2]) <= 1024
        np.testing.assert_array_equal(rank[t], np.argsort(-a[t], kind="stable")[:32])
        np.testing.assert_array_equal(price[t], np.argsort(text.costs - a[t], kind="stable")[:32])


@pytest.mark.parametrize("seed", range(10))
def test_guided_baseline(seed):
    text, lex, words, data, docs, q = fixture(seed)
    bank = Index(len(docs))
    deposit(bank, docs, np.arange(len(docs)))
    rng = np.random.default_rng(42 + seed)
    x = rng.random((len(docs), 4)).astype("f")
    probes = {word: rng.random((2, 4)).astype("f") for word in words}
    tokens = {word: rng.uniform(-0.25, 0.25, (32, 96)) for word in words}
    data = signals(text, lex, words)
    logits, _ = guided(
        text,
        words,
        data,
        np.stack([probes[w] @ x.T for w in words]),
        bank,
        [signed(tokens[w]) for w in words],
        Toy(91),
    )
    parts = dict(text=text, sparse=lex, dense=x, late=bank.parts[0].payload)
    reader = Reader(parts, (Toy(48), Toy(91)), probes.get, tokens.get)
    for i, word in enumerate(words):
        plan = reader.request(word, "pop", k=32).plan
        np.testing.assert_array_equal(logits[i, plan.ids], plan.scores)
        np.testing.assert_array_equal(plan.open()[0], np.argsort(-logits[i], kind="stable")[:32])
