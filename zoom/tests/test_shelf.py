from itertools import combinations

import numpy as np
import orjson
import pytest

from src.demand import coverage
from src.index import BM
from src.landmarks import Dictionary, parameters
from src.shelf import METHODS, POLICIES, Lexicon, Reader, Store, Text, signed


@pytest.mark.parametrize("seed", range(31))
def test_prefix(seed):
    rng = np.random.default_rng(seed)
    n = rng.integers(1, 10)
    r = rng.random((n, 21)) < rng.random()
    fee = rng.integers(1, 100, size=r.shape[1])
    labels = tuple(range(1, n + 2))
    ans = list(coverage(r, fee, labels))
    assert len(ans) == n + 1
    for row in ans:
        m = row["requests"]
        exp = [fee[r[list(s)].any(0)].sum() / fee.sum() for s in combinations(range(n), m)]
        assert np.mean(exp) == pytest.approx(row["expected"])
        assert exp[0] == pytest.approx(row["fraction"])
        assert row["scores"] == sum(fee[y].sum() for y in r[:m])


@pytest.mark.parametrize("d", [1, 5, 64, 96, 128, 256, 511, 1024])
@pytest.mark.parametrize("seed", range(9))
def test_vector(d, seed):
    rng = np.random.default_rng(349 + seed)
    length = rng.integers(1, 12, 14)
    docs = [rng.uniform(-1, 1, (m, d)) for m in length]
    docs[3][:] = -1
    q = rng.uniform(-1, 1, (32, d))
    q[2] = 0
    q[0] = 1
    bank = Store.from_rows([docs[:5], docs[5:]])
    rows = rng.permutation(len(docs)).astype("i8")
    a, b = signed(q)
    raw = a.astype("i4") @ bank.tokens.astype("i4").T
    exact = np.maximum.reduceat(raw.astype("f") * bank.scale, bank.ptr[:-1], axis=1)
    exact = (exact.T * b).astype("f2").astype("f")
    np.testing.assert_array_equal(bank.read((a, b), rows), exact[rows])
    np.testing.assert_array_equal(bank.read((a, b), [3]), exact[[3]])
    assert exact[3, 0] == -d and exact[3, 2] == 0
    for ids in ([-1], [len(rows)]):
        with pytest.raises(ValueError):
            bank.read((a, b), ids)


@pytest.mark.parametrize("data", [[], [[]], [[np.inf]], [[2.1]], [[0] * 1025]])
def test_bad_row(data):
    with pytest.raises(ValueError):
        signed(data)


def docs(m=132):
    return [
        f"The book of tapestries {i % 31}, written for chapter {i % 5}." + " echo" * (i % 17)
        for i in range(m)
    ]


def test_dictionary():
    texts = docs()
    search = ["What book was written for 12?", "wholly unknown", "Tapestry echo echo"]
    lex = Lexicon(texts)
    result = lex.signals(search)
    d = Dictionary.build(texts)
    q = d.queries(search)
    raw = parameters(d, q, "cosine")
    doc = d.records(d.tfidf)
    q_norm = np.sqrt(np.maximum(np.asarray(raw.power(2).sum(1)), 1e-12))
    d_norm = np.sqrt(np.maximum(np.asarray(doc.power(2).sum(1)).reshape(1, -1), 1e-12))
    expected = ((raw @ doc.T).toarray() / d_norm / q_norm).astype("f")
    np.testing.assert_allclose(result["tfidf"], expected)
    np.testing.assert_allclose(result["stem"], (q @ d.records(d.bm).T).toarray(), rtol=1e-6)
    for k in result:
        for i, t in enumerate(search):
            np.testing.assert_allclose(lex.signals([t])[k], result[k][i : i + 1])


class Model:
    def __init__(self, base):
        self.base = base

    def predict(self, x, **kwargs):
        return x[:, 5] - 4.5 if self.base else x[:, 48] / 2 - 5


@pytest.mark.parametrize("seed", range(9))
def test_independent_pipeline(seed):
    rng = np.random.default_rng(seed)
    m = int(rng.integers(96, 200))
    lines = docs(m)
    addresses = [("a", i, i + 1) for i in range(m)]
    text = Text(lines, addresses)
    q = "Which chapter was written for tapestries?"
    q1 = rng.normal(size=(2, 32)).astype("f")
    q2 = rng.uniform(-0.2, 0.2, (32, 96))
    bank = Store.from_rows([[rng.uniform(-0.2, 0.2, (4, 96)) for _ in lines]])
    parts = dict(
        text=text, sparse=Lexicon(lines), dense=rng.normal(size=(m, 32)).astype("f"), late=bank
    )
    svc = Reader(parts, (Model(True), Model(False)), lambda _: q1, lambda _: q2)
    sol = {mode: svc.request(q, mode) for mode in METHODS}
    for mode, r in sol.items():
        ids = r.plan.open()[0]
        assert [x[2] for x in orjson.loads(r.direct)] == [lines[i] for i in ids]
        if mode in POLICIES:
            assert r.direct == sol["all"].direct
            np.testing.assert_array_equal(sol["all"].plan.ids, r.plan.ids)
            np.testing.assert_array_equal(sol["all"].plan.scores, r.plan.scores)
    assert sol["minimum"].tokens * 1.25 >= sol["refund"].tokens
    assert sol["pop"].paid == m
    assert sol["base"].paid == 0
    assert sol["prefix"].paid >= 96
    assert np.array_equal(
        sol["bm"].plan.open()[0], np.argsort(-BM(lines).score([q])[0], kind="stable")[:8]
    )
