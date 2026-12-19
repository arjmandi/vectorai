from types import SimpleNamespace

import numpy as np
import pytest

from src.data import key
from src.rowan import Input
from src.yew import METHODS, Work, convert, memory, ordered, planning, price


def trial(seed=1, n=39, pages=24, short=False):
    rng = np.random.default_rng(seed)
    q = np.r_[0, np.cumsum(rng.integers(1, 8 if short else 25, n))]
    d = np.r_[0, np.cumsum(rng.integers(2, 20 if short else 410, pages))]
    words = rng.integers(1, 200, q[-1])
    ids = rng.integers(1, 200, d[-1])
    refs = SimpleNamespace(qp=q, dp=d, question=words, document=ids)
    terms = SimpleNamespace(q=np.zeros((len(words), 64), "f"), g=np.ones(len(words), "f"))
    z = SimpleNamespace(
        search=SimpleNamespace(code=np.zeros((len(words), 384), "f2")), words=refs, terms=terms
    )
    model = SimpleNamespace(token=ids, code=np.zeros((len(ids), 96), "f2"))
    bank = memory(z, model, np.zeros((len(ids), 64), "f"))
    options = np.array([rng.permutation(pages)[:8] for _ in range(n)])
    i, j = np.indices(options.shape).reshape(2, -1)
    return Work.make(bank, options, i, j)


@pytest.mark.parametrize("seed", range(6))
def test_packing(seed):
    w = trial(seed)
    bank = w.bank
    for ix in w.chunks():
        pack = w.packet(ix)
        direct = Input.make(
            [
                (bank.word[bank.qp[i] : bank.qp[i + 1]], bank.token[bank.dp[j] : bank.dp[j + 1]])
                for i, j in zip(w.ask[ix], w.page[ix], strict=True)
            ]
        )
        for k in ("types", "ids", "valid", "doc", "length", "question"):
            assert np.array_equal(getattr(pack, k), getattr(direct, k))
        x = w.arrays(ix)
        assert np.array_equal(x[-1].sum(1), pack.length) and np.array_equal(
            x[2].sum(1), pack.question
        )
    assert w.full().max() <= 384
    assert np.array_equal(np.concatenate(list(w.chunks())), np.argsort(w.full(), kind="stable"))


@pytest.mark.parametrize("method,rate", METHODS)
def test_audit(method, rate):
    w = trial(134, n=9)
    rng = np.random.default_rng(864)
    bills = np.zeros((len(w.q), 6), int)
    for ix in w.chunks():
        pack = w.packet(ix)
        y = rng.random((len(ix), pack.length.max(), 5))
        y *= w.arrays(ix)[-1][:, :, None]
        y /= y.sum(1, keepdims=True)
        layout, bill = planning(pack, y, method, rate)
        bills[ix] = bill
        assert np.all(layout.offer.sum(1) > 1)
    w.audit(bills, method, rate)
    assert price(bills)["token_layers"] == 12 * (w.q + 3 + np.ceil(w.d * rate)).sum()
    bills[0, 4] += 1
    with pytest.raises(ValueError):
        w.audit(bills, method, rate)


def test_conversion():
    w = trial(533, n=2, short=True)
    offsets = np.concatenate(
        [np.column_stack((2 * np.arange(k), 2 * np.arange(1, k + 1))) for k in np.diff(w.bank.dp)]
    )
    text = ["a " * k for k in np.diff(w.bank.dp)]
    x = np.ones((len(w.q), 6), "f")
    x[:, 0] = w.rank
    x[:, 1] = 0
    x[:, 2] = 2
    raw = convert(w, x, offsets, text)
    assert np.all(raw[:, 0] == 0) and np.all(raw[:, 1] == 3)
    assert np.all(raw[:, 5] == 2) and np.array_equal(raw[:, 6], w.full())
    x[1, 2] = 31
    with pytest.raises(ValueError):
        convert(w, x, offsets, text)


@pytest.mark.parametrize("name,prefix", [("tune", "rowan."), ("check", "maple.")])
def test_orders(name, prefix):
    ids = [str(i) for i in range(5100)]
    questions = [str(i % 4010) for i in range(len(ids))]
    blocked = {
        questions[i] for i in sorted(range(len(ids)), key=lambda i: key(prefix + ids[i]))[:1024]
    }
    ix = ordered(name, ids, questions)
    out = {questions[j] for j in ix}
    assert len(out) == len(ix) == 2048 and not (blocked & out)
    with pytest.raises(ValueError):
        ordered(name, ids, questions, len(ids))


def test_device():
    mx = pytest.importorskip("mlx.core")
    from test_rowan_field import tiny

    from src.maple import Selector
    from src.yew_reader import Offers, evaluate

    with mx.stream(mx.cpu):
        w = trial(356, n=2, short=True)
        offsets = np.concatenate(
            [np.column_stack((np.arange(k), np.arange(1, k + 1))) for k in np.diff(w.bank.dp)]
        )
        text = ["z" * k for k in np.diff(w.bank.dp)]
        mdl = Selector()
        mdl.eval()
        offers = Offers.make(w, mdl)
        t = tiny(mx, 526)
        for method, rate in [("original", 1.0), ("heat", 0.5), ("window", 0.25)]:
            out = evaluate(w, (t, t), offers, offsets, text, method, rate, True)
            out.audit(w, method, rate)
            assert len(out.points()) == np.sum(out.charged[:, 1] - w.q - 2)
            assert np.all(out.charged[:, 2] <= w.full() * 12)
