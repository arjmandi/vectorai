import numpy as np
import pytest

pytest.importorskip("torch")

import torch

from src.absence import Example, flags, measure, simple
from src.absence_field import Sum, locate, nll, solve, unfold


def ways(positions, many=True):
    yield ()
    for i, x in enumerate(positions):
        for j in range(i, len(positions)):
            for rest in ways(positions[j + 1 :] if many else ()):
                yield ((x, positions[j]),) + rest


def total(y, intervals):
    return sum((y[i, 0] + y[j, 1] for i, j in intervals), y.new_zeros(()))


@pytest.mark.parametrize("seed", range(144))
def test_scan(seed):
    rng = np.random.default_rng(seed)
    n = 1 + seed % 6
    m = torch.tensor(rng.random((1, n)) > 0.2)
    y = torch.tensor(rng.normal(size=(1, n, 2)), dtype=torch.float32, requires_grad=True)
    data, edges = solve(y.detach().numpy(), m.numpy(), 0.74)
    items = np.flatnonzero(m.numpy()[0]).tolist()
    for many in (False, True):
        variants = list(ways(items, many))
        terms = torch.stack([total(y[0].double(), v) for v in variants])
        direct = torch.logsumexp(terms, dim=0) + 0 * y.sum()
        expected = torch.autograd.grad(direct, y)[0]
        area = Sum.apply(y, m, many).sum()
        got = torch.autograd.grad(area, y)[0]
        assert float(area.detach()) == pytest.approx(float(direct.detach()), abs=2e-6)
        assert np.allclose(expected.numpy(), got.numpy(), atol=2e-6)
        row = data[0]
        assert row[5 if many else 4] == pytest.approx(float(direct.detach()))
        if many:
            brute = max(
                (float(w) - 0.74 * len(v) for w, v in zip(terms.detach(), variants, strict=True))
            )
            assert row[6] == pytest.approx(brute, abs=1e-6)
            found = unfold(edges[0])
            assert found in variants
            v = total(y[0].detach(), found) - 0.74 * len(found)
            assert float(v) == pytest.approx(brute, abs=1e-6)
        else:
            top = sorted(terms[1:].detach().tolist(), reverse=True) + [-np.inf, -np.inf]
            assert row[2:4].tolist() == pytest.approx(top[:2])
            if items:
                i, j = int(row[0]), int(row[1])
                assert total(y[0].detach(), ((i, j),)).item() == pytest.approx(row[2], abs=1.0e-6)
            else:
                assert row[0] == -1


def test_ties():
    x = np.array([[[0.0, 0.0], [0.0, 0.0], [-1.0, 5.0]]], dtype="f")
    r, edges = solve(x, np.ones((1, 3), bool))
    assert tuple(r[0, :4]) == (0, 2, 5.0, 5.0)
    assert unfold(edges[0]) == ((0, 2),)
    with pytest.raises(ValueError):
        solve(x, np.ones((2, 3), bool))
    x[0, 0, 1] = np.inf
    with pytest.raises(ValueError):
        solve(x, np.ones((1, 3), bool))


@pytest.mark.parametrize("kind", ("ends", "one", "many"))
def test_nll(kind):
    z = torch.zeros((2, 5, 2), requires_grad=True)
    ok = torch.tensor([[False, True, True, True, True], [False, False, True, False, False]])
    marks = torch.zeros((2, 5, 2), dtype=torch.bool)
    marks[0, 1, 0] = True
    marks[0, 2, 1] = True
    marks[0, 4, :] = True
    raw = nll(z, ok, marks, kind)
    if kind == "ends":
        assert np.allclose(raw.detach().numpy(), 2 * np.log([5, 2]))
    else:
        n = len(list(ways([1, 2, 3, 4], kind == "many")))
        assert np.allclose(raw.detach().numpy(), np.log([n, 2]))
    raw.sum().backward()
    assert torch.allclose(z.grad.sum(1), torch.zeros((2, 2)), atol=2.0e-6)
    assert (z.grad[1, 2] > 0).all()


def test_locations():
    assert locate("xy xy", ["xy", "y"], [0, 1, 3, 4], [1, 2, 4, 5]) == [(0, 1), (3, 3)]
    assert locate("purple", ["urp"], [0, 1], [1, 6]) is None
    assert locate("nothing", [], [], []) == []


def test_format():
    a = Example.parse("role\tWho knows XXX?\tJo\tJo knows Jin and Mei.\tMei\tJin\n")
    q = a.request()
    assert q.question == "Who knows Jo?" and q.sentence == a.text and q.title == a.title
    assert flags(a.answers, "Jin and Mei!") == (1, 0, 1, 1)
    assert flags(a.answers, "Jin") == (0, 0, 1, 1)
    assert flags((), "the") == (0, 1, 0, 0)
    assert simple("I-s -- blue.") == {"is", "blue"}
    assert measure(2, 1, 3, 4, 6)["f1"] == pytest.approx(4 / 7)
