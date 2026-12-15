from itertools import product

import numpy as np
import pytest

pytest.importorskip("torch")

import torch

from src.absence_field import nll
from src.data import CACHE
from src.half import BLOCKS, NAMES, Half, T, divergence, loss


def collections(sequence):
    yield ()
    for i, x in enumerate(sequence):
        for j in range(i, len(sequence)):
            for rest in collections(sequence[j + 1 :]):
                yield ((x, sequence[j]),) + rest


def logp(y, good, mode, temp):
    if mode == "many":
        possible = list(collections(good))
    else:
        possible = [(v,) for v in product([0] + good, repeat=2)]
    x = (y.double() - y[:1].double()) / temp
    total = [sum((x[p, 0] + x[q, 1] for p, q in spans), x[0, 0]) for spans in possible]
    return torch.log_softmax(torch.stack(total), dim=0)


@pytest.mark.parametrize("seed", range(84))
@pytest.mark.parametrize("mode", ("ends", "many"))
def test_divergence_and_gradient_by_enumeration(seed, mode):
    rng = np.random.default_rng(seed)
    n = 1 + seed % 7
    mask = torch.tensor(rng.random((1, n)) > 0.35)
    mask[:, 0] = False
    a = torch.tensor(rng.normal(size=(1, n, 2)), dtype=torch.float, requires_grad=True)
    b = torch.tensor(rng.normal(size=(1, n, 2)), dtype=torch.float, requires_grad=True)
    ix = np.flatnonzero(mask.numpy()[0]).tolist()
    t = (0.25, 1.0, T, 2.0)[seed % 4]
    pt = logp(b[0], ix, mode, t)
    ps = logp(a[0], ix, mode, t)
    direct = torch.dot(pt.exp(), pt - ps)
    exact = torch.autograd.grad(direct, a)[0]
    value = divergence(a, b, mask, mode, t).sum()
    value.backward()
    assert b.grad is None
    assert float(value.detach()) == pytest.approx(float(direct.detach()), abs=9e-6)
    assert torch.allclose(exact, a.grad, atol=1e-5)
    assert not a.grad[:, 1:][~mask[:, 1:]].any()


@pytest.mark.parametrize("name", NAMES)
def test_identical_models_and_contract(name):
    x = torch.randn(4, 6, 2, requires_grad=True)
    m = torch.tensor([[False, False, True, True, True, False]] * 4)
    h = torch.zeros_like(x, dtype=torch.bool)
    h[:2, 2, 0] = h[:2, 4, 1] = True
    fixed = x.detach().clone()
    taught = name.startswith("taught")
    value, hard, kl = loss(name, x, m, h, fixed if taught else None)
    reference = nll(x, m, h, name.split("_")[1])
    assert torch.allclose(hard, reference)
    assert torch.equal(kl, torch.zeros_like(hard)) if taught else kl is None
    assert torch.allclose(value, reference * (0.3 if taught else 1))
    with pytest.raises(ValueError):
        loss(name, x, m, h, None if taught else fixed)


@pytest.mark.parametrize("bad", ("temperature", "null", "shape", "mode"))
def test_bad_calls(bad):
    y = torch.zeros(2, 4, 2)
    ok = torch.zeros(2, 4, dtype=torch.bool)
    if bad == "null":
        ok[1, 0] = True
    with pytest.raises(ValueError):
        divergence(
            y,
            y[:, :-1] if bad == "shape" else y,
            ok,
            "other" if bad == "mode" else "many",
            0.0 if bad == "temperature" else 1.0,
        )


@pytest.mark.skipif(
    not (CACHE / "reader" / "model.safetensors").exists(), reason="weights not installed"
)
def test_pretrained_selection():
    from src.absence_model import Deep, run

    student = Half().initial().eval()
    model = Deep().initial().eval()
    blocks = [*model.basis.blocks, *model.heads["many"].blocks]
    ids = torch.tensor([[101, 2008, 102, 1104, 102, 0], [101, 102, 2213, 2451, 4510, 102]])
    shape = torch.tensor([[1, 1, 1, 3, 2, 0], [1, 1, 5, 6, 5, 2]])
    with torch.inference_mode():
        b = model.basis
        x = b.words(ids) + b.segment((shape > 1).long()) + b.positions.weight[:6]
        h = run([blocks[i] for i in BLOCKS], b.norm(x), shape != 0)
        assert torch.equal(model.heads["many"].out(h), student(ids, shape))
    assert len(BLOCKS) == len(blocks) // 2 == 6
    assert [k for k, v in student.named_parameters() if not v.requires_grad] == ["words.weight"]
