import numpy as np
import pytest

from src.tangent import Memory, Signal, response

torch = pytest.importorskip("torch")
from src.tangent_learn import encode, objective, predict  # noqa: E402


def make():
    rng = np.random.default_rng(921)
    q = rng.normal(size=(64, 4))
    m = Memory(rng.normal(size=(9, 4)), rng.normal(size=9), rng.normal(size=(9, 3)))
    shifted = Memory(m.k + 0.15 * rng.normal(size=m.k.shape), m.b, m.v + 0.1)
    return q, m, shifted


@pytest.mark.parametrize("field", [True, False])
def test_velocity_formula_and_loss_autograd(field):
    q, m, r = make()
    gold = response(q, r)
    expected = response(q, m)
    tensors = tuple(map(torch.tensor, (q, m.k, m.b, m.v)))
    pred = predict(*tensors, field)
    size = 4 if field else 2
    for v, w in zip(pred, expected.as_tuple()[:size], strict=True):
        np.testing.assert_allclose(v.numpy(), w, atol=2e-15)
    target = tuple(map(torch.tensor, gold.as_tuple()[:size]))
    loss = objective(pred, target, gold.energy / len(q))
    truth = expected.loss(gold)
    if field:
        truth += 0.125 * (
            np.sum((gold.d - expected.d) ** 2) / gold.energy
            + 0.05 * np.mean((gold.slope - expected.slope) ** 2)
        )
    np.testing.assert_allclose(loss.item(), truth)
    small = tuple(x[:4].requires_grad_() for x in tensors)
    target = tuple(x[:4] for x in target)
    assert torch.autograd.gradcheck(
        lambda *x: objective(predict(*x, field), target, 1.0), small, eps=1e-6
    )


@pytest.mark.parametrize("field", [True, False])
def test_update_reproducibility_and_recovery(field):
    q, m, r = make()
    target = response(q, r)
    params = (q, target, m, 4, field, (8, 48), 16)
    a = encode(*params)
    b = encode(*params)
    assert list(a) == [8, 48]
    np.testing.assert_array_equal(a[48].k, b[48].k)
    assert response(q, a[48]).loss(target) < response(q, m).loss(target) * 0.25
    assert a[48].b.dtype == np.float32
    assert not np.array_equal(a[8].v, a[48].v)
    with pytest.raises(ValueError):
        encode(q, target, m, 4, field, (3, 1))


def test_output_only_has_no_derivative_access():
    q, m, r = make()
    teacher = response(q, r)
    broken = Signal(teacher.y, teacher.z, None, None)
    a = encode(q, broken, m, 1, False, (3,))
    b = encode(q, teacher, m, 1, False, (3,))
    np.testing.assert_array_equal(a[3].k, b[3].k)
