import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.route_net import Intervals, gold, loss, sublists  # noqa: E402
from src.subview import Pieces  # noqa: E402


@pytest.mark.parametrize("k", (1, 2, 6, 10, 14, 28))
def test_predict_grid(k):
    torch.manual_seed(2 * k)
    n = 5
    count = torch.tensor([0, 1, (k + 1) // 2, k, k])
    sizes = torch.randint(0, 5, (n, k)) * (torch.arange(k)[None, :] < count[:, None])
    rng = np.random.default_rng(k)
    labels = [
        Pieces.from_terms(rng.integers(0, 5, int(z.sum())), rng.integers(0, 5, 21), z.numpy())
        for z in sizes
    ]
    grade = np.asarray([2 * p.total / (21 + p.lengths.sum()) for p in labels])
    x = dict(
        atom=torch.randn(n, k, 7),
        whole=torch.randn(n, 9),
        pairs=torch.zeros(n, k, k),
        target=torch.full((n,), 21),
        count=count,
        size=sizes,
        grade=torch.tensor(grade, dtype=torch.float),
        group=torch.zeros(n, dtype=torch.long),
        widths=torch.tensor([n]),
        h=torch.tensor(np.stack([v.h for v in labels])),
        d=torch.tensor(np.stack([v.d for v in labels])),
    )
    net = Intervals(7, 9)
    target = gold(x)
    den = (21 + sizes.sum(-1))[:, None, None]
    assert torch.allclose(
        target * den / 2, torch.tensor(np.stack([v.responses() for v in labels])).float()
    )
    pred = net(x)
    assert torch.all((pred["curve"] >= 0) & (pred["curve"] <= 1))
    assert torch.equal(torch.tril(pred["curve"], -1), torch.zeros_like(target))
    assert not pred["curve"][0].any()
    y, aux = loss(pred, x)
    assert torch.isfinite(y) and torch.isfinite(aux)
    y.backward()
    for name in ("ends", "value", "offset", "amount", "message", "link"):
        grad = getattr(net, name).weight.grad
        assert grad is not None and torch.isfinite(grad).all()
    net.eval()
    with torch.inference_mode():
        baseline = net(x)["curve"]
        x["atom"][torch.arange(k)[None, :] >= count[:, None]] = 100.0
        assert torch.equal(baseline, net(x)["curve"])
    assert len(net.link._forward_pre_hooks) == 0


def test_scan():
    x = torch.arange(24).reshape(2, 4, 3)
    y = sublists(x)
    assert y.shape == (2, 4, 4, 3)
    assert torch.equal(y[0, 1, 3], x[0, 1:4].sum(0))
    assert torch.equal(y[1, 2, 2], x[1, 2])
