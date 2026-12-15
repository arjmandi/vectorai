import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.quotation_flow import Process, totals  # noqa: E402
from src.quotation_net import Field, captured, loss, masks, saturated  # noqa: E402
from src.subview import intervals  # noqa: E402


@pytest.mark.parametrize("k", (1, 2, 4, 8, 12, 16))
def test_laws(k):
    torch.manual_seed(24 + k)
    n = 4
    counts = torch.tensor([k, k // 2, 1, 0])
    sizes = torch.randint(1, 16, (n, k)) * (torch.arange(k)[None, :] < counts[:, None])
    targets = torch.full((n,), 36)
    x = dict(
        atom=torch.randn(n, k, 8),
        whole=torch.randn(n, 9),
        pairs=torch.zeros(n, k, k),
        target=targets,
        count=counts,
        size=sizes,
        grade=torch.rand(n),
        sets=torch.randint(0, 1 << k, (n, 64)),
        credit=torch.randint(0, 25, (n, 64)),
        group=torch.tensor([0, 0, 1, 1]),
        widths=torch.tensor([2, 2]),
        h=torch.zeros(n, k),
        d=torch.zeros(n, k, k),
    )
    net = Field(8, 9)
    out = net(x)
    visible = masks(x)
    sat = saturated(out["rates"], out["shares"], visible)
    pred = captured(out["h"], out["d"], visible)
    for i in range(n):
        weights = out["shares"][i].detach().numpy().astype(float)
        val = -np.expm1(-totals(out["rates"][i].detach().numpy().T.astype(float)))
        expected = weights @ val
        h = out["h"][i].detach().numpy().astype(float)
        d = out["d"][i].detach().numpy().astype(float)
        truth = Process.from_grid(intervals(h, d)).capture(np.eye(k))
        names = x["sets"][i].numpy()
        assert np.allclose(pred[i].detach().numpy(), truth[names], atol=1e-6)
        assert np.allclose(sat[i].detach().numpy(), expected[names], atol=1e-6)
    assert torch.allclose(pred[-1], torch.zeros_like(pred[-1]))
    assert torch.allclose(sat[-1], torch.zeros_like(sat[-1]))
    for method in ("whole", "paths", "sets", "direct"):
        net.zero_grad()
        score, _ = loss(net(x), x, method)
        assert torch.isfinite(score)
        score.backward()
        for v in net.parameters():
            if v.grad is not None:
                assert torch.isfinite(v.grad).all()
        assert (net.rates.weight.grad is not None) == (method == "direct")
        assert len(net.link._forward_pre_hooks) == 0


def test_derivative():
    torch.manual_seed(927)
    h = torch.rand(2, 5, dtype=torch.double) + 1.0
    d = torch.triu(torch.rand(2, 5, 5, dtype=torch.double) / 8, diagonal=1)
    z = torch.rand(2, 4, 5, dtype=torch.double, requires_grad=True)
    total = captured(h, d, z)
    total.sum().backward()
    for i in range(2):
        law = Process.from_grid(intervals(h.numpy()[i], d.numpy()[i]))
        for j in range(4):
            value, grad = law.visit(z.detach().numpy()[i, j])
            assert np.isclose(total.detach().numpy()[i, j], value)
            assert np.allclose(z.grad.numpy()[i, j], grad)
