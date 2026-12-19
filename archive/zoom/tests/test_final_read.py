"""Independent dense full-block calculation versus a single surviving output."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from src.final_read import finish  # noqa: E402


class Last(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.attention_type = "full_attention"
        self.attn_norm = torch.nn.LayerNorm(32)
        self.attn = torch.nn.Module()
        self.attn.Wqkv = torch.nn.Linear(32, 96, bias=False)
        self.attn.Wo = torch.nn.Linear(32, 32)
        self.attn.head_dim = 8
        self.mlp_norm = torch.nn.LayerNorm(32)
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(32, 48), torch.nn.GELU(), torch.nn.Linear(48, 32)
        )


@pytest.mark.parametrize("seed", range(19))
def test_dense(seed):
    torch.manual_seed(seed)
    m = 7 + seed
    layer = Last().double().eval()
    x = torch.randn(3, m, 32, dtype=torch.double)
    angles = (
        torch.arange(m, dtype=torch.double)[:, None]
        * (1.0 / torch.arange(1, 5, dtype=torch.double))[None]
    )
    cos, sin = (t.repeat(1, 2)[None] for t in (angles.cos(), angles.sin()))
    ok = torch.arange(m)[None, None, None, :] < torch.tensor([2, m, m - 5])[:, None, None, None]
    with torch.inference_mode():
        actual = finish(x, layer, cos, sin, ok)
        q, k, v = layer.attn.Wqkv(layer.attn_norm(x)).reshape(3, m, 3, 4, 8).unbind(2)

        def rotate(z):
            left, right = z.chunk(2, -1)
            c, s = cos[:, :, :4, None].transpose(2, 3), sin[:, :, :4, None].transpose(2, 3)
            return torch.cat((left * c - right * s, right * c + left * s), -1)

        prob = torch.einsum("nihd,njhd->nhij", rotate(q), rotate(k)) / 8.0**0.5
        a = torch.softmax(prob.masked_fill(~ok, float("-inf")), -1)
        y = torch.einsum("nhij,njhd->nihd", a, v).reshape(x.shape)
        full = x + layer.attn.Wo(y)
        full = full + layer.mlp(layer.mlp_norm(full))
        np.testing.assert_allclose(full[:, :1].numpy(), actual.numpy(), rtol=1.0e-12, atol=1.0e-12)
    with pytest.raises(ValueError):
        finish(x, layer.train(), cos, sin, ok)
