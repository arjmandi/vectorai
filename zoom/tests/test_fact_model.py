import pytest

from src.fact_codec import RELATIONS


@pytest.mark.parametrize("seed", range(12))
def test_masks(seed):
    torch = pytest.importorskip("torch")
    from src.fact_model import Writer, loss

    torch.manual_seed(seed)
    torch.set_num_threads(1)
    model = Writer(depth=1).eval()
    ids = torch.randint(100, 300, (2, 11))
    shape = torch.tensor([[1, 1, 1, 3, 4, 2, 6, 6, 2, 0, 0], [1, 1, 1, 3, 4, 2, 6, 6, 2, 3, 2]])
    lines = torch.tensor(
        [[-1, -1, -1, 0, 0, -1, 1, 1, -1, -1, -1], [-1, -1, -1, 0, 0, -1, 1, 1, -1, 2, -1]]
    )
    labels = torch.tensor([[0, 1, 3, 4], [0, 2, 6, 6], [1, 0, 9, 9]])
    x = model(ids, shape)
    assert x.shape == (2, 11, len(RELATIONS), 2)
    y = model(ids[:1, :9], shape[:1, :9])
    torch.testing.assert_close(y, x[:1, :9], atol=2e-6, rtol=1e-5)
    a = loss(x, lines, labels, "span")
    b = loss(x, lines, labels, "line")
    assert a >= b and b > 0
    z = torch.autograd.grad(a + b, x)[0]
    assert not z.masked_select((lines < 0)[:, :, None, None]).any()
    assert z[0, 3, 1, 0] < 0 and z[1, 9, 0, 1] < 0
    assert not z[:, :, 4:].any()
