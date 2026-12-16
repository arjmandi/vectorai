import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")


@pytest.fixture(autouse=True)
def cpu():
    prior = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prior)


@pytest.mark.parametrize(
    "size,count,head", [(8, 8, 7), (100, 7, 0), (512, 16, 16), (222, 180, 69), (4096, 1024, 24)]
)
def test_sampling(size, count, head):
    from src.folio_reader import sample_positions

    pos = sample_positions(size, count, head)
    assert len(pos) == len(set(pos)) == count
    assert min(pos) >= 0 and max(pos) < size and sorted(pos) == pos
    assert pos[:head] == list(range(head))
    if head < count:
        xx = head + (np.arange(count - head) + 0.5) * (size - head) / (count - head)
        assert np.all(np.abs(xx - 0.5 - np.array(pos[head:])) <= 0.50000001)


@pytest.mark.parametrize("size,count,head", [(0, 1, 1), (3, 4, 0), (40, 20, 21), (11, 10, -1)])
def test_positions(size, count, head):
    from src.folio_reader import sample_positions

    with pytest.raises(ValueError):
        sample_positions(size, count, head)


def test_integrated_small():
    pytest.importorskip("mlx_lm.models.qwen3")
    from experiments.folio_validate import certify, challenge, synthetic

    mx.random.seed(398701)
    certify(challenge(synthetic(64), 64))
