import numpy as np
import pytest


@pytest.mark.parametrize("seed", range(30))
def test_bucket(seed):
    pytest.importorskip("mlx")
    from src.survey_read import fixed_batches

    g = np.random.default_rng(seed)
    n = int(g.integers(1, 6000))
    length = g.integers(1, 385, n)
    for batch in (16, 32):
        for flex in (False, True):
            done = np.zeros(n, "i")
            for ids, width, slots in fixed_batches(length, batch, flex=flex):
                assert 0 < len(ids) <= slots <= batch and (flex or slots == batch)
                assert length[ids].max() <= width <= 384
                if flex:
                    assert len(ids) == slots and width % 8 == 0 and width - 8 < length[ids].max()
                else:
                    assert np.all((length[ids] + 31) // 32 * 32 == width)
                done[ids] += 1
            assert np.all(done == 1)
