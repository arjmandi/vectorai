import numpy as np

from src.cress_fit import SHAPE, score


def test_the_prior_never_reads_a_post_purchase_value_and_offsets_cancel():
    rng = np.random.default_rng(42)
    raw = rng.normal(size=(61, *SHAPE))
    x = score(raw)
    assert x.shape == (61, 2, 2)
    assert np.allclose(x, (score(raw, "early") + score(raw, "late")) / 2)
    assert np.allclose(x, (score(raw, "relative") + score(raw, "level")) / 2)
    changed = raw.copy()
    changed[:, 1, 0] = rng.normal(size=changed[:, 1, 0].shape)
    assert np.array_equal(score(changed)[:, 0], x[:, 0])
    raw[:, :, 1] += rng.normal(size=(1, 1, 2, 2))
    assert np.allclose(np.diff(score(raw), axis=1), np.diff(x, axis=1))
