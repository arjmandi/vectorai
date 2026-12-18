import numpy as np
import pytest

from src.pansy import language, tag


def test_answer_context():
    q = "Who was born in 2014?"
    t = "Zora was born in 2014."
    f = language(q, t, 0, 4, str.split)
    g = language(q, t, 17, 21, str.split)
    assert np.isfinite(np.r_[f, g]).all() and f.shape == g.shape
    assert f[18] and not f[19] and g[19] and not g[18]
    assert tag(f) != tag(g)
    assert tag(g.copy()) == tag(g)
    assert language(q, t, 3, 7, lambda _: [])[11] == 1
    with pytest.raises(ValueError):
        language(q, t, 3, 3, str.split)
