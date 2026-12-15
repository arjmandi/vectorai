import itertools

import numpy as np
import pytest

from src.literary import Novel, quote, window
from src.quote_path import nested, starts


def test_window_at_edges():
    r = np.random.default_rng(38)
    for n in [1, 6, 40]:
        a = r.random((4, n))
        for radius in [0, 1, 3, 7, 30]:
            y = np.stack([a[:, max(0, i - radius) : i + radius + 1].sum(1) for i in range(n)], 1)
            np.testing.assert_allclose(window(a, radius), y, rtol=1.0e-6, atol=1.0e-8)
    assert quote(0, 3, 10) == (0, 3)
    assert quote(9, 5, 10) == (5, 10)
    with pytest.raises(ValueError):
        quote(10, 1, 10)


@pytest.mark.parametrize("seed", range(7))
def test_multiscale_paths_are_optimal_among_candidates(seed):
    rng = np.random.default_rng(seed)
    n = np.array([5, 12, 22, 409, 6079])
    z = np.stack([rng.choice(x, size=5, replace=False) for x in n])
    u = rng.normal(size=(len(n), 3, 5))
    ans = nested(z, n, u)
    st = [starts(z, n, i) for i in range(3)]
    for h in range(len(n)):
        paths = []
        for i, j, k in itertools.product(range(5), repeat=3):
            a, b, c = st[0][h, i], st[1][h, j], st[2][h, k]
            if 0 <= a - b <= 2 and 0 <= b - c <= 2:
                paths.append((u[h, 0, i] + u[h, 1, j] + u[h, 2, k], (i, j, k)))
        assert tuple(ans[h]) == max(paths)[1]


def test_novel_inputs_only_need_critique_and_primary_source():
    ss = [
        "The old man lives in the woods.",
        "One night the stream flooded.",
        "A child ran from the bank.",
        "The river washed the bridge away.",
        "The next morning two boats arrived.",
        "They brought baskets and firewood.",
    ]
    q = (
        "His flood scene mentions a child beside a flooded stream.",
        "That bridge soon goes under.",
    )
    model = Novel(ss)
    f = model.inputs([q], 5)
    assert f.ids.shape == (1, 5)
    assert 0 < f.ordinary < f.x.shape[2]
    assert np.isfinite(f.x).all()
    assert len(set(f.ids[0])) == 5
