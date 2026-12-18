from itertools import product

import numpy as np

from src.bluebell import paths
from src.catnip import incidence
from src.catnip_display import NAMES, NESTED, Material, audit, exact, plan
from src.catnip_features import DIMS, Store, design
from src.lilac import Input


def test_inventory():
    item = Input(
        "  If this is so, no one can hear us.  "
        + "Quiet " * 47
        + "voices. A story was never told. “Could it change?”   "
        + "A new day will come again. " * 10,
        "Who couldn't hear the voices?",
    )
    s = Store.from_rows([item])
    x = design(s.x, np.full((len(s.x), 3), 0.2))
    beta = np.random.default_rng(42).standard_normal((12, DIMS))
    all_paths, n, t = exact(item, s.pages[0], x, beta)
    assert n > 1 and all_paths.shape == (len(NAMES), 4)
    a, v, _ = audit(item, all_paths)
    assert not v[NESTED].any()
    assert a[:, 1].max() <= 48
    assert paths(item) == Material.from_item(item).show(all_paths[0])


def test_brute_nesting_and_independent():
    length = [25, 15, 19, 44, 55]
    weights = np.array([[7, 10], [4, 2], [5, 11], [11, 4], [12, 21]])
    dec, _, _ = plan(length, weights)
    n = len(length)
    score = np.full((2, 4), -np.inf)
    for x, y in product(range(1 << n), repeat=2):
        flags = incidence(np.array([x, y]), n)
        if ((flags @ length) > [48, 112]).any():
            continue
        a, b = flags @ weights
        if x & y == x:
            score[:, :3] = np.maximum(score[:, :3], np.column_stack([a + b, 3 * a + b, a + 3 * b]))
        score[:, 3] = np.maximum(score[:, 3], a + b)
    for j in range(len(dec)):
        a, b = incidence(dec[j], n) @ weights[:, j // 4]
        assert score[j // 4, j % 4] == [a + b, 3 * a + b, a + 3 * b, a + b][j % 4]
