import numpy as np

from src.anise_limits import minimum, price
from src.azalea_scope import spread
from src.caraway_scope import Scope, boundaries


def test_all_mandatory_masks():
    n = 8
    groups = [spread((i, i + 1) for i in range(n) if (s >> i) & 1) for s in range(1 << n)]
    for i, parts in enumerate(groups):
        for k in (1, 2, 3):
            cost = min(j.bit_count() for j, v in enumerate(groups) if j & i == i and len(v) <= k)
            assert cost == minimum(parts, k)


def test_close_alternatives_once():
    w = "Stop. She did not come. Nobody came. Go.".split()
    scope = Scope.make(boundaries(w, np.arange(len(w))))
    assert price(scope, [[(3, 4)], [(5, 6)]], 1) == 2
    assert price(scope, [[(3, 4)], [(5, 6)]], 1, [(1, 2)]) == 4
    assert price(scope, [[(3, 4), (5, 6)]], 3) == 6
    assert price(scope, [()], 1) > 224
