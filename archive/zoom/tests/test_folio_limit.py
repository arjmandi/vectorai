from collections import defaultdict
from itertools import product

import pytest

from experiments.folio_limit import costs, extremes, tri


@pytest.mark.parametrize("m", range(1, 7))
def test_exact(m):
    groups = defaultdict(list)
    for t in product(range(1, 7), repeat=m):
        groups[sum(t), max(t)].append(sum(map(tri, t)))
    for (s, b), values in groups.items():
        assert extremes(m, s, b) == (min(values), max(values))


@pytest.mark.parametrize("m,s,b", [(0, 1, 1), (3, 2, 2), (4, 9, 2), (2, 5, 5)])
def test_wrong(m, s, b):
    with pytest.raises(ValueError):
        extremes(m, s, b)


def test_by_hand():
    rows = [dict(n=2, prefix=30, ask=4, longest=3)]
    result = costs(rows, (5, 3, 2, 1, 3, 6, 9), 3)
    # t = 1 and 3. Seven causal pairs and 120 prefix pairs.
    assert result["min_links"] == result["max_links"] == 7
    assert result["dense"] == 2 * 5 * 6 + 2 * 5 * 3 + 3 * 5 * 3
    assert result["pair"] == 12
    assert result["min_full"] == 6 * (4 * 135 + 127 * 12) + 90
    assert result["max_compact"] == 6 * (4 * 135 + 19 * 12) + 90
    assert result["ceiling"] == result["floor"] <= result["simple_bound"]
    value = result["depth_hi"]
    assert (
        2 * (value * (4 * 135 + 19 * 12) + 90)
        <= result["min_full"]
        < 2 * ((value + 1) * (4 * 135 + 19 * 12) + 90)
    )
    with pytest.raises(ValueError):
        costs(rows, (5, 3, 2, 1, 3, 6, 9), 30)
