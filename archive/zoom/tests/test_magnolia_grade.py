import numpy as np
import pytest

from src.magnolia_display import MENUS, policy_names
from src.magnolia_grade import groups, select


def test_comparison_sets():
    x = np.zeros((len(MENUS), 3), int)
    v = select(x)
    assert v["policy"] == "integral_near_65_0__coupled"
    assert v["endpoint"] == "tangent_near_65_0__coupled"
    assert v["rival"] == "direct_near_65_0__coupled"
    a = "integral_exact_100_50__coupled"
    x[MENUS.index(a)] = [4, 5, 6]
    x[MENUS.index(v["policy"])] = [3, 20, 20]
    x[MENUS.index("integral_exact_100_50__independent")] = [9, 20, 30]
    x[MENUS.index("tangent_near_100_50__independent")] = [4, 4, 4]
    x[MENUS.index("raw_best__coupled")] = [1, 2, 6]
    b = select(x)
    assert b["policy"] == a and b["minimum"] == 0 and b["margin"] == 1
    group = groups(policy_names(a))
    assert sum(group["baseline"] | group["additional"]) == 127
    with pytest.raises(ValueError):
        select(x, MENUS[::-1])
