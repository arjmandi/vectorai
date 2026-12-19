import numpy as np
import pytest

from src.dice import slow
from src.dice_scale import SEPARATIONS, SIZES, check_result, create, design


@pytest.mark.parametrize("case", SEPARATIONS)
@pytest.mark.parametrize("k", [8, 9, 10, 13])
def test_formula(case, k):
    d = design(8 * k, k, case)
    w, p = create(d)
    a, b, t, _ = slow(w)
    assert a == d["second"] and b - a == d["length"] and t == 1


@pytest.mark.parametrize("n,k", SIZES)
def test_power(n, k):
    for name in SEPARATIONS:
        d = design(n, k, name)
        if name == "one":
            assert d["right"] - d["left"] == 1
        with pytest.raises(ValueError):
            check_result(d, np.array([[0, 1, 1, 2, 1, 1, 1, 2]]))
        with pytest.raises(ValueError):
            create(dict(d, right=d["left"]))
