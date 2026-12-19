import numpy as np
import pandas as pd
import pytest

from experiments.reread_times import interval


def test_overlap_group_bootstrap():
    x = pd.Series([1.0, 8.0, 12.0], index=[6, 35, 37])
    y = pd.Series([3.0, 10.0, 14.0], index=x.index)
    groups = [6, 35, 35]
    score, lo, hi = interval(x, y, groups, "factor")
    assert score == pytest.approx(27 / 21)
    assert lo == 1.2
    assert hi == 3
    assert interval(y, x, groups, "difference") == (2.0, 2.0, 2.0)
    x.loc[37] = y.loc[37] = np.nan
    assert interval(y, x, groups, "difference") == (2.0, 2.0, 2.0)
    with pytest.raises(ValueError):
        interval(y, x.fillna(0), groups, "factor")
    with pytest.raises(ValueError):
        interval(y, x[::-1], groups, "difference")
