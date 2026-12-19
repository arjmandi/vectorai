from dataclasses import replace

import numpy as np
import pytest
from test_azalea_model import example

from src.azalea_model import base_features
from src.guten_features import Features
from src.magnolia_model import interval_input, merge, regional_input
from src.magnolia_words import TERMS


def test_merge():
    a = Features(("shared", "other"), np.array([[[1.0, 2.0]]]), None, None, None, None)
    b = replace(a, x=np.array([[[1.0, 3.0]]]))
    c = merge(a, b, 1)
    assert c.names == ("shared", "other", "mag_other")
    np.testing.assert_array_equal(c.x, [[[1.0, 2.0, 3.0]]])
    with pytest.raises(ValueError):
        merge(a, replace(b, x=-b.x), 1)


def test_paired_regions_and_intervals():
    c, v, d, z, slot, guard = example()
    rows = np.array([0, 0])
    cols = np.array([0, 1])
    raw = base_features(c, guard, ["Why now?"], rows)
    basic = Features(("zero",), np.zeros((1, 2, 1)), None, None, None, None)
    word = v + 123
    likelihood = np.arange(1, len(TERMS) + 1).reshape(1, -1)
    for i, k in enumerate(("direct", "tangent", "integral")):
        r = regional_input(z, d, v, slot, word, likelihood, k, basic)
        assert r.x[0, 0, r.names.index("mag_az_inside_mean")] == word[:, i, 0].mean()
        assert r.x[0, 0, r.names.index("az_inside_mean")] == v[:, 0, 0].mean()
        assert list(r.x[0, :, r.names.index("conditional_abs_ll")]) == [1, 0]
        s = interval_input(c, rows, cols, slot, z, v, word, k, raw)
        j = s.names.index("mag_word_inside_inside")
        assert s.x[0, j] == word[:2, i, 0].mean()
        assert s.x[0, s.names.index("word_inside_inside")] == v[:2, 0, 0].mean()
        assert np.all(s.x[3:, j] == 0)
