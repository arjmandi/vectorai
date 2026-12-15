import os
import shutil

import numpy as np
import pytest

from src.collection import Collection

pytest.importorskip("pybind11")
pytestmark = pytest.mark.skipif(
    not shutil.which(os.environ.get("CXX", "c++")), reason="Needs C++ compiler"
)


def test_stable_shelf():
    source = {
        f"volume {i}": [
            f"Scene {j} began with {title} and words written in a notebook." for j in range(34)
        ]
        for i, title in enumerate(["daisy", "daffodil", "rose", "iris"])
    }
    s = Collection(source)
    questions = [
        ("a daisy", "notebook"),
        ("an iris", "began"),
        ("a rose", ""),
        ("words written", "daffodil"),
    ]
    trial, _, _ = s.plan(questions)
    assert np.allclose(trial.posterior.sum((1, 2)), 1.0)
    for tag in ("fixed", "batch", "greedy", "nested", "price"):
        result, _ = s.search(questions, 8, tag)
        if tag != "price":
            assert sum(map(len, result)) == 8 * len(questions)
        for pair, views in zip(questions, result, strict=True):
            for v in views:
                assert v.text == " ".join(source[v.book][v.start : v.stop])
            if tag == "price":
                assert views == s.zoom(*pair).at_price(s.reader.prices["8"])
    old = None
    for level in [1, 3, 5, 8, 16]:
        result, _ = s.search(questions, level)
        if old is not None:
            for x, y in zip(old, result, strict=True):
                assert x == y[: len(x)]
        old = result
    with pytest.raises(ValueError):
        s.zoom("", "")
    with pytest.raises(ValueError):
        s.search(questions, 2, "price")
    with pytest.raises(ValueError):
        Collection({"title": ["The tree."] * 10})
