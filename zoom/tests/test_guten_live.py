from collections import Counter

import numpy as np
import pytest

from experiments.guten_live import READERS, orders
from src.guten_service import Index
from tests.test_guten_service import book


def test_experiment_order():
    values = list(orders(list(range(60))))
    assert sorted(k for k, _ in values) == list(range(60))
    for j in range(0, 60, len(READERS)):
        schedule = [v for _, v in values[j : j + len(READERS)]]
        assert all(set(v) == set(READERS) for v in schedule)
        assert all(Counter(v) == Counter(READERS) for v in zip(*schedule, strict=True))
    with pytest.raises(ValueError):
        list(orders(list(range(15))))


def test_no_control_inputs():
    shelf = Index.open(*book())
    rng = np.random.default_rng(42)
    query = rng.normal(size=(1, 384)).astype("f2")
    plan = shelf.initial(["who?"], query)
    assert not any(key.startswith("reply") or "grid" in key for key in plan)
