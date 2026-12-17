from collections import Counter

import numpy as np
import pytest

from experiments.pool_live import TRANSFER, board, rotation
from experiments.pool_select import select
from src.guten import Shelf
from src.pool import METHODS, memory, write_book
from src.pool_service import MODES, ONE, build, fingerprint
from tests.test_pool import Engine


@pytest.mark.parametrize("name", ONE)
def test_independent_memory(name):
    engine = Engine()
    engine.name, mode = name.split("_")
    shelf = Shelf.build(["Hello, here is a first sentence. " * 199, "More tokens."])
    archive, _ = write_book(engine, shelf)
    x, stats = build(name, engine, shelf)
    y = memory(archive, mode)
    assert all(np.array_equal(x[k], y[k]) for k in x)
    assert fingerprint(y) == stats["sha"]
    assert fingerprint(dict(passage=x["child"], child=x["passage"])) != stats["sha"]
    with pytest.raises(ValueError):
        fingerprint(dict(x, question=x["child"]))


def test_balanced_rotation():
    rows = list(zip(*(rotation(i) for i in range(60)), strict=True))
    assert len(rows) == len(MODES) == 5
    assert all(Counter(col) == {k: 12 for k in MODES} for col in rows)


def test_all_arms():
    gen = np.random.default_rng(42)
    shape = (16, len(METHODS), 30, 32)
    rows, choices = select(
        dict(
            initial=gen.normal(size=shape),
            reply=gen.normal(size=shape),
            bill=gen.integers(10, 30, shape),
        ),
        gen.random((*shape[:-1], 33, 3)) < 0.47,
    )
    tasks, primary = board(choices["choices"], choices["primary"], rows)
    assert primary in tasks and len(tasks) == 30
    for m in MODES:
        assert m + "." + TRANSFER in tasks
        arms = [rule.family for k, rule in tasks.values() if k == m]
        assert len(arms) == 6 and arms.count("fixed") == 4 + (m == "dense")
