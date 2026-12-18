from dataclasses import dataclass, replace

import numpy as np
import pytest

from src.caraway_reader import Sample
from src.cumin_read import check_lengths, enroll, new_values, verify_samples


def example():
    s = Sample(0, 6, 9, [101, 10, 102, 4, 5, 6, 102], 3, np.array([1, 0, 2]), 1)
    x = dict(
        data=np.array([[6, 9, 7, 3, 1, 7], [0] * 6]),
        ptr=np.array([0, 3, 3]),
        sizes=s.sizes,
        null=np.array([[1, 2], [0, 0]], "f"),
        score=np.array([[0.4, 0.1], [-10000, -10000], [0.6, 0.01]], "f"),
    )
    return s, x


def test_identical_prompt_geometry():
    s, x = example()
    key = verify_samples(x, [s])
    assert len(key) == 64 and key != verify_samples(x, [replace(s, ids=[101, 13, *s.ids[2:]])])
    for seq in ([s, s], [], [replace(s, begin=4)], [replace(s, sizes=s.sizes[::-1])]):
        with pytest.raises(ValueError):
            verify_samples(x, seq)


def test_replace_logits_only():
    s, x = example()
    d = check_lengths(x, x)
    new = d["score"].copy()
    new[0, 1] = 0.9
    y = new_values(x, {**d, "score": new})
    assert y["score"][0, 1] != x["score"][0, 1]

    @dataclass
    class Item:
        j: int
        chosen: list
        info: dict

    p = Item(0, [0, 1], x)
    q = enroll(p, y)
    assert q.info["score"][0, 1] == new[0, 1] and np.array_equal(p.info["data"], q.info["data"])
    new[1, 0] = 0
    with pytest.raises(ValueError):
        new_values(x, {**d, "score": new})
