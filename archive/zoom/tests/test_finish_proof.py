from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import zstandard as zstd

from src.finish_field import Field, windows
from src.finish_proof import check, dumps, main, read, record
from src.finish_tree import search


@pytest.mark.parametrize("seed", range(56))
def test_round_trip_binary_menus(tmp_path, seed):
    g = np.random.default_rng(seed)
    n = 6
    f = Field(g.random(n), g.random(n) * 0.08, g.random(4))
    menus = [windows([3, 5], g.dirichlet([1, 1]), 0.5) for i in range(n)]
    tree, answer = search(f, menus, 21, 32, 40)
    data = record(seed, f, menus, 21, tree, answer, 40)
    file = Path(tmp_path) / "proof.zst"
    file.write_bytes(zstd.ZstdCompressor(level=3).compress(dumps(data)))
    (restored,) = read(file)
    assert check(restored) == answer
    assert main(file)[21][0] == 1
    bad = deepcopy(restored)
    bad["result"]["lower"] += 1
    with pytest.raises(ValueError):
        check(bad)
    bad = deepcopy(restored)
    bad["options"][0][0][0] = -1
    with pytest.raises(ValueError):
        check(bad)
    bad = deepcopy(restored)
    bad["proof"] = []
    with pytest.raises(ValueError):
        check(bad)


def test_equal_interchangeable_sources():
    f = Field(np.ones(3), np.ones(3), np.ones(4))
    menus = [windows([1], [1.0]) for _ in range(3)]
    tree, answer = search(f, menus, 2, 128, 40)
    assert answer.exact
    assert check(record(1, f, menus, 2, tree, answer, 40)) == answer
