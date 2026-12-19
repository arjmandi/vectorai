from dataclasses import replace

import numpy as np
import pytest

from src.yardstick import EXTRA, PROFILES, pack
from src.yardstick_grade import columns, intact
from tests.test_tilt import example


@pytest.mark.parametrize("seed", range(7))
def test_exact(seed):
    rng = np.random.default_rng(seed)
    _, _, book = example(seed + 700, n=32)
    book = replace(book, article=np.arange(book.n) % 4, quality=rng.random(book.quality.shape))
    codes = rng.integers(16, size=(len(PROFILES), book.n, 5, 9), dtype=np.uint8)
    codes[:, :, :, 0] = 0
    codes[:, :, 0, 8] = 2 * book.winner + 1
    count, arr = pack(book, codes)
    intact(count, arr)
    cols = columns(arr, count.sum(0).tolist())
    assert len(cols) == len(EXTRA)
    for j in (0, 1, 7, 9, 151, 444, 788, 1113, 1240, len(EXTRA) - 1):
        m, k = divmod(j, 45)
        z, h = divmod(k, 9)
        out = codes[m, :, z, h]
        observed = book.score(np.full(book.n, 255, np.uint8), out)
        observed["reads"] = np.full(book.n, h)
        assert book.columns(observed) == cols[j]
    arr[0, 0, 2] += 1
    with pytest.raises(ValueError):
        intact(count, arr)
