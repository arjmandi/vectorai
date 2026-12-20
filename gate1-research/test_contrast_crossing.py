import numpy as np
import pytest
from contrast_crossing import reversal
from contrast_planes import compare


def test_reversal():
    rng = np.random.default_rng(411)
    for n in (2, 4, 8):
        bank = rng.normal(size=(n, 12))
        codes = [compare(bank, state=x)[0] for x in bank]
        for j, y in enumerate(bank):
            with pytest.raises(ValueError):
                reversal(bank, y, j)
            for k, x in enumerate(bank):
                if j == k:
                    continue
                level, a, b, margin = reversal(bank, x, j)
                assert a @ y - b >= margin - 1e-10
                assert a @ x - b <= -margin + 1e-10
                assert codes[j][: level - 1] == codes[k][: level - 1]
                assert codes[j][level - 1] != codes[k][level - 1]
