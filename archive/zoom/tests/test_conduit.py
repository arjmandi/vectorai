import numpy as np
import pytest
from scipy.special import softmax

from src.conduit import ITEMS, TEMPERATURES, uncertainty
from src.pointer import anchors


@pytest.mark.parametrize("m", [1, 2, 17, 30, 31, 86])
def test_span_distribution(m):
    rng = np.random.default_rng(m)
    n = 9
    lengths = rng.integers(1, m + 1, n)
    raw = rng.normal(size=(n, m, 3)).astype("f2")
    raw[0] = 0
    raw[np.arange(m) >= lengths[:, None]] = -1e4
    q = anchors(raw)
    f = uncertainty(raw, lengths, q)
    for i, k in enumerate(lengths):
        a, b = q[i, :2].astype(int)
        pairs = [(j, h) for j in range(k) for h in range(j + 1, min(k, j + 30) + 1)]
        logits = [float(raw[i, j, 0]) + float(raw[i, h - 1, 1]) for j, h in pairs]
        for t, temp in enumerate(TEMPERATURES):
            p = softmax(np.asarray(logits) / temp)
            expected = 0
            for prob, (j, h) in zip(p, pairs, strict=True):
                expected += prob * 2 * max(0, min(h, b) - max(j, a)) / (h - j + b - a)
            result = dict(zip(ITEMS, f[i, t * len(ITEMS) : (t + 1) * len(ITEMS)], strict=True))
            assert abs(result["mass"] - p.max()) < 1e-6
            assert abs(result["entropy"] + p @ np.log(p)) < 1e-6
            assert abs(result["f1"] - expected) < 1e-6
    q[0, 0] += 1
    with pytest.raises(ValueError):
        uncertainty(raw, lengths, q)
