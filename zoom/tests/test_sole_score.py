import numpy as np
import pytest

from experiments.sheet_transfer import partition, summary
from src.sole_score import audit, choose, reliability, report


def test_precommit_selection():
    ref = [[0.55, 0.6, 0.5], [0.55, 0.5, 0.6]]
    scores = [[0.55, 0.5, 0.6], [0.54, 0.54, 0.54], [0.56, 0.53, 0.59]]
    assert choose(scores, [1, 2, 4], ref) == 1
    assert choose(scores, [1, 2, 4], np.array(ref) + 0.1) == 2
    assert choose(scores[1:2] * 2, [4, 1], ref) == 1
    with pytest.raises(ValueError):
        choose(scores, [1], ref)


def test_calibration_last_bin():
    a, b, total = reliability([0, 0.09, 0.97, 1.0], [1, 0, 1, 1], "x")
    assert a["bin"] == 0 and b["bin"] == 9
    assert b["n"] == 2 and a["observed"] == 0.5
    assert total["brier"] == pytest.approx((1 + 0.09**2 + 0.03**2) / 4)


@pytest.mark.parametrize("seed", range(60))
def test_decomposition(seed):
    rng = np.random.default_rng(seed)
    n = 1 + seed % 9
    records = []
    for _ in range(5):
        h = rng.random((n + 2, 6)) > 0.8
        h[0, :2] = True
        h[-1, :] = False
        h[:, -1] = False
        h[-1, -1] = True
        h[1, 0] = True
        t = 2 * h.any(0).astype(int)
        g = rng.integers(3, size=6)
        c = np.ones(len(h), dtype=bool)
        masks = rng.random((2, 3, n + 2)) > 0.3
        groups, hits, private = audit(h, t, g, c, masks)
        for i in range(6):
            expected = bool(h[:, i].any() and not np.delete(h[h[:, i]], i, axis=1).any())
            assert private[i] == expected
        for a in range(2):
            for b in range(3):
                true = sum(
                    t[i] == g[i] and t[i] != 0 and np.all(masks[a, b, h[:, i]]) for i in range(6)
                )
                assert hits[a, b, 0] == true
        records.append((groups, hits))
    count, value = map(np.stack, zip(*records, strict=True))
    draws = rng.multinomial(len(count), [0.2] * 5, size=50)
    scores, diffs = report(
        count, value, ["one", "two"], draws, [112, 256, 512], [("one", "two")], "all"
    )
    assert len(scores) == 48
    order = [0, 3, 1, 4, 5]
    sizes, points = partition(count[:, order], value[..., order])
    for row in summary(sizes, points, [0, 1], draws):
        (match,) = [t for t in diffs if t["group"] == row["group"] and t["cap"] == row["cap"]]
        for k in ("difference", "first", "lo", "hi", "n"):
            assert row[k] == pytest.approx(match[k])
