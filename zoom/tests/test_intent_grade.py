import numpy as np

from experiments.intent_grade import PRIMARY, differences, split


def test_partial_split():
    rows = [
        dict(question=f"Who is the director of Film {j}?", context=[(f"Film {j}", [])])
        for j in range(1000)
    ]
    folds = split(rows)
    assert folds["first"].sum() == 4
    assert (folds["diagnostic"] | folds["remainder"] | folds["first"]).all()
    assert not (folds["remainder"] & folds["diagnostic"]).any()
    assert not (folds["remainder"] & folds["first"]).any()
    assert not folds["unseen_mask"].any()


def test_shared_title_bootstrap():
    x = np.arange(60).reshape(15, 4) / 100
    arrays = {k: x.copy() for a, b, _ in PRIMARY for k in (a, b)}
    labels = [i // 3 for i in range(15)]
    chosen = dict(remainder=np.arange(15) >= 5)
    arrays[PRIMARY[0][1]][:, 0] += 0.2
    table = differences(arrays, labels, chosen, count=512)
    assert len(table) == 8
    assert table[0]["n"] == 10 and table[0]["groups"] == 4 and table[-1]["groups"] == 5
    assert abs(table[0]["adjusted_high"] + 0.2) < 1e-10
    assert abs(table[0]["low"] + 0.2) < 1e-10
    assert table[1]["delta"] == 0 and table[-1]["delta"] == 0
