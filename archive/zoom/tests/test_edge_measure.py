from types import SimpleNamespace

import numpy as np
import pytest

from src.edge_data import Article, Mention
from src.edge_law import Law
from src.edge_measure import Inventory, breaches, contrasts
from src.edge_sentence import aligned, ordered, sentences


def test_slots():
    task = Inventory(
        [3, 1, 2],
        [0, 1, 96, 193, 672, 673],
        seen=[96],
        allowed=[0, 1],
        frequent=[0],
    )
    row, bydoc = task.evaluate([0, 96, 192, 193, 194, 289, 673])
    assert task.filter([0, 96, 192, 193, 194]).tolist() == [0, 96, 192, 193]
    assert row["predicted"] == 6 and row["truth"] == 6 and row["ok"] == 4
    np.testing.assert_array_equal(bydoc, [[5, 4, 3], [0, 0, 0], [1, 2, 1]])
    assert row["seen"] == 1
    assert row["f1"] == 2 / 3 and row["ign"] < row["f1"]
    assert row["requests"] == 12 and row["positive"] == 5
    assert row["multiple"] == 1 and row["complete_multi"] == 1
    assert row["exact"] == 2 and row["hit"] == 3
    assert row["false"] == 1 and row["empty"] == 7
    assert row["right_pair_wrong_property"] == 1 and row["wrong_property_fraction"] == 0.5
    assert row["tail_truth"] == 3 and row["tail_ok"] == 2
    perfect, data = task.evaluate(task.truth)
    assert perfect["f1"] == 1 and perfect["positive_exact"] == 1
    assert task.evaluate([])[0]["f1"] == 0
    effects = contrasts({"c": data, "d": bydoc}, {"method": "d", "main": "c"}, draws=180)
    assert len(effects) == 1 and effects[0]["change"] == pytest.approx(1 / 3)
    assert effects[0]["lower"] >= 0
    with pytest.raises(ValueError):
        task.evaluate([0, 0])
    with pytest.raises(ValueError):
        task.evaluate([768])


def test_transitive_counts():
    p = Inventory([3], [], frequent=[0])
    freq = np.zeros((96, 192), int)
    freq[0, 97] = 50
    freq[1, 2] = 50
    law = Law(np.full(96, 50, int), freq)
    rev = p.reverse()
    assert breaches(np.array([0]), rev, law)["obligations"] == 2
    assert breaches(np.array([0]), rev, law)["violations"] == 2
    r = breaches(np.array([0, 193]), rev, law)
    assert (r["obligations"], r["triggers"], r["violations"]) == (3, 2, 2)
    assert not breaches(np.array([0, 193, 194]), rev, law)["violations"]


def test_attach():
    a = Mention(0, 0, 1, "", "Kim")
    b = Mention(0, 3, 4, "", "she")
    c = Mention(0, 2, 3, "", "Oz")
    doc = Article("Oz", (("Kim", "entered", "Oz", "she", "said"),), ((b, a), (c,)))
    u, v = tuple(sentences(doc, 7, 85))
    assert u.subject == "Kim" and u.objects == ((85, 12, 14),)
    assert v.subject == "Oz" and v.objects == ((86, 0, 3), (86, 15, 18))
    record = SimpleNamespace(left=[0, 0, 4, 12], right=[0, 3, 11, 14])
    assert aligned(u, record) == ((85, 3, 3),)
    assert aligned(v, record) == ((86, 1, 1),)
    x, y = ordered({123: 1.0, 36: -3.0})
    assert x.tolist() == [36, 123] and y.tolist() == [-3.0, 1.0]
