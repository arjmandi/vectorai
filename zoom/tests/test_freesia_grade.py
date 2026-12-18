from types import SimpleNamespace

import numpy as np
import pytest

from src.freesia_grade import CHANGES, METRICS, PATH, grade, inspect, trace, transition
from src.guten import Shelf


def test_grade_counts_output_multiplicity_and_normalized_blanks():
    x = grade("A red day?", "Red RED white, blue.", "red blue", ("Blue text",), False, 0, 9, 4)
    assert x["missing"] == 3 and x["absent"] == 1 and x["length"] == 4
    assert x["f1"] == 2 / 3 and x["miss_f1"] == x["f1"] and not x["em"]
    y = grade("Q?", "The.", "a", (), True, 1, 1, 48)
    assert y["capped"] and y["blank"] and not y["em"] and y["f1"] == 0


def test_expansion_can_hurt_an_answer_even_with_more_support():
    v = ["not possible", "POSSIBLE", "none"]
    a = [grade("what?", z, "not possible", (), False, int(i > 0), 1, 1) for i, z in enumerate(v)]
    s = trace(v, a, [True, True])
    assert s["drop"] and s["both_drop"] and s["support_gain_f1_drop"]
    t = transition(a[0], a[1], v[0], v[1], True)
    assert t["cue_lost"] and t["loss"] and not t["same_normalized"]


def test_evidence_keeps_exact_coordinates_for_each_question():
    shelf = Shelf.build(["Before", "Never left."])
    names = ("item", "displaced", "blank")
    runs = np.empty((30, 3, 3), object)
    runs.fill(())
    for i in range(30):
        for j in (0, 1):
            runs[i, j, 0] = ((0, 1),)
            runs[i, j, 1] = runs[i, j, 2] = ((0, 3),)
    ids = np.arange(90).reshape(30, 3)
    table = ids[:, np.array([[0, 1, 1], [0, 1, 1], [2, 2, 2]])]
    view = dict(
        names=names,
        question=np.repeat(np.arange(30), 3),
        lookup=table,
        size=np.array([1, 3, 0])[table % 3],
        pieces=np.array([1, 2, 0])[table % 3],
        capped=np.zeros(90),
        inlen=np.full(90, 16),
        outlen=np.full(90, 2),
    )
    hits = np.tile([0, 1, 1], (30, 1, 1))
    inputs = (
        shelf,
        [SimpleNamespace(target="never left")] * 30,
        [((1, 3, 1),)] * 30,
        ["Q?"] * 30,
        ["no"] * 30,
        view,
        names,
        runs,
        ["no", "yes", ""] * 30,
    )
    a, b, c = inspect(*inputs, hits)
    assert a[1, 1, METRICS.index("support")] == 30
    assert a[2, 0, METRICS.index("blank")] == 30
    assert b[0, 0, 1, CHANGES.index("loss")] == 30
    assert c[0, PATH.index("support_gain_f1_drop")] == 30
    with pytest.raises(ValueError):
        inspect(*inputs, 1 - hits)
