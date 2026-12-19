import numpy as np

from src.catnip_features import Store, design, make_fold, supervised
from src.lilac import Input


def test_independent_inputs():
    questions = [
        Input("The green light " + s + " on. She left. It rained.", "Could the light have lit?")
        for s in ("was", "was not", "was nowhere near", "remained")
    ]
    z = Store.from_rows(questions)
    check = Store.from_rows(list(reversed(questions)))
    assert np.array_equal(z.x[z.location(2)], check.x[check.location(1)])
    assert z.x[z.location(1), 1].sum() == 1
    assert z.x[z.location(0), 1].sum() == 0
    predictions = np.ones((len(z.x), 3)) * 0.75
    x = design(z.x, predictions)
    assert np.isfinite(x).all()
    g = make_fold(["A", "B", "C", "A", "D", "E", "F", "F"])
    assert g[0] == g[3] and g[-1] == g[-2]
    raw = [
        dict(
            PassageID="book",
            QuestionID=1,
            PassageEditID=i,
            sentence2=q.question,
            label="yes" if i in (0, 3) else "no",
        )
        for i, q in enumerate(questions)
    ]
    edge, group, goal, y = supervised(z, raw)
    assert group.tolist() == [[0, 1, 2, 3]] and goal[0].bit_count() == 4
    assert (edge[::3] > 0).all() and (y[::3] == 1).all()
    assert y.sum() == 8
