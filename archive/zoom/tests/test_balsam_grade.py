import numpy as np

from src.balsam_grade import TRANSITIONS, results, tally, transitions
from src.lilac import ANSWERS


def test_history_does_not_change_until_distinct_evidence():
    raw = [
        dict(
            PassageID=str(i // 4),
            QuestionID=1,
            PassageEditID=i % 4,
            sentence2="q",
            label=ANSWERS[int(i % 4 == 2)],
        )
        for i in range(8)
    ]
    raw[-1]["label"] = "other"
    v = np.zeros((8, 4, 4, 87), "u1")
    v[2, 2:, 0, 0] = 1
    v[2, 2:, 2, 0] = 1
    v[6, 3, 0, 0] = 1
    p = [{"index": i} for i in range(4)]
    d = tally(raw, v, p)
    rows, _, x = results(d, p, draws=30)
    key = dict(metric="available", target="history", against="omit", width=112)

    def pick(a):
        return next(q for q in a if all(q[k] == y for k, y in key.items()))

    assert pick(rows)["delta"] == 50 and pick(x)["history_only"] == 1
    key["width"] = 48
    assert pick(rows)["delta"] == 0 and pick(x)["neither"] == 2
    z = np.eye(3)[v[:, :, 0, 0]]
    assert transitions(raw, z)[TRANSITIONS.index("yes_to_no"), 0] == 2
