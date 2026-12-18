import numpy as np

from src.palmetto_grade import KNOWN, PRIOR, competitions, crossing
from src.palmetto_options import FAMILIES, MENU


def test_changed_unknowns_and_group_counts():
    raw = [
        dict(PassageID="p", QuestionID=i // 2, PassageEditID=i % 2, sentence2="same", label=t)
        for i, t in enumerate(("yes", "don't know", "no", "no", "don't know", "outside"))
    ]
    direct = [0, 0, 1, 1, 2, 2]
    next_ = [0, 2, 1, 2, 0, 1]
    z = np.tile(np.array([direct, next_]).T[:, None, :], (1, 4, 1))
    v = crossing(raw, z, 0)
    assert not v[:, 0, 3:].any()
    assert (v[1:] == v[0]).all()
    assert dict(zip(KNOWN, v[0, 1], strict=True)) == dict(
        unknown=2,
        issued=2,
        correct=1,
        gained=1,
        lost=1,
        lost_binary=1,
        regained_binary=0,
        different=4,
        added_groups=1,
        lost_groups=1,
    )


def test_control_envelope_and_attribution():
    picked = {k: next(i for i, s in enumerate(MENU) if s.eligible(k)) for k in FAMILIES}
    a = competitions(picked, len(MENU) + PRIOR)
    assert len(a) == 22
    complete = next(r for r in a if r[0] == "area" and r[2] == "all_direct")
    assert len(set(complete[3])) == 2727
    assert picked["area"] not in complete[3] and picked["direct"] in complete[3]
    assert set(complete[3]) >= set(range(len(MENU), len(MENU) + PRIOR))
    matrix = next(r for r in a if r[2] == "matched_matrix")
    assert len(matrix[3]) == 1
    assert MENU[matrix[3][0]] == MENU[picked["area"]].matched("matrix")
