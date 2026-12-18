import numpy as np

from src.cumin_pair import pool, report


def test_repeated_titles_and_answer_changes():
    labels = ["x", "y", "x", "x", "z"]
    result = np.array([[1, 0, 1, 1, 0], [1, 1, 1, 0, 1], [1, 1, 1, 0, 1], [1, 1, 1, 0, 1]]).T
    values = np.concatenate(
        (
            np.repeat(result[..., None], 4, axis=2),
            (result > result[:, :1])[..., None],
            (result < result[:, :1])[..., None],
        ),
        axis=2,
    )
    d = dict(steps=[0, 5, 10, 20])
    for key in ("all", "uncut", "cropped"):
        d[key] = pool(labels, values.reshape(5, -1))
    assert d["all"][:, 0].sum() == 5 and len(d["all"]) == 3
    rows = report(d, draws=500)
    assert all(r["gain"] == 20 and r["lost"] == 1 and r["gained"] == 2 for r in rows)
