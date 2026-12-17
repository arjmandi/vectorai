import numpy as np

from experiments.council_results import fixed_competition, samples


def test_rebuild_each_pair():
    def block(z, c):
        rows = []
        for i, k in enumerate(z):
            rows.append(
                dict(
                    article=i,
                    n=10,
                    difficult=6,
                    ops=c,
                    same=k,
                    hard=1,
                    correct=3,
                    fixed=0,
                    lost=0,
                    layers=10,
                    exits=0,
                )
            )
        return rows

    records = {
        "cheap": block([3, 5], 7),
        "long": block([9, 7], 9),
        "special": block([4, 10], 9),
        "active": block([7, 9], 8),
    }
    sample = samples(records, 2, 100)
    x, y = fixed_competition(["cheap", "long", "special"], ["active"], ["active"], "same", sample)
    assert (
        x["active"].left == "cheap"
        and x["active"].right == "long"
        and np.isclose(x["active"].weight, 0.5)
    )
    assert set(y["active"]) == {0.6, 0.75}
    assert (y["active"] == 0.75).sum() > 1
