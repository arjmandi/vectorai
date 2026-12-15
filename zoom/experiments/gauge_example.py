"""A matched word can be lost even when no original coordinate clips."""

import numpy as np

from src.gauge import BASIS, D, N, extend, modes, unit
from src.gauge_backend import Program, release
from .gauge_read import save


def pair():
    x = np.r_[np.full(6, 8), np.ones(90)] / np.sqrt(474)
    z = np.r_[np.zeros(6), np.tile([-1, 1], 45)] / np.sqrt(90)
    y = np.ones(D) / np.sqrt(D)
    c = 0.8 * x + 0.6 * z
    q = np.tile(x, (N, 1)).astype("f")
    d = np.vstack([x, y, c] + [-x] * 14).astype("f")
    p = np.r_[0, np.arange(2, 18)]
    truth = x @ np.array([x, y, c]).T
    return q, d, p, truth


def report():
    release()
    q, d, p, truth = pair()
    table = []
    for basis in BASIS:
        case = extend(basis, d, unit(d))
        ask = extend(basis, q, unit(q))
        reader = Program(case, p)
        idx, dist, _ = reader.search(ask, 0.0)
        scores = 1 - dist[:2] * modes(basis)[0].distance_scale / N
        if sorted(idx[:2]) != [0, 1] or truth[1] >= truth[2] or truth[2] >= truth[0]:
            raise ArithmeticError("Unexpected counterexample")
        a, b = scores[np.argsort(idx[:2])]
        table.append(
            dict(
                basis=basis,
                returned=int(idx[0]),
                first=a,
                second=b,
                exact=truth[0],
                decoy=truth[1],
                intermediate=truth[2],
            )
        )
    return table


if __name__ == "__main__":
    save("example", report())
