import json

import numpy as np

from src.coverage import choose
from src.data import OUT

from .claim_eval import forecast
from .claim_fit import Batch


def prices():
    d = Batch("cal")
    z, _, _, likelihood, _ = forecast(d)
    ids, values, _ = choose(d.x, d.hi, z, tuple(range(1, 17)), "greedy", start=d.lo)
    delta = np.diff(values * likelihood[:, None], axis=1)
    assert (np.diff(delta, axis=1) <= 1.0e-10).all()
    rank = np.sort(delta.ravel())[::-1]
    result = {}
    for k in (3, 5, 8, 12):
        p = (k - 1) * len(z)
        boundary = float(0.5 * (rank[p - 1] + rank[p]))
        result[k] = boundary
        print(k, boundary, 1 + (delta > boundary).sum() / len(z))
    (OUT / "claims-price.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    prices()
