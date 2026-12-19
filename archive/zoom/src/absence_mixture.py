"""Static lotteries at the realized cost. All mixtures pool counts before taking a ratio."""

from itertools import combinations

import numpy as np


def envelope(tp, given, truth, price, at, exact=False):
    """Last axis gives the competing policies. Randomization is independent of request."""
    tp, given, price = np.broadcast_arrays(tp, given, price)
    truth, at = np.broadcast_arrays(truth, at)
    if tp.shape[:-1] != truth.shape or tp.ndim < 1 or tp.shape[-1] == 0:
        raise ValueError("Check policy-count dimensions")
    answer = np.full(at.shape, -np.inf)
    iout = np.full(at.shape, -1, dtype=int)
    jout = iout.copy()
    portion = np.zeros(at.shape)

    def try_mix(i, j, u, eligible):
        share = np.clip(u, 0.0, 1.0)
        total = truth + given[..., i] + share * (given[..., j] - given[..., i])
        correct = tp[..., i] + share * (tp[..., j] - tp[..., i])
        f = np.divide(2.0 * correct, total, out=np.zeros(at.shape), where=total > 0.0)
        better = eligible & (f > answer)
        answer[better] = f[better]
        iout[better] = i
        jout[better] = j
        portion[better] = share[better]

    for i in range(tp.shape[-1]):
        p = price[..., i]
        try_mix(i, i, np.zeros(at.shape), p == at if exact else p <= at)
    for i, j in combinations(range(tp.shape[-1]), 2):
        a, b = price[..., i], price[..., j]
        use = (a != b) & (np.minimum(a, b) <= at) & (np.maximum(a, b) >= at)
        u = np.divide(at - a, b - a, out=np.zeros(at.shape), where=use)
        try_mix(i, j, u, use)
    if (iout < 0).any():
        raise ValueError("No feasible policy mixture")
    return answer, iout, jout, portion
