"""Independent, dense integer program and literal corner check on sampled requests."""

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


def direct(words, score, caps, nested):
    order = sorted(range(len(score)), key=lambda i: (-score[i], i))
    selected = set()
    out = []
    for limit in caps:
        if not nested:
            selected.clear()
        left = limit - sum(words[i] for i in selected)
        for i in order:
            if i not in selected and words[i] <= left:
                selected.add(i)
                left -= words[i]
        out.append([i in selected for i in range(len(words))])
    return np.array(out, bool)


def precedes(a, ia, b, ib):
    return (a > b) | ((a == b) & (ia < ib))


def dense(cost, fee, lower, upper, answer, caps, nested, kept):
    """Build the unreduced covering constraints, independently of native code."""
    assert np.array_equal(direct(cost, answer, caps, nested), kept)
    n, m = len(cost), len(fee)
    rows = []
    rhs = []
    prior = np.zeros(n, bool)
    for cap, selected in zip(caps, kept, strict=True):
        if not nested:
            prior[:] = False
        stage = np.flatnonzero(selected & ~prior)
        required = cap - cost[prior].sum() + 1 - cost
        for j in np.flatnonzero(~selected & (required > 0)):
            for paid, s in [(False, upper[j]), (True, answer[j])]:
                earlier = precedes(lower[stage], stage, s, j)
                deficit = required[j] - cost[stage[earlier]].sum()
                if deficit <= 0:
                    continue
                could = precedes(answer[stage], stage, s, j) & ~earlier
                coeff = np.zeros(n)
                coeff[stage[could]] = cost[stage[could]]
                if not paid and j < m:
                    coeff[j] = deficit
                assert not coeff[m:].any() and coeff.sum() >= deficit
                rows.append(coeff[:m])
                rhs.append(deficit)
        prior = selected.copy()
    if not rows:
        return np.zeros(m, bool), 0
    v = milp(
        fee,
        integrality=np.ones(m),
        bounds=Bounds(0.0, 1.0),
        constraints=LinearConstraint(np.array(rows), np.array(rhs), np.inf),
        options={"mip_rel_gap": 0.0},
    )
    if not v.success or abs(v.fun - np.round(v.fun)) > 1.0e-6:
        raise ArithmeticError("MILP did not certify")
    mask = v.x > 0.5
    assert np.all(np.asarray(rows) @ mask >= rhs)
    assert round(v.fun) == fee[mask].sum()
    return mask, len(rows)


def extremes(cost, lower, upper, actual, paid, caps, nested, claimed):
    # At each stage choose the adversarial completion that hurts incumbents
    # and advances outsiders. Earlier levels have already been certified.
    lo, hi = lower.copy(), upper.copy()
    idx = np.flatnonzero(paid)
    lo[idx] = actual[idx]
    hi[idx] = actual[idx]
    for j, wanted in enumerate(claimed):
        worst = np.where(wanted, lo, hi)
        got = direct(cost, worst, caps, nested)
        if not np.array_equal(got[j], wanted):
            return False
    return True


def independent(d, offer, center, lo, hi, caps, nested, answer, how_many=8):
    actual = center.copy()
    actual[:, : d.fee.shape[1]] = np.take_along_axis(offer, d._bins[:, :, None], axis=2)[:, :, 0]
    rng = np.random.default_rng(12884 + d.j)
    sample = rng.choice(len(actual), min(how_many, len(actual)), replace=False)
    for i in sample:
        y = answer.show[i]
        a = d.words[i], d.fee[i], lo[i], hi[i], actual[i], caps, nested, y
        x, rows = dense(*a)
        assert answer.tokens[i] == x @ d.fee[i]
        for plan in (x, answer.paid[i], answer.greedy[i]):
            assert extremes(d.words[i], lo[i], hi[i], actual[i], plan, caps, nested, y)
        yield dict(
            book=d.j,
            index=i,
            tokens=answer.tokens[i],
            rules=rows,
            solver_nodes=answer.nodes[i],
            different=int((x != answer.paid[i]).any()),
        )
