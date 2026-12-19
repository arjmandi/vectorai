"""Fitting-only opportunities at measured quote prefixes and observed word cuts."""

import numpy as np
from scipy.special import expit

from .guten import WIDTHS, check
from .hazel import END, MAX
from .hazel_flow import edges, laws, make

COUNT = 4
POLICIES = ("direct", "greedy", "per_token", "legal")


def survive(ends, terminal):
    """Stop masses, residual survival and comparison to direct discrete hazards."""
    check(ends.ndim == 2 and ends.shape == (len(terminal), 2) and terminal.dtype == bool)
    z = ends[:, 0].astype("d") - ends[:, 1]
    rate = np.where(terminal, 0.0, np.logaddexp(0, z))
    survival = np.exp(-np.r_[0.0, rate.cumsum()])
    m = survival[:-1] * (-np.expm1(-rate))
    h = np.where(terminal, 0.0, expit(z))
    p = np.r_[1.0, np.cumprod(1 - h)]
    gap = max(np.max(abs(p - survival)), np.max(abs(m - p[:-1] * h), initial=0.0))
    check(abs(survival[-1] + m.sum() - 1) < 1e-12 and gap < 1e-12)
    check(np.all(m[terminal] == 0))
    return m, survival[-1], float(gap)


def ranking(tree, logp):
    by_word, streams, _ = laws(tree, logp)
    q = 0
    picks = []
    for _ in range(MAX):
        children = list(tree.edges[q].values())
        if children:
            q = children[int(np.argmax(logp[np.asarray(children) - 1]))]
        picks.append(tree.members[q][0])
    nodes = tree.reached[:, 1:]
    sizes = np.array([len(x) for x in tree.members])[nodes]
    depths = np.array([len(x) for x in tree.tokens])[nodes]
    check((depths > 0).all() and (sizes > 0).all())
    average = streams[nodes, 0] / depths - np.log(sizes)
    choices = np.stack(
        (by_word[..., 0].argmax(0), picks, average.argmax(0), by_word[..., 1].argmax(0))
    )
    check(choices.shape == (len(POLICIES), MAX) and (choices >= 0).all())
    return choices, np.exp(by_word[:, -1, 1])


def reachable(g, ref, p, start, stop):
    """The cheapest continuous evidence interval starting exactly at this site."""
    valid = [(x, y) for x, y, k in ref if k == p]
    match = [(x, y) for x, y in valid if start <= x < y <= stop]
    z = dict(
        same=int(bool(valid)),
        start=int(any(x == start for x, _ in valid)),
        near=int(any(abs(x - start) <= 5 for x, _ in valid)),
        sentence=int(start == g.bounds[g.sentence[start]]),
    )
    for k in WIDTHS:
        z["plain_" + str(k)] = int(any(y - start <= k for x, y in match))
        closed = [g.close(start, y) for x, y in match]
        z["guard_" + str(k)] = int(any(b - a <= k for a, b in closed))
        z["bounded_" + str(k)] = int(
            any(b - a <= k and a == start and b <= stop for a, b in closed)
        )
    return z


def first(row, data, g, ref):
    _, pieces, items, tree = make(row)
    check(np.array_equal(data["edges"], edges(tree)))
    choices, legal = ranking(tree, data["logp"])
    chosen = data["nominated"][0]
    check(np.array_equal(chosen, np.argsort(-legal, kind="stable")[:4]))

    def geometry(j):
        a, i, _, p = map(int, items[j, :4])
        k, b, c, _, _ = pieces[i]
        check(p == k and b <= a < c)
        return a, p, b, c

    def marks(j):
        a, p, b, c = geometry(j)
        record = reachable(g, ref, p, a, c)
        record["any_piece"] = int(any(k == p and b <= x < y <= c for x, y, k in ref))
        return record

    located = [[marks(j) for j in v] for v in choices]
    direct = [marks(j) for j in chosen]
    joint = {k: max(v[k] for v in direct) for k in direct[0]}
    terminal = data["cuts"][:, 3] == END
    traced = []
    for j in chosen:
        a, p, b, c = geometry(j)
        mask = data["cuts"][:, 0] == j
        length = data["cuts"][mask, 1]
        term = terminal[mask]
        check(np.all(np.diff(length) > 0) and len(length) > 0 and a + length[-1] <= c)
        prob, tail, error = survive(data["ends"][mask], term)
        y = int(length[prob.argmax()]) + a if prob.max() > 0 else -1
        exact = [u for x, u, k in ref if k == p and x == a]
        all_ends = [u for x, u, k in ref if k == p and a <= x]
        cuts = length + a
        right = set(cuts[~term])
        traced.append(
            dict(
                measured=int(bool(right)),
                observed=int(tail < 0.5),
                forced=int(term.sum()),
                cuts=len(length),
                survivor=tail,
                spike=prob.max(),
                gap=error,
                both_possible=int(any(u in right for u in exact)),
                right=int(y in all_ends),
                close=int(any(abs(y - u) <= 2 for u in all_ends)),
                both=int(y in exact),
                contained=int(any(u <= y for u in all_ends)),
                nominal_mass=legal[j],
            )
        )
    joint.update(
        possible=int(bool(ref)),
        visible=int(any(p == k and b <= x < y <= c for p, b, c, _, _ in pieces for x, y, k in ref)),
    )
    joint.update(
        {
            "end_" + k: max(v[k] for v in traced)
            for k in ("both_possible", "both", "contained", "right", "close")
        }
    )
    joint["selected_mass"] = legal[chosen].sum()
    return located, traced, joint
