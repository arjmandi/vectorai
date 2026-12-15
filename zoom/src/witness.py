"""Protect the addresses behind a summary even when compulsory context is expensive."""

import numpy as np

from .witness_kernel import kernel


def mask(n, ids):
    result = np.zeros(n, bool)
    if len(ids):
        a = np.asarray(ids)
        if (
            a.ndim != 1
            or not np.issubdtype(a.dtype, np.integer)
            or (a < 0).any()
            or (a >= n).any()
            or (a[1:] <= a[:-1]).any()
        ):
            raise ValueError("Supply unique, increasing source positions")
        result[a] = True
    return result


def closure(scope, ids):
    # A simple path in a chain moves in only one direction.
    x = mask(scope.n, ids)
    for i in range(len(x) - 1):
        if scope.right[i] and x[i]:
            x[i + 1] = True
    for i in range(len(x) - 2, -1, -1):
        if scope.left[i] and x[i + 1]:
            x[i] = True
    return np.flatnonzero(x).tolist()


def chunks(ids):
    if not len(ids):
        return []
    return np.split(np.asarray(ids), np.flatnonzero(np.diff(ids) != 1) + 1)


def feasible(ids, cap, runs, minimum):
    bins = chunks(ids)
    return len(ids) <= cap and len(bins) <= runs and all(len(b) >= minimum for b in bins)


def repair(scope, lengths, old, cap, runs, minimum, required=(), method="exact"):
    lengths = np.asarray(lengths)
    if (
        lengths.ndim != 1
        or not np.issubdtype(lengths.dtype, np.integer)
        or (lengths <= 0).any()
        or lengths.sum() != scope.n
        or cap < 0
        or runs < 1
        or minimum < 1
        or method not in ("exact", "longest", "greedy", "always")
    ):
        raise ValueError("Invalid sentences, method or limits")
    ref = mask(scope.n, old)
    mandatory = mask(scope.n, required)
    prior = np.flatnonzero(ref | mandatory)
    z = closure(scope, prior)
    if method != "always" and feasible(z, cap, runs, minimum):
        return z, 0
    if method in ("longest", "greedy"):
        selected = closure(scope, required)
        if not feasible(selected, cap, runs, minimum):
            raise ValueError("Greedy repair requires a feasible initial view")
        blocks = chunks(old)
        if method == "longest":
            blocks = sorted(blocks, key=lambda x: -len(x))
        for r in blocks:
            proposal = closure(scope, np.union1d(np.asarray(selected, int), r))
            if feasible(proposal, cap, runs, minimum):
                selected = proposal
        return selected, -1
    end = np.zeros(scope.n, bool)
    end[lengths.cumsum() - 1] = True
    selected, hits, words, count = kernel().choose(
        ref, mandatory, scope.right, scope.left, end, cap, runs, minimum
    )
    ips = mask(scope.n, selected)
    if (
        scope.omitted(selected)
        or not feasible(selected, cap, runs, minimum)
        or not ips[mandatory].all()
        or int((ips & ref).sum()) != words
        or len(np.unique(np.repeat(np.arange(len(lengths)), lengths)[ips & ref])) != hits
    ):
        raise ArithmeticError("Incomplete witness")
    return selected, count
