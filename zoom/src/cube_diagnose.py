"""Verify the finite response surface, optimal paths and the cost of nesting."""

from fractions import Fraction
from itertools import product
from math import comb

from .cube import (
    direct,
    envelope,
    grid,
    levels,
    min_drop,
    parents,
    peak,
    predecessors,
    price,
    regret,
    response,
    size,
    spectrum,
)


def pack(items):
    return " ".join("-" if x is None else str(x) for x in items)


def inspect(v):
    v = tuple(v)
    if size(v) != 4 or any(not isinstance(x, Fraction) for x in v):
        raise ValueError("Check rational score table on four passages")
    anchor = v[0]
    a = spectrum(v)
    credit = price(a)
    if grid(a, 4) != v or credit != direct(v) or sum(credit) != v[-1] - anchor:
        raise ArithmeticError("Inconsistent exact spectrum")
    # Integrate each possible coordinate step once. Also check one nonbinary point.
    reconstruction = [anchor]
    for s in range(16):
        exposure = [(s >> j) & 1 for j in range(4)]
        scalar, gradient = response(a, exposure)
        if scalar != v[s]:
            raise ArithmeticError("Wrong continuous extension")
        if s:
            answers = [reconstruction[t] + gradient[(s ^ t).bit_length() - 1] for t in parents(s)]
            if set(answers) != {v[s]}:
                raise ArithmeticError("Nonconservative reconstructed derivative")
            reconstruction.append(answers[0])
    pt = tuple(Fraction(j, 5) for j in range(1, 5))
    true = 0
    for b in product((0, 1), repeat=4):
        weight = 1
        for bit, prob in zip(b, pt, strict=True):
            weight *= prob if bit else 1 - prob
        true += v[sum(k << i for i, k in enumerate(b))] * weight
    if true != response(a, pt)[0]:
        raise ArithmeticError("Inconsistent interior point")

    eps, pair, monotone = envelope(v)
    drop, order, witness = min_drop(v)
    c = regret(v)
    best = levels(v)
    orders = tuple(predecessors(15))
    if len(set(orders)) != 24:
        raise ArithmeticError("Missing or repeated route")
    regrets = [tuple(best[j] - v[s] for j, s in enumerate(r)) for r in orders]
    loss = [peak(v, r) for r in orders]
    if (
        2 * eps != max(loss)
        or drop != min(loss)
        or c.value != min(map(max, regrets))
        or c.sum_value != min(map(sum, regrets))
        or max(abs(x - y) for x, y in zip(v, monotone, strict=True)) != eps
        or any(monotone[t] > monotone[s] for s in range(1, 16) for t in parents(s))
        or pair[0] & pair[1] != pair[0]
        or v[pair[0]] - v[pair[1]] != 2 * eps
        or sum(best[j] - v[s] for j, s in enumerate(c.sum_path)) != c.sum_value
    ):
        raise ArithmeticError("Failed exhaustive path check")
    increases = [v[s] - v[t] for s in range(1, 16) for t in parents(s)]
    top = max(v[:-1])
    summary = dict(
        empty=float(anchor),
        full=float(v[-1]),
        gain=float(v[-1] - v[0]),
        missing_best=float(top),
        full_wins=int(v[-1] > top),
        full_loses=int(v[-1] < top),
        all_monotone=int(eps == 0),
        any_path=int(drop == 0),
        best_path=int(c.value == 0),
        mono_error=float(eps),
        path_error=float(drop / 2),
        nesting_regret=float(c.value),
        nesting_sum=float(c.sum_value),
        down=sum(x < 0 for x in increases),
        up=sum(x > 0 for x in increases),
        largest_step_drop=float(max(0, -min(increases))),
        good_orders=sum(x == 0 for x in loss),
        peak_random=float(sum(loss) / 24),
        negative=sum(x < 0 for x in credit),
        credit_l1=float(sum(map(abs, credit))),
    )
    certificate = dict(
        exact=pack(v),
        pair=pack(pair),
        monotone=pack(monotone),
        path=pack(order),
        peaks=pack(witness),
        regret=pack(c.path),
        cut=pack(sorted(c.reachable)),
        sum_path=pack(c.sum_path),
        coefficients=pack(a),
        integrated=pack(credit),
    )
    fits = []
    for k in range(5):
        approximation = grid(a, k)
        square = sum((x - y) ** 2 for x, y in zip(approximation, v, strict=True)) / 16
        energy = sum(x**2 for i, x in enumerate(a) if i.bit_count() == k)
        if square != sum(x**2 for i, x in enumerate(a) if i.bit_count() > k):
            raise ArithmeticError("Orthogonal expansion failed")
        fits.append(
            dict(
                degree=k,
                scalars=sum(comb(4, n) for n in range(k + 1)),
                energy=float(energy),
                mse=float(square),
                invalid=sum(not (0 <= x <= 1) for x in approximation),
                max_error=float(max(abs(x - y) for x, y in zip(approximation, v, strict=True))),
                match=sum(x == y for x, y in zip(approximation, v, strict=True)),
            )
        )
    return summary, certificate, fits
