"""Certified-in-real-arithmetic quadrature of an unnormalized attention trajectory."""

import numpy as np

STEPS = tuple(2**i for i in range(9))
TOLS = (0.01, 0.001, 0.0001, 0.00001)


def update(a):
    return 1 - a * (1 - a * (0.5 - a * (1.0 / 6 - a / 24)))


def solution(gaps, bias, n):
    if (
        type(n) is not int
        or n < 1
        or n & (n - 1)
        or gaps.ndim != 2
        or not gaps.size
        or bias.shape != (gaps.shape[1],)
        or np.any(gaps < 0)
        or not np.isfinite(gaps).all()
        or not np.isfinite(bias).all()
    ):
        raise ValueError("Check shifted scores, multiplicities and dyadic resolution")
    a = np.asarray(gaps, dtype=float) / n
    step = update(a)
    err = np.minimum(1.0, (n / 120.0) * a**5 / step)
    power = step
    for _ in range(n.bit_length() - 1):
        power = power / power.max(axis=1, keepdims=True)
        power *= power
    b = bias.astype(float)
    out = power * np.exp(b - b.max())
    out /= out.sum(axis=1, keepdims=True)
    bound = np.einsum("ij,ij->i", out, err)
    if not np.all(np.isfinite(bound)):
        raise ArithmeticError("Unrepresentable numerical trajectory")
    return out, bound


def select(bounds, tol, steps=STEPS):
    if (
        bounds.ndim != 2
        or len(bounds) != len(steps)
        or not 0 < tol < 1
        or not np.isfinite(bounds).all()
    ):
        raise ValueError("Invalid trial matrix")
    hit = bounds <= tol
    first = np.argmax(hit, axis=0)
    first[~np.any(hit, axis=0)] = len(steps)
    chosen = np.array([*steps, 0])[first]
    work = np.cumsum([n.bit_length() - 1 for n in steps])
    squares = work[np.minimum(first, len(steps) - 1)]
    trials = np.minimum(first + 1, len(steps))
    return first, chosen, trials, squares


def chart(q, memory, exact, source):
    """Report one row for each choice, counting unsuccessful grids too."""
    x = q.astype(float) @ memory.k.astype(float).T / np.sqrt(q.shape[1])
    gaps = np.max(x, axis=1, keepdims=True) - x
    rows = []
    values = memory.v.astype(float)
    center = exact @ values
    for n in STEPS:
        p, bound = solution(gaps, memory.b, n)
        tv = 0.5 * np.sum(np.abs(p - exact), axis=1)
        if np.max(tv - bound) > 1.0e-10:
            raise ArithmeticError("Observed variation outside numerical margin")
        est = p @ values
        rows.append(
            np.column_stack(
                (
                    tv,
                    bound,
                    np.sum((est - center) ** 2, axis=1),
                    np.sum((est - source) ** 2, axis=1),
                )
            )
        )
    rows.append(np.column_stack((np.zeros((len(q), 3)), np.sum((center - source) ** 2, axis=1))))
    stack = np.stack(rows)
    signal = np.column_stack((np.sum(center**2, axis=1), np.sum(source**2, axis=1)))
    data = {}

    def append(method, metrics, used, trials, work):
        data[method] = np.column_stack((metrics, signal, used, trials, work))

    for j, n in enumerate(STEPS):
        append(f"fixed{n}", rows[j], np.full(len(q), n), np.ones(len(q)), np.full(len(q), j))
    for tol in TOLS:
        idx, used, trials, cost = select(stack[:-1, :, 1], tol)
        append(f"bound{tol:g}", stack[idx, np.arange(len(q))], used, trials, cost)
    append("exact", stack[-1], *(np.zeros(len(q)) for _ in range(3)))
    return data


def aggregate(rows):
    a = np.vstack(rows)
    tv, bound, se, err, goal, y, n, trials, cost = a.T
    return dict(
        total=len(n),
        mean_tv=tv.mean(),
        max_tv=tv.max(),
        mean_bound=bound.mean(),
        max_bound=bound.max(),
        worst_excess=float(np.max(tv - bound)),
        solver=np.sqrt(se.sum() / max(goal.sum(), 1.0e-30)),
        source=np.sqrt(err.sum() / max(y.sum(), 1.0e-30)),
        mean_steps=n.mean(),
        max_steps=n.max(),
        trials=trials.mean(),
        squarings=cost.mean(),
        fallback=int(((n == 0) & (trials > 0)).sum()),
        **{f"at_{i}": int((n == i).sum()) for i in STEPS},
    )
