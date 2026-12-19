"""A box-constrained optimality gap on the exact fitting objective."""

import numpy as np

from .guten import check
from .lupine_model import restrictions


def upper(x, g, bounds):
    check(x.shape == g.shape == bounds.shape and (abs(x) <= bounds).all() and np.isfinite(g).all())
    p = np.clip(x - g, -bounds, bounds) - x
    value = float(-g @ p - 0.5 * (p @ p))
    check(value >= -1e-14)
    return max(0.0, value), float(abs(p).max())


def refine(problem, beta, mode, verbose=False):
    from scipy.optimize import minimize

    bounds = restrictions(mode)
    f, g = problem.loss(beta, mode)
    initial, old = upper(beta, g, bounds)
    calls = 0

    def objective(x):
        nonlocal calls
        value, slope = problem.loss(x, mode)
        calls += 1
        if verbose and calls % 25 == 0:
            print("continuation", mode, calls, round(value, 9), upper(x, slope, bounds), flush=True)
        return value, slope

    result = minimize(
        objective,
        beta,
        jac=True,
        method="L-BFGS-B",
        bounds=list(zip(-bounds, bounds, strict=True)),
        options={"maxiter": 600, "maxcor": 64, "ftol": 2e-15, "gtol": 1e-7, "maxls": 45},
    )
    x = result.x
    end, slope = problem.loss(x, mode)
    worst, projected = upper(x, slope, bounds)
    difference = f - end
    length = float(np.linalg.norm(x - beta))
    check(end <= f + 1e-9 and difference <= initial + 1e-8 and worst <= initial + 1e-10)
    check(length <= (2.0 * initial) ** 0.5 + (2.0 * worst) ** 0.5 + 1e-8)
    return x, dict(
        model=mode,
        n=problem.n,
        status=int(result.status),
        iterations=int(result.nit),
        calls=calls,
        before=f,
        after=end,
        change=difference,
        per_page=difference / problem.n,
        distance=length,
        upper=initial,
        remaining=worst,
        max_before=old,
        max_after=projected,
        radius=float(np.sqrt(2 * worst)),
    )


def sensitivity(old, new):
    from .lupine_answer import TAGS

    check(
        np.array_equal(old["records"], new["records"]) and np.array_equal(old["tags"], new["tags"])
    )
    rows = []
    for j, key in enumerate(TAGS):
        support = old["sizes"][:, j] > 0
        check(np.array_equal(support, new["sizes"][:, j] > 0))
        changed = np.any(old["source"][:, j] != new["source"][:, j], axis=(1, 2))
        words = np.any(old["word"][:, j] != new["word"][:, j], axis=(1, 2))
        check(np.array_equal(changed, words))
        delta = np.abs(old["scores"][support, j, 0] - new["scores"][support, j, 0])
        if key.startswith(("fixed", "independent")):
            check(not delta.any() and not changed.any())
        rows.append(
            dict(
                method=key,
                n=len(changed),
                supported=int(support.sum()),
                changed=int(changed.sum()),
                count_changed=int((old["sizes"][:, j] != new["sizes"][:, j]).sum()),
                mean=float(delta.mean()),
                maximum=float(np.max(delta, initial=0.0)),
            )
        )
    return rows
