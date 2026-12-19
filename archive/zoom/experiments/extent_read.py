"""Export integer prefix lengths for every queue and cost, with no test reference data."""

from time import perf_counter

import numpy as np
from scipy.optimize import isotonic_regression

from src.data import CACHE
from src.edge_data import digest
from src.extent import BASE, BUDGET, LAST, METHODS, OPTIONS, Law, allocate, batches, combine, inputs
from src.vertex_study import verify

from .common import write
from .extent_fit import development
from .reciprocal_display import saved
from .reciprocal_select import panel
from .rooted_data import tab

EXTRA = (1, 8, 128)
FILE = CACHE / "extent.npz"


def settings():
    for name in ("FIT", "READ-CODE"):
        verify(f"EXTENT-{name}.sha256")
    verify("RECIPROCAL-DISPLAY.sha256")
    pars = {r["method"]: float(r["value"]) for r in tab("extent_choices")}
    if (
        list(pars) != list(METHODS)
        or pars["next"] != pars["field"]
        or pars["size"]
        or pars["raw"]
        or any(pars[k] not in v for k, v in OPTIONS.items())
    ):
        raise ValueError("Unexpected operating point")
    return pars


def check(panel, width, size):
    if (
        width.shape != (len(panel.book), len(BUDGET))
        or width.dtype.kind not in "ui"
        or width.min() < BASE
        or width.max() > LAST
        or (np.diff(width.astype(int), axis=1) < 0).any()
    ):
        raise ArithmeticError("Invalid nested plan")
    groups = list(batches(panel, size))
    if not np.array_equal(np.sort(np.concatenate(groups)), np.arange(len(width))) or any(
        len(k) > size
        or len(np.unique(panel.book[k])) != 1
        or not np.array_equal(width[k].sum(0), len(k) * BUDGET)
        for k in groups
    ):
        raise ArithmeticError("Invalid queue")
    if size == 1 and not (width == BUDGET[None, :]).all():
        raise ArithmeticError("Bad limit at one request")
    return len(groups)


def certificate(values, width):
    """Independently compare each integer solution to the mixture permitting fractional steps."""
    s = np.diff(values, axis=1, prepend=0.0)
    p = np.array([isotonic_regression(line, increasing=False).x for line in s])
    gap = p.cumsum(1) - values
    if np.min(gap) < -1e-10 or np.max(abs(gap[:, -1])) > 1e-10:
        raise ArithmeticError("Not a concave majorant")
    ordered = np.sort(p.ravel())[::-1].cumsum()[len(s) - 1 :: len(s)]
    index = width[:, 1:].astype("i") - BASE - 1
    v = np.where(index >= 0, np.take_along_axis(values, index, 1), 0.0)
    g = ordered - v.sum(0)
    if g.min() < -1e-9 or g.max() > gap.max() + 1e-9:
        raise ArithmeticError("One-block bound failed")
    return g.max(), gap.max(), g.mean(), p.max(), p.min()


def main():
    chosen = settings()
    train, rank, ok = development()
    law = Law(train.features[ok], rank[ok])
    groups = []
    t0 = perf_counter()
    for (x, y), row in zip(panel("test"), tab("reciprocal_display"), strict=True):
        if x.book != int(row["book"]) or digest(saved(x.book)) != row["sha256"]:
            raise ValueError("Wrong positions")
        p, ids = inputs(x, y)
        with np.load(saved(x.book)) as earlier:
            if not np.array_equal(ids, earlier["incoming_rank"]):
                raise ArithmeticError("Different shortlist")
        groups.append(p)
    data = combine(groups)
    t1 = perf_counter()
    pred = law.read(data.features)
    t2 = perf_counter()
    print(
        "read",
        len(data.book),
        "error",
        pred.error,
        "setup",
        t1 - t0,
        "prediction",
        t2 - t1,
        flush=True,
    )
    output = {"book": data.book}
    proof = []
    logs = []
    for name, param in chosen.items():
        for size in (32, *EXTRA) if name == "field" else (32,):
            start = perf_counter()
            score = pred.value(name, param, data)
            when = allocate(data, score, size, name == "next")
            elapsed = perf_counter() - start
            count = check(data, when, size)
            desc = name if size == 32 else name + str(size)
            output[desc] = when
            logs.append(
                dict(
                    method=desc,
                    queue=size,
                    n=len(when),
                    batches=count,
                    parameter=param,
                    error=pred.error,
                    seconds=elapsed,
                )
            )
            print(name, size, count, elapsed, flush=True)
            if name == "field" and size == 32:
                for i, k in enumerate(batches(data, size)):
                    measured, bound, mean, hi, lo = certificate(score[k], when[k])
                    proof.append(
                        dict(
                            queue=i,
                            book=data.book[k[0]],
                            n=len(k),
                            maximum=measured,
                            mean=mean,
                            bound=bound,
                            peak=hi,
                            minimum=lo,
                        )
                    )
    np.savez(FILE, **output)
    write("extent_bills", logs)
    write("extent_proof", proof)
    write(
        "extent_display",
        [
            dict(
                n=len(data.book),
                methods=len(logs),
                setup=t1 - t0,
                read=t2 - t1,
                sha256=digest(FILE),
            )
        ],
    )


if __name__ == "__main__":
    main()
