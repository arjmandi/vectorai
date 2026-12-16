"""Diagnostics that do not use any grading data. Keep resolution separate from price."""

from hashlib import sha256
from time import perf_counter

import numpy as np

from .beacon import require
from .beacon_field import Benefit
from .prism import CHECK, GRIDS, TOL, Reader, execute, replay, usage

SETTING = {"winner": (0.125, 8, 8), "source": (2**-2.75, 8, 32)}
DESIGN = (2, 4, 8, 16, 32, 64, 128, 256)
STRESS = (512, 1024, 2048, 4096)


def fixed(est, name):
    price, late, hard = SETTING[name]
    return price, est.field(name, late, hard)


def select(field, sl):
    return Benefit(field.weights[sl], field.fallback[sl])


def service(law, field, price, y, raw, grids=GRIDS):
    reader = Reader(y, raw)
    solution = execute(law, field, price, reader, grids)
    reader.verify(solution)
    return solution, reader.bill


def timed(law, field, price, signals, n, curved=True):
    clock = perf_counter()
    result = execute(law, field, price, replay(signals), (n,), curved)
    return result, perf_counter() - clock


def diagnostics(result, price, curved, elapsed=None, baseline=None, exact=None):
    n = len(result.lower)
    if exact is not None:
        result.binary(exact)
    return dict(
        n=n,
        lower=result.lower.mean(),
        upper=result.upper.mean(),
        expected=result.expected.mean(),
        ref_cost=result.reference.mean(),
        gap=result.gap.mean(),
        p95=np.quantile(result.gap, 0.95),
        largest=result.gap.max(),
        bound=result.apriori(price, curved).mean(),
        exact=int((result.gap <= CHECK).sum()),
        within=int((result.gap <= TOL).sum()),
        certain=int((result.margin > CHECK).sum()),
        declines=int((result.first == 8).sum()),
        reads=usage(result).mean(),
        edge=result.edge.mean(),
        knots=result.knots.mean(),
        actions=result.actions.mean(),
        lookups=result.lookups.mean(),
        max_plan_bytes=int(result.storage.max()),
        attempts=result.attempts.mean(),
        seconds=elapsed,
        first_changed=None if baseline is None else int((baseline.first != result.first).sum()),
        set_changed=None if baseline is None else int((baseline.mask != result.mask).sum()),
        path_changed=None if baseline is None else int((baseline.trace != result.trace).sum()),
        exact_net=None if exact is None else exact.value[0].mean(),
        regret=None if exact is None else np.maximum(0, exact.value[0] - result.lower).mean(),
        exact_first_diff=None if exact is None else int((result.first != exact.first[0]).sum()),
        exact_set_diff=None if exact is None else int((result.mask != exact.mask[0]).sum()),
        mask_sha=sha256(result.mask.tobytes()).hexdigest(),
        order_sha=sha256(result.trace.astype("<u4").tobytes()).hexdigest(),
    )


def refinement_record(panel, method, result):
    expected = np.select([result.mesh == g for g in GRIDS], [1, 2, 3], 0)
    require(
        np.array_equal(expected, result.attempts)
        and np.all((result.mesh == GRIDS[-1]) | (result.gap <= TOL)),
        "Refinement cost or decision is invalid",
    )
    for g in GRIDS:
        hit = result.mesh == g
        n = int(hit.sum())
        yield dict(
            panel=panel,
            method=method,
            mesh=g,
            n=n,
            passed=int((result.gap[hit] <= TOL).sum()),
            reads=int(usage(result)[hit].sum()),
            purchases=int((result.mask[hit] > 0).sum()),
            gap=result.gap[hit].sum(),
            max_gap=float(result.gap[hit].max(initial=0)),
            actions=int(result.actions[hit].sum()),
            lookups=int(result.lookups[hit].sum()),
        )
