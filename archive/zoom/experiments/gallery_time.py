"""Time an exact price compiler, its switches, a numerical approximation and a direct DP."""

import resource
import sys
import time

import numpy as np

from src.gallery import engine
from src.gallery_flow import balance

from .common import write
from .gallery_data import FEES, questions, scale

CLOCK = time.perf_counter_ns


def check(c, solution, x, tile, parity):
    e = engine()
    a = b = 0
    count = 0
    for block, start in enumerate(range(0, len(x), tile)):
        v = x[start : start + tile]
        direct = first = None
        for use in (True, False) if (parity + block) % 2 else (False, True):
            if use:
                t = CLOCK()
                direct = e.point(*c.data, v)
                a += CLOCK() - t
            else:
                t = CLOCK()
                first = e.view(solution.release, v)
                b += CLOCK() - t
        if not np.array_equal(direct, first):
            raise ArithmeticError("Direct and compiled policies differ")
        count += int(np.sum(first))
    return a, b, count


def numeric(c, solution, order):
    target = solution.release[:, 0] / solution.release[:, 1]
    rows = []
    for steps in (0, 1, 4, 16):
        t = CLOCK()
        state = balance(c, steps)
        elapsed = CLOCK() - t
        current = state.clock
        err = np.abs(current - target)
        eps = max(abs(target).max() * 1e-14, 1e-12)
        bound = state.radius
        # The real gap bound is not an interval-arithmetic guarantee on doubles.
        n = order[(np.arange(64) * 2 + 1) * len(target) // 128]
        missing = 0
        near = 0
        maybe = 0
        for k in n:
            q = target[k]
            different = (current <= q) != (target <= q)
            missing += different.sum()
            near += (different & (target == q)).sum()
            maybe += (np.abs(q - current) <= bound).sum()
        rows.append(
            dict(
                steps=steps,
                elapsed=elapsed,
                maximum=err.max(),
                mae=err.mean(),
                relative=np.max(err / target),
                gap=state.gap,
                radius=bound.mean(),
                outside=(err > bound + eps).sum(),
                raw_outside=(err > bound).sum(),
                certificate=0.5 * np.sum(c.gain * err * err) - state.gap,
                decisions=64 * len(current),
                changed=missing,
                tied=near,
                uncertain=maybe,
            )
        )
    return rows


def benchmark(j, i, data, fee, large):
    t = CLOCK()
    c = data.chain(fee)
    form = CLOCK() - t
    timings = []
    n = len(c.gain)
    case = dict(book=j, index=i, fee=fee, n=n)
    for _ in (0, 1):
        a = CLOCK()
        ans = c.solve()
        b = CLOCK()
        track = ans.frontier()
        d = CLOCK()
        timings.append((b - a, d - b))
    path_ns, sort_ns = np.mean(timings, axis=0)
    # Check every cumulative slope by arbitrary-precision cross-products.
    ord = track.order
    key = ord[track.count[1:] - 1]
    roots = ans.release[key]
    if np.max(track.cost).item() * np.max(track.value).item() <= 2**62:
        ok = roots[:, 0] * np.diff(track.value) == roots[:, 1] * np.diff(track.cost)
        if not ok.all():
            raise ArithmeticError("Wrong front")
    elif not all(
        int(a) * int(dv) == int(b) * int(dc)
        for (a, b), dv, dc in zip(roots, np.diff(track.value), np.diff(track.cost), strict=True)
    ):
        raise ArithmeticError("Wrong frontier")
    if ans.work["insertions"] != ans.work["deletions"]:
        raise ArithmeticError("Open messages")
    stage = dict(
        **case,
        form=form,
        path=path_ns,
        sort=sort_ns,
        **ans.work,
        groups=len(roots),
        retained=ans.release.nbytes,
    )
    grid = []
    for m in (1, 4, 16, 64, 256) if large else (1, 4, 16, 64, 256, n):
        v = ord[(np.arange(m) * 2 + 1) * n // (2 * m)]
        x = np.ascontiguousarray(ans.release[v])
        tile = 8 if large else m
        out = [check(c, ans, x, tile, k + j + i + m) for k in range(2)]
        if out[0][2] != out[1][2]:
            raise ArithmeticError("Warm-up changed answers")
        direct, show = np.mean(np.array(out)[:, :2], axis=0)
        grid.append(
            dict(
                **case,
                grid=m,
                every=int(not large and m == n and len(grid) == 5),
                direct=direct,
                lookup=show,
                total=path_ns + show,
                path=path_ns,
                sort=sort_ns,
                on=out[0][2],
                comparisons=m * n,
            )
        )
    flow = [dict(**case, **u) for u in numeric(c, ans, ord)] if fee == 32 else []
    stage["peak_rss"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return stage, grid, flow


def run(stage):
    if stage not in ("books", "scale", "check"):
        raise ValueError(stage)
    engine()
    begin = CLOCK()
    times = []
    boards = []
    flows = []
    for large in (True, False) if stage == "check" else (stage == "scale",):
        corpus = scale if large else questions
        fees = (0, 32) if large else FEES
        for j, i, data in corpus(stage == "check"):
            for fee in fees:
                t, g, f = benchmark(j, i, data, fee, large)
                times.append(t)
                boards.extend(g)
                flows.extend(f)
            if i % 50 == 0:
                print(j, i, len(times), len(boards), round((CLOCK() - begin) / 1e9, 3), flush=True)
    if stage != "check":
        for tag, rows in (("timer", times), ("grid", boards), ("flow", flows)):
            write("gallery_" + tag + "_" + stage, rows)
    print(
        "verified",
        len(times),
        len(boards),
        len(flows),
        round((CLOCK() - begin) / 1e9, 3),
        flush=True,
    )


if __name__ == "__main__":
    run(sys.argv[1])
