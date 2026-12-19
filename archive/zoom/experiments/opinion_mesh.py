"""Error propagation from Markov velocities to purchased windows, cards and judgments."""

import sys
import time

import numpy as np

from experiments.clause_inference import write
from experiments.opinion_select import READERS, check, inputs, model
from src.clause_data import read
from src.opinion_buy import buy, order, primary
from src.opinion_law import blend, choose, field, integrate, show
from src.opinion_scores import columns, pairs, point


def examples():
    g = np.random.default_rng(128)
    for count, name in [(2, "pair"), (32, "short"), (512, "long"), (4096, "extreme")]:
        d = 17
        a, b, c, h = np.split(g.uniform(-7.0, 6.0, (4, count, d)), 4, axis=0)
        from scipy.special import expit

        p = expit(a[0])
        q = expit(a[0] + abs(b[0]))
        x = expit(c[0])
        y = expit(c[0] + abs(h[0]))
        q[0] = p[0]
        y[0] = x[0]
        yield name, (p, q, x, y)


def menu():
    for style in ("global", "midpoint", "gauss"):
        for n in (1, 2, 4, 8, 16, 32, 64):
            yield style, n


def artificial():
    rows = []
    for name, args in examples():
        t = 0.67
        eps = 1.0e-5
        a, d, z, g = field(*args, t)
        left = field(*args, t - eps)
        right = field(*args, t + eps)
        fd = (right[0] - left[0]) / (2 * eps)
        fz = (right[2] - left[2]) / (2 * eps)
        exact = integrate(*args, t)
        for style, n in menu():
            tick = time.perf_counter()
            estimate = integrate(*args, t, style, n)
            elapsed = time.perf_counter() - tick
            error = abs(np.array(estimate) - np.array(exact))
            rows.append(
                dict(
                    case=name,
                    positions=args[0].shape[0],
                    method=style,
                    n=n,
                    elapsed=elapsed,
                    derivative_max=abs(d - fd).max(),
                    partition_max=abs(g - fz).max(),
                    transitions=error[:2].max(),
                    margin=error[2].max(),
                    mae=error[2].mean(),
                )
            )
    write("opinion_mesh_law", rows)


def run(stage):
    if stage not in ("dev", "test"):
        raise ValueError(stage)
    plan = check()
    book = read(stage)
    a, b, u = [model(name, stage) for name in READERS]
    _, costs = inputs(book)
    groups = order(book.text)

    def run_law(mode, steps):
        t = time.perf_counter()
        x = blend(book, a, b, **plan["first"], mode=mode, steps=steps)
        first = time.perf_counter() - t
        z = show(book, x)
        v = primary(book, x, z)
        active = buy(groups, costs, v, [8])[0]
        paid_start = time.perf_counter()
        # The complete tilted specialist curve is diagnostic only. The buyer has
        # already made its choice at this point, and serves the purchased columns.
        y = blend(book, x, u, **plan["paid"], mode=mode, steps=steps)
        second = time.perf_counter() - paid_start
        out = choose(book, x, y, active)
        final = show(book, out, z, active)
        stats = dict(first_s=first, second_s=second, total_s=time.perf_counter() - t)
        return x, y, v, active, out, z, final, stats

    start, second, value, paid, end, init, ref, clock = run_law("global", 0)
    answers = book.marks(release=stage == "test")

    def evaluate(mode, n, result):
        x, y, v, active, out, z, w, timing = result
        scores, mask = pairs(answers.tag, out["guess"], columns(book, answers, w))
        diff = np.abs(x["prob"] - start["prob"])
        second_diff = np.abs(y["prob"] - second["prob"])
        return dict(
            method=mode,
            n=n,
            **timing,
            first_error=diff.max(),
            paid_error=second_diff.max(),
            first_mean=diff.mean(),
            paid_mean=second_diff.mean(),
            spend_error=abs(v - value).max(),
            starts=(z != init).any(1).sum(),
            purchases=(active != paid).sum(),
            windows=costs[active].sum(),
            verdict=(out["guess"] != end["guess"]).sum(),
            cards=(w != ref).any(1).sum(),
            spans=(w != ref).sum(),
            **point(scores, mask),
        )

    rows = [evaluate("analytic", 0, (start, second, value, paid, end, init, ref, clock))]
    for mode, n in [("local", 0), ("independent", 0), *menu()]:
        rows.append(evaluate(mode, n, run_law(mode, n)))
        info = rows[-1]
        print(
            stage,
            mode,
            n,
            info["purchases"],
            info["cards"],
            round(info["inspection"], 5),
            flush=True,
        )
    write(f"opinion_mesh_{stage}", rows)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        if job == "law":
            artificial()
        else:
            run(job)
