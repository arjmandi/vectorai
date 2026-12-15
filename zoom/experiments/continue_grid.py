"""Price integration on empirical history trees. Compare simultaneous and individual solutions."""

from time import perf_counter as clock

import numpy as np

from src.stop_curve import dynamic, frontier

from .common import write
from .continue_fit import OFFERS, ORDERS
from .continue_menu import WIDTH, restore


def run():
    rows = []
    for order in ORDERS:
        for goal in OFFERS:
            for w in WIDTH:
                t = restore("all", order, goal, w)
                b, p, u = t.benefit, t.parent, t.work
                n = len(p)
                num = t.work[p < 0].sum()
                x = np.geomspace(0.0001, 0.99, 64)
                times = []
                for _ in range(5):
                    a = clock()
                    curve = t.curve()
                    times.append(clock() - a)
                price = curve.offer
                a = clock()
                masks = np.asarray([dynamic(p, b, u, y)[1] for y in x])
                bell = clock() - a
                np.testing.assert_array_equal(masks, price[None, :] > x[:, None])
                meta = dict(
                    order=order,
                    goal=goal,
                    width=w,
                    states=n,
                    n=num,
                    prices=len(x),
                    pops=curve.pops,
                    ops=curve.operations,
                    unique=len(np.unique(price)),
                    simultaneous=np.median(times),
                    separate=bell,
                )
                for count in (1, 4, 16, 64, 256, 1024, 4096):
                    a = clock()
                    low, high = frontier(p, b, u, count)
                    seconds = clock() - a
                    if np.any((low > price + 1e-10) | (high < price - 1e-10)):
                        raise ArithmeticError("Price bracket")
                    regret = []
                    claims = unresolved = changed = wrong = 0
                    for y, right in zip(x, masks, strict=True):
                        approx = low > y
                        ambiguous = (low <= y) & (high > y)
                        dx = right.astype(float) - approx
                        changed += int(np.sum(dx != 0))
                        wrong += int(np.sum((dx != 0) & ~ambiguous))
                        claims += int(not ambiguous.any())
                        unresolved += int(ambiguous.sum())
                        regret.append(np.sum(dx * (b - y * u)) / num)
                    if wrong or min(regret) < -1e-10:
                        raise ArithmeticError("Incorrect certification")
                    rows.append(
                        dict(
                            **meta,
                            count=count,
                            seconds=seconds,
                            certified=claims,
                            unresolved=unresolved,
                            changed=changed,
                            wrong=wrong,
                            max_loss=max(regret),
                            mean_loss=np.mean(regret),
                            max_width=np.max(high - low),
                            max_error=np.max(price - low),
                        )
                    )
                print(order, goal, w, n, rows[-1]["certified"], round(seconds, 3), flush=True)
                write("continuation_grid", rows)


if __name__ == "__main__":
    run()
