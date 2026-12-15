"""Follow-up tie audit. No labels or new reader policies in this comparison."""

import time

import numpy as np
from scipy.special import expit

from src.indifferent import representatives, restore
from src.tolerance import prices

from .bid_data import Review
from .bid_fit import Sensor
from .common import write
from .hop_data import titles
from .tolerance_clock import PLANS, invoke


def assess(j, data):
    pl = data.planner("feedback")
    ch = pl.signal
    p = expit(np.clip(data.prior, -24, 24))
    c, cap, m = data.words, pl.cap, pl.width
    for goal in ("mass", "complete"):
        value = p if goal == "mass" else -np.log1p(-p)
        t = time.perf_counter()
        idx = representatives(c, value, m)
        setup = time.perf_counter() - t

        def compare(pairs, goal=goal, idx=idx):
            raw = prices(ch, p, pairs, goal)
            t = time.perf_counter()
            stable = restore(pairs, idx)
            cost = time.perf_counter() - t
            after = prices(ch, p, stable, goal)
            return pl.purchase(raw, 4), pl.purchase(after, 4), abs(after - raw).max(), cost

        ref = invoke("exact", c, value, cap, m)[0]
        before, best, _, _ = compare(ref)
        for key in PLANS:
            z = ref if key == "exact" else invoke(key, c, value, cap, m)[0]
            raw, adjusted, error, cost = compare(z)
            yield dict(
                book=j,
                n=len(p),
                purpose=goal,
                method=key,
                duplicates=(idx != np.arange(m)).sum(),
                changed=(raw != before).any(1).sum(),
                restored=(adjusted != best).any(1).sum(),
                to_old=(adjusted != before).any(1).sum(),
                revised=(adjusted != raw).any(1).sum(),
                token_changes=(pl.fee[adjusted].sum() - pl.fee[raw].sum()),
                max_change=error,
                setup=setup,
                restore=cost,
            )


def main():
    sensor = Sensor("full")
    out = []
    for j in titles("test"):
        out.extend(assess(j, Review(j, sensor)))
        print(j, len(out), flush=True)
    write("tolerance_ties", out)


if __name__ == "__main__":
    main()
