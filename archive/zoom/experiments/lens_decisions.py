"""Apply unrounded quality thresholds to the full paired service comparison."""

import sys

import numpy as np
import pandas as pd

from src.data import RESULTS

from .common import write


def family(tag):
    if tag.startswith(("fixed", "dual-", "direct_")):
        return "direct"
    if tag == "only":
        return "only"
    return "adaptive"


def run(name):
    x = pd.read_csv(RESULTS / (name + ".csv")).set_index("method")
    dif = pd.read_csv(RESULTS / (name + "_diff.csv")).set_index(["method", "baseline"])
    assert (x.n == 10000).all()
    rows = []
    for base in ("fixed8", "fixed8r"):
        for tolerance in (0.0, 0.01):
            for point in (True, False):
                good = {}
                for method, r in x.iterrows():
                    if method == base:
                        good[method] = True
                    else:
                        d = dif.loc[(method, base)]
                        lower = min(d["f1_lo"], d["hit_lo"])
                        actual = min(r.f1 - x.loc[base, "f1"], r.hit - x.loc[base, "hit"])
                        good[method] = bool((actual if point else lower) >= -tolerance)

                def eligible(group, good=good):
                    return [k for k in x.index if good[k] and family(k) == group]

                direct = min(eligible("direct"), key=lambda k: x.loc[k, "seconds"])
                candidates = eligible("adaptive")
                if not candidates:
                    rows.append(
                        dict(
                            base=base,
                            tolerance=tolerance,
                            estimate="mean" if point else "lower",
                            direct=direct,
                            adaptive="",
                            seconds="",
                            direct_seconds=x.loc[direct, "seconds"],
                            f1="",
                            hit="",
                            relative_to_base="",
                            ratio="",
                            lo="",
                            hi="",
                        )
                    )
                    continue
                method = min(candidates, key=lambda k: x.loc[k, "seconds"])
                a = x.loc[method]
                d = dif.loc[(method, direct)]
                assert np.isclose(x.loc[direct, "seconds"] / a.seconds, d.ratio)
                out = dict(
                    base=base,
                    tolerance=tolerance,
                    estimate="mean" if point else "lower",
                    direct=direct,
                    adaptive=method,
                    seconds=a.seconds,
                    direct_seconds=x.loc[direct, "seconds"],
                    f1=a.f1,
                    hit=a.hit,
                    relative_to_base=x.loc[base, "seconds"] / a.seconds,
                    ratio=d.ratio,
                    lo=d.lo,
                    hi=d.hi,
                )
                rows.append(out)
                print(
                    base, tolerance, "mean" if point else "lower", direct, method, round(d.ratio, 4)
                )
    write(name + "_decisions", rows)


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "lens")
