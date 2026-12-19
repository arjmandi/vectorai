"""Small operating-point grid chosen on a training collection only."""

import sys

import numpy as np

from src.flow import penalty, replay
from src.read import NULL, SCORE

from .common import Trial, hull, write


def main(split="tune", model="reader"):
    t = Trial(split, 1536 if model == "roberta" else 3072, model)
    print(
        split, "source", np.round([t.hit[:, :k].max(1).mean() for k in range(1, 9)], 3), flush=True
    )
    stats = []
    for null in [0, 0.5, 1.0]:
        raw = t.o[:, :, SCORE] - null * t.o[:, :, NULL]
        for rate in [0, 0.2, 0.4, 0.6, 0.8, 1, 1.5, 2, 4, 50]:
            for k in [1, 2, 3, 4, 5, 6, 7, 8]:
                s = t.p + rate * raw
                x = t.measure(s[:, :k].argmax(1), k)
                stats.append(dict(kind="fixed", null=null, scale=rate, center="", **x))
        for center in [-4, -2, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18]:
            for scale in [0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6]:
                ll = penalty(t.o, scale, center, null)
                w, n = replay(t.p, ll)
                stats.append(
                    dict(kind="event", null=null, scale=scale, center=center, **t.measure(w, n))
                )
    write(f"select-{split}-{model}", stats)
    for k in [1, 1.1, 1.2, 1.3, 1.5, 1.8, 2, 3, 4, 6, 8]:
        choices = [v for v in stats if v["kind"] == "fixed"]
        front = hull([v["reads"] for v in choices], [v["grounded"] for v in choices], k)
        s = max(
            (v for v in stats if v["kind"] == "event" and v["reads"] <= k + 0.0001),
            key=lambda d: d["grounded"],
            default=None,
        )
        best = max((v for v in choices if v["reads"] <= k), key=lambda d: d["grounded"])
        print(
            k,
            "best static",
            round(best["grounded"] * 100, 2),
            best["null"],
            best["scale"],
            "mixture",
            round(front[0] * 100, 2),
            "event",
            {}
            if s is None
            else {a: round(b, 4) for a, b in s.items() if isinstance(b, (float, int))},
        )


if __name__ == "__main__":
    main(*sys.argv[1:])
