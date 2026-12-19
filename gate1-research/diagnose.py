import math
from collections import Counter

import numpy as np
from factor_lab import ROOT, fc, heads, law
from first import bounds
from scene_codec import BASES, STYLE, encode, solve, width
from train_scene import PRIOR, extract

from common import save_json
from innovation_data import items
from innovation_run import path
from interaction_gap import gains
from machine import observations, words
from phase_score import observe, oracle


def run():
    head, word = heads()
    model = dict(np.load(PRIOR))
    print(
        "rates",
        [
            (
                math.prod(b),
                math.log2(math.prod(b)),
                max(i for i in range(600) if width(i, b) <= 2016),
            )
            for b in (BASES, BASES + STYLE)
        ],
    )
    print("split", max(i for i in range(600) if width(i, BASES) + width(i, STYLE) <= 2016))
    report = {}
    for d in items(16):
        if d.order not in ["reordered", "independent"]:
            continue
        y = np.load(path(d.key))
        t = observations.prepare(d, word)
        digits, styles = extract(y, head, model)
        results = report[d.order] = {}
        for cap in [2048, 4096]:
            wire, meta = encode(digits, styles, cap)
            z = solve(wire, model)
            r = oracle(z, head, word)
            errors = Counter(
                (a, b)
                for a, b in zip(d.sentences(), words.decode(r["slots"], word), strict=True)
                if a != b
            )
            stats = observe(r, t)[0]
            print(d.order, cap, meta, errors.most_common(3), bounds(z, y, t))
            results[str(cap)] = dict(
                meta=meta, stats=stats, conflicts=bounds(z, y, t), failures=errors.most_common(5)
            )
        if d.order == "reordered":
            rows = []
            for reader in ["linear", "ode"]:
                g, ids, _, _ = fc.read(
                    (ROOT / "tmp" / "pilot" / (d.key + "-" + reader)).read_bytes()
                )
                bits = 4 if reader == "linear" else 5
                for family in law.FAMILIES:
                    coeff = g.fit(y, ids, family)
                    wire = fc.encode(g, ids, coeff, family, bits, 2048, 0)
                    z = fc.solve(wire)
                    stats = observe(oracle(z, head, word), t)[0]
                    row = dict(
                        bits=bits,
                        family=family,
                        **stats,
                        **gains(y, z, lambda v, g=g, ids=ids: g.expand(ids, g.analyze(v)[ids])),
                    )
                    rows.append(row)
                    print(bits, family, row["strict"], row["clauses"], row["observed"])
            results["matched"] = rows
    save_json(ROOT / "diagnose.json", report)


if __name__ == "__main__":
    run()
