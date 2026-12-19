"""Only seen passages. Compare the change in region cost and the recovered directions."""

import numpy as np
from drop_pilot import capacity
from drop_planes import angles, calibrate, inputs, prepared, responses
from repeat_pilot import diagnose
from surface_fit import ROOT
from turn_planes import constants, ll, parameters, run
from turn_range import CONCENTRATIONS, decode, encode, shortest

from common import save_json


def sample(tok, bank, d):
    costs = []
    data = []
    for doc, z in prepared(tok):
        g = z["g"]
        x = responses(g, z["u"], d, bank)
        count = bank["count"]
        sizes = {}
        for mass in CONCENTRATIONS:
            w = encode(g, count, mass)
            sizes[str(mass)] = len(w)
            np.testing.assert_array_equal(decode(w, len(g), count, mass), g)
        chosen, w = shortest(g, count)
        costs.append(
            dict(
                n=len(g),
                uid=doc.uid,
                costs=sizes,
                best=chosen,
                original=min(sizes["-1"], sizes["0"]),
                adapted=len(w),
            )
        )
        data.append((doc, g, x, len(w)))
    print(
        "regions", sum(r["original"] for r in costs), sum(r["adapted"] for r in costs), flush=True
    )
    return costs, data


def main():
    tok, p, d = inputs()
    bank = calibrate(angles(p, d, 1.0), 6.0)
    costs, data = sample(tok, bank, d)
    store = []
    for b in (12, 13, 16):
        for level, gain in ((0, 6), (1, 6), (1, 12)):
            bank.update(constants(bank, gain))
            print("trial", b, level, gain, flush=True)
            cases = []
            for doc, g, x, size in data:
                count = 8 * (capacity(len(g), b) - 32 - size)
                q = parameters(bank, g, level)
                s, bits = run(q, level, count, x=x)
                np.testing.assert_array_equal(run(q, level, count, bits=bits)[0], s)
                cases.append((doc, g, ll(q, s, 6.0 if b == 16 else 12.0)))
            run_data = diagnose(
                bank, tok, cases, 4.0, ("row", "once", "fast", "exact", "field", "euler")
            )
            store.append(dict(rate=b, level=level, gain=gain, run=run_data))
    save_json(ROOT / "turn-range.json", dict(costs=costs, entries=store))


if __name__ == "__main__":
    main()
