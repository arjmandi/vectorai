"""Row diversification without dropping half the available planes. Development only."""

import numpy as np
from drop_pilot import capacity
from drop_planes import angles, calibrate, inputs, prepared, responses
from repeat_pilot import diagnose
from surface_fit import ROOT
from surface_wire import pack
from turn_planes import constants, ll, parameters, run

from common import save_json


def prepare(bank, cases, d):
    data = []
    for doc, z in cases:
        g = z["g"]
        x = responses(g, z["u"], d, bank)
        count = {n: pack(g, x, bank, capacity(len(g), n))[1]["unary"] for n in (12, 13, 16)}
        data.append((doc, g, x, count))
    return data


def assess(p, data, b, level, slopes):
    batch = {s: [] for s in slopes}
    for doc, g, x, count in data:
        q = parameters(p, g, level)
        s, bits = run(q, level, count[b], x=x)
        replay, _ = run(q, level, count[b], bits=bits)
        np.testing.assert_array_equal(s, replay)
        for slope in slopes:
            batch[slope].append((doc, g, ll(q, s, slope)))
    return batch


def main():
    tok, p, d = inputs()
    cases = prepared(tok)
    bank = calibrate(angles(p, d, 1.0), 6.0)
    data = prepare(bank, cases, d)
    store = []
    for gain in (6, 12):
        bank.update(constants(bank, gain))
        for level in (0, 1, 3):
            for b in (13, 12, 16):
                print("trial", gain, level, b, flush=True)
                collect = assess(bank, data, b, level, (6.0, 12.0))
                for slope in collect:
                    t = diagnose(
                        bank,
                        tok,
                        collect[slope],
                        4.0,
                        ("row", "once", "fast", "exact", "field", "euler"),
                    )
                    store.append(dict(gain=gain, level=level, rate=b, slope=slope, run=t))
    save_json(ROOT / "turn-pilot.json", store)


if __name__ == "__main__":
    main()
