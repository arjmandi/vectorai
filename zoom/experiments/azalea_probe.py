"""Check the word derivative against interventions and the unpadded reader."""

import numpy as np

from src.azalea import encode
from src.azalea_device import Reader
from src.data import CACHE

from .azalea_inputs import build, inventory
from .common import write


def run():
    ordered, receipts = inventory()
    m = ordered[0]
    meta, calls, owners = build(m, receipts[m["book"]])
    net = Reader.open(CACHE / "ettin")
    pairs = [(c, o) for c, o in zip(calls, owners, strict=True) if c.at < 24]
    if len(pairs) != 24:
        raise ValueError("Split pilot region")
    rng = np.random.default_rng(57628)
    rows = []
    slopes = []
    for t in range(0, len(pairs), 8):
        batch, addr = zip(*pairs[t : t + 8], strict=True)
        args = encode(batch, net.pad)
        s, x, u, z, w = net.run(*args)
        for i, (c, o) in enumerate(zip(batch, addr, strict=True)):
            single = encode([c], net.pad)
            a, b, d, zero, worst = net.run(*single)
            val = o.reduce(x[i], u[i], "d")
            own = o.reduce(b[0], d[0], "d")
            rows.append(
                dict(
                    book=m["book"],
                    slot=c.at,
                    length=c.length,
                    words=c.right - c.left,
                    base=s[i],
                    old=meta["reference"][c.at],
                    padding=abs(a[0] - s[i]),
                    word=np.max(np.abs(val - own)),
                    row=max(z, zero),
                    masked=max(w, worst),
                )
            )
            f = own[:, :360].reshape(len(own), 10, 6, 6)[:, :, :, 4].sum((1, 2))
            j = int(np.argmax(np.abs(f)))
            r = int(rng.choice(np.flatnonzero(np.arange(len(f)) != j)))
            for tag, key in (("largest", j), ("other", r)):
                gate = np.zeros(single[0].shape, "f")
                gate[0, o.positions[o.word == key]] = 1

                def score(delta, gate=gate, single=single):
                    return float(net.run(*single, gate * delta, False)[0])

                ref = float(a[0])
                deriv = (score(0.02) - score(-0.02)) / 0.04
                slopes.append(
                    dict(
                        book=m["book"],
                        slot=c.at,
                        kind=tag,
                        index=key,
                        slope=f[key],
                        observed=deriv,
                        error=abs(deriv - f[key]),
                        qtr=(ref - score(-0.25)) / 0.25,
                        unit=ref - score(-1.0),
                        deep=(ref - score(-4.0)) / 4.0,
                    )
                )
    write("azalea_probe", rows)
    write("azalea_slopes", slopes)
    peaks = {k: float(max(r[k] for r in rows)) for k in ("padding", "word", "row", "masked")}
    err = max(r["error"] for r in slopes)
    print(peaks, err)
    if (
        max(peaks["padding"], peaks["word"]) > 0.001
        or peaks["row"] >= 0.0001
        or peaks["masked"] != 0
        or err >= 0.005
    ):
        raise ArithmeticError("Pilot failed")
    print("verified", len(rows), len(slopes))


if __name__ == "__main__":
    run()
