"""Cross the two observed orderings of the sign measurements on a verified rate loss."""

import json
from hashlib import sha256

import numpy as np
from qa_rate import combine
from repeat_law import Repeat
from surface_fit import CACHE, ROOT, checked
from surface_reader import arrays
from turn_trial import names
from turn_wire import finish, inspect, posterior, read, values

from common import save_json, verify


def prefix(w, cap):
    f, b = inspect(w)
    r = list(f)
    if not 32 + r[9] <= cap <= r[6] or r[7] != len(w) - 32 or r[10] % 8:
        raise ValueError("Not a whole-byte truncation of the measurements")
    r[6] = cap
    r[7] = cap - 32
    r[10] = 8 * (r[7] - r[9])
    return finish(r, b[: r[7]])


def inputs():
    p = combine({**arrays(CACHE / "inverse.npz"), **arrays(CACHE / "regions.npz")})
    p.update(arrays(CACHE / "turn-centers.npz"))
    return checked(), p


def wire(i, b, m):
    x, folder = names("held", i, b)
    item = json.loads(x.read_text())
    return verify(folder / m, item["outcomes"][m]["sha256"]).read_bytes()


def analyze(w, j, tok, p, contrast):
    pkt = read(w, p)
    g = pkt["g"]
    alternatives = p["groups"][g[j]]
    lev, gain = pkt["level"], pkt["gain"]
    signs = pkt["signs"][j]
    idx = np.flatnonzero(signs)
    phases = values(p, g, lev, gain)["expected"][j][:, idx]
    like = pkt["log_likelihood"]
    model = Repeat(g, p, like, pkt["alpha"])

    def text(i):
        return tok.decode([int(alternatives[i])], skip_special_tokens=False)

    gaps = []
    for name in contrast:
        possible = [x for x in np.flatnonzero(p["valid"][g[j]]) if text(x) == name]
        if len(possible) != 1:
            raise ValueError("Unknown public alternative")
        gaps.append(possible[0])
    x, y = gaps

    def gap(z):
        return float(z[x] - z[y])

    weight = model.base[j]
    prior = gap(np.log(weight.clip(1.0e-100)))
    evidence = gap(like[j])
    methods = {}
    for mode in ("row", "once", "field", "exact"):
        q, calls = posterior(pkt, p, mode)
        qi = q[j]
        winner = qi.argmax()
        methods[mode] = dict(
            winner=text(winner),
            required=float(qi[x]),
            rival=float(qi[y]),
            log_odds=gap(np.log(qi.clip(1.0e-100))),
            calls=calls,
        )
    increments = -np.logaddexp(0.0, -pkt["slope"] * signs[idx] * phases)
    return dict(
        cap=len(w),
        digest=sha256(w).hexdigest(),
        source_mode=pkt["method"],
        soft=pkt["soft"],
        gain=gain,
        level=lev,
        slope=pkt["slope"],
        region=int(g[j]),
        positions=np.flatnonzero(g == g[j]).tolist(),
        prior=prior,
        likelihood=evidence,
        methods=methods,
        measured=[
            dict(
                axis=int(axis),
                sign=int(signs[axis]),
                required=float(phases[x, k]),
                rival=float(phases[y, k]),
                contribution=float(increments[x, k] - increments[y, k]),
            )
            for k, axis in enumerate(idx)
        ],
    )


def main():
    report = json.loads((ROOT / "turn-held-13-examples.json").read_text())
    lost = report["cases"]["direct"]
    i, j = lost["i"], lost["field"]["near"]
    if i != 8 or j != 87:
        raise ValueError("Different loss example")
    low = wire(i, 12, "field")
    rows = []
    tok, p = inputs()
    contrast = [lost["field"][k] for k in ("original", "replacement")]
    for mode in ("row", "field"):
        w = wire(i, 13, mode)
        before = prefix(w, len(low))
        if mode == "row" and inspect(low)[1] != inspect(before)[1]:
            raise ValueError("Short observations not a prefix")
        for buf in (before, w):
            r = analyze(buf, j, tok, p, contrast)
            rows.append(r)
            print(
                r["cap"], r["gain"], len(r["measured"]), r["methods"]["row"], r["methods"]["field"]
            )
    save_json(
        ROOT / "rates-hester.json",
        dict(
            i=i,
            j=j,
            contrast=contrast,
            original=sha256(low).hexdigest(),
            prefix_match=True,
            rows=rows,
        ),
    )


if __name__ == "__main__":
    main()
