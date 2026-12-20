"""Price the actual angular sign sequence, conditioned on an uncompressed prefix."""

import json
from time import perf_counter as clock

import numpy as np
import torch
from angular_wire import read
from cavity_wire import predict
from contrast_wire import GUIDES
from front_read import SHEET
from sign_price import CAP, strip
from string_screen import small, source
from string_wire import KEYS
from surface_fit import ROOT
from turn_planes import GRID
from turn_wire import values

from common import save_csv, save_json

FULL = 512
FREE = (256, 512, 768, -1)
SLOPES = (24, 48, 96, 192)
EPS = 1.0e-30


def likelihood(hi, lo, p, slope):
    # All order and threshold choices are determined by past observations.
    if not np.array_equal(hi["g"], lo["g"]) or any(
        hi[k] != lo[k] for k in ("gain", "level", "profile", "shift", "divisor")
    ):
        raise ValueError("Incompatible prefix")
    known = lo["signs"] != 0
    if not np.array_equal(lo["signs"][known], hi["signs"][known]) or not np.array_equal(
        lo["center"][known], hi["center"][known]
    ):
        raise ValueError("Changed early bits")
    i, j = np.where((hi["signs"] != 0) & ~known)
    grid = values(p, hi["g"], hi["level"], hi["gain"])
    expected = grid["expected"][i, :, j].astype("f8")
    r = hi["signs"][i, j, None] * (expected - hi["center"][i, j, None] / GRID)
    loglik = np.zeros_like(grid["valid"], dtype="f8")
    np.add.at(loglik, i, -np.logaddexp(0.0, -slope * r))
    return loglik, len(i)


def logcost(q, valid, loglik):
    # Mixture over the same public trial at a site throughout the suffix.
    pm = np.where(valid, np.maximum(q.astype("f8"), EPS), 0)
    pm /= pm.sum(1, keepdims=True)
    ll = np.full_like(pm, -np.inf)
    ll[valid] = np.log(pm[valid]) + loglik[valid]
    c = ll.max(1)
    if not np.isfinite(c).all():
        raise ValueError("Invalid trial probabilities")
    return -(c + np.log(np.exp(ll - c[:, None]).sum(1))) / np.log(2.0)


def summary(rows):
    out = []
    for free in FREE:
        for slope in SLOPES:
            for guide in GUIDES:
                r = [x for x in rows if (x["free"], x["slope"], x["guide"]) == (free, slope, guide)]
                if not r:
                    continue
                out.append(
                    dict(
                        free=free,
                        slope=slope,
                        method=guide,
                        records=len(r),
                        fits=sum(x["bits"] <= x["available"] for x in r),
                        fits32=sum(x["bits"] + 32 <= x["available"] for x in r),
                        raw=sum(x["raw"] for x in r),
                        available=sum(x["available"] for x in r),
                        bits=sum(x["bits"] for x in r),
                        worst=max(x["bits"] - x["available"] for x in r),
                    )
                )
    return out


def main():
    start = clock()
    torch.set_num_threads(1)
    _, p, public, *_ = small()
    refs = json.loads(SHEET.read_text())["rows"]
    cases = [x for x in refs if x["cap"] == FULL]
    rows = []
    for k, item in enumerate(cases, 1):
        orig = source(item)
        hi = read(strip(orig, 0), p)
        i, v = item["i"], item["version"]
        lower = next(x for x in refs if x["cap"] == CAP and x["i"] == i and x["version"] == v)
        for free in FREE:
            diff = 8 * (FULL - CAP)
            base = strip(orig, free + diff if free != -1 else -1)
            if base != strip(source(lower), free):
                raise ValueError("Writer prefixes disagree")
            lo = read(base, p)
            probabilities = {g: predict(KEYS[g], lo, p, public)[0] for g in GUIDES}
            for slope in SLOPES:
                lp, b = likelihood(hi, lo, p, slope)
                if b != 8 * (FULL - len(base)):
                    raise ValueError("Lost measurements")
                for g, q in probabilities.items():
                    costs = logcost(q, p["valid"][lo["g"]], lp)
                    rows.append(
                        dict(
                            i=i,
                            version=v,
                            guide=g,
                            free=free,
                            slope=slope,
                            raw=b,
                            available=b - diff,
                            bits=float(costs.sum()),
                            worst=float(costs.max()),
                        )
                    )
        print(k, i, v, len(rows), round(clock() - start, 1), flush=True)
        if k == 1:
            save_csv(ROOT / "sign-law-pilot.csv", summary(rows))
    save_csv(ROOT / "sign-law.csv", summary(rows))
    save_json(ROOT / "sign-law.json", dict(seconds=clock() - start, rows=rows))


if __name__ == "__main__":
    main()
