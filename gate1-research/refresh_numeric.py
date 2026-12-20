"""Forward-accuracy audit. Hold the decoded path fixed while checking approximations.

Do not substitute a different step count in an arithmetic decoder. A changed
CDF can alter the entire remaining path, even if the endpoints are close.
"""

import hashlib
import resource
from time import perf_counter as clock

import numpy as np
import torch
from angular_wire import inspect, read
from refresh_fit import folder, read_spec
from refresh_wire import BLOCK, restore
from sign_forecast import evidence
from sign_law import logcost
from sign_packet import raw
from sign_refresh import Filter
from sign_stream import initialize
from string_screen import small
from surface_fit import ROOT
from text_constraint import best_path

from common import save_json, verify


@torch.inference_mode()
def path(w, p, public, transitions, n, dtype):
    start = clock()
    f, body = inspect(w)
    initial = read(raw(f, body[: f[9]]), p)
    parts = evidence(w, p, BLOCK)
    valid = p["valid"][initial["g"]]
    groups = p["groups"][initial["g"]]
    m = Filter(initial, p, public, dtype)
    history = []
    observed = np.zeros_like(valid, dtype="f8")
    z = m.start
    cost = 0.0
    for part in parts:
        z, q = m.forecast("field", z, observed, steps=n)
        history.append(q.astype(float))
        cost += float(logcost(q, valid, part).sum())
        observed += part
    _, prob = m.forecast("field", z, observed, steps=n)
    a, ok = best_path(prob, groups, transitions)
    if not ok:
        raise ValueError("Invalid byte sequence")
    wts = np.array([initialize(q, valid) for q in history])
    return (
        np.array(history),
        wts,
        prob,
        a,
        dict(n=n, calls=m.count, ideal_bits=cost, elapsed_s=clock() - start),
    )


def delta(x, ref):
    hx, wx, px, ax, info = x
    hr, wr, pr, ar, stats = ref
    return dict(
        **info,
        peak_block_abs=float(np.max(np.abs(hx - hr))),
        peak_endpoint_abs=float(np.max(np.abs(px - pr))),
        differing_weights=int((wx != wr).sum()),
        changed_pieces=int((ax != ar).sum()),
        cost_delta=info["ideal_bits"] - stats["ideal_bits"],
    )


def main():
    start = clock()
    torch.set_num_threads(1)
    _, p, public, _, transitions = small()
    items = [x for x in read_spec() if x["version"] == "original"]
    rows = []
    for item in items:
        r = item["records"]["field"]
        data = verify(folder(item) / "field", r["sha256"]).read_bytes()
        w, q, g, _ = restore(data, p, public)
        if hashlib.sha256(w).hexdigest() != r["expanded"] or g != "field":
            raise ValueError("Different observations")
        lo = path(w, p, public, transitions, 2, torch.float32)
        if not np.allclose(lo[2], q, rtol=0.0, atol=2e-6):
            raise ValueError("Changed endpoint")
        mid = path(w, p, public, transitions, 4, torch.float64)
        high = path(w, p, public, transitions, 12, torch.float64)
        checks = dict(
            i=item["i"],
            sha256=r["sha256"],
            signs=r["rate"]["signs"],
            production=delta(lo, high),
            intermediate=delta(mid, high),
            reference=high[-1],
        )
        rows.append(checks)
        print(
            len(rows),
            len(items),
            checks["production"]["changed_pieces"],
            round(clock() - start, 1),
            flush=True,
        )
    save_json(
        ROOT / "refresh-numeric.json",
        dict(
            rows=rows,
            elapsed_s=clock() - start,
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


if __name__ == "__main__":
    main()
