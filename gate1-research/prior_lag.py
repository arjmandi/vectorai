"""Remove only the homogeneous carry in a causal log-prior update.

The experiment holds every measurement fixed and computes ideal bit costs.
The programs here are development probes, not new wire format identifiers.
"""

import argparse
import json
import resource
from time import perf_counter as clock

import numpy as np
import torch
from angular_wire import read
from front_read import SHEET
from prior_equation import ORIGINAL, PROBES, retention, step
from sign_forecast import BLOCK, evidence
from sign_law import FULL, logcost
from sign_price import CAP, strip
from sign_refresh import PROGRAMS, Filter
from string_screen import small, source
from surface_fit import ROOT

from common import digest, save_json


def measure(m, method, parts, *, update=step):
    """Update recursively and partition every predicted bit by block and region multiplicity."""
    start = clock()
    calls = m.count
    valid = m.model.valid[: m.model.n].numpy()
    repeated = np.bincount(m.model.dst.numpy(), minlength=m.model.n) > 0
    z = m.start
    history = np.zeros_like(parts[0])
    blocks = []
    for part in parts:
        obs = m.attach(history)
        z = update(m, method, z, obs)
        q = m.posterior(z, obs)[: m.model.n].numpy()
        cost = logcost(q, valid, part)
        blocks.append(
            dict(
                bits=float(cost.sum()),
                repeated=float(cost[repeated].sum()),
                unique=float(cost[~repeated].sum()),
            )
        )
        history += part
    return dict(
        bits=sum(x["bits"] for x in blocks),
        repeated=sum(x["repeated"] for x in blocks),
        unique=sum(x["unique"] for x in blocks),
        first=blocks[0]["bits"],
        stages=blocks,
        calls=m.count - calls,
        elapsed_s=clock() - start,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    start = clock()
    torch.set_num_threads(1)
    _, p, public, *_ = small()
    items = [x for x in json.loads(SHEET.read_text())["rows"] if x["cap"] == FULL]
    previous = ROOT / "sign-forecast.json"
    old = {(x["i"], x["version"], x["method"]): x for x in json.loads(previous.read_text())["rows"]}
    assert len(items) == 20 and len(old) == 20 * len(PROGRAMS)
    if args.pilot:
        items = items[:1]
    rows = []
    for j, x in enumerate(items, 1):
        orig = source(x)
        initial = strip(orig, -1)
        full = strip(orig, 0)
        parts = evidence(full, p)
        budget = 8 * (CAP - len(initial))
        with torch.inference_mode():
            m = Filter(read(initial, p), p, public)
            for name in ORIGINAL if args.pilot else PROBES:
                k = x["i"], x["version"], name
                rec = measure(m, name, parts)
                if name in PROGRAMS:
                    assert rec["bits"] == old[k]["bits"] and rec["calls"] == old[k]["calls"]
                    assert [b["bits"] for b in rec["stages"]] == old[k]["stages"]
                rows.append(
                    dict(i=x["i"], version=x["version"], method=name, available=budget, **rec)
                )
        print(j, len(items), round(clock() - start, 1), flush=True)
    label = "prior-lag-pilot.json" if args.pilot else "prior-lag.json"
    save_json(
        ROOT / label,
        dict(
            rows=rows,
            block=BLOCK,
            carry=retention("field"),
            source=digest(SHEET),
            reference=digest(previous),
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            seconds=clock() - start,
        ),
    )


if __name__ == "__main__":
    main()
