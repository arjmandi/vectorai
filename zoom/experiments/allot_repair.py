"""Evaluate the stricter first-paragraph contract with original phase budgets."""

import argparse
import copy
import json

import numpy as np

from src.arrival import prefix_targets
from src.mandatory import opening

from .allot_eval import controls, score
from .allot_select import CAPS, POLICY, Session
from .common import write
from .hop_data import titles
from .race_panel import reference, summarize


def audit(s, config, limit, rows):
    c = s.cost
    z = s.gain(config["source"], config["share"])
    cost = np.zeros_like(c)
    order = np.zeros_like(s.order)
    depth = np.zeros((s.n, len(CAPS)), "i")
    for start in range(0, s.n, 32):
        sl = slice(start, start + 32)
        perm, d = opening(c[sl], z[sl], CAPS, limit)
        cost[sl] = np.take_along_axis(c[sl], perm, 1)
        order[sl] = np.take_along_axis(s.order[sl], perm, 1)
        depth[sl] = d
        rows.append(
            dict(
                book=s.d.j,
                start=start,
                n=len(d),
                limit=limit,
                initial=c[sl, 0].sum(),
                first=cost[sl, 0].sum(),
                quota=len(d) * CAPS[0],
                minimum=c[sl].min(1).sum(),
                changes=np.count_nonzero(perm[:, 0]),
                rank_cost=perm[:, 0].sum(),
                max_rank=1 + int(perm[:, 0].max()),
            )
        )
    b = copy.copy(s)
    b.cost = cost
    b.order = order
    b.actual = prefix_targets(np.take_along_axis(s.d.hit, order, axis=1), s.d.required)
    return b, depth


def contracts(s, config, rows):
    for limit in (4096, 2048):
        a, d = audit(s, config, limit, rows)
        yield a, ("mandatory" if limit == 4096 else "limited", 32, limit, True, d)
    # Equal-share control. Charge everyone the chosen minimum first.
    # Split remaining words uniformly, retaining each unused allowance.
    out = np.zeros((s.n, len(CAPS)), "i")
    for i in range(0, s.n, 32):
        w = a.cost[i : i + 32]
        left = np.array(CAPS) - w[:, 0].sum() // len(w) - (w[:, 0].sum() % len(w) > 0)
        out[i : i + 32] = (
            w.cumsum(1)[:, :, None] <= np.minimum(2048, w[:, 0, None] + left[None, :])[:, None, :]
        ).sum(1)
    yield a, ("uniform_extra", 32, 2048, True, out)


MATCH = ("selected", "protected", "protected_2048", "direct", "prefix", "match_density", "upper")


def contrasts(mode, subset, cap):
    for method in ("mandatory", "limited"):
        for control in (
            *MATCH,
            "uniform_extra",
            "prior",
            "prior_free",
            "calibrated",
            "reviewed",
            "quarter",
        ):
            yield method, control
        if method == "limited":
            yield method, "mandatory"


def main(part):
    config = json.loads(POLICY.read_bytes())["selected"]
    table = []
    bills = []
    proof = []
    for j in titles(part):
        s = Session(j)
        for changed, data in contracts(s, config, proof):
            q, a = score(changed, data)
            table.extend(q)
            bills.extend(a)
    label = "allot_repair_" + part
    write(label + "_proof", proof)
    write(label + "_work", bills)
    others = [reference(part, "allot", MATCH), *controls(part)]
    summarize(table, label, contrasts, others)
    print(sum(a["empty"] for a in bills), sum(a["lost"] for a in bills), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=["val", "test"])
    main(p.parse_args().part)
