"""Grader-only geometric census on completed development records. Never a deployable policy."""

import json
from collections import Counter
from time import perf_counter as clock

import numpy as np
from angular_wire import read as angular
from cone_metric import geometry, radii, support
from counter_data import split
from counter_packets import filename
from polarity_wire import marker, read
from rate_signs import inputs
from relation_order_fit import loaded
from scope_pilot import DEST
from scope_sources import prepare
from surface_fit import ROOT

from common import save_csv, save_json, verify


def dated(tok, p):
    seen = split(tok)[0]["dev"]
    table = json.loads((ROOT / "counter-screen.json").read_text())["records"]
    for row in table:
        i, c = row["i"], row["cap"]
        for j, v in enumerate(("before", "after")):
            buf = verify(filename(i, c, v), row[v]["digest"]).read_bytes()
            yield "date", i, c, v, angular(buf, p), seen[i][j].ids


def scopes(tok, p):
    seen = prepare(tok)[0]["dev"]
    refs = json.loads((ROOT / "scope-dev-writes.json").read_text())["cases"]
    bank = marker(tok)
    for row in refs:
        i, c, v = row["i"], row["cap"], row["version"]
        path = DEST / f"{i}-{v}-{c}" / "standard-field"
        buf = verify(path, row["files"]["standard"]["field"]).read_bytes()
        yield "scope", i, c, v, read(buf, p, bank)[0], seen[i][v]


def analysis(p, pkt, truth):
    d, valid, nominal, bins = geometry(p, pkt)
    required = (p["groups"][pkt["g"]] == truth[:, None]) & valid
    outside = ~required.any(1)
    n = len(truth)
    exact = (required & nominal).any(1)
    compatible = (required & (d == 0)).any(1)
    stats = dict(
        n=n,
        outside=int(outside.sum()),
        nominal_correct=int(exact.sum()),
        nominal_empty=int((~nominal.any(1)).sum()),
        nominal_unique=int((nominal.sum(1) == 1).sum()),
        nominal_single_wrong=int(((nominal.sum(1) == 1) & ~exact).sum()),
        closed_correct=int(compatible.sum()),
    )
    info = []
    # Only an oracle diagnostic. Ignore missing reference rows when finding the smallest radius
    # and keep those rows in every denominator.
    for label, groups in (("global", np.zeros(n, int)), ("binned", bins)):
        code = radii(d[~outside], required[~outside], groups[~outside])
        keep = support(d[~outside], valid[~outside], groups[~outside], code)
        assert np.all((keep & required[~outside]).any(1))
        count = int((keep.sum(1) == 1).sum())
        stats[label + "_unique"] = count
        stats[label + "_candidates"] = int(keep.sum())
        info.append(dict(name=label, code=code.tolist(), unique=count))
    return stats, info


def main():
    start = clock()
    tok, p = inputs()
    p.update(loaded())
    rows, details = [], []
    totals = {}
    for pool in (dated, scopes):
        for kind, i, c, v, pkt, truth in pool(tok, p):
            stats, info = analysis(p, pkt, truth)
            tag = dict(kind=kind, i=i, version=v, cap=c)
            rows.append(dict(**tag, **stats))
            details.append(dict(**tag, oracle=info))
            totals.setdefault(f"{kind}-{c}", Counter()).update(stats)
    save_csv(ROOT / "cone-census.csv", rows)
    save_json(
        ROOT / "cone-census.json",
        dict(
            role="source only, not eligible",
            totals=totals,
            details=details,
            elapsed_s=clock() - start,
        ),
    )
    print(totals, flush=True)


if __name__ == "__main__":
    main()
