"""Audit deployed accuracy and asymmetric dependencies for the relative-sign pilot."""

import hashlib
import json
from time import perf_counter as clock

import numpy as np
import torch
from angular_bias import angular, inputs
from relation_assets import shared
from relation_audit import assess, pair
from relation_blocks import collection
from relative_law import Relative
from relative_pilot import CONFIG
from relative_wire import read, tag, write
from surface_fit import ROOT
from surface_public import context, embeddings

from common import save_json


def main():
    start = clock()
    m, tok, p, d, _, _, public = shared()
    raw = collection(tok)[0]["dev"][1]
    h = context(m, embeddings(m)[raw.ids])
    g, x, _ = angular(inputs(h, m, p, d, False), p, d, 2.0, 0.9, 1.0)
    w, _ = write(p, g, x, 1792, budget=240, kind="spread", **CONFIG)
    wt = tag(w, "field")
    sha = hashlib.sha256(wt).hexdigest()
    r = json.loads((ROOT / "relative-pilot.json").read_text())["records"][5]
    assert sha == r["sha256"]
    pkt = read(wt, p)
    full = Relative(pkt, p, public, dtype=torch.float64)
    small = Relative(pkt, p, public)
    truth = full.rows == torch.as_tensor(raw.ids.astype(int))[:, None]
    assert truth.any(1).all()
    # Find the group containing a site with highly contested orientation.
    group = int(abs(full.orientation[0] - 0.5).argmin())
    site = int(full.sites[group, 0])
    coupling = pair(full, site=site)
    assert np.isfinite(coupling["autodiff"])
    print("coupled", coupling, flush=True)
    records = []
    with torch.inference_mode():
        t = clock()
        ref = full.integrate(steps=32)
        elapsed = clock() - t
        for field, k in ((small, 4), (small, 8), (full, 16)):
            t = clock()
            q = field.integrate(steps=k)
            record = dict(steps=k, dtype=str(q.dtype), seconds=clock() - t, **assess(q, ref, truth))
            print(record, flush=True)
            records.append(record)
        single = small.solve("single")
        frozen = small.solve("frozen")
        analytic = small.local * np.exp(-3.0) + (1 - np.exp(-3.0)) * single
        assert torch.allclose(analytic, frozen, atol=2.0e-7)
        fixed = assess(frozen, ref, truth)
    save_json(
        ROOT / "relative-audit.json",
        dict(
            sha256=sha,
            reference=32,
            reference_s=elapsed,
            group=group,
            sites=full.sites[group].tolist(),
            coupling=coupling,
            records=records,
            frozen=fixed,
            elapsed_s=clock() - start,
        ),
    )


if __name__ == "__main__":
    main()
