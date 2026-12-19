"""Audit writer pruning against the earlier exhaustive development receipt."""

import json
import resource
from time import perf_counter as clock

import numpy as np
from modifier_wire import dictionary
from relation_assets import shared
from scope_check import search
from scope_fit import SEARCH, writer
from scope_sources import prepare
from surface_fit import ROOT
from surface_public import context, embeddings
from turn_write import sq

from common import save_json


def main():
    before = json.loads((ROOT / "scope-dry.json").read_text())
    old = shared()
    tok = old[1]
    bank = (*old, dictionary(tok))
    data, _ = prepare(tok)
    raw = data["dev"][0]["original"]
    h = context(old[0], embeddings(old[0])[raw])
    energy = sq(h - h.mean(0, dtype="f8"))
    cap = 448
    t = clock()
    out = writer(h, bank, cap)
    rows = []
    for mode, (buf, item) in out.items():
        ref = before["rows"][mode]
        delta = item["sse"] - ref["sse"]
        if mode in SEARCH:
            search(mode, item, energy, cap, buf)
            if ref["index"] != item["index"] or ref["loss"] != list(item["loss"]):
                raise ValueError(f"Different selection for {mode}")
        if not np.isfinite(delta) or delta:
            raise ValueError("Reconstruction changed")
        rows.append(
            dict(
                mode=mode,
                sse_delta=delta,
                new_s=item["fit_s"],
                previous_s=ref["fit_s"],
                lifts=item.get("lifts", 0),
                identical=item.get("identical", 0),
                skipped=item.get("skipped", 0),
            )
        )
    t1 = clock() - t
    save_json(
        ROOT / "scope-prune.json",
        dict(
            i=0,
            version="original",
            cap=cap,
            energy=energy,
            rows=rows,
            elapsed_s=t1,
            previous_s=before["elapsed_s"],
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )
    print(len(out), t1, before["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
