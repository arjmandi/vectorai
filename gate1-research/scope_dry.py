"""One previously measured development input, writer cost and selection geometry only."""

import resource
from time import perf_counter as clock

from modifier_wire import dictionary
from relation_assets import shared
from scope_check import search
from scope_fit import SEARCH, writer
from scope_sources import prepare
from surface_fit import ROOT
from surface_public import context, embeddings
from turn_trial import bytecheck
from turn_write import sq

from common import save_json


def main():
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
    summary = {}
    for mode, (buf, item) in out.items():
        bytecheck(item, cap)
        if mode in SEARCH:
            search(mode, item, energy, cap, buf)
        dt = item["fit_s"]
        summary[mode] = {k: v for k, v in item.items() if k != "trace"}
        print(
            mode,
            len(buf),
            round(dt, 2),
            item.get("tail"),
            item.get("key"),
            round(item["sse"] / energy, 5),
            flush=True,
        )
    save_json(
        ROOT / "scope-dry.json",
        dict(
            i=0,
            version="original",
            cap=cap,
            energy=energy,
            rows=summary,
            elapsed_s=clock() - t,
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


if __name__ == "__main__":
    main()
