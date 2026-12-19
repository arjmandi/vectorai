"""Check the first lexical choice on all development bundles. No question scoring."""

import hashlib
from time import perf_counter as clock

import numpy as np
from relation_assets import shared
from relation_blocks import collection
from relation_design import MENU, build
from relation_law import posterior
from relation_wire import tag
from surface_fit import ROOT
from surface_public import context, embeddings
from turn_trial import bytecheck

from common import save_json

MODES = ("row", "once", "prior", "single", "frozen", "stack", "field")


def fit(base, mode, p, net):
    t = clock()
    options = []
    values = []
    labels = base["labels"]
    for _w, _c, pkt in base["candidates"]:
        q, calls = posterior(pkt, p, net, mode)
        ref = p["groups"][pkt["g"]]
        y = ref[np.arange(len(labels)), q.argmax(1)]
        mass = np.sum(q * (ref == labels[:, None]), axis=1)
        options.append(
            dict(
                calls=calls,
                loss=int((y != labels).sum()),
                nll=float(-np.log(np.maximum(1.0e-30, mass)).mean()),
            )
        )
        values.append(y)
    choice = min(range(len(options)), key=lambda i: (options[i]["loss"], options[i]["nll"]))
    w, c, _ = base["candidates"][choice]
    packet = tag(w, mode)
    entry = dict(
        mode=mode,
        choice=choice,
        options=options,
        sha256=hashlib.sha256(packet).hexdigest(),
        rate=c,
        fit_s=clock() - t,
    )
    return entry, values


def trial(i, doc, cap, bank):
    m, _, p, d, _, _, net = bank
    t = clock()
    h = context(m, embeddings(m)[doc.ids])
    base = build(h, m, p, d, cap)
    results = {}
    for mode in MODES:
        entry, ys = fit(base, mode, p, net)
        bytecheck(entry, cap)
        for option, y in zip(entry["options"], ys, strict=True):
            option.update(errors=int(np.sum(y != doc.ids)))
        idx = entry["choice"]
        entry.update(
            errors=int(np.sum(ys[idx] != doc.ids)),
            sites=np.flatnonzero(ys[idx] != doc.ids).tolist(),
        )
        results[mode] = entry
    row = dict(
        i=i,
        uid=doc.uid,
        n=len(h),
        cap=cap,
        meta_s=base["pre_s"],
        elapsed_s=clock() - t,
        inverse_errors=int((base["labels"] != doc.ids).sum()),
        outcomes=results,
    )
    save_json(ROOT / "relation-development" / f"{i:02}-{cap}.json", row)
    print(
        i + 1,
        14,
        cap,
        row["n"],
        row["inverse_errors"],
        *[m["errors"] for m in results.values()],
        round(row["elapsed_s"], 2),
        flush=True,
    )


def main():
    bank = shared()
    dev = collection(bank[1])[0]["dev"]
    for cap in MENU:
        for i, doc in enumerate(dev):
            trial(i, doc, cap, bank)


if __name__ == "__main__":
    main()
