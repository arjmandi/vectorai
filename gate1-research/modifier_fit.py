"""One fixed base schedule and four operator budgets. No fit uses a question or position."""

import json
import resource
from time import perf_counter as clock

from angular_bias import angular, inputs
from angular_wire import write as plain
from counter_screen import PROFILE
from modifier_wire import dictionary, tag, write
from polarity_wire import original
from relation_order_fit import loaded
from scope_sources import VERSIONS, prepare
from surface_fit import CACHE, ROOT
from surface_public import context, embeddings
from turn_write import shared

from common import digest, save_json

MENU = {
    "base": (0, "equal"),
    "all8": (8, "equal"),
    "freq8": (8, "frequency"),
    "aux8": (8, "auxiliary"),
    "aux24": (24, "auxiliary"),
}
MODES = ("prior", "nominal", "fast", "single", "stack", "tied", "field")
RATES = (448, 512)
DEST = CACHE / "modifier"


def fit(h, m, p, d, bank):
    g, x, labels = angular(inputs(h, m, p, d, False), p, d, 2.0, 0.9, 1.0)
    rows = []
    for cap in RATES:
        t = clock()
        w, r = plain(p, g, x, cap, **PROFILE)
        dt = clock() - t
        choices = {}
        for name, (n, style) in MENU.items():
            t = clock()
            buf, info = write(w, p, bank, x, n, style)
            choices[name] = (buf, info, clock() - t)
        rows.append((cap, w, r, dt, choices))
    return labels, rows


def main():
    m, tok, p, d, *_ = shared()
    p.update(loaded())
    seen, metadata = prepare(tok)
    bank = dictionary(tok)
    prev = json.loads((ROOT / "scope-dev-writes.json").read_text())["cases"]
    cases = []
    t0 = clock()
    for i, collection in enumerate(seen["dev"]):
        for v in VERSIONS:
            raw = collection[v]
            t = clock()
            h = context(m, embeddings(m)[raw])
            encoded = clock() - t
            t = clock()
            labels, outputs = fit(h, m, p, d, bank)
            elapsed = clock() - t
            for cap, w, rate, base_s, choices in outputs:
                folder = DEST / f"{i}-{v}-{cap}"
                folder.mkdir(parents=True, exist_ok=True)
                old = next(r for r in prev if (r["i"], r["version"], r["cap"]) == (i, v, cap))
                from hashlib import sha256

                if sha256(original(w, "field")).hexdigest() != old["files"]["standard"]["field"]:
                    raise ValueError("Original packet changed")
                items = {}
                for name, (buf, info, extra) in choices.items():
                    files = {}
                    for key in MODES:
                        path = folder / f"{name}-{key}"
                        coded = tag(buf, key)
                        if len(coded) != cap:
                            raise ValueError("Rate violation")
                        path.write_bytes(coded)
                        files[key] = digest(path)
                    items[name] = dict(info=info, files=files, extra_s=extra)
                cases.append(
                    dict(
                        i=i,
                        version=v,
                        cap=cap,
                        target=metadata["dev"][i]["uids"][v],
                        encoded_s=encoded,
                        elapsed_s_both=elapsed,
                        inverse_errors=int((labels != raw).sum()),
                        rate=rate,
                        base_s=base_s,
                        profiles=items,
                    )
                )
            print(i, v, round(clock() - t0, 2), flush=True)
    save_json(
        ROOT / "modifier-fit.json",
        dict(
            cases=cases,
            menu=MENU,
            elapsed_s=clock() - t0,
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


if __name__ == "__main__":
    main()
