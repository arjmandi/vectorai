"""Two fixed observations, four independent variants, five development excerpts only."""

import resource
from time import perf_counter as clock

from angular_bias import angular, inputs
from angular_wire import write
from counter_screen import PROFILE
from polarity_wire import marker, original, repair, tag
from relation_order_fit import loaded
from scope_sources import VERSIONS, prepare
from surface_fit import CACHE, ROOT
from surface_public import context, embeddings
from turn_write import shared

from common import digest, save_json

RATES = (448, 512)
MODES = ("prior", "fast", "single", "stack", "tied", "field")
KINDS = ("standard", "polarity")
DEST = CACHE / "scope-dev"


def writer(h, m, p, d, dictionary):
    t = clock()
    g, x, labels = angular(inputs(h, m, p, d, False), p, d, 2.0, 0.9, 1.0)
    prior = clock() - t
    out = []
    for c in RATES:
        base = clock()
        w, r = write(p, g, x, c, **PROFILE)
        elapsed = clock() - base
        start = clock()
        fixed, adjustment = repair(w, p, dictionary, x)
        delta = clock() - start
        out.append(
            (
                c,
                w,
                fixed,
                dict(rate=r, adjustment=adjustment, pre_s=prior, base_s=elapsed, extra_s=delta),
            )
        )
    return out, labels


def main():
    m, tok, p, d, *_ = shared()
    p.update(loaded())
    seen, metadata = prepare(tok)
    bank = marker(tok)
    cases = []
    for i, collection in enumerate(seen["dev"]):
        for v in VERSIONS:
            raw = collection[v]
            t = clock()
            h = context(m, embeddings(m)[raw])
            encoded = clock() - t
            records, labels = writer(h, m, p, d, bank)
            for c, w, fixed, info in records:
                folder = DEST / f"{i}-{v}-{c}"
                folder.mkdir(parents=True, exist_ok=True)
                files = {}
                for kind in KINDS:
                    group = {}
                    for key in MODES:
                        buf = original(w, key) if kind == "standard" else tag(fixed, key)
                        assert len(buf) == c
                        path = folder / f"{kind}-{key}"
                        path.write_bytes(buf)
                        group[key] = digest(path)
                    files[kind] = group
                cases.append(
                    dict(
                        i=i,
                        version=v,
                        cap=c,
                        target=metadata["dev"][i]["uids"][v],
                        encoded_s=encoded,
                        inverse_errors=int((labels != raw).sum()),
                        **info,
                        files=files,
                    )
                )
            print(i, v, round(clock() - t, 2), flush=True)
    save_json(
        ROOT / "scope-dev-writes.json",
        dict(cases=cases, peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
    )


if __name__ == "__main__":
    main()
