"""An equal-rate intervention on seen sources. Only ordered states enter the writer."""

import json
import resource
from time import perf_counter as clock

from angular_bias import angular, inputs
from angular_wire import tag as oldtag
from angular_wire import write
from counter_data import split
from counter_screen import PROFILE
from polarity_wire import WORDS, marker, read, repair, tag
from relation_order_fit import loaded
from surface_fit import CACHE, ROOT
from surface_public import context, embeddings
from turn_write import shared

from common import digest, save_json

CAP = 768
DEST = CACHE / "polarity"
MODES = ("prior", "fast", "single", "stack", "tied", "field")


def fit(h, m, p, d, dictionary):
    t = clock()
    g, x, _ = angular(inputs(h, m, p, d, False), p, d, 2.0, 0.9, 1.0)
    w, rate = write(p, g, x, CAP, **PROFILE)
    base = clock() - t
    original = oldtag(w, "field")
    stamp = clock()
    buf, info = repair(w, p, dictionary, x)
    extra = clock() - stamp
    pkt, test = read(buf, p, dictionary)
    assert test == {k: info[k] for k in test} and (pkt["g"] == g).all()
    return original, buf, dict(rate=rate, changes=info, base_s=base, repair_s=extra)


def main():
    m, tok, p, d, *_ = shared()
    p.update(loaded())
    dictionary = marker(tok)
    sets, _ = split(tok)
    screen = json.loads((ROOT / "counter-screen.json").read_text())["records"]
    index = {}
    for s in screen:
        if s["cap"] == CAP:
            index[s["i"]] = s
    rows = []
    for i, pair in enumerate(sets["dev"]):
        for side, raw in zip(("before", "after"), pair, strict=True):
            dest = DEST / f"{i:02}-{side}"
            dest.mkdir(parents=True, exist_ok=True)
            stamp = clock()
            h = context(m, embeddings(m)[raw.ids])
            setup = clock() - stamp
            original, buf, info = fit(h, m, p, d, dictionary)
            assert len(buf) == len(original) == CAP
            (dest / "original").write_bytes(original)
            assert digest(dest / "original") == index[i][side]["digest"]
            receipts = {}
            for mode in MODES:
                payload = tag(buf, mode)
                (dest / mode).write_bytes(payload)
                receipts[mode] = digest(dest / mode)
            rows.append(
                dict(
                    i=i,
                    side=side,
                    n=len(h),
                    uid=raw.uid,
                    encoder_s=setup,
                    **info,
                    original=index[i][side]["digest"],
                    files=receipts,
                )
            )
            print(i, side, info["changes"], flush=True)
    save_json(
        ROOT / "polarity-fit.json",
        dict(
            rows=rows, cap=CAP, words=WORDS, peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        ),
    )


if __name__ == "__main__":
    main()
