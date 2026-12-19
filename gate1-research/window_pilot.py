"""Descriptive cross-context comparisons on the one development collection."""

from time import perf_counter as clock

import numpy as np
from window_basis import frame, score
from window_data import ROOT, index, material
from window_encode import load
from window_fit import fields, prior
from window_head import infer
from window_wire import PROFILES, fit, initial

from common import save_json
from interpreter import answer
from machine import attributes, words


def evaluate(y, z, h, lines, qs, pairs):
    f, w = infer(z, h)
    fs = attributes.typed(f)
    bad = np.flatnonzero((w != words.codes(lines, h)).any(1))
    first = None if not len(bad) else [lines[bad[0]], words.decode(w[bad[:1]], h)[0]]

    def check(q):
        pred = answer(fs, q.question, q.prefix)
        return pred.answer == q.answer and set(pred.evidence) == set(q.support)

    return dict(
        rrse=100 * float(np.linalg.norm(z - y) / np.linalg.norm(y)),
        benchmark=score(f, lines, qs),
        words=len(lines) - len(bad),
        example=first,
        paired=score(f, lines, pairs),
        pair_trace=[int(check(q)) for q in pairs],
    )


def main():
    data = index()
    p = prior()
    h = frame()
    p["center"] = h["center"]
    out = {}
    for v in ("original", "edited"):
        lines, off, q, pairs = material(data, "dev", v)
        y, _ = load("dev", v)
        f = fields(y, h)
        for profile in PROFILES:
            start = clock()
            b, meta = fit(y, f, off, p, 2048, profile)
            t = clock()
            z, *_ = initial(b, p)
            end = clock()
            stats = evaluate(y, z, h, lines, q, pairs)
            out[v + "_" + profile] = dict(**stats, **meta, write_s=t - start, restore_s=end - t)
            print(
                v,
                profile,
                stats["rrse"],
                stats["benchmark"],
                stats["paired"],
                stats["words"],
                stats["example"],
                meta,
                flush=True,
            )
    save_json(ROOT / "window-pilot.json", out)


if __name__ == "__main__":
    main()
