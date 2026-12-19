"""Ferry office only. Attribute initial errors to the region, truncation or later inference."""

from time import perf_counter as clock

import numpy as np
from pier_story import document
from qa_flow import probability
from qa_rate import combine
from surface_field import Field
from surface_fit import ROOT, objects
from surface_observe import observe
from surface_public import context, embeddings
from surface_regions import load
from surface_wire import pack, tag, unpack

from common import save_json


def compare(g, x, p, doc, cap, r, profile="active"):
    raw, cost = pack(g, x, p, cap, r, profile=profile)
    assert len(raw) == cap
    packet = unpack(raw, p)
    assert np.array_equal(g, packet["g"])
    methods = ("row", "once", "twice", "bp", "field", "map", "mf", "euler") if r else ("row",)
    result = dict(cost=cost, probes={})
    for slope in (3.0, 6.0, 12.0, 24.0):
        w = tag(raw, "field", slope, False)
        field = Field(p, unpack(w, p))
        trials = field.ids == doc.ids[:, None]
        scores = result["probes"][str(slope)] = dict(listed=int(trials.any(1).sum()), modes={})
        for method in methods:
            start = clock()
            y = field.endpoint(method)
            winner = field.selected(y)
            a = winner == doc.ids
            scores["modes"][method] = dict(
                correct=int(a.sum()),
                wrong=np.flatnonzero(~a).tolist(),
                nll=float(-np.log(np.maximum(1.0e-30, (probability(y) * trials).sum(1))).sum()),
                seconds=clock() - start,
            )
    return result


def main():
    m, tok, p, d = objects()
    p = combine({**p, **load()})
    doc = document(tok, 0)
    h = context(m, embeddings(m)[doc.ids])
    report = {}
    for blend in (0.35, 0.0, 0.7):
        g, x = observe(h, m, p, d, blend)
        membership = (p["groups"][g] == doc.ids[:, None]).any(1)
        row = report[str(blend)] = dict(
            n=len(g),
            group_hits=int(membership.sum()),
            diversity=len({(int(i), z.tobytes()) for i, z in zip(g, x > 0, strict=True)}),
            distinct=int(len(np.unique(doc.ids))),
            rates={},
        )
        print(blend, len(h), membership.sum(), row["distinct"], row["diversity"], flush=True)
        for cap in (2048, 1536, 1280):
            trials = row["rates"][str(cap)] = {}
            for r in (0, 1, 2, 3):
                try:
                    res = compare(g, x, p, doc, cap, r)
                except ValueError as exc:
                    if "Insufficient" in str(exc):
                        continue
                    raise
                trials[str(r)] = res
                print(
                    cap,
                    r,
                    res["cost"]["unary"],
                    *[
                        tuple(
                            [a["listed"]]
                            + [
                                v["correct"]
                                for k, v in a["modes"].items()
                                if k in ("row", "once", "field", "bp")
                            ]
                        )
                        for a in res["probes"].values()
                    ],
                    flush=True,
                )
    save_json(ROOT / "surface-pilot.json", report)


if __name__ == "__main__":
    main()
