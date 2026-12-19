"""Source and calibration checks, without fitting any reader or grading predictions."""

import numpy as np
from relation_news import corpus
from scope_sources import VERSIONS, prepare
from surface_fit import ROOT, checked, parts, training

from common import save_json


def main():
    tok = checked()
    data, spec = prepare(tok)
    bank = set(parts(training(tok)))
    prior = set(parts(corpus(tok)))
    runs = {}
    out = {}
    for k in data:
        rows = []
        runs[k] = set()
        for i, doc in enumerate(data[k]):
            info = spec[k][i]
            anchors, signals = info["spans"]["subject"], info["spans"]["adv"]
            a, b = (slice(*a) for a in anchors)
            c, d = (slice(*s) for s in signals)
            u = doc["original"]
            seen = set()
            for j, name in enumerate(VERSIONS):
                t = doc[name]
                np.testing.assert_array_equal(t[a], u[b] if j & 1 else u[a])
                np.testing.assert_array_equal(t[b], u[a] if j & 1 else u[b])
                np.testing.assert_array_equal(t[c], u[d] if j & 2 else u[c])
                np.testing.assert_array_equal(t[d], u[c] if j & 2 else u[d])
                np.testing.assert_array_equal(np.sort(t), np.sort(u))
                seen.update(parts(t))
            rows.append(
                dict(
                    i=i,
                    training=len(seen & bank),
                    context_training=len(seen & prior),
                    previous=len(seen & runs[k]),
                    size=info["size"],
                    words=info["words"],
                    separation=abs(c.start - d.start),
                    changed_anchor=info["edited_anchor"],
                    changed_marker=info["edited_signs"],
                )
            )
            runs[k].update(seen)
        out[k] = dict(
            rows=rows,
            groups=len({t["group"] for t in spec[k]}),
            collections=len(rows),
            pieces=4 * sum(len(t["original"]) for t in data[k]),
            source_bytes=4 * sum(r["size"] for r in rows),
            words=[min(r["words"] for r in rows), max(r["words"] for r in rows)],
            separation=[min(r["separation"] for r in rows), max(r["separation"] for r in rows)],
            coverage={s: sum(r["words"] >= s for r in rows) for s in (48, 112, 224)},
            overlap=sum(r["training"] + r["context_training"] for r in rows),
        )
    out["common"] = len(runs["dev"] & runs["held"])
    save_json(ROOT / "scope-audit.json", out)
    print(out["common"], out["dev"]["overlap"], out["held"]["overlap"], flush=True)


if __name__ == "__main__":
    main()
