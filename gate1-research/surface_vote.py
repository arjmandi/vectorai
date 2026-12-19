"""Separate trial error from pooled voting loss on the ferry office examples."""

import numpy as np
from pier_story import document
from qa_flow import probability
from surface_fit import ROOT, objects
from surface_map import project
from surface_observe import votes
from surface_public import context, embeddings
from surface_regions import load

from common import save_json


def diagnosis(doc, m, tok, p, d):
    h = context(m, embeddings(m)[doc.ids])
    u, a, e = project(h, m, p, d)
    similarity = (d[a] * u[:, None, :]).sum(2)
    modes = {f"cost{t}": -e / t for t in (8, 4, 2, 1)}
    modes.update({f"direction{t}": t * similarity for t in (16, 32, 64)})
    out = dict(
        complete=int((a == doc.ids[:, None]).any(1).sum()),
        trial_top=int((a[np.arange(len(h)), e.argmin(1)] == doc.ids).sum()),
        choices={},
    )
    for key, z in modes.items():
        g = votes(a, probability(z), p)
        hit = (p["groups"][g] == doc.ids[:, None]).any(1)
        row = out["choices"][key] = dict(correct=int(hit.sum()), missing=[])
        for i in np.flatnonzero(~hit)[:12]:
            row["missing"].append(
                dict(
                    j=int(i),
                    word=tok.decode([int(doc.ids[i])]),
                    cost=e[i].tolist(),
                    trials=[tok.decode([int(y)]) for y in a[i]],
                    cos=similarity[i].tolist(),
                )
            )
        print(key, hit.sum(), [r["word"] for r in row["missing"]], flush=True)
    return out


def main():
    m, tok, p, d = objects()
    p.update(load())
    report = {
        k: diagnosis(document(tok, i), m, tok, p, d) for i, k in enumerate(("before", "after"))
    }
    save_json(ROOT / "surface-vote.json", report)


if __name__ == "__main__":
    main()
