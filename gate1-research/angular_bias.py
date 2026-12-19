"""Calibrate continuously measured signs on the two seen examples, with no supplied locations."""

import json
from time import perf_counter as clock

import numpy as np
from angular_probe import audit
from drop_planes import responses
from qa_flow import probability
from qa_head import norm
from relation_assets import shared
from relation_blocks import collection
from relation_law import posterior
from relation_order import shortest
from relation_trial import names
from relation_wire import read, write
from surface_fit import ROOT
from surface_grade import decoded
from surface_map import conditional, project
from surface_observe import votes
from surface_public import context, directions, embeddings, nearest

from common import save_json, verify


def inputs(h, m, p, d, iterative):
    x = directions(h, p)
    _, a, e = project(h, m, p, d)
    if iterative:
        t = embeddings(m)[a]
        mix = np.einsum("nk,nkd->nd", probability(-e / 4.0), t)
        trial = conditional(m, mix, t)
        e = ((trial - h[:, None, :]) ** 2).sum(2)
    return x, a, e


def angular(data, p, d, t, blend, region=4.0):
    x, a, e = data
    g = votes(a, probability(-e / region), p)
    q = probability(-e / t)
    u = norm(np.einsum("nk,nkd->nd", q, d[a]))
    v = norm((1.0 - blend) * x + blend * u)
    return g, responses(g, v, d, p), nearest(u, d)


def main():
    start = clock()
    m, tok, p, d, _, _, public = shared()
    docs = collection(tok)[0]["dev"]
    results = []
    for i, cap in enumerate((2048, 1792)):
        doc = docs[i]
        h = context(m, embeddings(m)[doc.ids])
        path, folder = names("dev", i, cap)
        receipt = json.loads(path.read_text())
        record = receipt["outcomes"]["field"]
        w = verify(folder / "field", record["sha256"]).read_bytes()
        orig = read(w, p)
        cfg = {k: orig[k] for k in ("level", "gain", "slope", "profile")}
        for iterative in (False, True):
            t = clock()
            data = inputs(h, m, p, d, iterative)
            pre_s = clock() - t
            for scale, blend, region in (
                (8.0, 0.9, 4.0),
                (2.0, 0.9, 4.0),
                (2.0, 0.9, 1.0),
                (2.0, 0.97, 1.0),
            ):
                t = clock()
                g, x, y = angular(data, p, d, scale, blend, region)
                wt, rate = write(p, g, x, cap, region=shortest(g, p), **cfg)
                pkt = read(wt, p)
                if scale == 8.0 and not iterative:
                    assert wt[32:] == w[32:]
                fit = clock() - t
                out = {}
                for method in ("field", "stack", "frozen"):
                    q, _ = posterior(pkt, p, public, method)
                    values = audit(pkt, p, q, doc.ids, tok)
                    out[method] = values
                extra = {}
                for j in [122, 274, 614, 971, 1073] if i == 0 else [23, 1168]:
                    _, a, e = data
                    order = e[j].argsort()
                    extra[j] = dict(
                        target=decoded(tok, doc.ids[j : j + 1]),
                        inverse=decoded(tok, y[j : j + 1]),
                        mass=float(probability(-e[j : j + 1] / scale).max()),
                        alternatives=[decoded(tok, a[j, k : k + 1])[:20] for k in order[:2]],
                        scores=e[j, order].tolist(),
                    )
                result = dict(
                    i=i,
                    cap=cap,
                    iterative=iterative,
                    scale=scale,
                    blend=blend,
                    region=region,
                    rate=rate,
                    inverse_errors=int((y != doc.ids).sum()),
                    sites=extra,
                    results=out,
                    pre_s=pre_s,
                    fit_s=fit,
                )
                print(
                    i,
                    int(iterative),
                    scale,
                    blend,
                    region,
                    result["inverse_errors"],
                    out["field"]["absent"],
                    out["field"]["nominal_violations"],
                    *[r["errors"] for r in out.values()],
                    flush=True,
                )
                results.append(result)
    save_json(ROOT / "angular-bias.json", dict(records=results, elapsed_s=clock() - start))


if __name__ == "__main__":
    main()
