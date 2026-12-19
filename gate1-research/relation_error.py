"""Measure where one seen publisher name left its true cone. No reserved examples."""

import json

import numpy as np
from qa_rate import combine
from relation_blocks import collection
from relation_wire import read
from surface_fit import CACHE, ROOT, checked
from surface_grade import decoded
from surface_regions import load
from turn_public import assets
from turn_wire import posterior, values

from common import save_json, verify


def details(doc, tok, w, p, site):
    pkt = read(w, p)
    method = pkt["method"]
    q, _ = posterior(pkt, p, "field" if method == "repeat" else method)
    g = pkt["g"]
    ref = p["groups"][g]
    indexes = np.arange(len(g))
    target = doc.ids
    required = ref == target[:, None]
    winner = ref[indexes, q.argmax(1)]
    planes = values(p, g, pkt["level"], pkt["gain"])["expected"]
    margins = planes * pkt["signs"][:, None]
    matching = ((margins > 0) | ((margins == 0) & (pkt["signs"][:, None] >= 0))).all(2) & p[
        "valid"
    ][g]
    eligible = (matching & required).any(1)
    count = matching.sum(1)
    err = winner != target
    seq = []
    for i in np.flatnonzero(err):
        bits = np.flatnonzero(pkt["signs"][i])
        correct = required[i]
        j = int(q[i].argmax())
        value = q[i, correct].sum()
        rank = int(1 + np.sum((q[i] > value) & p["valid"][g[i]]))
        seq.append(
            dict(
                i=int(i),
                sites=int((g == g[i]).sum()),
                copies=int((target == target[i]).sum()),
                bits=len(bits),
                compatible=int(count[i]),
                in_region=bool(correct.any()),
                true_matches=bool(eligible[i]),
                probability=float(value),
                rank=rank,
                prediction=float(q[i, j]),
                winner_matches=bool(matching[i, j]),
            )
        )
    examples = []
    for i in range(*site):
        if not err[i]:
            continue
        a = np.flatnonzero(required[i])
        idx = q[i].argsort()[::-1][:5]
        use = np.flatnonzero(pkt["signs"][i])
        row = dict(
            i=i,
            truth=decoded(tok, target[i : i + 1]),
            top=[decoded(tok, ref[i, j : j + 1]) for j in idx],
            mass=q[i, idx].tolist(),
            site_signs=pkt["signs"][i, use].tolist(),
            signed=margins[i, a][:, use].tolist(),
            predicted=decoded(tok, winner[i : i + 1]),
            used=use.tolist(),
        )
        examples.append(row)
    summary = dict(
        n=len(g),
        errors=len(seq),
        absent=int((~required.any(1)).sum()),
        wrong_sign=int((~eligible & required.any(1)).sum()),
        all_tied=int((eligible & (count > 1)).sum()),
        wrong_sign_errors=int(np.sum(err & ~eligible & required.any(1))),
        ties_errors=int(np.sum(err & eligible & (count > 1))),
        sole_errors=int(np.sum(err & eligible & (count == 1))),
        rare_errors=sum(r["copies"] == 1 for r in seq),
        no_edges_errors=sum(r["sites"] == 1 for r in seq),
        rank_above_five=sum(r["rank"] > 5 for r in seq),
    )
    return dict(errors=seq, examples=examples, summary=summary)


def main():
    tok = checked()
    doc = collection(tok)[0]["dev"][0]
    p = combine({**load(), **assets()})
    pilot = json.loads((ROOT / "relation-pilot.json").read_text())
    assert doc.uid == pilot["uid"]
    out = {}
    for mode, c in pilot["outcomes"].items():
        w = verify(CACHE / "relation-pilot" / mode, c["sha256"]).read_bytes()
        audit = details(doc, tok, w, p, (62, 68))
        print(mode, audit["summary"], audit["examples"], flush=True)
        out[mode] = audit
    save_json(ROOT / "relation-error.json", out)


if __name__ == "__main__":
    main()
