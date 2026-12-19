"""Audit only seen reconstructions, before trying an alternative inverse problem."""

import json
from time import perf_counter as clock

import numpy as np
from relation_assets import shared
from relation_blocks import collection
from relation_law import posterior
from relation_trial import names
from relation_wire import read
from surface_fit import ROOT
from surface_grade import decoded
from turn_wire import values

from common import save_json, verify


def audit(pkt, p, q, ids, tok):
    g = pkt["g"]
    ref = p["groups"][g]
    choices = np.argsort(-q, axis=1, kind="stable")
    hard = ref[np.arange(len(ids)), choices[:, 0]]
    valid = ref == ids[:, None]
    assert valid.sum(axis=1).max() <= 1
    present = valid.any(axis=1)
    index = (np.arange(len(ids)), valid.argmax(axis=1))
    rank = np.where(present, np.argmax(choices == index[1][:, None], axis=1) + 1, -1)
    s = pkt["signs"]
    base = values(p, g, pkt["level"], pkt["gain"])["expected"]
    if "center" in pkt:
        base = base - pkt["center"][:, None, :] / 1024
    # Rules for zeros are explicit, even on quantized plane boundaries.
    sig = np.where(base >= 0.0, 1, -1)
    mismatch = ((-sig * s[:, None, :]) > 0).sum(axis=2)
    tol = ((-base * s[:, None, :]) > 0.1).sum(axis=2)
    truth = np.where(present, mismatch[index], -1)
    tol_truth = np.where(present, tol[index], -1)
    exact = ((mismatch == 0) & (ref > 0)).sum(axis=1)
    # This is conditional on a noiseless public-direction model, not an inverse bound.
    ambiguous = (truth == 0) & (exact > 1)
    error = hard != ids
    near = rank == 2
    mask = q.max(axis=1) > 0.99
    examples = []
    for i in np.flatnonzero(error)[:6]:
        examples.append(
            dict(
                i=int(i),
                rank=int(rank[i]),
                confidence=float(q[i].max()),
                original=decoded(tok, ids[i : i + 1])[:28],
                recovered=decoded(tok, hard[i : i + 1])[:28],
                measured=int(np.count_nonzero(s[i])),
                wrong=int(truth[i]),
                compatible=int(exact[i]),
            )
        )
    return dict(
        n=len(g),
        errors=int(error.sum()),
        within_two=int(near.sum()),
        within_four=int((error & present & (rank <= 4)).sum()),
        absent=int((~present).sum()),
        missing_sites=np.flatnonzero(~present).tolist(),
        worst_rank=int(rank.max()),
        nominal_violations=int((truth > 0).sum()),
        beyond_tolerance=int((tol_truth > 0).sum()),
        ambiguities=int(ambiguous.sum()),
        empty=int((exact == 0).sum()),
        nominally_decisive=int(((truth == 0) & (exact == 1)).sum()),
        missed_despite_unique=int(((truth == 0) & (exact == 1) & error).sum()),
        missed_despite_compliance=int(((truth == 0) & error).sum()),
        missed_with_large_violation=int(((tol_truth > 0) & error).sum()),
        confident_errors=int((mask & error).sum()),
        confident=int(mask.sum()),
        examples=examples,
    )


def main():
    start = clock()
    _, tok, p, _, _, _, public = shared()
    docs = collection(tok)[0]["dev"]
    results = []
    for i, cap in enumerate((2048, 1792)):
        path, folder = names("dev", i, cap)
        receipt = json.loads(path.read_text())
        for method in ("field", "stack", "frozen", "row"):
            record = receipt["outcomes"][method]
            w = verify(folder / method, record["sha256"]).read_bytes()
            pkt = read(w, p)
            q, _ = posterior(pkt, p, public)
            values = audit(pkt, p, q, docs[i].ids, tok)
            result = dict(i=i, cap=cap, method=method, sha256=record["sha256"], **values)
            if i == 1:
                loc = slice(23, 27)
                hard = p["groups"][pkt["g"], q.argmax(axis=1)]
                result.update(
                    phrase=decoded(tok, docs[i].ids[loc]), contrast=decoded(tok, hard[loc])
                )
            print(i, cap, method, *[v for k, v in values.items() if k != "examples"], flush=True)
            results.append(result)
    save_json(ROOT / "angular-probe.json", dict(records=results, elapsed_s=clock() - start))


if __name__ == "__main__":
    main()
