"""Reproduce sign reversals and decompose public trial error on the seen pilot."""

import hashlib
import json
from collections import Counter
from time import perf_counter as clock

import numpy as np
from contrast_build import folder, read_spec
from contrast_frame import evaluate
from contrast_planes import split
from contrast_run import filename, verify_case
from contrast_wire import parse, restore
from relation_assets import shared
from scope_sources import prepare
from surface_fit import ROOT
from surface_grade import decoded
from surface_public import context, embeddings

from common import save_json, verify


def reversal(bank, target, truth):
    """Orient the first failed split toward the correct public trial."""
    selected = np.arange(len(bank))
    for k in range(len(bank).bit_length() - 1):
        a, b, margin, branch = split(bank[selected])
        expected = int(branch[np.flatnonzero(selected == truth)[0]])
        seen = int(a @ target >= b)
        if expected != seen:
            s = 2 * expected - 1
            return k + 1, s * a, s * b, margin
        selected = selected[branch == seen]
    raise ValueError("The projection is on the expected branch")


def census(m, tok, x, h, q, est, i, v, arm):
    labels = q.labels
    sites = np.arange(labels.shape[1])[None, :] < (1 << q.order[:, None])
    hit = (labels == x[:, None]) & sites
    bad = np.flatnonzero((est != x) & hit.any(1))
    out = []
    for j in bad:
        k = int(np.flatnonzero(hit[j])[0])
        b = q.features[j, : 1 << q.order[j]]
        lev, a, cut, margin = reversal(b, h[j], k)
        trial = b[k].astype("f8")
        # Replace only the trial's own input, then propagate it through all neighbors.
        orig = labels[:, 0].copy()
        orig[j] = x[j]
        exact = context(m, embeddings(m)[orig])[j].astype("f8")
        clean = a @ trial - cut
        self_effect = a @ (exact - trial)
        neighbor_effect = a @ (h[j].astype("f8") - exact)
        measured = a @ h[j] - cut
        if (
            clean + 1e-8 < margin
            or measured > 1e-8
            or abs(clean + self_effect + neighbor_effect - measured) > 1e-6
        ):
            raise ValueError("Inconsistent additive decomposition")
        out.append(
            dict(
                i=i,
                version=v,
                method=arm,
                j=int(j),
                level=lev,
                bits=int(q.order[j]),
                truth=decoded(tok, x[j : j + 1]),
                prediction=decoded(tok, est[j : j + 1]),
                minimum=float(margin),
                clean=float(clean),
                own=float(self_effect),
                neighbors=float(neighbor_effect),
                observed=float(measured),
                own_sufficient=bool(clean + self_effect <= 0),
                neighbors_sufficient=bool(clean + neighbor_effect <= 0),
            )
        )
    return out


def main():
    start = clock()
    assets = shared()
    m, tok = assets[:2]
    m.requires_grad_(False)
    docs, _ = prepare(tok)
    records = []
    total = 0
    reads = 0
    for item in read_spec():
        r = json.loads(filename(item).read_text())
        verify_case(item, r)
        i, v = item["i"], item["version"]
        x = docs["dev"][i][v]
        h = context(m, embeddings(m)[x])
        if hashlib.sha256(h.tobytes()).hexdigest() != item["target"]:
            raise ValueError("Changed target")
        for arm, result in r["outcomes"].items():
            total += 1
            if result["plane_error"] == 0:
                continue
            data = verify(folder(item) / arm, result["sha256"]).read_bytes()
            est, frame, _ = restore(data, assets)
            _, bits, _ = evaluate(frame, h=h)
            if not np.array_equal(bits, parse(data)[-1]):
                raise ValueError("Nonreproducible signs")
            cases = census(m, tok, x, h, frame, est, i, v, arm)
            if len(cases) != result["plane_error"] or cases[0]["j"] != result["crossed"]["j"]:
                raise ValueError("Miss count changed")
            records.extend(cases)
            reads += 1
        print(i, v, total, reads, len(records), flush=True)
    stats = dict(
        packets=total,
        affected=reads,
        errors=len(records),
        level=Counter(r["level"] for r in records),
        own_sufficient=sum(r["own_sufficient"] for r in records),
        neighbors_sufficient=sum(r["neighbors_sufficient"] for r in records),
        sites=len({(r["i"], r["version"], r["j"]) for r in records}),
        seconds=clock() - start,
    )
    save_json(ROOT / "contrast-crossing.json", dict(stats=stats, rows=records))
    print(stats)


if __name__ == "__main__":
    main()
