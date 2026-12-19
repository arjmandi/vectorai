"""Did evolution or a different measurement protect the unqueried date? Development only."""

import json
import math
from time import perf_counter as clock

import numpy as np
import torch
from angular_wire import read
from counter_reader import compatible, flat
from counter_trial import names
from margin_report import shared
from relation_law import Flow
from surface_fit import ROOT, checked

from common import save_json, verify


def threshold(a, b, x, y, log_factor):
    """One-step log odds log_factor + log(a+w*x) - log(b+w*y), where 0<=w<=1."""
    # Rescale numerator and denominator so neither exponential exceeds one.
    d, e = math.exp(min(log_factor, 0)), math.exp(min(-log_factor, 0))
    constant = a * d - b * e
    slope = x * d - y * e
    if slope == 0:
        return None
    crossing = -constant / slope
    return crossing if 0 <= crossing <= 1 else None


def inspect_site(w, j, truth, rival, tok, p, public):
    name, base = flat(w)
    pkt = read(base, p)
    m = Flow(pkt, p, public, dtype=torch.float64)

    def word(t):
        return tok.decode([int(m.rows[j, t])], skip_special_tokens=False)

    def which(s):
        (k,) = [i for i in np.flatnonzero(m.valid[j].numpy()) if word(i) == s]
        return int(k)

    x, y = which(truth), which(rival)

    def odds(z):
        return float(z[j, x] - z[j, y])

    local = m.local
    like = odds(m.like)
    prior = odds(m.p0.log())
    context = m.weight * odds(m.message(local))
    counts = m.prior(local)
    current = odds(counts.log())
    members = np.flatnonzero(pkt["g"] == pkt["g"][j])
    correction = []
    for i in members:
        if i == j:
            continue
        corrected = counts[j] - local[i]
        correction.append(
            dict(
                i=int(i),
                winner=word(local[i].argmax()),
                required=float(local[i, x]),
                rival=float(local[i, y]),
                without=float(like + context + corrected[x].log() - corrected[y].log()),
            )
        )

    def describe(q):
        return dict(
            winner=word(q[j].argmax()),
            required=float(q[j, x]),
            rival=float(q[j, y]),
            margin=float(q[j, x] - q[j, y]),
        )

    results = {
        k: describe(m.solve(k))
        for k in ("prior", "single", "frozen", "stack", "deep", "tied", "field")
    }
    results["context_only"] = describe(m.target(local, copy=False))
    results["count_only"] = describe(m.target(local, content=False))
    log_factor = like + context
    base = m.rate * m.p0[j]
    extra = counts[j] - base
    cross = threshold(float(base[x]), float(base[y]), float(extra[x]), float(extra[y]), log_factor)
    match = compatible(p, pkt)[j]
    target = m.target(local)
    if abs(odds(target.log()) - (log_factor + current)) > 1.0e-9:
        raise ValueError("Wrong decomposition")
    return dict(
        writer=name,
        profile=pkt["profile"],
        shift=pkt["shift"],
        lift="soft" if pkt["soft"] else "hard",
        signs=int((pkt["signs"][j] != 0).sum()),
        alternatives=int(match.sum()),
        required_compatible=bool(match[x]),
        rival_compatible=bool(match[y]),
        term=dict(
            likelihood=like,
            prior=prior,
            context=context,
            count_delta=current - prior,
            local=like + prior,
            single=log_factor + current,
        ),
        crossing=cross,
        others=correction,
        results=results,
    )


def main():
    start = clock()
    torch.set_num_threads(1)
    tok = checked()
    p, public = shared()
    path, folder = names("dev", 0, 768)
    rec = json.loads(path.read_text())
    j = 433
    idx = rec["positions"].index(j)
    before = rec["sides"]["before"]
    rival = before["outcomes"]["single"]["names"][idx]
    good = before["outcomes"]["field"]
    if good["edits"][idx] != 1:
        raise ValueError("Grader did not certify the comparison word")
    truth = good["names"][idx]
    if j in rec["targets"] or truth == rival:
        raise ValueError("Expected the unqueried date loss")
    rows = []
    with torch.inference_mode():
        for key in ("single", "field"):
            source = before["outcomes"][key]
            packet = verify(folder / "before" / key, source["sha256"]).read_bytes()
            row = inspect_site(packet, j, truth, rival, tok, p, public)
            row["sha256"] = source["sha256"]
            rows.append(row)
            print(key, row["term"], row["results"]["single"], row["results"]["field"], flush=True)
    save_json(
        ROOT / "counter-miss.json",
        dict(
            source=0,
            cap=768,
            position=j,
            truth=truth,
            rival=rival,
            rows=rows,
            elapsed_s=clock() - start,
        ),
    )


if __name__ == "__main__":
    main()
