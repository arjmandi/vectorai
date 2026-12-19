"""Swap an omitted factor effect into the existing paid mode list when margins fail."""

import numpy as np
from factor_lab import fc, law
from margin import bounds, repair

from machine import attributes


def improve(y, head, wire):
    base, trace = repair(y, head, wire)
    g, ids, _, family = fc.read(wire)
    _, bits, _, _, _ = bounds(wire)
    labels = attributes.infer(y, head)[0]

    def wrong(z):
        return np.flatnonzero((labels != attributes.infer(z, head)[0]).any(1))

    z = fc.solve(base)
    fail = wrong(z)
    stats = dict(trace=trace, remaining=len(fail), add=[], remove=[], candidates=0)
    if not len(fail):
        return base, stats
    # The discarded signal most aligned to typed group boundaries in failed rows.
    features = np.column_stack(
        [np.eye(k + 1)[labels[:, j] + 1] for j, k in enumerate(attributes.WIDTHS)]
    )
    missing = g.analyze(features)
    missing[ids] = 0
    score = np.sum(missing**2, 1)
    score *= np.isin(np.arange(g.count) % law.M, fail % law.M)
    # Reserve the main effects with largest embedding energy and typed separation.
    energy = (g.analyze(y)[ids] ** 2).sum(1) + 2 * (g.analyze(features)[ids] ** 2).sum(1)
    old = ids[np.argsort(energy)]
    new = np.flatnonzero(score > 1e-14)
    new = new[np.argsort(-score[new])]
    best = base
    loss = (len(fail), float(np.sum((z - y) ** 2)))
    for k, j in [(1, 0), (1, 1), (2, 0), (4, 0), (8, 0)]:
        if len(new) < k + j or len(old) < k:
            continue
        proposed = np.sort(np.r_[np.setdiff1d(ids, old[:k]), new[j : j + k]])
        fit = g.fit(y, proposed, family)
        patch = fc.encode(g, proposed, fit, family, bits, len(wire), 0)
        candidate, hist = repair(y, head, patch)
        estimate = fc.solve(candidate)
        score = (len(wrong(estimate)), float(np.sum((estimate - y) ** 2)))
        stats["candidates"] += 1
        if score < loss:
            best = candidate
            loss = score
            stats.update(
                remaining=score[0],
                add=new[j : j + k].tolist(),
                remove=old[:k].tolist(),
                second=hist,
            )
        if not score[0]:
            break
    return best, stats


if __name__ == "__main__":
    import json

    from factor_lab import ROOT, heads, isolated
    from held import DEST, RECORDS
    from panel import TMP, docs
    from separator import test

    from common import save_json, verify
    from machine import observations
    from phase_score import observe

    h, w = heads()
    out = {}
    with isolated("factor_code") as client:
        for i, o in [(40, "mixed"), (41, "edit42")]:
            d = next(x for x in docs(i) if x.order == o)
            y = np.load(TMP / f"{d.key}.npy")
            obs = observations.prepare(d, w)
            for key in ("factor_ode", "factor_linear", "factor_direct"):
                r = json.loads((DEST / f"{d.key}.json").read_text())[key]
                wire = verify(RECORDS / d.key / key, r["sha256"]).read_bytes()
                candidate, stats = improve(y, h, wire)
                pred = client.request(candidate)
                stats["after"] = observe(pred, obs)[0]
                g, ids, _, _ = fc.read(candidate)
                if i == 40:
                    labs = attributes.infer(y, h)[0].reshape(-1, 9, 5)[:, 8, 0]
                    stats["new_separator"] = test(g.matrix[:, ids[ids % 9 == 8] // 9], labs == 1)
                out[f"{d.key}/{key}"] = stats
                print(
                    i,
                    key,
                    stats["remaining"],
                    stats["add"],
                    stats["remove"],
                    stats["after"]["strict"],
                    stats.get("new_separator", {}).get("separable"),
                    flush=True,
                )
    save_json(ROOT / "exchange-pilot.json", out)
