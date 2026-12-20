"""Diagnostic only. Distinguish missing alternatives from sign errors and reader errors."""

import hashlib
from collections import Counter
from time import perf_counter as clock

import numpy as np
from relation_assets import shared
from relation_law import posterior
from scope_sources import prepare
from sketch_build import BITS, name
from sketch_clash import once
from sketch_geometry import frame
from sketch_run import read_sheet
from sketch_wire import MODES, parse
from surface_fit import ROOT
from surface_grade import decoded
from surface_public import context, embeddings
from turn_write import sq

from common import save_json, verify


def distort(z, b, s):
    if z.shape != s.shape or b.shape != (len(z), len(z)):
        raise ValueError("Invalid axes")
    if not np.allclose(b.T @ b, np.eye(len(z)), atol=1.0e-12):
        raise ValueError("Expected orthogonal observation")
    y = b @ z
    if not np.array_equal(y >= 0, s > 0) or not np.isin(s, [-1.0, 1.0]).all():
        raise ValueError("Sign mismatch")
    projection = b.T @ s
    best = float(np.mean(np.abs(y)))
    gap = best * projection - z
    error = sq(gap)
    formula = sq(z) - len(z) * best**2
    flip = (projection >= 0) != (z >= 0)
    lower = sq(z[flip])
    if not np.isclose(error, formula, atol=1.0e-10) or lower > error + 1.0e-9:
        raise ValueError("Projection identity failed")
    reflected = (y[:, None] - 2 * b * z[None, :]) >= 0
    invariant = (reflected == (s > 0)[:, None]).all(0)
    return projection, flip, invariant, dict(scale=best, sse=error, identity=formula, lower=lower)


def check(row, assets, raw, meta, style):
    m, tok, p, _, _, _, public = assets
    t = clock()
    key = style + "_field"
    src = name(row["i"], row["version"]) / key
    data = verify(src, row["records"][key]["sha256"]).read_bytes()
    pkt, b, s, mode, rule = parse(data, p)
    if mode != style or rule != "clash_field":
        raise ValueError("Wrong method")
    g = p["groups"][pkt["g"]]
    local = posterior(pkt, p, public, "prior")[0]
    second = once(pkt, p, public)
    axes = frame(m, g, local, BITS, second)
    sites = axes.positions
    pair = g[sites[:, None], axes.pair]
    proposal = g[np.arange(len(g)), second.argmax(1)]
    score = b.T @ s
    # Compute decisions before inspecting ground truth.
    selected = pair[np.arange(len(sites)), (score >= 0).astype(int)]
    guess = proposal.copy()
    guess[sites] = selected
    prep = clock() - t
    h = context(m, embeddings(m)[raw])
    if hashlib.sha256(h.tobytes()).hexdigest() != row["target"]:
        raise ValueError("Wrong target")
    z = axes.coordinates(h)
    _, flip, invisible, ident = distort(z, b, s)
    truth = raw[sites]
    inside = (truth[:, None] == pair).any(1)
    bad = selected != truth
    nominal = pair[np.arange(len(z)), (z >= 0).astype(int)]
    flags = dict(
        missing=~inside,
        wrong_axis=(truth != nominal) & inside,
        recovered=(~bad) & (truth != nominal),
        spoiled=bad & (truth == nominal),
        wrong=bad,
        sign_flip=flip,
        reflection=invisible,
        lost=(proposal[sites] == truth) & bad,
        gained=(proposal[sites] != truth) & ~bad,
        zero=score == 0,
    )
    if np.any(bad != (flags["missing"] | ((truth != nominal) & ~flip) | flags["spoiled"])):
        raise ValueError("Inconsistent error categories")
    counts = {k: int(v.sum()) for k, v in flags.items()}
    counts.update(
        total=len(z),
        pieces=len(raw),
        correct=int((guess == raw).sum()),
        outside_miss=int((guess != raw).sum() - bad.sum()),
        base=int((proposal == raw).sum()),
        support=int(all(np.array_equal(guess[a:d], raw[a:d]) for a, d in meta["supports"])),
    )
    examples = []
    for j in np.flatnonzero(bad)[:3]:
        examples.append(
            dict(
                site=int(sites[j]),
                target=decoded(tok, truth[j : j + 1]),
                decoded=decoded(tok, selected[j : j + 1]),
                alternatives=[decoded(tok, pair[j, a : a + 1]) for a in range(2)],
                coordinate=float(z[j]),
                signed_proxy=float(score[j]),
                flags=[k for k, v in flags.items() if v[j]],
            )
        )
    return dict(
        i=row["i"],
        version=row["version"],
        mode=style,
        counts=counts,
        projection=ident,
        examples=examples,
        prep_s=prep,
    )


def main():
    start = clock()
    assets = shared()
    assets[0].requires_grad_(False)
    docs, meta = prepare(assets[1])
    rows = []
    for row in read_sheet():
        i, v = row["i"], row["version"]
        for style in MODES:
            rows.append(check(row, assets, docs["dev"][i][v], meta["dev"][i], style))
    totals = {}
    for style in MODES:
        counts = Counter()
        for row in rows:
            if row["mode"] == style:
                counts.update(row["counts"])
        totals[style] = dict(counts)
    save_json(ROOT / "sketch-axes.json", dict(totals=totals, rows=rows, elapsed_s=clock() - start))
    print(totals, flush=True)


if __name__ == "__main__":
    main()
