"""Paired directional derivatives and finite-depth accuracy on a single seen excerpt."""

import json
from time import perf_counter as clock

import numpy as np
import torch
from angular_wire import read
from front_read import SHEET
from relation_assets import shared
from relation_law import posterior
from scope_sources import prepare
from sketch_clash import once
from sketch_flow import Observation
from sketch_geometry import frame
from sketch_probe import BITS
from sketch_wire import MODES, parse, prefix, write
from string_screen import source
from surface_fit import ROOT
from surface_public import context, embeddings
from text_constraint import alphabet, best_path

from common import save_json


def contrasts(flow, limit=8):
    """Unit orthogonal zero-sum directions at distinct sites. Stay on the simplex."""
    pos = flow.axes.positions[:limit]
    pairs = flow.axes.pair[:limit]
    base = flow.local.clone()
    row = np.arange(len(pos))
    d = torch.zeros((len(pos), *base.shape), dtype=base.dtype)
    for k, i, (a, b) in zip(row, pos, pairs, strict=True):
        base[i] *= 0.6
        base[i, a] += 0.2
        base[i, b] += 0.2
        d[k, i, a] = 2**-0.5
        d[k, i, b] = -(2**-0.5)

    def f(x):
        return flow.transfer(x, "full", 0.5) - x

    responses = []
    with torch.no_grad():
        for h in (0.04, 0.02):
            projected = []
            for j in range(len(pos)):
                v = (f(base + h * d[j]) - f(base - h * d[j])) / (2 * h)
                projected.append((v * d).sum((1, 2)).numpy())
            responses.append(np.stack(projected, axis=1))
    difference = responses[0] - responses[0].T
    i, j = np.unravel_index(np.abs(difference).argmax(), difference.shape)
    return dict(
        sites=[int(pos[i]), int(pos[j])],
        derivative=[[float(x[i, j]), float(x[j, i])] for x in responses],
        deviations=[float(np.linalg.norm(x - x.T)) for x in responses],
        change=float(np.linalg.norm(responses[0] - responses[1])),
    )


def audit(flow, transitions):
    rows = flow.rows.numpy()
    t = clock()
    answers = []
    for n in (4, 8, 16, 32):
        flow.trace = []
        flow.calls = 0
        q, info = flow.solve("field", steps=n)
        idx, ok = best_path(q, rows, transitions)
        answers.append((n, q, idx, ok, info["sum_error"], info["minimum"], clock() - t))
        print(n, round(clock() - t, 1), flush=True)
    _, ref, y, *_ = answers[-1]
    result = []
    for n, q, idx, ok, err, low, dt in answers:
        result.append(
            dict(
                steps=n,
                feasible=ok,
                minimum=low,
                mass_error=err,
                time_until_s=dt,
                max_error=float(np.abs(q - ref).max()),
                rel=float(np.linalg.norm(q - ref) / np.linalg.norm(ref)),
                hard=int((q.argmax(1) != ref.argmax(1)).sum()),
                words=int((idx != y).sum()),
            )
        )
    return result


def main():
    start = clock()
    m, tok, p, _, _, _, public = shared()
    m.requires_grad_(False)
    transitions = alphabet(tok)
    docs, _ = prepare(tok)
    row = json.loads(SHEET.read_text())["rows"][0]
    h = context(m, embeddings(m)[docs["dev"][row["i"]][row["version"]]])
    base = prefix(source(row), BITS)
    pkt = read(base, p)
    q = posterior(pkt, p, public, "prior")[0]
    ax = frame(m, p["groups"][pkt["g"]], q, BITS, once(pkt, p, public))
    reports = []
    for mode in MODES:
        w, _ = write(base, h, ax, mode, "clash_field")
        pkt, b, s, _, _ = parse(w, p)
        flow = Observation(m, p, pkt, public, b, s, proposal=once(pkt, p, public))
        evidence = contrasts(flow)
        print(mode, evidence["derivative"], flush=True)
        record = Observation(m, p, pkt, public, b, s, proposal=once(pkt, p, public))
        reports.append(dict(mode=mode, contrasts=evidence, grid=audit(record, transitions)))
        del flow, record
    save_json(ROOT / "sketch-check.json", dict(reports=reports, seconds=clock() - start))


if __name__ == "__main__":
    main()
