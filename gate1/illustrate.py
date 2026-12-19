"""Post-read illustration for the beginning of Alice. No grades are changed."""

import json
from pathlib import Path

import numpy as np
from common import MINILM, save_json
from frame_isolate import run
from frame_score import path, record
from lexical_data import hidden, labels
from lexical_read import classify
from particles import probabilities, read
from particles_data import HEAD, asset, compress, frame
from record import STEPS, grid

DATA = Path("tmp/illustration.json")
EXAMPLE = 15
BINS = 64


def attention(wire, recovered):
    spec, par = read(wire)
    h = -1 / STEPS
    decay = (1 + h + h**2 / 2 + h**3 / 6 + h**4 / 24) ** STEPS
    state = np.column_stack((recovered, decay * grid(spec.n, spec.p)[0]))
    weights = probabilities(state[:EXAMPLE] @ par["q"].T, state @ par["k"].T)
    edges = np.arange(BINS + 1) * spec.n // BINS
    mass = np.add.reduceat(weights, edges[:-1], axis=1)
    np.testing.assert_allclose(mass.sum(axis=1), 1)
    return edges, mass


def data():
    wire, _, _ = record("alice", "particle_evolving")
    state, _, words, _ = run(wire)
    # This point is the interface. All subsequent access is for evaluation and display only.
    y = compress(hidden("alice")[:EXAMPLE], frame())
    ids = labels("alice")
    first = classify(y, np.load(asset(HEAD)))
    assert len(state) == len(ids) == 36219
    score = json.loads(path("alice", "particle_evolving").read_text())["score"]
    np.testing.assert_allclose(score["top1_pct"], 100 * (ids == words).mean(), atol=1e-8)
    vocab = (MINILM / "vocab.txt").read_text().splitlines()
    edges, mass = attention(wire, state)
    res = state[:EXAMPLE]
    peak = float(max(abs(y).max(), abs(res).max()))
    return dict(
        sites=len(state),
        bytes=len(wire),
        hits=int((ids == words).sum()),
        edges=edges.tolist(),
        peak=peak,
        points=[
            dict(
                target=vocab[ids[i]],
                best=vocab[first[i]],
                predicted=vocab[words[i]],
                # Dimensionless display levels. The original arrays are absent from this page.
                source=np.rint(y[i] / peak * 32767).astype(int).tolist(),
                restored=np.rint(res[i] / peak * 32767).astype(int).tolist(),
                weights=np.round(mass[i], 9).tolist(),
            )
            for i in range(EXAMPLE)
        ],
    )


def render(observations):
    page = Path("illustrate.html").read_text()
    if page.count("DATA_GOES_HERE") != 1:
        raise ValueError("Missing or repeated data marker")
    payload = json.dumps(observations, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    page = page.replace("DATA_GOES_HERE", payload.replace("<", "\\u003c"))
    dest = Path("output/Vectorai-Embeddings.html")
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(page)
    return dest


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--read-only", action="store_true")
    parser.add_argument("--render-only", action="store_true")
    opts = parser.parse_args()
    if not opts.render_only:
        save_json(DATA, data())
    observation = json.loads(DATA.read_text())
    print(observation["hits"], observation["sites"])
    for row in observation["points"]:
        print(row["target"], row["best"], row["predicted"])
    if not opts.read_only:
        print(render(observation))
