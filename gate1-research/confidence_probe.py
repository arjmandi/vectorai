"""One already seen document. Compare unsupervised writer penalties on a fixed candidate set."""

import json

import numpy as np
from drop_data import split
from surface_fit import ROOT
from surface_public import context, embeddings
from turn_wire import posterior
from turn_write import prepare, shared

from common import save_json


def risk(q, g, p, labels):
    required = p["groups"][g] == labels[:, None]
    mass = np.sum(q * required, axis=1)
    # Include any omitted target at the same finite floor.
    penalty = -np.log(np.maximum(1.0e-12, mass))
    return dict(
        mean_log=float(penalty.mean()),
        maximum=float(penalty.max()),
        brier=float((np.square(q - required).sum(1)).mean()),
        expected=float((1.0 - mass).mean()),
        missing=int((~required.any(1)).sum()),
    )


def loss_table(squared, mismatch, penalties):
    return dict(
        original=squared + mismatch,
        state=squared,
        log=squared + penalties["mean_log"],
        brier=squared + penalties["brier"],
        linear=squared + penalties["expected"],
        maximum=penalties["maximum"] + squared,
    )


def main():
    m, tok, p, d, _, _ = shared()
    raw = split(tok)[0]["dev"][1]
    h = context(m, embeddings(m)[raw.ids])
    base = prepare(h, m, p, d, 377, 13)
    observed = json.loads((ROOT / "turn-lesion.json").read_text())
    out = {}
    for mode in ("field", "row", "once", "fast"):
        records = [item for item in observed if item["mode"] == mode]
        candidates = []
        for r in records:
            i = r["index"]
            pkt = base["candidates"][i // 2][2]
            q, _ = posterior(pkt, p, mode)
            g = pkt["g"]
            labels = base["labels"]
            err = np.mean(p["groups"][g, q.argmax(1)] != labels)
            state = r["loss"] - err
            penalty = risk(q, g, p, labels)
            losses = loss_table(float(state), float(err), penalty)
            candidates.append(dict(i=i, penalty=penalty, losses=losses))
        selected = {
            k: min(candidates, key=lambda r: r["losses"][k])["i"] for k in candidates[0]["losses"]
        }
        out[mode] = dict(choices=candidates, selected=selected)
        print(mode, selected, flush=True)
    save_json(ROOT / "confidence-probe.json", out)


if __name__ == "__main__":
    main()
