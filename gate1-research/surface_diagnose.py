"""Oracle neighbor and derivative checks. These labels never enter a comparison reader."""

import json

import numpy as np
from pier_story import document
from qa_flow import probability
from qa_rate import combine
from surface_demo import TEMP
from surface_field import Field, local
from surface_fit import ROOT, checked
from surface_regions import load
from surface_wire import hops, unpack

from common import save_json, verify


def with_neighbors(p, packet, truth):
    g = packet["g"]
    slope = packet["slope"]
    e = packet["edges"]
    r = e.shape[2]
    data = p["expected"][g]
    ids = p["groups"][g]
    known = ids == truth[:, None]
    assert np.all(known.sum(1) == 1)
    y = local(p, g, packet["signs"], slope)
    n = len(truth)
    correct = np.argmax(known, axis=1)
    for j, k in enumerate(hops(n)):
        i = 16 * j + np.arange(r)
        a = data[..., i] - data[..., i + 4]
        b = data[..., i + 8] + data[..., i + 12]
        right = np.roll(b[np.arange(n), correct], -k, axis=0)
        left = np.roll(a[np.arange(n), correct], k, axis=0)
        y -= np.logaddexp(0.0, -0.5 * slope * e[:, j, None, :] * (a + right[:, None, :])).sum(2)
        y -= np.logaddexp(
            0.0, -0.5 * slope * np.roll(e[:, j, None, :], k, axis=0) * (b + left[:, None, :])
        ).sum(2)
    return ids[np.arange(n), y.argmax(1)]


def derivative(field):
    x = field.initial

    def response(step, v):
        return (field.drift(x + step * v) - field.drift(x - step * v)) / (2 * step)

    # Incoming long edge to i affects the outgoing short edge from i.
    # That outgoing edge arrives at i+1, not at the source of the incoming edge.
    v = x.copy()
    v[:, 1, 0, 0] = 1.0
    z = response(1.0e-4, v)[:, 0, 1, :]
    i, channel = np.unravel_index(abs(z).argmax(), z.shape)
    v.fill(0)
    v[i, 1, 0, 0] = 1.0
    w = x.copy()
    w[i, 0, 1, channel] = 1.0
    pairs = [
        dict(
            step=h,
            forward=float((w * response(h, v)).sum()),
            reverse=float((v * response(h, w)).sum()),
        )
        for h in (1.0e-3, 1.0e-4, 1.0e-5)
    ]
    return dict(i=int(i), channel=int(channel), pairs=pairs)


def audit(doc, key, p, tok, cap, results):
    logs = {}
    targets = doc.ids
    pred = {}
    for name in ("field", "bp", "row", "once"):
        entry = results[name]
        w = verify(TEMP / f"{key}-{cap}-{name}", entry["sha256"]).read_bytes()
        packet = unpack(w, p)
        f = Field(p, packet, "f8")
        selected = f.selected(f.endpoint())
        assert int((selected == targets).sum()) == entry["mode_correct"]
        pred[name] = selected
        if name == "field":
            pred["initial"] = f.selected(f.base)
            pred["ideal"] = with_neighbors(p, packet, targets)
            logs["jacobian"] = derivative(f)
            logs["uniform_prior_entropy"] = float((-np.log(1.0 / len(f.ids[0]))))
            q = probability(f.base)
            logs["mean_entropy"] = float(-(q * np.log(q + 1.0e-99)).sum(1).mean())
            logs["missing"] = int((f.ids != targets[:, None]).all(1).sum())
    a = pred["field"] == targets
    logs["overlap"] = {}
    for name, q in pred.items():
        right = q == targets
        logs["overlap"][name] = dict(
            correct=int(right.sum()),
            field_only=int((a & ~right).sum()),
            rival_only=int((right & ~a).sum()),
            different=int((pred["field"] != q).sum()),
        )
    logs["cases"] = []
    for i in np.flatnonzero((a != (pred["once"] == targets)) | (pred["row"] != targets))[:20]:
        row = {k: tok.decode([int(z[i])]) for k, z in pred.items()}
        logs["cases"].append(dict(i=int(i), truth=tok.decode([int(targets[i])]), **row))
    return logs


def main():
    data = json.loads((ROOT / "surface-demo.json").read_text())
    tok = checked()
    p = combine(load())
    results = {}
    for i, key in enumerate(("before", "after")):
        doc = document(tok, i)
        output = results[key] = {}
        for cap in (2048, 1280):
            r = output[str(cap)] = audit(doc, key, p, tok, cap, data[key]["rates"][str(cap)])
            print(key, cap, r["jacobian"]["pairs"][1], r["missing"], r["overlap"], flush=True)
    save_json(ROOT / "surface-diagnosis.json", results)


if __name__ == "__main__":
    main()
