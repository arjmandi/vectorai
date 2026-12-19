"""Sealed cross-domain lexical experiment, one independent write and restore per version."""

import json
import resource

import numpy as np
import torch
from aligned_data import PAIRS, aligned, collections, manifest
from aligned_fit import HOME, TRACE
from aligned_write import axes, load, propose
from factor_lab import CAP, ROOT, clock
from natural_code import solve
from natural_score import isolated
from prose_data import bounds, encoder, hidden, tokenizer
from prose_score import STAGES, evaluate, grade, pair_grade

from common import digest, save_json
from lexical_read import classify
from lexical_score import NEG
from particles_data import HEAD, asset, compress, frame

RESULT = ROOT / "aligned"
PACKETS = HOME / "packets"
TYPES = ("polarity", "time", "pronoun")


def fingerprint():
    meta = manifest()
    info = dict(
        calibration=digest(TRACE),
        protocol=digest(ROOT / "aligned.md"),
        inputs=digest(ROOT / "aligned-inputs.json"),
        earlier=[digest(ROOT / f"natural-train-{k}.json") for k in (0, 1)],
    )
    f = ROOT / "aligned-freeze.json"
    if f.exists():
        assert info == json.loads(f.read_text())
    else:
        save_json(f, info)
    return meta["groups"]


def classify384(x, axis):
    return axis["active"][classify(x, axis["weights"])]


def decode(y, frm, head, axis, tag, ref):
    # Reuse the earlier frozen writers, but keep this experiment's packets separate.
    for cost, x, pred in evaluate(y, frm, head, tag, root=PACKETS):
        yield cost, x, pred
    yield dict(method="teacher384"), y, classify384(y, axis)
    for m, wire, path, used, fit, trace in propose(y, frm, axis):
        file = PACKETS / f"{tag}-{m}.bin"
        assert len(wire) == CAP and used <= CAP and not any(wire[used:])
        file.write_bytes(wire)
        r, wall = isolated(file, path)
        cost = dict(
            method=m,
            wire_sha=digest(file),
            cap=CAP,
            used=used,
            fit_s=fit,
            prior_bytes=path.stat().st_size,
            writer_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            wall_s=wall,
            read_s=float(r["read"]),
            solve_s=float(r["solve"]),
            reader_peak=int(r["peak"]),
            **trace,
        )
        x, pred = r["x"], r["ids"]
        assert x.shape == y.shape and np.isfinite(x).all()
        if ref and m == "inverse_ode":
            _, p = load("ode")
            comp = solve(wire, p, frm, steps=16)
            check = classify(compress(comp, frm), head)
            cost.update(
                reference=float(np.linalg.norm(comp - x) / np.linalg.norm(comp)),
                different=int(np.sum(check != pred)),
            )
        yield cost, x, pred


def compare(targets, preds, tok, changes):
    a, b = targets
    x, y = preds
    row = pair_grade(targets, preds, tok)
    same = changes == 0
    row.update(same=int(same.sum()), same_correct=int(np.sum(same & (x == a) & (y == b))))
    for j, key in enumerate(TYPES, 1):
        mask = changes == j
        both = (x == a) & (y == b)
        row[key] = dict(
            pairs=int(mask.sum()),
            both=int(np.sum(mask & both)),
            sensitive=int(np.sum(mask & (x != y))),
        )
        for word in PAIRS[j - 1]:
            k = tok.token_to_id(word)
            row[key][word] = int(np.sum(mask & (((a == k) & (x == a)) | ((b == k) & (y == b)))))
    return row


def measure(tag, n, targets, changes, tok, model, frm, head, axis, neg, spans):
    rows = {}
    preds = {}
    costs = []
    for stage, ids in zip(STAGES, targets, strict=True):
        t = clock()
        y = hidden(ids, tok, model)
        costs.append(clock() - t)
        supported = head[-1, ids] > -1e7
        for cost, x, pred in decode(y, frm, head, axis, f"{tag}-{stage}", n == 0):
            m = cost["method"]
            outcome = grade(y, x, ids, pred, neg, spans, supported)
            rows.setdefault(m, {})[stage] = {**outcome, **cost}
            preds.setdefault(m, []).append(pred)
        del x, y
    for m in rows:
        rows[m]["pair"] = compare(targets, preds[m], tok, changes)
    return dict(tag=tag, rows=rows, encoder_s=costs)


def main():
    from prose_data import SIZE

    RESULT.mkdir(exist_ok=True, parents=True)
    PACKETS.mkdir(exist_ok=True, parents=True)
    groups = fingerprint()
    tok = tokenizer()
    model = encoder()
    torch.set_num_threads(1)
    frm = frame()
    head = np.load(asset(HEAD))
    axis = axes()
    neg = np.array([tok.token_to_id(t) for t in NEG])
    for j, (name, n, _ids, doc, a) in enumerate(collections(tok), 1):
        t = clock()
        tag = f"{name}-{n:02}"
        dest = RESULT / f"{tag}.json"
        if dest.exists():
            continue
        targets, changes = aligned(tok, doc, a)
        spans = bounds(doc, a.offsets[:SIZE])
        data = measure(tag, n, targets, changes, tok, model, frm, head, axis, neg, spans)
        save_json(dest, data)
        keys = ("1_ode", "inverse_ode", "inverse_stack", "teacher", "teacher384")
        print(
            f"{j}/{len(groups)} {tag} {clock() - t:.2f}s {data['rows']['teacher']['pair']['polarity']['pairs']} not/now",
            [(k, data["rows"][k]["pair"]["polarity"]["both"]) for k in keys],
            flush=True,
        )


if __name__ == "__main__":
    main()
