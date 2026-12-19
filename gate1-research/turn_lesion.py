"""One seen development document. Did the selector discard a better record?"""

import hashlib
import json

import numpy as np
from drop_data import align, split
from drop_grade import grade
from surface_fit import ROOT
from surface_grade import decoded
from surface_public import context, embeddings
from turn_isolate import worker
from turn_trial import names
from turn_wire import posterior, tag
from turn_write import prepare, shared

from common import save_json


def review(pkt, p, doc, tok, mode):
    q, _ = posterior(pkt, p, mode)
    out = []
    for i in (15, 90):
        g = pkt["g"][i]
        candidates = p["groups"][g]
        truth = np.flatnonzero(candidates == doc.ids[i])
        if not len(truth):
            raise ValueError("Required direction outside the region")
        a = truth[0]
        j = q[i].argmax()
        out.append(
            dict(
                i=i,
                group=int(g),
                copies=int((doc.ids == doc.ids[i]).sum()),
                sites=int(np.sum(pkt["g"] == g)),
                bits=int(np.count_nonzero(pkt["signs"][i])),
                truth_rank=1 + int(np.sum(q[i] > q[i, a])),
                truth_mass=float(q[i, a]),
                winner=decoded(tok, candidates[j : j + 1]),
                winner_mass=float(q[i, j]),
            )
        )
    return out


def main():
    m, tok, p, d, _, _ = shared()
    raw = split(tok)[0]["dev"][1]
    path, _ = names("dev", 1, 13)
    initial = json.loads(path.read_text())
    target = context(m, embeddings(m)[raw.ids])
    base = prepare(target, m, p, d, initial["cap"], 13)
    packets = []
    labels = ("row", "once", "field", "fast")
    for mode in labels:
        for j, (w, _c, pkt) in enumerate(base["candidates"]):
            for soft in (False, True):
                i = 2 * j + int(soft)
                wire = tag(w, mode, soft)
                old = initial["outcomes"][mode]
                if old["write"]["index"] == i:
                    assert hashlib.sha256(wire).hexdigest() == old["sha256"]
                packets.append((mode, i, wire, pkt))
    doc = align(tok, raw)
    prompts = [q["question"] for q in doc.question_rows]
    logs = []
    with worker() as client:
        for mode, i, wire, pkt in packets:
            old = initial["outcomes"][mode]
            result = client.ask(wire, prompts)
            y = result["ids"]
            scores = grade(doc, tok, y, result["positions"])
            same = scores["trace"] == old["trace"]
            if old["write"]["index"] == i:
                assert same
            trace = {q["qid"]: q for q in scores.pop("trace")}
            keep = sum(
                trace[q["qid"]]["verified"] * q["verified"] for q in initial["teacher"]["trace"]
            )
            watch = trace["fc998b9217bd4dd19a35810d74a8cd31"]
            row = dict(
                mode=mode,
                index=i,
                sha256=hashlib.sha256(wire).hexdigest(),
                paid=len(wire),
                selected=old["write"]["index"] == i,
                loss=old["write"]["choices"][i],
                read_s=float(result["read_s"]),
                teacher_keep=keep,
                comparison=watch["verified"],
                answer=decoded(tok, y[slice(*watch["range"])])[:42],
                affected=review(pkt, p, doc, tok, mode),
                **scores,
            )
            logs.append(row)
            print(
                mode,
                i,
                row["selected"],
                round(row["loss"], 6),
                row["top1"],
                keep,
                row["verified"],
                watch["verified"],
                flush=True,
            )
    save_json(ROOT / "turn-lesion.json", logs)


if __name__ == "__main__":
    main()
